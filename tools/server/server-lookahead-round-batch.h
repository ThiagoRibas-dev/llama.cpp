#pragma once

#include "server-batch.h"
#include "server-lookahead-budget.h"
#include "server-lookahead-sequences.h"

#include <algorithm>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <utility>

// Exclusive, single-use decode submission for a reference round. It does not
// integrate into the server scheduler: the caller must hold the lease, prevent
// all other context/slot/sampler/window mutations through decode and commit/abort,
// keep the context, lease and reference state alive, gate the task and sampler, and handle output, cancellation and backend errors.
// In particular this is NOT a KV reservation, checkpoint or rollback handler.
// On decode_error or exception, quarantine the context; even an abort may have
// changed backend state. Only resource_rejected carries an admission reason.
class server_lookahead_round_batch {
public:
    enum class status { ok, context_changed, lease_changed, window_changed, position_changed, resource_rejected, decode_error, already_used };
    struct result {
        status state;
        int backend_code;
        server_lookahead_admission admission;
    };

    server_lookahead_round_batch(llama_context * ctx, int64_t slot_positions,
            const server_lookahead_reference & state, llama_token root, llama_pos pos,
            const server_lookahead_sequences & lease) :
            ctx_(ctx), slot_positions_(slot_positions), lease_(lease), lease_generation_(lease.generation()),
            reference_(state), reference_revision_(state.get_revision()), vocab_(state.get_vocab_size()), width_(state.get_width()),
            ngram_size_(state.get_ngram_size()), max_ngrams_(state.get_max_ngrams()), pos_(pos) {
        if (!context_ready() || !lease_.owns(llama_get_memory(ctx_), lease_generation_) ||
                !lease_.matches_partition(width_, max_ngrams_) || lease_.ids()[0] != 0 ||
                vocab_ != llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(ctx_))) || !append_position()) {
            throw std::invalid_argument("unsupported lookahead context, lease, or position");
        }
        server_lookahead_budget budget;
        if (preflight(budget) != server_lookahead_admission::ok) {
            throw std::invalid_argument("lookahead round resource preflight failed");
        }
        auto plan = state.plan(root, pos_, lease_.ids());
        validate_plan(plan, budget);
        auto staged = std::make_unique<server_batch>();
        staged->init(ctx_, (int32_t) plan.rows.size(), llama_model_n_embd_inp(llama_get_model(ctx_)));
        for (const auto & row : plan.rows) {
            if (!staged->add_shared(0, row.token, row.pos, row.seq_ids, row.output, false)) {
                throw std::runtime_error("failed to stage lookahead round batch");
            }
        }
        // One complete view only: the encapsulated batch is never exposed for
        // mixed-slot additions, slicing, preemption, or batch-size retries.
        staged->render(0, staged->size());
        plan_ = std::move(plan);
        batch_ = std::move(staged);
    }

    // Reference members do not extend the lifetime of constructor arguments.
    // Reject direct temporaries; callers still must keep lvalues alive.
    server_lookahead_round_batch(llama_context *, int64_t, const server_lookahead_reference &&,
            llama_token, llama_pos, const server_lookahead_sequences &) = delete;
    server_lookahead_round_batch(llama_context *, int64_t, const server_lookahead_reference &,
            llama_token, llama_pos, const server_lookahead_sequences &&) = delete;

    server_lookahead_round_batch(const server_lookahead_round_batch &) = delete;
    server_lookahead_round_batch & operator=(const server_lookahead_round_batch &) = delete;
    const server_lookahead_plan & plan() const { return plan_; }
    uint64_t lease_generation() const noexcept { return lease_generation_; }
    uint64_t reference_revision() const noexcept { return reference_revision_; }

    result decode() {
        if (attempted_) return {status::already_used, 0, server_lookahead_admission::ok};
        attempted_ = true;
        if (!context_ready()) return {status::context_changed, 0, server_lookahead_admission::ok};
        if (!lease_.owns(llama_get_memory(ctx_), lease_generation_)) return {status::lease_changed, 0, server_lookahead_admission::ok};
        if (reference_.get_revision() != reference_revision_) return {status::window_changed, 0, server_lookahead_admission::ok};
        if (!append_position()) return {status::position_changed, 0, server_lookahead_admission::ok};
        server_lookahead_budget budget;
        const auto admission = preflight(budget);
        if (admission != server_lookahead_admission::ok) return {status::resource_rejected, 0, admission};
        const int ret = llama_process(ctx_, LLAMA_PROCESS_TYPE_DECODE, batch_->view.get());
        if (ret == 0) llama_synchronize(ctx_);
        return {ret == 0 ? status::ok : status::decode_error, ret, admission};
    }

private:
    void validate_plan(const server_lookahead_plan & plan, const server_lookahead_budget & budget) const {
        if (plan.rows.empty() || plan.rows.size() > budget.batch_rows ||
                plan.candidates.size() > (size_t) max_ngrams_ || plan.window_rows.size() != (size_t) width_ ||
                plan.rows[0].seq_ids != lease_.ids() || plan.rows[0].pos != pos_ || !plan.rows[0].output) {
            throw std::logic_error("invalid lookahead plan dimensions");
        }
        size_t n_outputs = 0;
        for (const auto & row : plan.rows) {
            if (row.token < 0 || row.token >= vocab_ || row.pos < pos_ ||
                    (uint64_t) row.pos > (uint64_t) pos_ + budget.max_position_offset || row.seq_ids.empty()) {
                throw std::logic_error("invalid lookahead plan row");
            }
            for (const auto id : row.seq_ids) {
                if (std::find(lease_.ids().begin(), lease_.ids().end(), id) == lease_.ids().end()) {
                    throw std::logic_error("lookahead row uses an unleased sequence");
                }
            }
            n_outputs += row.output;
        }
        if (n_outputs > budget.output_rows) throw std::logic_error("lookahead plan exceeds output budget");
        for (size_t i = 0; i < plan.window_rows.size(); ++i) {
            const auto row = plan.window_rows[i];
            if (row <= 0 || (size_t) row >= plan.rows.size() || !plan.rows[row].output ||
                    std::find(plan.window_rows.begin(), plan.window_rows.begin() + i, row) != plan.window_rows.begin() + i) {
                throw std::logic_error("invalid lookahead window output");
            }
        }
        // Also validate the verifier's root/candidate index and membership rules.
        (void) server_lookahead_verifier(plan);
    }

    bool context_ready() const { return ctx_ && llama_lookahead_context_supported(ctx_); }
    bool append_position() const {
        const auto max_pos = llama_memory_seq_pos_max(llama_get_memory(ctx_), 0);
        return max_pos >= 0 && (int64_t) max_pos + 1 == pos_;
    }
    server_lookahead_admission preflight(server_lookahead_budget & budget) const {
        const auto cap = server_lookahead_context_capacity(ctx_, slot_positions_);
        return server_lookahead_preflight(vocab_, width_, ngram_size_, max_ngrams_, pos_, cap, budget);
    }

    llama_context * ctx_;
    int64_t slot_positions_;
    const server_lookahead_sequences & lease_;
    uint64_t lease_generation_;
    const server_lookahead_reference & reference_;
    uint64_t reference_revision_;
    int32_t vocab_;
    int32_t width_;
    int32_t ngram_size_;
    int32_t max_ngrams_;
    llama_pos pos_;
    server_lookahead_plan plan_;
    std::unique_ptr<server_batch> batch_;
    bool attempted_ = false;
};
