#pragma once

#include "llama.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <utility>

// Fixed capacity equals the reference helper's maximum n-gram depth. Tokens
// are still subject to the server's stop/response rules after handoff.
struct server_lookahead_committed_tokens {
    static constexpr size_t capacity = 32;
    std::array<llama_token, capacity> tokens{};
    size_t size = 0;
};

// Non-owning, test-only finalization seam for an already-decoded round. It does
// not verify candidates, enforce task eligibility, own the scheduler, handle
// streaming, stop strings, request cancellation, or make separate commits atomic.
// The caller must hold context-thread exclusivity, keep all dependencies alive,
// pair the lease/sampler/window with the same round, pass the lease generation
// captured by its batch, stage only verifier-selected samples up to the chosen
// stop boundary, and never publish sampled tokens before this helper succeeds.
// Any partial commit or uncertain backend state requires quarantine; this
// helper reports that outcome but cannot itself invalidate a server context.
// Destruction does not abort a lease: explicitly commit, cancel, or quarantine.
template <typename Lease, typename Sampling, typename Window>
class server_lookahead_round_commit {
    static_assert(noexcept(std::declval<Sampling &>().discard()), "sampler discard must not throw");
    static_assert(noexcept(std::declval<Window &>().discard()), "window discard must not throw");
public:
    enum class result { committed, rejected, cancelled, quarantine, already_finished };

    server_lookahead_round_commit(Lease & lease, Sampling & sampler, Window & window,
            llama_memory_t memory, uint64_t batch_generation, llama_pos start, llama_seq_id selected, int32_t max_tokens) noexcept :
            lease_(lease), sampler_(sampler), window_(window), memory_(memory), generation_(batch_generation),
            start_(start), selected_(selected), max_tokens_(max_tokens) {}
    server_lookahead_round_commit(const server_lookahead_round_commit &) = delete;
    server_lookahead_round_commit & operator=(const server_lookahead_round_commit &) = delete;

    result commit() noexcept {
        if (state_ != state::open) return result::already_finished;
        state_ = state::closed;
        try {
            if (!lease_.owns(memory_, generation_)) return finish_quarantine();
            // A stale or failed stage may indicate untracked request mutation;
            // do not claim recoverability or abort another owner's state.
            if (!sampler_.ready_to_commit() || !window_.ready_to_commit()) return finish_quarantine();
            const size_t count = sampler_.staged_target_count();
            if (start_ < 0 || max_tokens_ < 1 || max_tokens_ > (int32_t) server_lookahead_committed_tokens::capacity ||
                    count == 0 || count > (size_t) max_tokens_ ||
                    (uint64_t) start_ + count > (uint64_t) std::numeric_limits<llama_pos>::max()) {
                return abort_before_commit(result::rejected);
            }
            server_lookahead_committed_tokens pending;
            pending.size = count;
            for (size_t i = 0; i < count; ++i) pending.tokens[i] = sampler_.staged_target_at(i);
            const auto end = (llama_pos) ((uint64_t) start_ + count);
            // Once KV commit begins, a failure may have changed state. Do not
            // try to roll it back here or expose any of the pending tokens.
            if (!lease_.commit(selected_, start_, end) || !sampler_.commit() || !window_.commit()) {
                return finish_quarantine();
            }
            output_ = pending;
            state_ = state::committed;
            return result::committed;
        } catch (...) {
            return finish_quarantine();
        }
    }

    // Only for a recoverable, append-only round; never use after an uncertain
    // backend failure. Stale lease/window or replaced sampler are quarantined.
    // Sampler pointer equality cannot detect in-place mutation.
    result cancel() noexcept {
        if (state_ != state::open) return result::already_finished;
        state_ = state::closed;
        try {
            if (!lease_.owns(memory_, generation_) || !sampler_.same_live_sampler() || !window_.same_live_revision()) {
                return finish_quarantine();
            }
            return abort_before_commit(result::cancelled);
        } catch (...) {
            return finish_quarantine();
        }
    }

    // Explicitly report an unsafe backend error without attempting KV repair.
    result quarantine() noexcept {
        if (state_ != state::open) return result::already_finished;
        state_ = state::closed;
        return finish_quarantine();
    }

    // At most one handoff and only after all three commits succeed. A nonempty
    // destination is not overwritten. Processing tokens is not itself streaming.
    bool take(server_lookahead_committed_tokens & out) noexcept {
        if (state_ != state::committed || out.size != 0) return false;
        out = output_;
        state_ = state::taken;
        return true;
    }

private:
    enum class state { open, closed, committed, taken };

    void discard_stages() noexcept {
        sampler_.discard();
        window_.discard();
    }
    result finish_quarantine() noexcept {
        discard_stages();
        return result::quarantine;
    }
    result abort_before_commit(result success) {
        const bool clean = lease_.abort();
        discard_stages();
        return clean ? success : result::quarantine;
    }

    Lease & lease_;
    Sampling & sampler_;
    Window & window_;
    llama_memory_t memory_;
    uint64_t generation_;
    llama_pos start_;
    llama_seq_id selected_;
    int32_t max_tokens_;
    state state_ = state::open;
    server_lookahead_committed_tokens output_{};
};
