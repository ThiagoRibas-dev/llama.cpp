#pragma once

#include "server-lookahead.h"

#include <cstdint>
#include <memory>
#include <stdexcept>

// Test-only building block for staging one round's reference-window changes.
// The caller must serialize access, keep live alive and budget process memory.
// This is NOT a combined KV/sampler/window transaction or a scheduler gate.
// A failure after KV or sampler commit can leave inconsistent state: quarantine
// the context/request instead of streaming or reusing it.
class server_lookahead_window_stage {
public:
    // The limit covers an upper bound on logical clone payload, not allocator
    // overhead, existing live state, logits, model/KV, or process-wide memory.
    // A second full state is temporarily resident through commit or discard.
    server_lookahead_window_stage(server_lookahead_reference & live, uint64_t max_clone_payload) :
            live_(live), revision_(live.get_revision()) {
        const auto bound = server_lookahead_reference::estimated_payload_bytes(
                live.get_vocab_size(), live.get_width(), live.get_ngram_size(), live.get_max_ngrams());
        if (bound > max_clone_payload) throw std::invalid_argument("lookahead window clone exceeds payload budget");
        staged_ = std::make_unique<server_lookahead_reference>(live);
    }
    server_lookahead_window_stage(server_lookahead_reference &&, uint64_t) = delete;
    server_lookahead_window_stage(const server_lookahead_window_stage &) = delete;
    server_lookahead_window_stage & operator=(const server_lookahead_window_stage &) = delete;

    void advance(const std::vector<llama_token> & samples, bool first_sample) {
        try {
            if (terminal_ || failed_ || !staged_ || live_.get_revision() != revision_) {
                throw std::logic_error("inactive or stale lookahead window stage");
            }
            staged_->advance(samples, first_sample);
        } catch (...) {
            failed_ = true;
            throw;
        }
    }

    // Call only after deciding the round can commit. A successful swap cannot
    // throw, but coordination with KV and sampler commit is the caller's job.
    bool commit() noexcept {
        if (terminal_) return false;
        terminal_ = true;
        if (failed_ || !staged_ || live_.get_revision() != revision_) return false;
        if (staged_->revision_ != revision_) {
            live_.count.swap(staged_->count);
            live_.head.swap(staged_->head);
            live_.pool.swap(staged_->pool);
            live_.levels.swap(staged_->levels);
            live_.revision_ = staged_->revision_;
        }
        staged_.reset();
        return true;
    }

private:
    server_lookahead_reference & live_;
    uint64_t revision_;
    std::unique_ptr<server_lookahead_reference> staged_;
    bool failed_ = false;
    bool terminal_ = false;
};
