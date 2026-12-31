#pragma once

#include "llama.h"

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

// Exclusive first-milestone lease: one request slot (sequence 0), followed by
// W + G internal sequences. Caller must serialize access on the context thread,
// restrict this to tested pure-attention memory, and call release() before the
// memory is destroyed. This does not reserve capacity or gate server settings.
class server_lookahead_sequences {
public:
    server_lookahead_sequences(int32_t slots, uint32_t capacity, int32_t width, int32_t max_ngrams) {
        if (slots != 1 || width < 1 || width > 128 || max_ngrams < 1 || max_ngrams > 128 ||
                (uint64_t) 1 + width + max_ngrams > capacity) {
            throw std::invalid_argument("unsupported lookahead sequence capacity");
        }
        ids_.reserve(1 + width + max_ngrams);
        for (int32_t i = 0; i < 1 + width + max_ngrams; ++i) ids_.push_back(i);
    }

    server_lookahead_sequences(const server_lookahead_sequences &) = delete;
    server_lookahead_sequences & operator=(const server_lookahead_sequences &) = delete;
    server_lookahead_sequences(server_lookahead_sequences &&) = delete;
    server_lookahead_sequences & operator=(server_lookahead_sequences &&) = delete;

    const std::vector<llama_seq_id> & ids() const { return ids_; }
    bool active() const { return memory_ != nullptr; }

    // Reject stale internal IDs before making any changes. Sequence copy has no
    // status return, so verify the copied position bounds and clean up on error.
    bool acquire(llama_memory_t memory) {
        if (!memory || memory_) return false;
        const llama_pos lo = llama_memory_seq_pos_min(memory, ids_[0]);
        const llama_pos hi = llama_memory_seq_pos_max(memory, ids_[0]);
        if (lo < 0 || hi < lo) return false;
        for (size_t i = 1; i < ids_.size(); ++i) {
            if (llama_memory_seq_pos_min(memory, ids_[i]) != -1 || llama_memory_seq_pos_max(memory, ids_[i]) != -1) return false;
        }
        memory_ = memory;
        for (size_t i = 1; i < ids_.size(); ++i) {
            llama_memory_seq_cp(memory_, ids_[0], ids_[i], -1, -1);
            if (llama_memory_seq_pos_min(memory_, ids_[i]) != lo || llama_memory_seq_pos_max(memory_, ids_[i]) != hi) {
                release(); // on failure active() remains true and the caller must quarantine the context
                return false;
            }
        }
        return true;
    }

    // Never clear the owner or wildcard IDs. On failure retain the lease so the
    // caller can retry or quarantine the context rather than reuse dirty IDs.
    bool release() {
        if (!memory_) return true;
        bool ok = true;
        for (size_t i = 1; i < ids_.size(); ++i) {
            if (!llama_memory_seq_rm(memory_, ids_[i], -1, -1) ||
                    llama_memory_seq_pos_min(memory_, ids_[i]) != -1 || llama_memory_seq_pos_max(memory_, ids_[i]) != -1) ok = false;
        }
        if (ok) memory_ = nullptr;
        return ok;
    }

private:
    std::vector<llama_seq_id> ids_;
    llama_memory_t memory_ = nullptr;
};
