#pragma once

#include "llama.h"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

// Exclusive first-milestone lease: one request slot (sequence 0), followed by
// W + G internal sequences. Caller must serialize access on the context thread,
// restrict this to tested pure-attention memory, and explicitly commit/abort
// before the memory is destroyed. This does not reserve capacity or gate server
// settings. Abort restores only KV positions; the caller must restore sampler,
// prompt, and window state and quarantine after backend failures as appropriate.
class server_lookahead_sequences {
public:
    server_lookahead_sequences(int32_t slots, uint32_t capacity, int32_t width, int32_t max_ngrams) {
        if (slots != 1 || width < 1 || width > 128 || max_ngrams < 1 || max_ngrams > 128 ||
                (uint64_t) 1 + width + max_ngrams > capacity) {
            throw std::invalid_argument("unsupported lookahead sequence capacity");
        }
        first_verification_ = 1 + width;
        ids_.reserve(1 + width + max_ngrams);
        for (int32_t i = 0; i < 1 + width + max_ngrams; ++i) ids_.push_back(i);
    }

    server_lookahead_sequences(const server_lookahead_sequences &) = delete;
    server_lookahead_sequences & operator=(const server_lookahead_sequences &) = delete;
    server_lookahead_sequences(server_lookahead_sequences &&) = delete;
    server_lookahead_sequences & operator=(server_lookahead_sequences &&) = delete;

    const std::vector<llama_seq_id> & ids() const { return ids_; }
    // The width fixes the boundary between window and verification IDs.
    bool matches_partition(int32_t width, int32_t max_ngrams) const {
        return width > 0 && max_ngrams > 0 && width == first_verification_ - 1 &&
                (uint64_t) 1 + (uint64_t) width + (uint64_t) max_ngrams == ids_.size();
    }
    bool active() const { return memory_ != nullptr; }
    bool poisoned() const { return poisoned_; }
    uint64_t generation() const { return generation_; }
    bool owns(llama_memory_t memory) const { return memory && memory_ == memory && !poisoned_; }
    bool owns(llama_memory_t memory, uint64_t generation) const {
        return owns(memory) && generation == generation_;
    }
    // Permanently disable reuse of this lease when the caller already verified
    // ownership of `generation` (including right after commit() released IDs if
    // a downstream stage commit fails). Never poisons a different generation.
    void poison(uint64_t generation) noexcept {
        if (generation != 0 && generation == generation_) {
            poisoned_ = true;
        }
    }

    // Reject stale internal IDs before making any changes. Sequence copy has no
    // status return, so verify the copied position bounds and clean up on error.
    bool acquire(llama_memory_t memory) {
        if (!memory || memory_ || poisoned_ || generation_ == std::numeric_limits<uint64_t>::max()) return false;
        try {
            const llama_pos lo = llama_memory_seq_pos_min(memory, ids_[0]);
            const llama_pos hi = llama_memory_seq_pos_max(memory, ids_[0]);
            if (lo < 0 || hi < lo || hi >= std::numeric_limits<llama_pos>::max() - 1) return false;
            for (size_t i = 1; i < ids_.size(); ++i) {
                if (llama_memory_seq_pos_min(memory, ids_[i]) != -1 || llama_memory_seq_pos_max(memory, ids_[i]) != -1) return false;
            }
            memory_ = memory;
            ++generation_; // never reuse a token, including after a partial acquire failure
            owner_min_ = lo;
            owner_max_ = hi;
            for (size_t i = 1; i < ids_.size(); ++i) {
                llama_memory_seq_cp(memory_, ids_[0], ids_[i], -1, -1);
                if (llama_memory_seq_pos_min(memory_, ids_[i]) != lo || llama_memory_seq_pos_max(memory_, ids_[i]) != hi) {
                    release_temporary();
                    return false;
                }
            }
            return true;
        } catch (...) {
            if (memory_) release_temporary();
            poisoned_ = true; // unknown backend state, even if temporary IDs were removed
            return false;
        }
    }

    // Commit the evaluated prefix [round_start, end) of the selected path.
    // The owner must contain exactly the round root at round_start. end is
    // exclusive, and the final sampled-but-unevaluated token is not included.
    // Any failure after mutation poisons the context; caller must quarantine it.
    bool commit(llama_seq_id selected, llama_pos round_start, llama_pos end) {
        if (!memory_ || poisoned_ || round_start < 0 || end <= round_start) return false;
        const bool owner = selected == ids_[0];
        if (!owner && (selected < first_verification_ || (size_t) selected >= ids_.size())) return false;
        try {
            const auto owner_min = llama_memory_seq_pos_min(memory_, ids_[0]);
            if (owner_min != owner_min_ || round_start < owner_max_ || (int64_t) round_start > (int64_t) owner_max_ + 1 ||
                    owner_min > round_start || llama_memory_seq_pos_max(memory_, ids_[0]) != round_start ||
                    (owner && (int64_t) end != (int64_t) round_start + 1) ||
                    llama_memory_seq_pos_min(memory_, selected) > round_start ||
                    llama_memory_seq_pos_min(memory_, selected) < 0 || llama_memory_seq_pos_max(memory_, selected) < end - 1) return false;

            if (!owner) {
                if (!llama_memory_seq_rm(memory_, ids_[0], round_start, -1)) { poisoned_ = true; return false; }
                llama_memory_seq_cp(memory_, selected, ids_[0], round_start, end);
            }
            if (llama_memory_seq_pos_min(memory_, ids_[0]) != owner_min ||
                    llama_memory_seq_pos_max(memory_, ids_[0]) != end - 1) {
                poisoned_ = true;
                return false;
            }
            if (!release_temporary()) { poisoned_ = true; return false; }
            return true;
        } catch (...) {
            poisoned_ = true;
            return false;
        }
    }

    // Release without rollback only when observed owner bounds are unchanged.
    // Bounds cannot detect holes or content mutation within the saved prefix.
    bool release() {
        if (!memory_) return !poisoned_;
        if (poisoned_) return false;
        try {
            const auto lo = llama_memory_seq_pos_min(memory_, ids_[0]);
            const auto hi = llama_memory_seq_pos_max(memory_, ids_[0]);
            if (lo != owner_min_ || hi < owner_max_) { poisoned_ = true; return false; }
            if (hi != owner_max_) return false;
            return release_temporary();
        } catch (...) {
            poisoned_ = true;
            return false;
        }
    }

    // Rewind a successfully/recoverably decoded pure-attention round to the
    // owner bounds captured by acquire, then release temporary sequences. The
    // caller must guarantee the saved prefix was append-only and unmodified;
    // bounds alone cannot detect holes or changed contents. This is not a
    // checkpoint or proof that a fatal backend error is recoverable.
    bool abort() {
        if (!memory_) return !poisoned_;
        if (poisoned_) return false;
        try {
            const auto lo = llama_memory_seq_pos_min(memory_, ids_[0]);
            const auto hi = llama_memory_seq_pos_max(memory_, ids_[0]);
            if (lo != owner_min_ || hi < owner_max_) { poisoned_ = true; return false; }
            if (hi > owner_max_ && !llama_memory_seq_rm(memory_, ids_[0], owner_max_ + 1, -1)) {
                poisoned_ = true;
                return false;
            }
            if (llama_memory_seq_pos_min(memory_, ids_[0]) != owner_min_ ||
                    llama_memory_seq_pos_max(memory_, ids_[0]) != owner_max_) {
                poisoned_ = true;
                return false;
            }
            return release_temporary();
        } catch (...) {
            poisoned_ = true;
            return false;
        }
    }

private:
    // Never clear wildcard IDs. On failure retain the lease and poison it so
    // the caller must quarantine the context rather than reuse dirty IDs.
    bool release_temporary() {
        bool ok = true;
        for (size_t i = 1; i < ids_.size(); ++i) {
            try {
                if (!llama_memory_seq_rm(memory_, ids_[i], -1, -1) ||
                        llama_memory_seq_pos_min(memory_, ids_[i]) != -1 || llama_memory_seq_pos_max(memory_, ids_[i]) != -1) ok = false;
            } catch (...) {
                ok = false;
            }
        }
        if (ok) memory_ = nullptr;
        else poisoned_ = true;
        return ok;
    }

    std::vector<llama_seq_id> ids_;
    llama_memory_t memory_ = nullptr;
    uint64_t generation_ = 0;
    int32_t first_verification_ = 0;
    llama_pos owner_min_ = -1;
    llama_pos owner_max_ = -1;
    bool poisoned_ = false;
};
