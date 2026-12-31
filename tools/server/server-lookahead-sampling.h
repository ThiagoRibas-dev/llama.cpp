#pragma once

#include "sampling.h"

#include <array>
#include <chrono>
#include <stdexcept>

// This is a sampler gate only, not a complete server capability check.
inline bool server_lookahead_sampling_is_greedy(const common_params_sampling & p) {
    if (p.temp != 0.0f || p.dynatemp_range != 0.0f || p.mirostat != 0 || p.n_probs != 0 ||
            p.backend_sampling || p.samplers.empty() || p.samplers.back() != COMMON_SAMPLER_TYPE_TEMPERATURE) return false;
    for (const auto sampler : p.samplers) {
        switch (sampler) {
            case COMMON_SAMPLER_TYPE_PENALTIES:
            case COMMON_SAMPLER_TYPE_DRY:
            case COMMON_SAMPLER_TYPE_TOP_N_SIGMA:
            case COMMON_SAMPLER_TYPE_TOP_K:
            case COMMON_SAMPLER_TYPE_TYPICAL_P:
            case COMMON_SAMPLER_TYPE_TOP_P:
            case COMMON_SAMPLER_TYPE_MIN_P:
            case COMMON_SAMPLER_TYPE_TEMPERATURE:
                break;
            case COMMON_SAMPLER_TYPE_XTC:
                if (p.xtc_probability != 0.0f) return false;
                break;
            default:
                return false;
        }
    }
    return true;
}

// The caller must pass the live sampler's actual configuration and serialize access.
// Backend sampling is unsupported; commit replaces the live sampler pointer.
class server_lookahead_sampling {
public:
    static constexpr size_t target_capacity = 32; // reference n-gram depth limit
    explicit server_lookahead_sampling(common_sampler_ptr & live, const common_params_sampling & params) :
            live_(live), original_(live.get()) {
        if (!original_ || !server_lookahead_sampling_is_greedy(params)) throw std::invalid_argument("lookahead requires a supported greedy sampler");
        const auto start = std::chrono::steady_clock::now();
        staged_.reset(common_sampler_clone(original_));
        clone_time_ = std::chrono::steady_clock::now() - start;
        if (!staged_) throw std::runtime_error("failed to clone sampler");
    }

    server_lookahead_sampling(const server_lookahead_sampling &) = delete;
    server_lookahead_sampling & operator=(const server_lookahead_sampling &) = delete;

    std::chrono::nanoseconds clone_time() const { return clone_time_; }
    std::chrono::nanoseconds proposal_time() const { return proposal_time_; }

    // Reports ownership of the cloned or swapped-out sampler, not allocator RSS.
    bool has_snapshot() const noexcept { return staged_ != nullptr; }

    // Pointer equality does not detect in-place sampler mutation; caller must serialize.
    bool same_live_sampler() const noexcept { return live_.get() == original_; }
    bool ready_to_commit() const noexcept {
        return !terminal_ && !failed_ && staged_ && same_live_sampler() && accepted_ > 0;
    }
    void discard() noexcept {
        terminal_ = true;
        staged_.reset();
    }

    // Proposals use a clone of the current staged history without advancing it.
    llama_token proposal(llama_context * ctx, int row) {
        const auto start = std::chrono::steady_clock::now();
        try {
            check_active(ctx);
            llama_token token;
            {
                common_sampler_ptr copy(common_sampler_clone(staged_.get()));
                if (!copy) throw std::runtime_error("failed to clone proposal sampler");
                token = common_sampler_sample(copy.get(), ctx, row);
                if (token == LLAMA_TOKEN_NULL) throw std::runtime_error("lookahead proposal failed");
            }
            proposal_time_ += std::chrono::steady_clock::now() - start;
            return token;
        } catch (...) {
            proposal_time_ += std::chrono::steady_clock::now() - start;
            failed_ = true;
            staged_.reset();
            throw;
        }
    }

    llama_token target(llama_context * ctx, int row) {
        try {
            check_active(ctx);
            if (accepted_ == target_capacity) throw std::overflow_error("lookahead target count exceeded");
            const auto token = common_sampler_sample(staged_.get(), ctx, row);
            if (token == LLAMA_TOKEN_NULL) throw std::runtime_error("lookahead sampling failed");
            common_sampler_accept(staged_.get(), token, true);
            targets_[accepted_++] = token;
            return token;
        } catch (...) {
            failed_ = true;
            staged_.reset();
            throw;
        }
    }

    // Call only after the selected KV path is committed and before streaming.
    bool commit() noexcept {
        if (!ready_to_commit()) {
            terminal_ = true;
            staged_.reset();
            return false;
        }
        live_.swap(staged_);
        terminal_ = true;
        staged_.reset();
        return true;
    }

private:
    template <typename Lease, typename Sampling, typename Window> friend class server_lookahead_round_commit;
    size_t staged_target_count() const noexcept { return accepted_; }
    llama_token staged_target_at(size_t i) const noexcept { return targets_[i]; }

    void check_active(llama_context * ctx) const {
        if (terminal_ || failed_ || !ctx || !staged_ || live_.get() != original_) throw std::logic_error("inactive lookahead sampler");
    }

    common_sampler_ptr & live_;
    common_sampler * original_ = nullptr;
    common_sampler_ptr staged_;
    std::array<llama_token, target_capacity> targets_{};
    size_t accepted_ = 0;
    bool failed_ = false;
    bool terminal_ = false;
    std::chrono::nanoseconds clone_time_{0};
    std::chrono::nanoseconds proposal_time_{0};
};
