#pragma once

#include "sampling.h"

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
            throw;
        }
    }

    llama_token target(llama_context * ctx, int row) {
        try {
            check_active(ctx);
            const auto token = common_sampler_sample(staged_.get(), ctx, row);
            if (token == LLAMA_TOKEN_NULL) throw std::runtime_error("lookahead sampling failed");
            common_sampler_accept(staged_.get(), token, true);
            ++accepted_;
            return token;
        } catch (...) {
            failed_ = true;
            throw;
        }
    }

    // Call only after the selected KV path is committed and before streaming.
    bool commit() noexcept {
        if (terminal_ || failed_ || !staged_ || live_.get() != original_ || accepted_ == 0) {
            terminal_ = true;
            return false;
        }
        live_.swap(staged_);
        terminal_ = true;
        return true;
    }

private:
    void check_active(llama_context * ctx) const {
        if (terminal_ || failed_ || !ctx || !staged_ || live_.get() != original_) throw std::logic_error("inactive lookahead sampler");
    }

    common_sampler_ptr & live_;
    common_sampler * original_ = nullptr;
    common_sampler_ptr staged_;
    size_t accepted_ = 0;
    bool failed_ = false;
    bool terminal_ = false;
    std::chrono::nanoseconds clone_time_{0};
    std::chrono::nanoseconds proposal_time_{0};
};
