#pragma once

#include "sampling.h"

#include <stdexcept>

// Stages target sampler changes until the selected KV path has been committed.
// The caller owns the live sampler and must not mutate it during the round.
// Backend sampling must be disabled; commit replaces the live sampler pointer.
class server_lookahead_sampling {
public:
    explicit server_lookahead_sampling(common_sampler_ptr & live) : live_(live), original_(live.get()) {
        if (!original_) throw std::invalid_argument("lookahead requires a sampler");
        staged_.reset(common_sampler_clone(original_));
        if (!staged_) throw std::runtime_error("failed to clone sampler");
    }

    server_lookahead_sampling(const server_lookahead_sampling &) = delete;
    server_lookahead_sampling & operator=(const server_lookahead_sampling &) = delete;

    // Proposal sampling cannot advance the target sampler's history or RNG.
    llama_token proposal(llama_context * ctx, int row) {
        try {
            check_active(ctx);
            common_sampler_ptr copy(common_sampler_clone(staged_.get()));
            if (!copy) throw std::runtime_error("failed to clone proposal sampler");
            const auto token = common_sampler_sample(copy.get(), ctx, row);
            if (token == LLAMA_TOKEN_NULL) throw std::runtime_error("lookahead proposal failed");
            return token;
        } catch (...) {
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
        if (failed_ || !staged_ || live_.get() != original_ || accepted_ == 0) return false;
        live_.swap(staged_);
        original_ = nullptr;
        return true;
    }

private:
    void check_active(llama_context * ctx) const {
        if (failed_ || !ctx || !staged_ || live_.get() != original_) throw std::logic_error("inactive lookahead sampler");
    }

    common_sampler_ptr & live_;
    common_sampler * original_ = nullptr;
    common_sampler_ptr staged_;
    size_t accepted_ = 0;
    bool failed_ = false;
};
