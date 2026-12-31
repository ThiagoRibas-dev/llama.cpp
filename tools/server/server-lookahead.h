#pragma once

#include "llama.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

struct server_lookahead_row {
    llama_token token;
    llama_pos pos;
    std::vector<llama_seq_id> seq_ids;
    bool output;
};

struct server_lookahead_candidate {
    bool active = true;
    llama_seq_id seq_id;
    std::vector<llama_token> tokens;
    std::vector<int32_t> rows;
};

struct server_lookahead_plan {
    std::vector<server_lookahead_row> rows;
    std::vector<server_lookahead_candidate> candidates;
    std::vector<int32_t> window_rows;
};

class server_lookahead_reference {
public:
    // Bounds requested element/object storage for one state, one worst-case plan,
    // and one verifier candidate copy.
    // Allocator overhead, concurrent plans, model/KV memory and process-wide usage need
    // separate accounting before this helper can be used by the server.
    static constexpr uint64_t payload_limit = (uint64_t) 256 * 1024 * 1024;

    static uint64_t estimated_payload_bytes(int32_t vocab, int32_t width, int32_t ngram_size, int32_t max_ngrams) {
        if (vocab <= 0 || width < 1 || width > 128 || ngram_size < 3 || ngram_size > 32 ||
                max_ngrams < 1 || max_ngrams > 128 || (int64_t) 100 + width > vocab) {
            throw std::invalid_argument("invalid lookahead dimensions or vocabulary");
        }
        // All dimensions have been bounded; even INT32_MAX vocabulary fits in uint64_t.
        const uint64_t v = (uint64_t) vocab;
        const uint64_t w = (uint64_t) width;
        const uint64_t j = (uint64_t) ngram_size;
        const uint64_t g = (uint64_t) max_ngrams;
        const uint64_t rows = (w + g) * (j - 1);
        const uint64_t memberships = 1 + w + g + g * (j - 1) + w * (w - 1) / 2 + w * (j - 2);
        return sizeof(server_lookahead_reference) + sizeof(server_lookahead_plan) +
            v * g * (j - 1) * sizeof(llama_token) + v * 2 * sizeof(int32_t) +
            (j - 1) * sizeof(std::vector<llama_token>) + w * j * sizeof(llama_token) +
            rows * sizeof(server_lookahead_row) + memberships * sizeof(llama_seq_id) +
            2 * g * (sizeof(server_lookahead_candidate) + j * (sizeof(llama_token) + sizeof(int32_t))) +
            w * sizeof(int32_t);
    }

    server_lookahead_reference(int32_t vocab, int32_t width, int32_t ngram_size, int32_t max_ngrams) :
        vocab(vocab), width(width), ngram_size(ngram_size), max_ngrams(max_ngrams) {
        if (estimated_payload_bytes(vocab, width, ngram_size, max_ngrams) > payload_limit) {
            throw std::invalid_argument("lookahead estimated payload exceeds memory limit");
        }
        const uint64_t n_tokens = (uint64_t) vocab * (uint64_t) max_ngrams * (uint64_t) (ngram_size - 1);
        count.resize(vocab, 0);
        head.resize(vocab, 0);
        pool.resize((size_t) n_tokens);
        levels.resize(ngram_size - 1, std::vector<llama_token>(width));
        for (auto & level : levels) {
            for (int32_t i = 0; i < width; ++i) {
                level[i] = 100 + i;
            }
        }
    }

    // Copies are independent snapshots; assignment and moves are disabled so
    // a staged round cannot silently retain a reference to replaced state.
    server_lookahead_reference(const server_lookahead_reference &) = default;
    server_lookahead_reference & operator=(const server_lookahead_reference &) = delete;
    server_lookahead_reference(server_lookahead_reference &&) = delete;
    server_lookahead_reference & operator=(server_lookahead_reference &&) = delete;

    server_lookahead_plan plan(llama_token root, llama_pos pos, const std::vector<llama_seq_id> & seq_ids) const {
        check_token(root);
        const int64_t max_offset = std::max<int64_t>(ngram_size - 1, (int64_t) width + ngram_size - 3);
        if (pos < 0 || (int64_t) pos + max_offset >= std::numeric_limits<llama_pos>::max() ||
                seq_ids.size() != (size_t) 1 + width + max_ngrams) {
            throw std::invalid_argument("invalid lookahead position or sequence ids");
        }
        for (size_t i = 0; i < seq_ids.size(); ++i) {
            if (seq_ids[i] < 0 || std::find(seq_ids.begin(), seq_ids.begin() + i, seq_ids[i]) != seq_ids.begin() + i) {
                throw std::invalid_argument("lookahead sequence ids must be distinct");
            }
        }

        server_lookahead_plan result;
        result.rows.reserve((size_t) (width + max_ngrams) * (ngram_size - 1));
        result.rows.push_back({ root, pos, seq_ids, true });
        const int32_t n_candidates = count[root];
        result.candidates.resize(n_candidates);
        for (int32_t g = 0; g < n_candidates; ++g) {
            auto & candidate = result.candidates[g];
            candidate.seq_id = seq_ids[1 + width + g];
            candidate.tokens.resize(ngram_size);
            candidate.rows.resize(ngram_size);
            candidate.tokens[0] = root;
            candidate.rows[0] = 0;
        }
        for (int32_t j = 0; j < ngram_size - 1; ++j) {
            for (int32_t g = 0; g < n_candidates; ++g) {
                auto & candidate = result.candidates[g];
                const llama_token token = pool[index(root, g, j)];
                candidate.tokens[j + 1] = token;
                candidate.rows[j + 1] = (int32_t) result.rows.size();
                result.rows.push_back({ token, (llama_pos) (pos + j + 1), { candidate.seq_id }, true });
            }
        }
        for (int32_t i = 1; i < width; ++i) {
            std::vector<llama_seq_id> ids(seq_ids.begin() + 1 + i, seq_ids.begin() + 1 + width);
            result.rows.push_back({ levels[0][i], (llama_pos) (pos + i), std::move(ids), false });
        }
        for (int32_t j = 1; j < ngram_size - 1; ++j) {
            for (int32_t i = 0; i < width; ++i) {
                const bool output = j == ngram_size - 2;
                if (output) {
                    result.window_rows.push_back((int32_t) result.rows.size());
                }
                result.rows.push_back({ levels[j][i], (llama_pos) (pos + j + i), { seq_ids[1 + i] }, output });
            }
        }
        return result;
    }

    void advance(const std::vector<llama_token> & samples, bool first_sample) {
        if (first_sample && samples.size() != (size_t) width) {
            throw std::invalid_argument("invalid lookahead sample count");
        }
        if (first_sample) {
            for (const auto token : samples) {
                check_token(token);
            }
        }
        if (revision_ == std::numeric_limits<uint64_t>::max()) throw std::overflow_error("lookahead state revision exhausted");
        ++revision_; // invalidate staged rounds even if a later allocation fails
        const auto previous = levels[0];
        for (int32_t j = 0; j < ngram_size - 2; ++j) {
            levels[j] = levels[j + 1];
        }
        levels[ngram_size - 2] = first_sample ? samples : levels[0];
        if (first_sample) {
            for (int32_t f = 0; f < width; ++f) {
                const llama_token key = previous[f];
                bool duplicate = false;
                for (int32_t g = 0; g < count[key] && !duplicate; ++g) {
                    duplicate = true;
                    for (int32_t j = 0; j < ngram_size - 1; ++j) {
                        if (pool[index(key, g, j)] != levels[j][f]) {
                            duplicate = false;
                            break;
                        }
                    }
                }
                if (!duplicate) {
                    for (int32_t j = 0; j < ngram_size - 1; ++j) {
                        pool[index(key, head[key], j)] = levels[j][f];
                    }
                    count[key] = std::min(max_ngrams, count[key] + 1);
                    head[key] = (head[key] + 1) % max_ngrams;
                }
            }
        }
    }

    uint64_t get_revision() const { return revision_; }
    int32_t get_vocab_size() const { return vocab; }
    int32_t get_width() const { return width; }
    int32_t get_ngram_size() const { return ngram_size; }
    int32_t get_max_ngrams() const { return max_ngrams; }
    // Borrowed view; it must not outlive this state. A window-stage commit
    // updates tokens in place, so existing row/element references remain valid
    // across that commit and observe the new values. Callers must serialize
    // access; do not assume stability across other mutations of the state.
    const std::vector<std::vector<llama_token>> & window() const { return levels; }

private:
    friend class server_lookahead_window_stage;

    void check_token(llama_token token) const {
        if (token < 0 || token >= vocab) {
            throw std::invalid_argument("lookahead token outside vocabulary");
        }
    }

    size_t index(llama_token token, int32_t ngram, int32_t offset) const {
        return ((size_t) token * max_ngrams + ngram) * (ngram_size - 1) + offset;
    }

    uint64_t revision_ = 0;
    int32_t vocab;
    int32_t width;
    int32_t ngram_size;
    int32_t max_ngrams;
    std::vector<int32_t> count;
    std::vector<int32_t> head;
    std::vector<llama_token> pool;
    std::vector<std::vector<llama_token>> levels;
};

struct server_lookahead_pick {
    int32_t row;
    llama_seq_id seq_id;
    int32_t accepted;
};

// Pure candidate selection only. The caller samples the target at pick().row,
// emits/stops according to server policy, and calls accept() only when it is
// safe to continue. This class neither samples nor changes model/KV state.
class server_lookahead_verifier {
public:
    explicit server_lookahead_verifier(const server_lookahead_plan & plan) {
        if (plan.candidates.size() > 128 || plan.rows.empty() || plan.rows[0].seq_ids.empty() || plan.rows[0].seq_ids[0] < 0 || !plan.rows[0].output) {
            throw std::invalid_argument("invalid lookahead root row");
        }
        root_id = plan.rows[0].seq_ids[0];
        for (const auto & c : plan.candidates) {
            if (!c.active || c.seq_id < 0 || c.tokens.size() < 3 || c.tokens.size() > 32 || c.rows.size() != c.tokens.size() ||
                    std::find(plan.rows[0].seq_ids.begin(), plan.rows[0].seq_ids.end(), c.seq_id) == plan.rows[0].seq_ids.end() ||
                    c.tokens[0] != plan.rows[0].token || c.rows[0] != 0 ||
                    (depth_limit != 0 && c.tokens.size() != depth_limit)) {
                throw std::invalid_argument("invalid lookahead candidate");
            }
            depth_limit = c.tokens.size();
            for (size_t i = 1; i < c.rows.size(); ++i) {
                if (c.rows[i] <= 0 || (size_t) c.rows[i] >= plan.rows.size() || !plan.rows[c.rows[i]].output ||
                        plan.rows[c.rows[i]].token != c.tokens[i] ||
                        (int64_t) plan.rows[c.rows[i]].pos != (int64_t) plan.rows[0].pos + (int64_t) i ||
                        std::find(plan.rows[c.rows[i]].seq_ids.begin(), plan.rows[c.rows[i]].seq_ids.end(), c.seq_id) == plan.rows[c.rows[i]].seq_ids.end()) {
                    throw std::invalid_argument("invalid lookahead candidate row");
                }
            }
        }
        candidates = plan.candidates;
    }

    bool done() const {
        if (depth == 0) return false;
        if (depth >= depth_limit) return true;
        return std::none_of(candidates.begin(), candidates.end(), [](const auto & c) { return c.active; });
    }

    server_lookahead_pick pick() const {
        if (done()) throw std::logic_error("lookahead verification is complete");
        if (depth == 0) return {0, root_id, 0};
        for (const auto & c : candidates) {
            if (c.active) return {c.rows[depth], c.seq_id, (int32_t) depth};
        }
        throw std::logic_error("no active lookahead candidate");
    }

    void accept(llama_token sampled) {
        if (done()) throw std::logic_error("lookahead verification is complete");
        if (sampled < 0) throw std::invalid_argument("invalid sampled token");
        for (auto & c : candidates) {
            if (c.active && (depth + 1 >= c.tokens.size() || c.tokens[depth + 1] != sampled)) c.active = false;
        }
        ++depth;
    }

private:
    std::vector<server_lookahead_candidate> candidates;
    llama_seq_id root_id = -1;
    size_t depth = 0;
    size_t depth_limit = 0;
};
