#pragma once

// Independent, deliberately simple model of the reference window and per-key
// physical ring slots in examples/lookahead/lookahead.cpp. No llama context needed.
#include "../tools/server/server-lookahead.h"

#include <algorithm>
#include <map>
#include <vector>

struct lookahead_oracle {
    struct bucket {
        std::vector<std::vector<llama_token>> slots;
        size_t next = 0;
    };

    int width;
    int depth;
    int capacity;
    std::vector<std::vector<llama_token>> window;
    std::map<llama_token, bucket> buckets;
    size_t duplicates = 0;
    size_t evictions = 0;

    lookahead_oracle(int w, int j, int g) : width(w), depth(j), capacity(g),
        window(j - 1, std::vector<llama_token>(w)) {
        for (auto & row : window) {
            for (int i = 0; i < width; ++i) row[i] = 100 + i;
        }
    }

    void advance(const std::vector<llama_token> & samples, bool first) {
        const auto old = window.front();
        window.erase(window.begin());
        window.push_back(first ? samples : window.front());
        if (!first) return;
        for (int i = 0; i < width; ++i) {
            std::vector<llama_token> continuation;
            for (const auto & row : window) continuation.push_back(row[i]);
            auto & b = buckets[old[i]];
            if (std::find(b.slots.begin(), b.slots.end(), continuation) != b.slots.end()) {
                ++duplicates;
                continue;
            }
            if (b.slots.size() < (size_t) capacity) b.slots.push_back(continuation);
            else { b.slots[b.next] = continuation; ++evictions; }
            b.next = (b.next + 1) % capacity;
        }
    }

    // Compare the complete physical bucket for the given key and all batch rows.
    bool matches(const server_lookahead_reference & state, llama_token key, llama_pos pos,
                 const std::vector<llama_seq_id> & ids) const {
        if (window != state.window()) return false;
        const auto plan = state.plan(key, pos, ids);
        auto it = buckets.find(key);
        const std::vector<std::vector<llama_token>> empty;
        const auto & slots = it == buckets.end() ? empty : it->second.slots;
        if (plan.candidates.size() != slots.size()) return false;
        const size_t expected_rows = (size_t) width * (depth - 1) + slots.size() * (depth - 1);
        if (plan.rows.size() != expected_rows || plan.window_rows.size() != (size_t) width) return false;
        size_t row = 0;
        auto check = [&](llama_token token, llama_pos position, std::vector<llama_seq_id> members, bool output) {
            if (row >= plan.rows.size()) return false;
            const auto & r = plan.rows[row++];
            return r.token == token && r.pos == position && r.seq_ids == members && r.output == output;
        };
        if (!check(key, pos, ids, true)) return false;
        for (int j = 0; j < depth - 1; ++j) {
            for (size_t g = 0; g < slots.size(); ++g) {
                const auto & c = plan.candidates[g];
                if (c.seq_id != ids[1 + width + g] || c.tokens.size() != (size_t) depth ||
                    c.rows.size() != (size_t) depth || c.tokens[0] != key || c.rows[0] != 0 ||
                    c.tokens[j + 1] != slots[g][j] || c.rows[j + 1] != (int32_t) row || !c.active) return false;
                if (!check(slots[g][j], pos + j + 1, {c.seq_id}, true)) return false;
            }
        }
        for (int i = 1; i < width; ++i) {
            std::vector<llama_seq_id> members(ids.begin() + 1 + i, ids.begin() + 1 + width);
            if (!check(window[0][i], pos + i, members, false)) return false;
        }
        for (int j = 1; j < depth - 1; ++j) {
            for (int i = 0; i < width; ++i) {
                const bool output = j == depth - 2;
                if (output && plan.window_rows[i] != (int32_t) row) return false;
                if (!check(window[j][i], pos + j + i, {ids[1 + i]}, output)) return false;
            }
        }
        return row == plan.rows.size();
    }
};
