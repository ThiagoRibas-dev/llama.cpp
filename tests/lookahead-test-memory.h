#pragma once

#include "../src/llama-memory.h"

#include <limits>
#include <map>
#include <set>
#include <stdexcept>

// Test-only metadata memory with controlled failure injection. It deliberately
// models neither tensor contents nor hybrid/recurrent cache behavior.
struct lookahead_test_memory : llama_memory_i {
    std::map<llama_seq_id, std::set<llama_pos>> positions;
    llama_seq_id fail_remove = -1;
    llama_seq_id throw_copy_destination = -1;

    llama_memory_context_ptr init_batch(llama_batch_allocr &, uint32_t, bool) override { return nullptr; }
    llama_memory_context_ptr init_full() override { return nullptr; }
    llama_memory_context_ptr init_update(llama_context *, bool) override { return nullptr; }
    bool get_can_shift() const override { return true; }
    void clear(bool) override { positions.clear(); }
    bool seq_rm(llama_seq_id id, llama_pos p0, llama_pos p1) override {
        if (id == fail_remove) return false;
        if (p0 < 0) p0 = 0;
        if (p1 < 0) p1 = std::numeric_limits<llama_pos>::max();
        auto & values = positions[id];
        values.erase(values.lower_bound(p0), values.lower_bound(p1));
        return true;
    }
    void seq_cp(llama_seq_id src, llama_seq_id dst, llama_pos p0, llama_pos p1) override {
        if (p0 < 0) p0 = 0;
        if (p1 < 0) p1 = std::numeric_limits<llama_pos>::max();
        const auto source = positions[src];
        for (auto p : source) if (p >= p0 && p < p1) positions[dst].insert(p);
        if (dst == throw_copy_destination) throw std::runtime_error("injected copy failure");
    }
    void seq_keep(llama_seq_id) override {}
    void seq_add(llama_seq_id, llama_pos, llama_pos, llama_pos) override {}
    void seq_div(llama_seq_id, llama_pos, llama_pos, int) override {}
    llama_pos seq_pos_min(llama_seq_id id) const override {
        auto it = positions.find(id);
        return it == positions.end() || it->second.empty() ? -1 : *it->second.begin();
    }
    llama_pos seq_pos_max(llama_seq_id id) const override {
        auto it = positions.find(id);
        return it == positions.end() || it->second.empty() ? -1 : *it->second.rbegin();
    }
    std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown() const override { return {}; }
    void state_write(llama_io_write_i &, llama_seq_id, llama_state_seq_flags) const override {}
    void state_read(llama_io_read_i &, llama_seq_id, llama_state_seq_flags) override {}
};
