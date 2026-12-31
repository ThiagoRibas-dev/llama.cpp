#pragma once

#include "server-lookahead.h"

#include <cstdint>
#include <limits>
#include <stdexcept>

// Conservative worst-case sizing for one indivisible reference round. These
// checks do not replace model/sampler feature gates, ID ownership, or a real
// backend-reported KV availability check on the context thread.
struct server_lookahead_budget {
    uint64_t sequence_ids;
    uint64_t batch_rows;
    uint64_t output_rows;
    uint64_t outputs_per_sequence;
    uint64_t max_position_offset;
    uint64_t estimated_payload_bytes;
};

enum class server_lookahead_admission {
    ok,
    invalid_dimensions,
    payload_limit,
    sequence_capacity,
    batch_capacity,
    output_capacity,
    position_capacity,
    kv_unknown,
    kv_capacity,
};

// Supply effective output limits (resolve API zero/default semantics first).
struct server_lookahead_capacity {
    uint64_t sequence_ids = 0;
    uint64_t batch_rows = 0;
    uint64_t ubatch_rows = 0;
    uint64_t output_rows = 0;
    uint64_t outputs_per_sequence = 0;
    uint64_t context_positions = 0;
    bool kv_available_known = false;
    uint64_t kv_available_cells = 0;
};

inline server_lookahead_admission server_lookahead_preflight(
        int32_t vocab, int32_t width, int32_t ngram_size, int32_t max_ngrams,
        llama_pos round_start, const server_lookahead_capacity & capacity, server_lookahead_budget & result) {
    result = {};
    uint64_t payload = 0;
    try {
        payload = server_lookahead_reference::estimated_payload_bytes(vocab, width, ngram_size, max_ngrams);
    } catch (const std::invalid_argument &) {
        return server_lookahead_admission::invalid_dimensions;
    }
    if (payload > server_lookahead_reference::payload_limit) return server_lookahead_admission::payload_limit;
    const uint64_t w = (uint64_t) width;
    const uint64_t j = (uint64_t) ngram_size;
    const uint64_t g = (uint64_t) max_ngrams;
    result = {1 + w + g, (w + g) * (j - 1), 1 + g * (j - 1) + w, j,
              std::max(j - 1, w + j - 3), payload};
    if (capacity.sequence_ids < result.sequence_ids) return server_lookahead_admission::sequence_capacity;
    if (capacity.batch_rows < result.batch_rows || capacity.ubatch_rows < result.batch_rows) return server_lookahead_admission::batch_capacity;
    if (capacity.output_rows < result.output_rows || capacity.outputs_per_sequence < result.outputs_per_sequence) return server_lookahead_admission::output_capacity;
    if (round_start < 0 || (uint64_t) round_start + result.max_position_offset >= (uint64_t) std::numeric_limits<llama_pos>::max() ||
        (uint64_t) round_start + result.max_position_offset >= capacity.context_positions) return server_lookahead_admission::position_capacity;
    // One new cell per input row is a conservative upper bound for this round.
    if (!capacity.kv_available_known) return server_lookahead_admission::kv_unknown;
    if (capacity.kv_available_cells < result.batch_rows) return server_lookahead_admission::kv_capacity;
    return server_lookahead_admission::ok;
}
