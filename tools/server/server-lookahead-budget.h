#pragma once

#include "server-lookahead.h"
#include "../../src/llama-ext.h"

#include <algorithm>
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
    // Unknown state is limited by default; CPU logits without attached backend
    // samplers do not have the backend sampler's per-sequence restriction.
    bool per_seq_outputs_limited = true;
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
    if (capacity.output_rows < result.output_rows ||
            (capacity.per_seq_outputs_limited && capacity.outputs_per_sequence < result.outputs_per_sequence)) return server_lookahead_admission::output_capacity;
    if (round_start < 0 || (uint64_t) round_start + result.max_position_offset >= (uint64_t) std::numeric_limits<llama_pos>::max() ||
        (uint64_t) round_start + result.max_position_offset >= capacity.context_positions) return server_lookahead_admission::position_capacity;
    // One new cell per input row is a conservative upper bound for this round.
    if (!capacity.kv_available_known) return server_lookahead_admission::kv_unknown;
    if (capacity.kv_available_cells < result.batch_rows) return server_lookahead_admission::kv_capacity;
    return server_lookahead_admission::ok;
}

// Slot position limits are exclusive. Invalid/unknown inputs fail closed.
inline uint64_t server_lookahead_position_limit(int64_t slot_positions, uint32_t context_positions, int32_t training_positions) {
    if (slot_positions <= 0 || context_positions == 0 || training_positions <= 0) return 0;
    return std::min<uint64_t>({(uint64_t) slot_positions, context_positions, (uint32_t) training_positions});
}

// The caller MUST supply the actual target slot's effective position limit.
// sequence_ids is total context capacity, not currently leaseable IDs. KV and
// sampler state are snapshots, not reservations; serialize through decode and
// handle failures. Backend sampler presence is NOT a sampler eligibility gate.
inline server_lookahead_capacity server_lookahead_context_capacity(llama_context * ctx, int64_t slot_positions) {
    server_lookahead_capacity result;
    if (!ctx) return result;
    result.sequence_ids = llama_n_seq_max(ctx);
    result.batch_rows = llama_n_batch(ctx);
    result.ubatch_rows = llama_n_ubatch(ctx);
    result.context_positions = server_lookahead_position_limit(slot_positions, llama_n_ctx_seq(ctx),
            llama_model_n_ctx_train(llama_get_model(ctx)));
    uint32_t total = 0, per_seq = 0;
    if (llama_get_output_limits(ctx, &total, &per_seq)) {
        result.output_rows = total;
        result.outputs_per_sequence = per_seq;
    }
    bool backend_samplers = true;
    if (llama_get_backend_sampler_presence(ctx, &backend_samplers)) result.per_seq_outputs_limited = backend_samplers;
    uint32_t kv_total = 0, kv_free = 0;
    result.kv_available_known = llama_get_lookahead_kv_cells(ctx, &kv_total, &kv_free);
    if (result.kv_available_known) result.kv_available_cells = kv_free;
    return result;
}
