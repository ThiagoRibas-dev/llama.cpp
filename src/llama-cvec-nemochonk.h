#pragma once

#include "ggml.h"

#include <cstdint>

// NemoChonk stores hyper-connection activations in contiguous order
// [n_stream, n_embd * n_tokens], with the stream dimension varying fastest.
// Represent each feature/token by the mean of its streams so the standard
// control-vector GGUF width (n_embd) and existing direction.N layout apply.
inline void llama_cvec_nemochonk_mean_streams(
        const float * src, float * dst, int64_t n_stream, int64_t n_embd, int64_t n_tokens) {
    GGML_ASSERT(n_stream > 0 && n_embd > 0 && n_tokens > 0);
    for (int64_t i = 0; i < n_embd*n_tokens; ++i) {
        float sum = 0.0f;
        for (int64_t s = 0; s < n_stream; ++s) {
            sum += src[i*n_stream + s];
        }
        dst[i] = sum / float(n_stream);
    }
}

// Broadcast the same vector to every stream and every token. This is dual to
// mean pooling: mean(streams + vector) == mean(streams) + vector.
// nullptr means there is no active direction for this layer; leave the graph
// unchanged, including its memory layout and unsteered inference performance.
inline ggml_tensor * llama_cvec_nemochonk_apply(
        ggml_context * ctx, ggml_tensor * streams, ggml_tensor * direction,
        int64_t n_embd, int64_t n_tokens) {
    if (direction == nullptr) {
        return streams;
    }
    GGML_ASSERT(ggml_is_contiguous(streams));
    GGML_ASSERT(streams->ne[0] > 0 && streams->ne[1] == n_embd*n_tokens &&
                streams->ne[2] == 1 && streams->ne[3] == 1);
    GGML_ASSERT(ggml_is_contiguous(direction) && ggml_nelements(direction) == n_embd);

    const int64_t n_stream = streams->ne[0];
    auto * states = ggml_reshape_3d(ctx, streams, n_stream, n_embd, n_tokens);
    auto * vector = ggml_reshape_3d(ctx, direction, 1, n_embd, 1);
    auto * result = ggml_add(ctx, states, vector);
    return ggml_reshape_2d(ctx, result, n_stream, n_embd*n_tokens);
}
