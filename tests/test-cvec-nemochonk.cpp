#ifdef NDEBUG
#undef NDEBUG
#endif

#include "../src/llama-cvec-nemochonk.h"
#include "../tools/cvector-generator/cvector-utils.h"

#include "ggml-backend.h"
#include "ggml.h"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <vector>

static void test_shapes(int64_t n_tokens) {
    const int64_t n_stream = 3;
    const int64_t n_embd = 4;
    const int64_t elements = n_stream*n_embd*n_tokens;
    const ggml_init_params params = { ggml_tensor_overhead()*32 + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(params);
    assert(ctx);
    ggml_tensor * streams = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_stream, n_embd*n_tokens);
    ggml_tensor * direction = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_embd);
    assert(llama_cvec_nemochonk_apply(ctx, streams, nullptr, n_embd, n_tokens) == streams);
    ggml_tensor * result = llama_cvec_nemochonk_apply(ctx, streams, direction, n_embd, n_tokens);
    assert(result->ne[0] == n_stream && result->ne[1] == n_embd*n_tokens);
    ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, result);

    ggml_backend_t backend = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    assert(backend);
    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    assert(buffer);
    std::vector<float> input(elements), output(elements), before(n_embd*n_tokens), after(n_embd*n_tokens);
    const std::vector<float> vector = { -1.0f, 0.5f, 2.0f, -0.25f };
    for (int64_t i = 0; i < elements; ++i) {
        input[i] = float(i - elements/2)*0.25f;
    }
    ggml_backend_tensor_set(streams, input.data(), 0, ggml_nbytes(streams));
    ggml_backend_tensor_set(direction, vector.data(), 0, ggml_nbytes(direction));
    assert(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
    ggml_backend_tensor_get(result, output.data(), 0, ggml_nbytes(result));
    llama_cvec_nemochonk_mean_streams(input.data(), before.data(), n_stream, n_embd, n_tokens);
    llama_cvec_nemochonk_mean_streams(output.data(), after.data(), n_stream, n_embd, n_tokens);
    for (int64_t i = 0; i < n_embd*n_tokens; ++i) {
        float sum = 0.0f;
        for (int64_t s = 0; s < n_stream; ++s) {
            const int64_t index = i*n_stream + s;
            assert(std::fabs(output[index] - (input[index] + vector[i % n_embd])) < 1e-6f);
            sum += input[index];
        }
        assert(std::fabs(before[i] - sum/float(n_stream)) < 1e-6f);
        assert(std::fabs(after[i] - before[i] - vector[i % n_embd]) < 1e-6f);
    }
    ggml_backend_buffer_free(buffer);
    ggml_backend_free(backend);
    ggml_free(ctx);
}

static void test_negative_difference_rows() {
    const ggml_init_params params = { 4096, nullptr, false };
    ggml_context * ctx = ggml_init(params);
    assert(ctx);
    auto * tensor = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 3, 2);
    ggml_set_zero(tensor);
    ggml_set_f32_nd(tensor, 1, 0, 0, 0, -0.5f);
    assert(cvector_row_has_nonzero(tensor, 0, 1e-6f));
    assert(!cvector_row_has_nonzero(tensor, 1, 1e-6f));
    ggml_free(ctx);
}

int main() {
    ggml_backend_load_all();
    test_negative_difference_rows();
    test_shapes(1); // generation
    test_shapes(3); // prefill
    std::puts("NemoChonk control-vector pooling and broadcast tests passed");
}
