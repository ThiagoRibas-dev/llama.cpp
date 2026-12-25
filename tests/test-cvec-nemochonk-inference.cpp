#ifdef NDEBUG
#undef NDEBUG
#endif

#include "common.h"
#include "ggml-backend.h"
#include "llama.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <vector>

static std::vector<float> logits(llama_model * model, llama_context * ctx, int n_tokens) {
    llama_memory_clear(llama_get_memory(ctx), true);
    std::vector<llama_token> tokens(n_tokens);
    for (int i = 0; i < n_tokens; ++i) {
        tokens[i] = 10 + i;
    }
    common_batch batch(ctx);
    for (int i = 0; i < n_tokens; ++i) {
        batch.add(tokens[i], i, 0, i == n_tokens - 1);
    }
    assert(llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0);
    const float * values = llama_get_logits_ith(ctx, -1);
    assert(values);
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    return std::vector<float>(values, values + n_vocab);
}

static std::vector<float> prefill_then_decode(llama_model * model, llama_context * ctx) {
    llama_memory_clear(llama_get_memory(ctx), true);
    common_batch prompt(ctx);
    for (int i = 0; i < 4; ++i) {
        prompt.add(10 + i, i, 0, false);
    }
    assert(llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, prompt.get()) == 0);
    common_batch next(ctx);
    next.add(14, 4, 0, true);
    assert(llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, next.get()) == 0);
    const float * values = llama_get_logits_ith(ctx, -1);
    assert(values);
    return std::vector<float>(values, values + llama_vocab_n_tokens(llama_model_get_vocab(model)));
}

static float max_delta(const std::vector<float> & a, const std::vector<float> & b) {
    assert(a.size() == b.size());
    float max = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        assert(std::isfinite(a[i]) && std::isfinite(b[i]));
        max = std::max(max, std::fabs(a[i] - b[i]));
    }
    return max;
}

int main(int argc, char ** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s tiny-nemochonk.gguf [control-vector.gguf ...]\n", argv[0]);
        return 1;
    }
    ggml_backend_load_all();
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    assert(model);
    auto cp = llama_context_default_params();
    cp.n_ctx = 256;
    cp.n_batch = 32;
    cp.n_ubatch = 32;
    cp.n_threads = 2;
    cp.n_threads_batch = 2;
    llama_context * ctx = llama_init_from_model(model, cp);
    assert(ctx);
    const int n_embd = llama_model_n_embd(model);
    const int n_layer = llama_model_n_layer(model);
    assert(n_layer >= 2);
    std::vector<float> zero(size_t(n_layer - 1)*n_embd, 0.0f);
    std::vector<float> vector(zero.size());
    for (size_t i = 0; i < vector.size(); ++i) {
        vector[i] = 0.5f*std::sin(float(i + 1)*0.37f);
    }
    for (int n_tokens : {1, 4}) {
        assert(llama_set_adapter_cvec(ctx, nullptr, 0, 0, 0, 0) == 0);
        auto baseline = logits(model, ctx, n_tokens);
        assert(llama_set_adapter_cvec(ctx, zero.data(), zero.size(), n_embd, 1, n_layer - 1) == 0);
        auto zero_logits = logits(model, ctx, n_tokens);
        assert(max_delta(baseline, zero_logits) < 1e-6f);
        assert(llama_set_adapter_cvec(ctx, vector.data(), vector.size(), n_embd, 1, n_layer - 1) == 0);
        auto steered = logits(model, ctx, n_tokens);
        const float delta = max_delta(baseline, steered);
        std::printf("n_tokens=%d steered max logit delta=%g\n", n_tokens, delta);
        assert(delta > 1e-6f);
        for (int il = 1; il < n_layer; ++il) {
            assert(llama_set_adapter_cvec(ctx, vector.data(), vector.size(), n_embd, il, il) == 0);
            const auto one_layer = logits(model, ctx, n_tokens);
            const float layer_delta = max_delta(baseline, one_layer);
            std::printf("n_tokens=%d layer=%d max logit delta=%g\n", n_tokens, il, layer_delta);
            assert(layer_delta > 1e-7f);
        }
        assert(llama_set_adapter_cvec(ctx, nullptr, 0, 0, 0, 0) == 0);
        auto restored = logits(model, ctx, n_tokens);
        assert(max_delta(baseline, restored) < 1e-6f);
    }
    assert(llama_set_adapter_cvec(ctx, nullptr, 0, 0, 0, 0) == 0);
    const auto baseline_decode = prefill_then_decode(model, ctx);
    assert(llama_set_adapter_cvec(ctx, vector.data(), vector.size(), n_embd, 1, n_layer - 1) == 0);
    const auto steered_decode = prefill_then_decode(model, ctx);
    assert(max_delta(baseline_decode, steered_decode) > 1e-7f);

    for (int i = 2; i < argc; ++i) {
        const auto generated = common_control_vector_load({{1.0f, argv[i]}}, n_layer);
        assert(generated.n_embd == n_embd);
        assert(generated.data.size() >= size_t(n_embd));
        assert(llama_set_adapter_cvec(ctx, nullptr, 0, 0, 0, 0) == 0);
        const auto baseline = logits(model, ctx, 4);
        assert(llama_set_adapter_cvec(ctx, generated.data.data(), generated.data.size(), n_embd, 1, n_layer - 1) == 0);
        const auto steered = logits(model, ctx, 4);
        const float delta = max_delta(baseline, steered);
        std::printf("generated %s: max logit delta=%g\n", argv[i], delta);
        assert(delta > 1e-7f);
    }
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    std::puts("NemoChonk control-vector inference test passed");
}
