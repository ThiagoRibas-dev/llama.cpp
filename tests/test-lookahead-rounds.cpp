// Optional model-backed assembly test. It is not a server HTTP or sampler test.
// Run pure greedy logits (plus optional fixed logit bias) on a small reference
// window and compare every token to an independent ordinary decoding context.
#include "arg.h"
#include "common.h"
#include "llama.h"
#include "../tools/server/server-batch.h"
#include "../tools/server/server-lookahead.h"
#include "../tools/server/server-lookahead-sequences.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <memory>
#include <vector>

static llama_token greedy(llama_context * ctx, int32_t row, const std::vector<float> & bias) {
    const float * logits = llama_get_logits_ith(ctx, row);
    if (!logits) return LLAMA_TOKEN_NULL;
    llama_token best = 0;
    double score = -INFINITY;
    for (size_t i = 0; i < bias.size(); ++i) {
        const double value = (double) logits[i] + bias[i];
        if (std::isnan(value)) return LLAMA_TOKEN_NULL;
        if (value > score) { score = value; best = (llama_token) i; }
    }
    return std::isfinite(score) ? best : LLAMA_TOKEN_NULL;
}

int main(int argc, char ** argv) {
    common_params params;
    common_init();
    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_COMMON)) return 1;
    constexpr int W = 2, J = 3, G = 2;
    const int limit = params.n_predict < 0 ? 24 : params.n_predict;
    if (limit < 1 || limit > 256) { fprintf(stderr, "set -n between 1 and 256\n"); return 1; }
    params.n_parallel = 1;
    params.n_seq_capacity = 1 + W + G;
    params.kv_unified = true;
    params.n_outputs_max = std::max(params.n_outputs_max, 1 + G * (J - 1) + W);
    params.n_outputs_max_per_seq = std::max(params.n_outputs_max_per_seq, J);
    params.sampling.backend_sampling = false;
    llama_backend_init();
    auto init = common_init_from_params(params);
    llama_model * model = init->model();
    llama_context * target = init->context();
    if (!model || !target || llama_model_is_recurrent(model) || llama_model_is_hybrid(model) || llama_model_has_encoder(model)) {
        fprintf(stderr, "requires a loaded pure-attention causal model\n"); return 1;
    }
    auto * vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);
    const auto prompt = common_tokenize(target, params.prompt.empty() ? "The capital of France is" : params.prompt, true, true);
    if (prompt.empty() || prompt.size() + limit + W + J >= (size_t) llama_n_ctx(target)) {
        fprintf(stderr, "prompt and requested output exceed test context\n"); return 1;
    }
    std::vector<float> bias(n_vocab, 0.0f);
    for (const auto & entry : params.sampling.logit_bias) {
        if (entry.token < 0 || entry.token >= n_vocab || std::isnan(entry.bias)) {
            fprintf(stderr, "invalid fixed logit bias\n"); return 1;
        }
        bias[entry.token] += entry.bias;
    }
    auto serial_params = common_context_params_to_llama(params);
    serial_params.n_seq_max = 1;
    std::unique_ptr<llama_context, decltype(&llama_free)> serial(llama_init_from_model(model, serial_params), llama_free);
    if (!serial) { fprintf(stderr, "ordinary context initialization failed\n"); return 1; }
    auto batch_target = common_batch_get_one(target, prompt);
    auto batch_serial = common_batch_get_one(serial.get(), prompt);
    if (llama_process(target, LLAMA_PROCESS_TYPE_DECODE, batch_target.get()) != 0 ||
        llama_process(serial.get(), LLAMA_PROCESS_TYPE_DECODE, batch_serial.get()) != 0) return 1;
    llama_token pending = greedy(target, -1, bias);
    if (pending == LLAMA_TOKEN_NULL || pending != greedy(serial.get(), -1, bias)) {
        fprintf(stderr, "initial prompt greedy mismatch\n"); return 1;
    }
    int generated = 1, accepted = 0, rounds = 0;
    bool stop = llama_vocab_is_eog(vocab, pending) || generated == limit;
    llama_pos pos = (llama_pos) prompt.size();
    server_lookahead_reference state(n_vocab, W, J, G);
    server_lookahead_sequences lease(1, llama_n_seq_max(target), W, G);
    auto memory = llama_get_memory(target);
    while (!stop) {
        if (!lease.acquire(memory)) { fprintf(stderr, "sequence lease acquisition failed\n"); return 1; }
        const auto plan = state.plan(pending, pos, lease.ids());
        server_batch combined;
        combined.init(target, (int32_t) plan.rows.size(), llama_model_n_embd_inp(model));
        for (const auto & row : plan.rows) {
            if (!combined.add_shared(0, row.token, row.pos, row.seq_ids, row.output, false)) return 1;
        }
        combined.render(0, combined.size());
        if (llama_process(target, LLAMA_PROCESS_TYPE_DECODE, combined.view.get()) != 0) return 1;
        std::vector<llama_token> proposals;
        for (int row : plan.window_rows) {
            const auto token = greedy(target, row, bias);
            if (token == LLAMA_TOKEN_NULL) return 1;
            proposals.push_back(token);
        }
        server_lookahead_verifier verifier(plan);
        int round_tokens = 0;
        llama_seq_id selected = 0;
        while (!verifier.done()) {
            const auto pick = verifier.pick();
            const llama_token actual = greedy(target, pick.row, bias);
            common_batch ordinary(serial.get());
            ordinary.add(pending, pos + round_tokens, 0, true);
            if (llama_process(serial.get(), LLAMA_PROCESS_TYPE_DECODE, ordinary.get()) != 0) return 1;
            const llama_token expected = greedy(serial.get(), 0, bias);
            if (actual == LLAMA_TOKEN_NULL || actual != expected) {
                fprintf(stderr, "greedy mismatch at output %d: lookahead=%d ordinary=%d\n", generated, actual, expected); return 1;
            }
            pending = actual;
            selected = pick.seq_id;
            accepted += pick.accepted > 0;
            ++round_tokens;
            ++generated;
            stop = llama_vocab_is_eog(vocab, pending) || generated == limit;
            if (stop) break;
            verifier.accept(pending);
            state.advance(pick.accepted == 0 ? proposals : std::vector<llama_token>{}, pick.accepted == 0);
        }
        if (!lease.commit(selected, pos, pos + round_tokens) || lease.poisoned() || lease.active()) {
            fprintf(stderr, "scoped path commit failed at round %d\n", rounds); return 1;
        }
        pos += round_tokens;
        ++rounds;
    }
    printf("greedy parity passed: %d tokens, %d rounds, %d accepted, stop=%s\n", generated, rounds, accepted,
           llama_vocab_is_eog(vocab, pending) ? "eog" : "limit");
    return 0;
}
