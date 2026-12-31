// Compare staged server sampler decisions with ordinary serial decoding.
// This is not a server HTTP, streaming, or cancellation test.
#include "lookahead-test-utils.h"
#include "arg.h"
#include "common.h"
#include "llama.h"
#include "../tools/server/server-batch.h"
#include "../tools/server/server-lookahead.h"
#include "../tools/server/server-lookahead-sequences.h"
#include "../tools/server/server-lookahead-sampling.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <memory>
#include <vector>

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
    params.sampling.temp = 0.0f;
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
    auto serial_params = common_context_params_to_llama(params);
    serial_params.n_seq_max = 1;
    std::unique_ptr<llama_context, decltype(&llama_free)> serial(llama_init_from_model(model, serial_params), llama_free);
    if (!serial) { fprintf(stderr, "ordinary context initialization failed\n"); return 1; }
    if (!lookahead_test_eval_prompt(target, prompt) || !lookahead_test_eval_prompt(serial.get(), prompt)) {
        fprintf(stderr, "prompt evaluation failed\n"); return 1;
    }
    common_sampler_ptr target_sampler(common_sampler_init(model, params.sampling));
    common_sampler_ptr serial_sampler(common_sampler_init(model, params.sampling));
    if (!target_sampler || !serial_sampler) return 1;
    for (const auto token : prompt) {
        common_sampler_accept(target_sampler.get(), token, false);
        common_sampler_accept(serial_sampler.get(), token, false);
    }
    llama_token pending = common_sampler_sample(target_sampler.get(), target, -1);
    const llama_token first = common_sampler_sample(serial_sampler.get(), serial.get(), -1);
    if (pending == LLAMA_TOKEN_NULL || pending != first) {
        fprintf(stderr, "initial prompt sampler mismatch\n"); return 1;
    }
    common_sampler_accept(target_sampler.get(), pending, true);
    common_sampler_accept(serial_sampler.get(), first, true);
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
        // A discarded attempt must leave the live sampler unchanged.
        const auto before = common_sampler_last(target_sampler.get());
        {
            server_lookahead_sampling discarded(target_sampler);
            if (discarded.commit()) return 1;
            for (int row : plan.window_rows) {
                if (discarded.proposal(target, row) == LLAMA_TOKEN_NULL) return 1;
            }
            (void) discarded.target(target, 0);
            if (common_sampler_last(target_sampler.get()) != before) return 1;
        }
        if (common_sampler_last(target_sampler.get()) != before) return 1;
        {
            server_lookahead_sampling failed(target_sampler);
            (void) failed.target(target, 0);
            try {
                (void) failed.proposal(nullptr, 0);
                fprintf(stderr, "invalid sampler context was accepted\n"); return 1;
            } catch (const std::logic_error &) {}
            if (failed.commit() || common_sampler_last(target_sampler.get()) != before) return 1;
        }
        {
            server_lookahead_sampling superseded(target_sampler);
            (void) superseded.target(target, 0);
            common_sampler_ptr replacement(common_sampler_clone(target_sampler.get()));
            target_sampler.swap(replacement);
            if (superseded.commit()) return 1;
            target_sampler.swap(replacement);
            if (common_sampler_last(target_sampler.get()) != before) return 1;
        }
        server_lookahead_sampling sampling(target_sampler);
        std::vector<llama_token> proposals;
        for (int row : plan.window_rows) {
            const auto token = sampling.proposal(target, row);
            if (token == LLAMA_TOKEN_NULL) return 1;
            proposals.push_back(token);
        }
        server_lookahead_verifier verifier(plan);
        int round_tokens = 0;
        llama_seq_id selected = 0;
        while (!verifier.done()) {
            const auto pick = verifier.pick();
            const llama_token actual = sampling.target(target, pick.row);
            common_batch ordinary(serial.get());
            ordinary.add(pending, pos + round_tokens, 0, true);
            if (llama_process(serial.get(), LLAMA_PROCESS_TYPE_DECODE, ordinary.get()) != 0) return 1;
            const llama_token expected = common_sampler_sample(serial_sampler.get(), serial.get(), 0);
            common_sampler_accept(serial_sampler.get(), expected, true);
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
        if (common_sampler_last(target_sampler.get()) != before ||
            !lease.commit(selected, pos, pos + round_tokens) || lease.poisoned() || lease.active() ||
            !sampling.commit() || sampling.commit() || common_sampler_last(target_sampler.get()) != pending ||
            common_sampler_last(serial_sampler.get()) != pending) {
            fprintf(stderr, "KV or staged sampler commit failed at round %d\n", rounds); return 1;
        }
        pos += round_tokens;
        ++rounds;
    }
    printf("sampler parity passed: %d tokens, %d rounds, %d accepted, stop=%s\n", generated, rounds, accepted,
           llama_vocab_is_eog(vocab, pending) ? "eog" : "limit");
    return 0;
}
