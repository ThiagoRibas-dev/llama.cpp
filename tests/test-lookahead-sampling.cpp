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
#include "../tools/server/server-lookahead-round-batch.h"
#include "../tools/server/server-lookahead-window-stage.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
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
    if (!server_lookahead_sampling_is_greedy(params.sampling)) {
        fprintf(stderr, "unsupported lookahead sampler configuration\n"); return 1;
    }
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
    {
        const auto * original = common_sampler_get_candidates(target_sampler.get(), false);
        common_sampler_ptr clone(common_sampler_clone(target_sampler.get()));
        const auto * copied = common_sampler_get_candidates(clone.get(), false);
        if (!original || !copied || original->size != copied->size ||
            (original->size && (original->data == copied->data || original->data[0].id != copied->data[0].id))) {
            fprintf(stderr, "sampler clone candidate buffer mismatch\n"); return 1;
        }
        common_sampler_copy(target_sampler.get(), clone.get());
        copied = common_sampler_get_candidates(clone.get(), false);
        if (original->size != copied->size || (original->size && original->data == copied->data)) return 1;
    }
    int generated = 1, accepted = 0, rounds = 0;
    bool stop = llama_vocab_is_eog(vocab, pending) || generated == limit;
    llama_pos pos = (llama_pos) prompt.size();
    server_lookahead_reference state(n_vocab, W, J, G);
    server_lookahead_sequences lease(1, llama_n_seq_max(target), W, G);
    auto memory = llama_get_memory(target);
    while (!stop) {
        if (!lease.acquire(memory)) { fprintf(stderr, "sequence lease acquisition failed\n"); return 1; }
        if (rounds == 0) {
            const auto before_cap = server_lookahead_context_capacity(target, llama_n_ctx_seq(target));
            const auto before_pos = llama_memory_seq_pos_max(memory, 0);
            const auto before_revision = state.get_revision();
            const auto before_last = common_sampler_last(target_sampler.get());
            {
                server_lookahead_round_batch discarded_batch(target, llama_n_ctx_seq(target), state, pending, pos, lease);
                if (discarded_batch.decode().state != server_lookahead_round_batch::status::ok) return 1;
                server_lookahead_sampling discarded_sampler(target_sampler, params.sampling);
                server_lookahead_window_stage discarded_window(state,
                        server_lookahead_reference::estimated_payload_bytes(n_vocab, W, J, G));
                (void) discarded_sampler.target(target, 0);
                std::vector<llama_token> proposals;
                for (const auto row : discarded_batch.plan().window_rows) {
                    proposals.push_back(discarded_sampler.proposal(target, row));
                }
                discarded_window.advance(proposals, true);
                if (state.get_revision() != before_revision || common_sampler_last(target_sampler.get()) != before_last) {
                    fprintf(stderr, "discarded staged values changed live state\n"); return 1;
                }
            }
            if (!lease.abort() || lease.active() || lease.poisoned() ||
                    llama_memory_seq_pos_max(memory, 0) != before_pos || state.get_revision() != before_revision ||
                    common_sampler_last(target_sampler.get()) != before_last ||
                    server_lookahead_context_capacity(target, llama_n_ctx_seq(target)).kv_available_cells != before_cap.kv_available_cells ||
                    !lease.acquire(memory)) {
                fprintf(stderr, "discarded round did not restore live KV/sampler/window\n"); return 1;
            }
        }
        server_lookahead_round_batch combined(target, llama_n_ctx_seq(target), state, pending, pos, lease);
        const auto & plan = combined.plan();
        if (combined.decode().state != server_lookahead_round_batch::status::ok) return 1;
        const auto state_revision = state.get_revision();
        const auto clone_budget = server_lookahead_reference::estimated_payload_bytes(n_vocab, W, J, G);
        server_lookahead_window_stage window(state, clone_budget);
        // A discarded attempt must leave the live sampler unchanged.
        const auto before = common_sampler_last(target_sampler.get());
        {
            server_lookahead_sampling discarded(target_sampler, params.sampling);
            for (int row : plan.window_rows) {
                if (discarded.proposal(target, row) == LLAMA_TOKEN_NULL) return 1;
            }
            (void) discarded.target(target, 0);
            if (common_sampler_last(target_sampler.get()) != before) return 1;
        }
        if (common_sampler_last(target_sampler.get()) != before) return 1;
        {
            server_lookahead_sampling empty(target_sampler, params.sampling);
            if (empty.commit()) return 1;
            try {
                (void) empty.target(target, 0);
                fprintf(stderr, "failed commit did not close stage\n"); return 1;
            } catch (const std::logic_error &) {}
        }
        {
            server_lookahead_sampling failed(target_sampler, params.sampling);
            (void) failed.target(target, 0);
            try {
                (void) failed.proposal(nullptr, 0);
                fprintf(stderr, "invalid sampler context was accepted\n"); return 1;
            } catch (const std::logic_error &) {}
            if (failed.commit() || common_sampler_last(target_sampler.get()) != before) return 1;
        }
        {
            server_lookahead_sampling superseded(target_sampler, params.sampling);
            (void) superseded.target(target, 0);
            common_sampler_ptr replacement(common_sampler_clone(target_sampler.get()));
            target_sampler.swap(replacement);
            if (superseded.commit()) return 1;
            target_sampler.swap(replacement);
            if (superseded.commit() || common_sampler_last(target_sampler.get()) != before) return 1;
            try {
                (void) superseded.target(target, 0);
                fprintf(stderr, "failed commit reactivated stage\n"); return 1;
            } catch (const std::logic_error &) {}
        }
        const auto samples_before = llama_perf_sampler(common_sampler_get(target_sampler.get())).n_sample;
        {
            common_sampler_ptr temporary(common_sampler_clone(target_sampler.get()));
            server_lookahead_sampling finished(temporary, params.sampling);
            (void) finished.target(target, 0);
            if (!finished.commit()) return 1;
            temporary.reset();
            if (finished.commit() || temporary) return 1;
            try {
                (void) finished.proposal(target, 0);
                fprintf(stderr, "committed stage became active again\n"); return 1;
            } catch (const std::logic_error &) {}
        }
        server_lookahead_sampling sampling(target_sampler, params.sampling);
        std::vector<llama_token> proposals;
        // Independent reference sampler for the reference's root-then-window order.
        common_sampler_ptr reference_sampler(common_sampler_clone(target_sampler.get()));
        server_lookahead_verifier verifier(plan);
        int round_tokens = 0;
        llama_seq_id selected = 0;
        while (!verifier.done()) {
            const auto pick = verifier.pick();
            const llama_token actual = sampling.target(target, pick.row);
            if (pick.accepted == 0) {
                const auto reference_root = common_sampler_sample(reference_sampler.get(), target, pick.row);
                common_sampler_accept(reference_sampler.get(), reference_root, true);
                if (actual != reference_root) { fprintf(stderr, "reference root sampler mismatch\n"); return 1; }
                if (!llama_vocab_is_eog(vocab, actual) && generated + 1 < limit) {
                    for (int row : plan.window_rows) {
                        const auto token = sampling.proposal(target, row);
                        const auto expected_proposal = common_sampler_sample(reference_sampler.get(), target, row);
                        if (token != expected_proposal || token == LLAMA_TOKEN_NULL) {
                            fprintf(stderr, "reference window sampler mismatch\n"); return 1;
                        }
                        proposals.push_back(token);
                    }
                }
            }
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
            window.advance(pick.accepted == 0 ? proposals : std::vector<llama_token>{}, pick.accepted == 0);
        }
        if (common_sampler_last(target_sampler.get()) != before || state.get_revision() != state_revision ||
            !lease.commit(selected, pos, pos + round_tokens) || lease.poisoned() || lease.active() ||
            !sampling.commit() || sampling.commit() || !window.commit() || window.commit() ||
            common_sampler_last(target_sampler.get()) != pending ||
            common_sampler_last(serial_sampler.get()) != pending ||
            llama_perf_sampler(common_sampler_get(target_sampler.get())).n_sample != samples_before + round_tokens ||
            sampling.clone_time().count() < 0 || sampling.proposal_time().count() < 0) {
            fprintf(stderr, "KV or staged sampler commit failed at round %d\n", rounds); return 1;
        }
        pos += round_tokens;
        ++rounds;
    }
    if (std::getenv("LLAMA_LOOKAHEAD_REQUIRE_ACCEPTED") &&
            (accepted == 0 || generated != limit || llama_vocab_is_eog(vocab, pending))) {
        fprintf(stderr, "expected accepted draft tokens and the requested output limit\n"); return 1;
    }
    if (std::getenv("LLAMA_LOOKAHEAD_REQUIRE_EOG") && (!llama_vocab_is_eog(vocab, pending) || rounds == 0)) {
        fprintf(stderr, "expected EOG after a lookahead round\n"); return 1;
    }
    printf("sampler parity passed: %d tokens, %d rounds, %d accepted, stop=%s\n", generated, rounds, accepted,
           llama_vocab_is_eog(vocab, pending) ? "eog" : "limit");
    return 0;
}
