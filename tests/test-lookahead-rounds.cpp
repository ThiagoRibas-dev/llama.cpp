// Optional model-backed assembly test. It is not a server HTTP or sampler test.
// Run pure greedy logits (plus optional fixed logit bias) on a small reference
// window and compare every token to an independent ordinary decoding context.
#include "lookahead-test-utils.h"
#include "arg.h"
#include "common.h"
#include "llama.h"
#include "../tools/server/server-batch.h"
#include "../tools/server/server-lookahead.h"
#include "../tools/server/server-lookahead-sequences.h"
#include "../tools/server/server-lookahead-round-batch.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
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
    const bool inject_abort = std::getenv("LLAMA_LOOKAHEAD_INJECT_ABORT") != nullptr;
    const bool exhaust_after_staging = std::getenv("LLAMA_LOOKAHEAD_RESOURCE_RACE") != nullptr;
    if (inject_abort) params.n_gpu_layers = 0; // abort callback is exercised on CPU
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
    if (!lookahead_test_eval_prompt(target, prompt) || !lookahead_test_eval_prompt(serial.get(), prompt)) {
        fprintf(stderr, "prompt evaluation failed\n"); return 1;
    }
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
        if (rounds == 0) {
            if (llama_lookahead_context_supported(nullptr) || !llama_lookahead_context_supported(target)) return 1;
            const auto before = server_lookahead_context_capacity(target, llama_n_ctx_seq(target));
            // Equal total ID counts do not imply the same verification boundary.
            // Reject both mismatched partitions before a decode changes KV state.
            if (!lease.abort()) return 1;
            for (int mismatch : {-1, 1}) {
                server_lookahead_sequences wrong(1, llama_n_seq_max(target), W + mismatch, G - mismatch);
                if (!wrong.acquire(memory)) return 1;
                bool partition_rejected = false;
                try {
                    server_lookahead_round_batch bad(target, llama_n_ctx_seq(target), state, pending, pos, wrong);
                } catch (const std::invalid_argument &) { partition_rejected = true; }
                const auto after = server_lookahead_context_capacity(target, llama_n_ctx_seq(target));
                if (!partition_rejected || !wrong.active() || !after.kv_available_known ||
                        after.kv_available_cells != before.kv_available_cells ||
                        llama_memory_seq_pos_max(memory, 0) != pos - 1 || !wrong.abort()) {
                    fprintf(stderr, "equal-size mismatched lease partition was not rejected without mutation\n"); return 1;
                }
            }
            if (!lease.acquire(memory)) return 1;
            bool rejected = false;
            try {
                server_lookahead_round_batch bad(target, pos, state, pending, pos, lease);
            } catch (const std::invalid_argument &) { rejected = true; }
            if (!rejected || !lease.active()) { fprintf(stderr, "small slot was not rejected\n"); return 1; }
            rejected = false;
            try {
                server_lookahead_round_batch bad(serial.get(), llama_n_ctx_seq(serial.get()), state, pending, pos, lease);
            } catch (const std::invalid_argument &) { rejected = true; }
            if (!rejected || !lease.active()) { fprintf(stderr, "cross-context lease was not rejected\n"); return 1; }
            rejected = false;
            try {
                server_lookahead_round_batch bad(target, llama_n_ctx_seq(target), state, pending, pos + 1, lease);
            } catch (const std::invalid_argument &) { rejected = true; }
            if (!rejected || !lease.active()) { fprintf(stderr, "non-append position was not rejected\n"); return 1; }
            auto * backend = llama_sampler_chain_init(llama_sampler_chain_default_params());
            llama_sampler_chain_add(backend, llama_sampler_init_greedy());
            if (!llama_set_sampler(target, 1, backend) || llama_lookahead_context_supported(target)) {
                fprintf(stderr, "attached backend sampler admitted\n"); return 1;
            }
            rejected = false;
            try {
                server_lookahead_round_batch bad(target, llama_n_ctx_seq(target), state, pending, pos, lease);
            } catch (const std::invalid_argument &) { rejected = true; }
            if (!rejected || !llama_set_sampler(target, 1, nullptr)) {
                fprintf(stderr, "backend sampler did not block round\n"); return 1;
            }
            llama_sampler_free(backend);
            server_lookahead_round_batch stale(target, llama_n_ctx_seq(target), state, pending, pos, lease);
            llama_set_embeddings(target, true);
            const auto denied = stale.decode();
            llama_set_embeddings(target, false);
            if (denied.state != server_lookahead_round_batch::status::context_changed ||
                    stale.decode().state != server_lookahead_round_batch::status::already_used ||
                    server_lookahead_context_capacity(target, llama_n_ctx_seq(target)).kv_available_cells != before.kv_available_cells ||
                    !lease.active()) {
                fprintf(stderr, "stale context was not rejected without mutation\n"); return 1;
            }
            llama_set_causal_attn(target, false);
            if (llama_lookahead_context_supported(target)) { fprintf(stderr, "non-causal context admitted\n"); return 1; }
            llama_set_causal_attn(target, true);
            auto changed_state = state; // independent copy; leave the real window untouched
            server_lookahead_round_batch stale_window(target, llama_n_ctx_seq(target), changed_state, pending, pos, lease);
            changed_state.advance({pending, pending}, true);
            if (stale_window.decode().state != server_lookahead_round_batch::status::window_changed ||
                    stale_window.decode().state != server_lookahead_round_batch::status::already_used || !lease.active()) {
                fprintf(stderr, "changed window was not rejected\n"); return 1;
            }
            if (exhaust_after_staging) {
                server_lookahead_round_batch starved(target, llama_n_ctx_seq(target), state, pending, pos, lease);
                const auto cap = server_lookahead_context_capacity(target, llama_n_ctx_seq(target));
                server_lookahead_budget budget;
                if (server_lookahead_preflight(n_vocab, W, J, G, pos, cap, budget) != server_lookahead_admission::ok ||
                        cap.kv_available_cells < budget.batch_rows) return 1;
                const uint64_t consume = cap.kv_available_cells - budget.batch_rows + 1;
                for (uint64_t off = 0; off < consume;) {
                    const uint64_t count = std::min<uint64_t>(llama_n_batch(target), consume - off);
                    common_batch filler(target);
                    for (uint64_t i = 0; i < count; ++i) {
                        filler.add(pending, (llama_pos) (pos + off + i), lease.ids()[1], false);
                    }
                    if (llama_process(target, LLAMA_PROCESS_TYPE_DECODE, filler.get()) != 0) return 1;
                    off += count;
                }
                const auto denied_resource = starved.decode();
                if (denied_resource.state != server_lookahead_round_batch::status::resource_rejected ||
                        denied_resource.admission != server_lookahead_admission::kv_capacity ||
                        starved.decode().state != server_lookahead_round_batch::status::already_used ||
                        !lease.abort() || !lease.acquire(memory)) {
                    fprintf(stderr, "stale KV capacity was not rejected\n"); return 1;
                }
            }
            server_lookahead_round_batch lost_lease(target, llama_n_ctx_seq(target), state, pending, pos, lease);
            // Reacquire the same IDs and memory before attempting the old
            // submission: a lease generation must prevent ABA reuse.
            if (!lease.abort() || !lease.acquire(memory) ||
                    lost_lease.decode().state != server_lookahead_round_batch::status::lease_changed ||
                    lost_lease.decode().state != server_lookahead_round_batch::status::already_used || !lease.active()) {
                fprintf(stderr, "stale reacquired lease was not rejected\n"); return 1;
            }
        }
        server_lookahead_round_batch combined(target, llama_n_ctx_seq(target), state, pending, pos, lease);
        const auto & plan = combined.plan();
        if (inject_abort) {
            llama_set_abort_callback(target, [](void *) { return true; }, nullptr);
            const auto failed = combined.decode();
            llama_set_abort_callback(target, nullptr, nullptr);
            if (failed.state != server_lookahead_round_batch::status::decode_error || failed.backend_code != 2 ||
                    combined.decode().state != server_lookahead_round_batch::status::already_used || !lease.active()) {
                fprintf(stderr, "aborted decode was retried or not reported\n"); return 1;
            }
            // Quarantine: do not attempt to reuse or commit a context after a
            // backend failure. Its owning objects are destroyed on return.
            printf("exclusive aborted decode reported without retry\n");
            return 0;
        }
        const auto decoded = combined.decode();
        if (decoded.state != server_lookahead_round_batch::status::ok || decoded.backend_code != 0 ||
                combined.decode().state != server_lookahead_round_batch::status::already_used) {
            fprintf(stderr, "exclusive lookahead decode failed or was repeated\n"); return 1;
        }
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
