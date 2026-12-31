// Optional model-backed test: compare each Jacobi/verification output row to
// a separate serial causal history. This is not a llama-server integration test.
#include "arg.h"
#include "common.h"
#include "llama.h"
#include "../tools/server/server-lookahead.h"
#include "../tools/server/server-batch.h"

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
    params.n_parallel = 1;
    params.n_seq_capacity = W + G + 1;
    params.kv_unified = true;
    params.n_outputs_max_per_seq = std::max(params.n_outputs_max_per_seq, J + 1);
    llama_backend_init();
    auto init = common_init_from_params(params);
    llama_model * model = init->model();
    llama_context * coupled = init->context();
    if (!model || !coupled) { fprintf(stderr, "model/context initialization failed\n"); return 1; }
    if (params.n_parallel != 1 || llama_n_seq_max(coupled) < W + G + 1) {
        fprintf(stderr, "request slots and internal sequence capacity were not kept separate\n"); return 1;
    }
    if (llama_model_is_recurrent(model) || llama_model_is_hybrid(model) || llama_model_has_encoder(model)) {
        fprintf(stderr, "serial lookahead test currently requires a causal pure-attention model\n"); return 1;
    }
    const auto vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);
    const auto prompt = common_tokenize(coupled, params.prompt.empty() ? "The capital of France is" : params.prompt, true, true);
    if (prompt.empty() || prompt.size() + W + J >= (size_t) llama_n_ctx(coupled)) {
        fprintf(stderr, "invalid prompt/context size\n"); return 1;
    }
    auto serial_params = common_context_params_to_llama(params);
    serial_params.n_seq_max = 1;
    serial_params.kv_unified = true;
    std::unique_ptr<llama_context, decltype(&llama_free)> serial(llama_init_from_model(model, serial_params), llama_free);
    if (!serial) { fprintf(stderr, "serial context initialization failed\n"); return 1; }

    auto prompt_batch = common_batch_get_one(coupled, prompt);
    if (llama_process(coupled, LLAMA_PROCESS_TYPE_DECODE, prompt_batch.get()) != 0) return 1;
    for (int id = 1; id < 1 + W + G; ++id) llama_memory_seq_cp(llama_get_memory(coupled), 0, id, -1, -1);

    server_lookahead_reference state(n_vocab, W, J, G);
    // Populate a verification candidate in addition to the Jacobi rows.
    state.advance({prompt.back(), prompt.back()}, true);
    std::vector<llama_seq_id> ids{0, 1, 2, 3, 4};
    auto plan = state.plan(100, (llama_pos) prompt.size(), ids);
    if (plan.candidates.empty()) { fprintf(stderr, "candidate fixture is empty\n"); return 1; }
    server_batch combined;
    combined.init(coupled, (int32_t) plan.rows.size(), llama_model_n_embd_inp(model));
    for (const auto & row : plan.rows) {
        if (!combined.add_shared(0, row.token, row.pos, row.seq_ids, row.output, false)) {
            fprintf(stderr, "could not add server batch row\n"); return 1;
        }
    }
    combined.render(0, combined.size());
    if (llama_process(coupled, LLAMA_PROCESS_TYPE_DECODE, combined.view.get()) != 0) return 1;

    int checked = 0;
    double worst = 0.0;
    for (size_t row = 0; row < plan.rows.size(); ++row) {
        if (!plan.rows[row].output) continue;
        // Derive the expected causal path from the logical window/candidates,
        // not from row memberships: wrong memberships must fail this oracle.
        std::vector<llama_token> history = prompt;
        history.push_back(plan.rows[0].token);
        bool found = row == 0;
        for (const auto & candidate : plan.candidates) {
            for (size_t depth = 1; depth < candidate.rows.size(); ++depth) {
                if ((size_t) candidate.rows[depth] == row) {
                    if (found) { fprintf(stderr, "duplicate output mapping\n"); return 1; }
                    history.insert(history.end(), candidate.tokens.begin() + 1, candidate.tokens.begin() + depth + 1);
                    found = true;
                }
            }
        }
        for (size_t i = 0; i < plan.window_rows.size(); ++i) {
            if ((size_t) plan.window_rows[i] == row) {
                if (found) { fprintf(stderr, "duplicate output mapping\n"); return 1; }
                for (size_t k = 1; k <= i; ++k) history.push_back(state.window()[0][k]);
                for (int level = 1; level < J - 1; ++level) history.push_back(state.window()[level][i]);
                found = true;
            }
        }
        if (!found || plan.rows[row].pos != (llama_pos) history.size() - 1) {
            fprintf(stderr, "invalid logical output path at row %zu\n", row); return 1;
        }
        llama_memory_clear(llama_get_memory(serial.get()), true);
        common_batch serial_batch(serial.get());
        for (size_t i = 0; i < history.size(); ++i) {
            serial_batch.clear();
            serial_batch.add(history[i], (llama_pos) i, 0, i + 1 == history.size());
            if (llama_process(serial.get(), LLAMA_PROCESS_TYPE_DECODE, serial_batch.get()) != 0) return 1;
        }
        const float * actual = llama_get_logits_ith(coupled, (int32_t) row);
        const float * expected = llama_get_logits_ith(serial.get(), -1);
        if (!actual || !expected) { fprintf(stderr, "missing logits for row %zu\n", row); return 1; }
        int actual_best = 0, expected_best = 0;
        for (int k = 0; k < n_vocab; ++k) {
            if (!std::isfinite(actual[k]) || !std::isfinite(expected[k])) {
                fprintf(stderr, "nonfinite logits at row %zu token %d\n", row, k); return 1;
            }
            const double diff = std::abs((double) actual[k] - expected[k]);
            worst = std::max(worst, diff);
            if (diff > 0.05 + 0.005 * std::abs((double) expected[k])) {
                fprintf(stderr, "logits differ at row %zu token %d: batched %.8g serial %.8g\n", row, k, actual[k], expected[k]); return 1;
            }
            if (actual[k] > actual[actual_best]) actual_best = k;
            if (expected[k] > expected[expected_best]) expected_best = k;
        }
        if (actual_best != expected_best) {
            fprintf(stderr, "greedy mismatch at row %zu: batched %d serial %d\n", row, actual_best, expected_best); return 1;
        }
        ++checked;
    }
    printf("serial oracle passed: %d output rows, %zu candidates, max absolute logit difference %.8g\n", checked, plan.candidates.size(), worst);
    const int expected_outputs = 1 + (J - 1) * (int) plan.candidates.size() + W;
    return checked == expected_outputs && plan.window_rows.size() == W ? 0 : 1;
}
