// Optional model-backed test: compare each Jacobi/verification output row to
// a separate serial causal history. This is not a llama-server integration test.
#include "lookahead-test-utils.h"
#include "arg.h"
#include "common.h"
#include "llama.h"
#include "../tools/server/server-lookahead.h"
#include "../tools/server/server-lookahead-budget.h"
#include "../tools/server/server-lookahead-sequences.h"
#include "../tools/server/server-lookahead-round-batch.h"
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
    params.n_seq_capacity = W + G + 2; // one extra sentinel sequence
    params.kv_unified = true;
    params.n_outputs_max_per_seq = 1; // CPU logits need no backend sampler output limit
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
    if (llama_model_n_swa(model) > 0 && !params.swa_full) {
        fprintf(stderr, "SWA models require --swa-full for lookahead cell-snapshot support\n"); return 1;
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

    // Capacity reports actual physical cells, not the number of sequence
    // memberships, and unknown configurations must leave outputs untouched.
    uint32_t total = 77, free = 88;
    bool present = true;
    if (llama_get_backend_sampler_presence(nullptr, &present) || !present ||
        llama_get_backend_sampler_presence(coupled, nullptr) ||
        llama_get_lookahead_kv_cells(nullptr, &total, &free) || total != 77 || free != 88 ||
        llama_get_lookahead_kv_cells(coupled, &total, &total) ||
        llama_get_output_limits(coupled, &total, &total)) {
        fprintf(stderr, "invalid capacity query did not fail closed\n"); return 1;
    }
    const auto empty_cap = server_lookahead_context_capacity(coupled, llama_n_ctx_seq(coupled));
    if (!empty_cap.kv_available_known || !empty_cap.kv_available_cells ||
        empty_cap.sequence_ids != llama_n_seq_max(coupled) ||
        empty_cap.batch_rows != llama_n_batch(coupled) || empty_cap.ubatch_rows != llama_n_ubatch(coupled) ||
        empty_cap.context_positions != llama_n_ctx_seq(coupled) || empty_cap.outputs_per_sequence != 1 ||
        empty_cap.per_seq_outputs_limited) {
        fprintf(stderr, "unexpected empty context capacity\n"); return 1;
    }
    auto nonunified_params = serial_params;
    nonunified_params.kv_unified = false;
    std::unique_ptr<llama_context, decltype(&llama_free)> nonunified(llama_init_from_model(model, nonunified_params), llama_free);
    if (!nonunified || llama_lookahead_context_supported(nonunified.get()) ||
        server_lookahead_context_capacity(nonunified.get(), llama_n_ctx_seq(nonunified.get())).kv_available_known) {
        fprintf(stderr, "non-unified cache should be unknown\n"); return 1;
    }
    nonunified.reset();
    if (llama_model_n_swa(model) > 0) {
        auto compact_swa_params = serial_params;
        compact_swa_params.swa_full = false;
        std::unique_ptr<llama_context, decltype(&llama_free)> compact_swa(
                llama_init_from_model(model, compact_swa_params), llama_free);
        if (!compact_swa || llama_lookahead_context_supported(compact_swa.get()) ||
                server_lookahead_context_capacity(compact_swa.get(), llama_n_ctx_seq(compact_swa.get())).kv_available_known) {
            fprintf(stderr, "compact SWA cache without --swa-full should fail closed\n"); return 1;
        }
    }
    // Exercise holes in a real cache: non-contiguous allocation can reuse
    // empty cells, but the count itself still is not a reservation.
    if (prompt.size() >= 5) {
        if (!lookahead_test_eval_prompt(serial.get(), prompt)) return 1;
        auto * serial_memory = llama_get_memory(serial.get());
        const auto before_holes = server_lookahead_context_capacity(serial.get(), llama_n_ctx_seq(serial.get()));
        if (!llama_memory_seq_rm(serial_memory, 0, 1, 2) || !llama_memory_seq_rm(serial_memory, 0, 3, 4)) return 1;
        const auto holes = server_lookahead_context_capacity(serial.get(), llama_n_ctx_seq(serial.get()));
        if (!holes.kv_available_known || holes.kv_available_cells != before_holes.kv_available_cells + 2) {
            fprintf(stderr, "fragmented-cell accounting mismatch\n"); return 1;
        }
        common_batch refill(serial.get());
        refill.add(prompt.back(), (llama_pos) prompt.size(), 0, true);
        if (llama_process(serial.get(), LLAMA_PROCESS_TYPE_DECODE, refill.get()) != 0 ||
            server_lookahead_context_capacity(serial.get(), llama_n_ctx_seq(serial.get())).kv_available_cells + 1 != holes.kv_available_cells) {
            fprintf(stderr, "fragmented cache refill failed\n"); return 1;
        }
        llama_memory_clear(serial_memory, true);
    }
    if (!lookahead_test_eval_prompt(coupled, prompt)) { fprintf(stderr, "prompt evaluation failed\n"); return 1; }
    auto memory = llama_get_memory(coupled);
    const auto prompt_cap = server_lookahead_context_capacity(coupled, llama_n_ctx_seq(coupled));
    if (!prompt_cap.kv_available_known || prompt_cap.kv_available_cells + prompt.size() != empty_cap.kv_available_cells) {
        fprintf(stderr, "prompt physical-cell accounting mismatch\n"); return 1;
    }
    const llama_seq_id sentinel = W + G + 1;
    llama_memory_seq_cp(memory, 0, sentinel, -1, -1);
    if (server_lookahead_context_capacity(coupled, llama_n_ctx_seq(coupled)).kv_available_cells != prompt_cap.kv_available_cells) {
        fprintf(stderr, "shared prefix counted twice\n"); return 1;
    }
    server_lookahead_budget budget;
    const auto cap = server_lookahead_context_capacity(coupled, llama_n_ctx_seq(coupled));
    if (server_lookahead_preflight(n_vocab, W, J, G, (llama_pos) prompt.size(), cap, budget) != server_lookahead_admission::ok) {
        fprintf(stderr, "model-backed preflight failed\n"); return 1;
    }
    // An attached backend sampler makes the configured per-sequence limit
    // binding, even if its ID is unrelated to this round. Detach it before
    // exercising the CPU-logits coupled decoder.
    auto * backend = llama_sampler_chain_init(llama_sampler_chain_default_params());
    llama_sampler_chain_add(backend, llama_sampler_init_greedy());
    if (!llama_set_sampler(coupled, sentinel, backend)) { fprintf(stderr, "backend sampler attach failed\n"); return 1; }
    const auto limited_cap = server_lookahead_context_capacity(coupled, llama_n_ctx_seq(coupled));
    if (!limited_cap.per_seq_outputs_limited || server_lookahead_preflight(n_vocab, W, J, G,
            (llama_pos) prompt.size(), limited_cap, budget) != server_lookahead_admission::output_capacity ||
            !llama_set_sampler(coupled, sentinel, nullptr)) {
        fprintf(stderr, "attached backend sampler limit was bypassed\n"); return 1;
    }
    llama_sampler_free(backend);
    if (server_lookahead_context_capacity(coupled, llama_n_ctx_seq(coupled)).per_seq_outputs_limited) {
        fprintf(stderr, "detached sampler still limits CPU logits\n"); return 1;
    }
    auto insufficient = cap;
    insufficient.kv_available_cells = budget.batch_rows - 1;
    if (server_lookahead_preflight(n_vocab, W, J, G, (llama_pos) prompt.size(), insufficient, budget) != server_lookahead_admission::kv_capacity) {
        fprintf(stderr, "insufficient snapshot was admitted\n"); return 1;
    }
    if (!llama_memory_seq_rm(memory, 0, -1, -1) ||
        server_lookahead_context_capacity(coupled, llama_n_ctx_seq(coupled)).kv_available_cells != prompt_cap.kv_available_cells ||
        !llama_memory_seq_rm(memory, sentinel, -1, -1) ||
        server_lookahead_context_capacity(coupled, llama_n_ctx_seq(coupled)).kv_available_cells != empty_cap.kv_available_cells ||
        !lookahead_test_eval_prompt(coupled, prompt)) {
        fprintf(stderr, "shared-cell release accounting mismatch\n"); return 1;
    }
    llama_memory_seq_cp(memory, 0, sentinel, -1, -1);
    const auto sentinel_min = llama_memory_seq_pos_min(memory, sentinel);
    const auto sentinel_max = llama_memory_seq_pos_max(memory, sentinel);
    server_lookahead_sequences lease(1, llama_n_seq_max(coupled), W, G);
    if (!lease.acquire(memory) || !lease.active() || lease.acquire(memory) ||
        !lease.abort() || lease.active() || !lease.abort() || !lease.acquire(memory)) {
        fprintf(stderr, "could not acquire/abort lookahead sequences before decode\n"); return 1;
    }

    server_lookahead_reference state(n_vocab, W, J, G);
    // Populate a verification candidate in addition to the Jacobi rows.
    state.advance({prompt.back(), prompt.back()}, true);
    auto plan = state.plan(100, (llama_pos) prompt.size(), lease.ids());
    if (plan.candidates.empty()) { fprintf(stderr, "candidate fixture is empty\n"); return 1; }
    server_batch combined;
    combined.init(coupled, (int32_t) plan.rows.size(), llama_model_n_embd_inp(model));
    for (const auto & row : plan.rows) {
        if (!combined.add_shared(0, row.token, row.pos, row.seq_ids, row.output, false)) {
            fprintf(stderr, "could not add server batch row\n"); return 1;
        }
    }
    combined.render(0, combined.size());
    // Exercise the actual exclusive submission seam before comparing every
    // output row to its independently reconstructed serial history below.
    server_lookahead_round_batch submitted(coupled, llama_n_ctx_seq(coupled), state, 100,
            (llama_pos) prompt.size(), lease);
    if (submitted.decode().state != server_lookahead_round_batch::status::ok) return 1;
    const auto decoded_cap = server_lookahead_context_capacity(coupled, llama_n_ctx_seq(coupled));
    if (!decoded_cap.kv_available_known || decoded_cap.kv_available_cells + plan.rows.size() != cap.kv_available_cells) {
        fprintf(stderr, "round physical-cell accounting mismatch\n"); return 1;
    }

    int checked = 0;
    double worst = 0.0;
    auto eval_serial_history = [&](const std::vector<llama_token> & history) -> bool {
        if (history.size() <= prompt.size()) return false;
        llama_memory_clear(llama_get_memory(serial.get()), true);
        if (!lookahead_test_eval_prompt(serial.get(), prompt)) return false;
        common_batch serial_batch(serial.get());
        for (size_t i = prompt.size(); i < history.size(); ++i) {
            serial_batch.clear();
            serial_batch.add(history[i], (llama_pos) i, 0, i + 1 == history.size());
            if (llama_process(serial.get(), LLAMA_PROCESS_TYPE_DECODE, serial_batch.get()) != 0) return false;
        }
        return true;
    };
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
        if (!eval_serial_history(history)) return 1;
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
    // Reproduce a rejected commit after the root was decoded. Plain release
    // must not claim rollback; abort must restore the pre-round owner prefix.
    if (lease.commit(lease.ids()[1], (llama_pos) prompt.size(), (llama_pos) prompt.size() + 1) ||
        lease.release() || !lease.active() || lease.poisoned() || !lease.abort() || lease.active() ||
        llama_memory_seq_pos_min(memory, 0) != sentinel_min || llama_memory_seq_pos_max(memory, 0) != sentinel_max ||
        llama_memory_seq_pos_min(memory, sentinel) != sentinel_min || llama_memory_seq_pos_max(memory, sentinel) != sentinel_max) {
        fprintf(stderr, "rejected round was not safely rolled back\n"); return 1;
    }
    // Replay the same round, then explicitly commit its root to continue the
    // existing cleanup and selected-path fixtures.
    if (!lease.acquire(memory) || llama_process(coupled, LLAMA_PROCESS_TYPE_DECODE, combined.view.get()) != 0 ||
        !lease.commit(0, (llama_pos) prompt.size(), (llama_pos) prompt.size() + 1) || lease.active() || !lease.release()) {
        fprintf(stderr, "round replay after rollback failed\n"); return 1;
    }
    const auto owner_min = llama_memory_seq_pos_min(memory, 0);
    const auto owner_max = llama_memory_seq_pos_max(memory, 0);
    for (size_t i = 1; i < lease.ids().size(); ++i) {
        if (llama_memory_seq_pos_min(memory, lease.ids()[i]) != -1 || llama_memory_seq_pos_max(memory, lease.ids()[i]) != -1) {
            fprintf(stderr, "lookahead sequence not cleared\n"); return 1;
        }
    }
    if (llama_memory_seq_pos_min(memory, 0) != owner_min || llama_memory_seq_pos_max(memory, 0) != owner_max ||
        llama_memory_seq_pos_min(memory, sentinel) != sentinel_min || llama_memory_seq_pos_max(memory, sentinel) != sentinel_max) {
        fprintf(stderr, "lookahead cleanup affected owner or sentinel\n"); return 1;
    }
    // A stale internal ID must be rejected without clearing it or the sentinel.
    llama_memory_seq_cp(memory, 0, lease.ids()[1], -1, -1);
    if (lease.acquire(memory) || lease.active() || llama_memory_seq_pos_max(memory, lease.ids()[1]) != owner_max ||
        llama_memory_seq_pos_max(memory, sentinel) != sentinel_max) {
        fprintf(stderr, "stale internal sequence was not safely rejected\n"); return 1;
    }
    if (!llama_memory_seq_rm(memory, lease.ids()[1], -1, -1) || !lease.acquire(memory) || !lease.release()) {
        fprintf(stderr, "lookahead sequence reuse failed\n"); return 1;
    }
    // Position metadata alone is not enough: continue both the owner and an
    // unrelated sentinel and compare their logits with serial re-evaluation.
    for (const llama_seq_id seq : {llama_seq_id(0), sentinel}) {
        std::vector<llama_token> history = prompt;
        if (seq == 0) history.push_back(plan.rows[0].token);
        history.push_back(prompt.back());
        common_batch next(coupled);
        next.add(history.back(), (llama_pos) history.size() - 1, seq, true);
        if (llama_process(coupled, LLAMA_PROCESS_TYPE_DECODE, next.get()) != 0) return 1;
        if (!eval_serial_history(history)) return 1;
        const float * observed = llama_get_logits_ith(coupled, 0);
        const float * expected = llama_get_logits_ith(serial.get(), -1);
        if (!observed || !expected) { fprintf(stderr, "missing continuation logits\n"); return 1; }
        for (int k = 0; k < n_vocab; ++k) {
            if (!std::isfinite(observed[k]) || !std::isfinite(expected[k]) ||
                std::abs((double) observed[k] - expected[k]) > 0.05 + 0.005 * std::abs((double) expected[k])) {
                fprintf(stderr, "cleanup corrupted continuation for sequence %d token %d\n", seq, k); return 1;
            }
        }
    }
    // Build a second round with a longer verification branch and commit only
    // its first drafted token. The later token must be discarded.
    const llama_pos round_start = llama_memory_seq_pos_max(memory, 0);
    const llama_pos sentinel_before = llama_memory_seq_pos_max(memory, sentinel);
    if (!lease.acquire(memory)) { fprintf(stderr, "commit fixture acquire failed\n"); return 1; }
    const llama_seq_id chosen = lease.ids()[1 + W];
    common_batch verify(coupled);
    verify.add(prompt.back(), round_start + 1, chosen, false);
    verify.add(100, round_start + 2, chosen, true);
    if (llama_process(coupled, LLAMA_PROCESS_TYPE_DECODE, verify.get()) != 0) return 1;
    if (lease.commit(lease.ids()[1], round_start, round_start + 2) || lease.poisoned() || !lease.active() ||
        lease.commit(chosen, round_start, round_start + 4) || lease.poisoned() || !lease.active()) {
        fprintf(stderr, "invalid commit was not rejected before mutation\n"); return 1;
    }
    if (!lease.commit(chosen, round_start, round_start + 2) || lease.active() || lease.poisoned() ||
        llama_memory_seq_pos_max(memory, 0) != round_start + 1 ||
        llama_memory_seq_pos_max(memory, sentinel) != sentinel_before) {
        fprintf(stderr, "partial path commit failed or affected sentinel\n"); return 1;
    }
    std::vector<llama_token> committed = prompt;
    committed.push_back(plan.rows[0].token);
    committed.push_back(prompt.back()); // earlier owner continuation
    committed.push_back(prompt.back()); // accepted first verification token
    committed.push_back(100);           // new probe token
    if ((llama_pos) committed.size() - 1 != round_start + 2) {
        fprintf(stderr, "commit fixture position mismatch\n"); return 1;
    }
    common_batch probe(coupled);
    probe.add(committed.back(), round_start + 2, 0, true);
    if (llama_process(coupled, LLAMA_PROCESS_TYPE_DECODE, probe.get()) != 0) return 1;
    if (!eval_serial_history(committed)) return 1;
    const float * committed_logits = llama_get_logits_ith(coupled, 0);
    const float * serial_logits = llama_get_logits_ith(serial.get(), -1);
    if (!committed_logits || !serial_logits) return 1;
    for (int k = 0; k < n_vocab; ++k) {
        if (!std::isfinite(committed_logits[k]) || !std::isfinite(serial_logits[k]) ||
            std::abs((double) committed_logits[k] - serial_logits[k]) > 0.05 + 0.005 * std::abs((double) serial_logits[k])) {
            fprintf(stderr, "committed prefix mismatch at token %d\n", k); return 1;
        }
    }
    // No-match commit retains only the owner root, then a full-match commit
    // transfers both candidate tokens. Compare the resulting continuation.
    const llama_pos next_round = llama_memory_seq_pos_max(memory, 0);
    if (!lease.acquire(memory) || !lease.commit(0, next_round, next_round + 1) || lease.poisoned()) {
        fprintf(stderr, "no-match commit failed\n"); return 1;
    }
    if (!lease.acquire(memory)) return 1;
    common_batch full(coupled);
    full.add(100, next_round + 1, chosen, false);
    full.add(prompt.back(), next_round + 2, chosen, true);
    if (llama_process(coupled, LLAMA_PROCESS_TYPE_DECODE, full.get()) != 0 ||
        !lease.commit(chosen, next_round, next_round + 3) || lease.poisoned() || lease.active() ||
        llama_memory_seq_pos_max(memory, sentinel) != sentinel_before) {
        fprintf(stderr, "full path commit failed\n"); return 1;
    }
    committed.push_back(100);
    committed.push_back(prompt.back());
    committed.push_back(100);
    common_batch full_probe(coupled);
    full_probe.add(committed.back(), next_round + 3, 0, true);
    if (llama_process(coupled, LLAMA_PROCESS_TYPE_DECODE, full_probe.get()) != 0) return 1;
    if (!eval_serial_history(committed)) return 1;
    committed_logits = llama_get_logits_ith(coupled, 0);
    serial_logits = llama_get_logits_ith(serial.get(), -1);
    if (!committed_logits || !serial_logits) return 1;
    for (int k = 0; k < n_vocab; ++k) {
        if (!std::isfinite(committed_logits[k]) || !std::isfinite(serial_logits[k]) ||
            std::abs((double) committed_logits[k] - serial_logits[k]) > 0.05 + 0.005 * std::abs((double) serial_logits[k])) {
            fprintf(stderr, "full committed prefix mismatch at token %d\n", k); return 1;
        }
    }
    // A pending KV shift is deliberately unsupported. Use the independent
    // serial context so this does not corrupt the coupled-path fixture.
    llama_memory_seq_add(llama_get_memory(serial.get()), 0, 0, -1, 1);
    total = 77; free = 88;
    if (llama_get_lookahead_kv_cells(serial.get(), &total, &free) || total != 77 || free != 88 ||
        llama_lookahead_context_supported(serial.get())) {
        fprintf(stderr, "pending shift was not rejected\n"); return 1;
    }
    // Simulate loss of an existing prefix cell: abort must fail closed and
    // retain the poisoned lease so the caller cannot reuse this context.
    if (!lease.acquire(memory) || !llama_memory_seq_rm(memory, 0, 0, 1) || lease.abort() ||
        !lease.poisoned() || !lease.active() || lease.release() || lease.acquire(memory)) {
        fprintf(stderr, "unrecoverable prefix loss was not quarantined\n"); return 1;
    }
    printf("serial oracle passed: %d output rows, %zu candidates, max absolute logit difference %.8g\n", checked, plan.candidates.size(), worst);
    const int expected_outputs = 1 + (J - 1) * (int) plan.candidates.size() + W;
    return checked == expected_outputs && plan.window_rows.size() == W ? 0 : 1;
}
