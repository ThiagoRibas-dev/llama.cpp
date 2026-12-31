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
#include "../tools/server/server-lookahead-round-commit.h"
#include "../tools/server/server-lookahead-window-stage.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <vector>

using test_round_commit = server_lookahead_round_commit<server_lookahead_sequences,
        server_lookahead_sampling, server_lookahead_window_stage>;
static_assert(server_lookahead_sampling::target_capacity == server_lookahead_committed_tokens::capacity,
        "sampler and handoff bounds must agree");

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
    const auto clone_budget = server_lookahead_reference::estimated_payload_bytes(n_vocab, W, J, G);
    auto memory = llama_get_memory(target);
    while (!stop) {
        if (!lease.acquire(memory)) { fprintf(stderr, "sequence lease acquisition failed\n"); return 1; }
        if (rounds == 0) {
            const auto before_cap = server_lookahead_context_capacity(target, llama_n_ctx_seq(target));
            const auto before_pos = llama_memory_seq_pos_max(memory, 0);
            const auto before_revision = state.get_revision();
            const auto before_last = common_sampler_last(target_sampler.get());
            {
                server_lookahead_sampling discarded_sampler(target_sampler, params.sampling);
                server_lookahead_window_stage discarded_window(state, clone_budget);
                server_lookahead_round_batch discarded_batch(target, llama_n_ctx_seq(target), state, pending, pos, lease);
                if (discarded_batch.decode().state != server_lookahead_round_batch::status::ok) return 1;
                // Standalone sampler-stage checks while decoded logits are live.
                {
                    server_lookahead_sampling discarded(target_sampler, params.sampling);
                    for (int row : discarded_batch.plan().window_rows) {
                        if (discarded.proposal(target, row) == LLAMA_TOKEN_NULL) return 1;
                    }
                    (void) discarded.target(target, 0);
                    if (!discarded.has_snapshot() || common_sampler_last(target_sampler.get()) != before_last) return 1;
                }
                if (common_sampler_last(target_sampler.get()) != before_last) return 1;
                {
                    server_lookahead_sampling empty(target_sampler, params.sampling);
                    if (empty.commit() || empty.has_snapshot()) return 1;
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
                    if (failed.has_snapshot() || failed.commit() || failed.has_snapshot() ||
                            common_sampler_last(target_sampler.get()) != before_last) return 1;
                }
                {
                    server_lookahead_sampling superseded(target_sampler, params.sampling);
                    (void) superseded.target(target, 0);
                    common_sampler_ptr replacement(common_sampler_clone(target_sampler.get()));
                    target_sampler.swap(replacement);
                    if (superseded.commit() || superseded.has_snapshot()) return 1;
                    target_sampler.swap(replacement);
                    if (superseded.commit() || common_sampler_last(target_sampler.get()) != before_last) return 1;
                    try {
                        (void) superseded.target(target, 0);
                        fprintf(stderr, "failed commit reactivated stage\n"); return 1;
                    } catch (const std::logic_error &) {}
                }
                {
                    common_sampler_ptr temporary(common_sampler_clone(target_sampler.get()));
                    server_lookahead_sampling finished(temporary, params.sampling);
                    (void) finished.target(target, 0);
                    if (!finished.commit() || finished.has_snapshot()) return 1;
                    temporary.reset();
                    if (finished.commit() || temporary) return 1;
                    try {
                        (void) finished.proposal(target, 0);
                        fprintf(stderr, "committed stage became active again\n"); return 1;
                    } catch (const std::logic_error &) {}
                }
                (void) discarded_sampler.target(target, 0);
                std::vector<llama_token> proposals;
                for (const auto row : discarded_batch.plan().window_rows) {
                    proposals.push_back(discarded_sampler.proposal(target, row));
                }
                discarded_window.advance(proposals, true);
                if (state.get_revision() != before_revision || common_sampler_last(target_sampler.get()) != before_last) {
                    fprintf(stderr, "discarded staged values changed live state\n"); return 1;
                }
                test_round_commit cancelled(lease, discarded_sampler, discarded_window, memory,
                        discarded_batch.lease_generation(), discarded_batch.reference_revision(), pos, 0, J);
                server_lookahead_committed_tokens withheld;
                if (cancelled.take(withheld) || cancelled.cancel() != test_round_commit::result::cancelled ||
                        cancelled.take(withheld) || discarded_sampler.has_snapshot() || discarded_window.has_snapshot()) {
                    fprintf(stderr, "cancelled round exposed output or failed cleanup\n"); return 1;
                }
            }
            if (lease.active() || lease.poisoned() ||
                    llama_memory_seq_pos_max(memory, 0) != before_pos || state.get_revision() != before_revision ||
                    common_sampler_last(target_sampler.get()) != before_last ||
                    server_lookahead_context_capacity(target, llama_n_ctx_seq(target)).kv_available_cells != before_cap.kv_available_cells ||
                    !lease.acquire(memory)) {
                fprintf(stderr, "discarded round did not restore live KV/sampler/window\n"); return 1;
            }
            // Recoverable bounds rejection on the concrete lease/sampler/window trio.
            {
                server_lookahead_sampling rejected_sampler(target_sampler, params.sampling);
                server_lookahead_window_stage rejected_window(state, clone_budget);
                server_lookahead_round_batch rejected_batch(target, llama_n_ctx_seq(target), state, pending, pos, lease);
                if (rejected_batch.decode().state != server_lookahead_round_batch::status::ok) return 1;
                (void) rejected_sampler.target(target, 0);
                std::vector<llama_token> proposals;
                for (const auto row : rejected_batch.plan().window_rows) {
                    proposals.push_back(rejected_sampler.proposal(target, row));
                }
                rejected_window.advance(proposals, true);
                test_round_commit over_budget(lease, rejected_sampler, rejected_window, memory,
                        rejected_batch.lease_generation(), rejected_batch.reference_revision(), pos, 0, 0);
                server_lookahead_committed_tokens withheld;
                if (over_budget.commit() != test_round_commit::result::rejected || over_budget.take(withheld) ||
                        rejected_sampler.has_snapshot() || rejected_window.has_snapshot()) {
                    fprintf(stderr, "rejected round exposed output or failed cleanup\n"); return 1;
                }
            }
            if (lease.active() || lease.poisoned() ||
                    llama_memory_seq_pos_max(memory, 0) != before_pos || state.get_revision() != before_revision ||
                    common_sampler_last(target_sampler.get()) != before_last ||
                    server_lookahead_context_capacity(target, llama_n_ctx_seq(target)).kv_available_cells != before_cap.kv_available_cells ||
                    !lease.acquire(memory)) {
                fprintf(stderr, "rejected round did not restore live KV/sampler/window\n"); return 1;
            }
        }
        const bool stale_commit = std::getenv("LLAMA_LOOKAHEAD_TEST_STALE_COMMIT") != nullptr;
        const bool stale_cancel = std::getenv("LLAMA_LOOKAHEAD_TEST_STALE_CANCEL") != nullptr;
        if (rounds == 0 && (stale_commit || stale_cancel)) {
            const auto before = common_sampler_last(target_sampler.get());
            if (!lease.abort()) return 1;
            auto scrub_memory = [&] {
                if (!llama_memory_seq_rm(memory, 0, pos, -1)) return false;
                for (llama_seq_id id = 1; id <= W + G; ++id) {
                    if (!llama_memory_seq_rm(memory, id, -1, -1)) return false;
                }
                return llama_memory_seq_pos_max(memory, 0) == pos - 1;
            };
            // 1. Window mutated between batch decode and stage construction.
            {
                server_lookahead_reference pre_state(n_vocab, W, J, G);
                server_lookahead_sequences pre_lease(1, llama_n_seq_max(target), W, G);
                if (!pre_lease.acquire(memory)) return 1;
                server_lookahead_round_batch pre_batch(target, llama_n_ctx_seq(target), pre_state, pending, pos, pre_lease);
                if (pre_batch.decode().state != server_lookahead_round_batch::status::ok) return 1;
                pre_state.advance({pending, pending}, true);
                server_lookahead_window_stage pre_window(pre_state, clone_budget);
                server_lookahead_sampling pre_sampler(target_sampler, params.sampling);
                (void) pre_sampler.target(target, 0);
                std::vector<llama_token> proposals;
                for (int row : pre_batch.plan().window_rows) proposals.push_back(pre_sampler.proposal(target, row));
                pre_window.advance(proposals, true);
                test_round_commit stale(pre_lease, pre_sampler, pre_window, memory,
                        pre_batch.lease_generation(), pre_batch.reference_revision(), pos, 0, J);
                server_lookahead_committed_tokens output;
                const auto ret = stale_cancel ? stale.cancel() : stale.commit();
                if (ret != test_round_commit::result::quarantine || stale.take(output) ||
                        !pre_lease.active() || !pre_lease.poisoned() || pre_lease.abort() || pre_lease.acquire(memory) ||
                        pre_window.has_snapshot() || pre_sampler.has_snapshot() || pre_state.get_revision() != 1 ||
                        common_sampler_last(target_sampler.get()) != before || !scrub_memory()) {
                    fprintf(stderr, "pre-stage stale window was not quarantined and poisoned\n"); return 1;
                }
            }
            // 2. Window mutated after stage construction.
            {
                server_lookahead_reference post_state(n_vocab, W, J, G);
                server_lookahead_sequences post_lease(1, llama_n_seq_max(target), W, G);
                if (!post_lease.acquire(memory)) return 1;
                server_lookahead_window_stage post_window(post_state, clone_budget);
                server_lookahead_sampling post_sampler(target_sampler, params.sampling);
                server_lookahead_round_batch post_batch(target, llama_n_ctx_seq(target), post_state, pending, pos, post_lease);
                if (post_batch.decode().state != server_lookahead_round_batch::status::ok) return 1;
                (void) post_sampler.target(target, 0);
                post_state.advance({pending, pending}, true);
                test_round_commit stale(post_lease, post_sampler, post_window, memory,
                        post_batch.lease_generation(), post_batch.reference_revision(), pos, 0, J);
                server_lookahead_committed_tokens output;
                const auto ret = stale_cancel ? stale.cancel() : stale.commit();
                if (ret != test_round_commit::result::quarantine || stale.take(output) ||
                        !post_lease.active() || !post_lease.poisoned() || post_lease.abort() || post_lease.acquire(memory) ||
                        post_window.has_snapshot() || post_sampler.has_snapshot() ||
                        common_sampler_last(target_sampler.get()) != before || !scrub_memory()) {
                    fprintf(stderr, "post-stage stale window was not quarantined and poisoned\n"); return 1;
                }
            }
            // 3. Live sampler pointer replaced before finalization.
            {
                server_lookahead_sequences samp_lease(1, llama_n_seq_max(target), W, G);
                if (!samp_lease.acquire(memory)) return 1;
                server_lookahead_window_stage samp_window(state, clone_budget);
                server_lookahead_sampling samp_stage(target_sampler, params.sampling);
                server_lookahead_round_batch samp_batch(target, llama_n_ctx_seq(target), state, pending, pos, samp_lease);
                if (samp_batch.decode().state != server_lookahead_round_batch::status::ok) return 1;
                (void) samp_stage.target(target, 0);
                common_sampler_ptr replacement(common_sampler_clone(target_sampler.get()));
                target_sampler.swap(replacement);
                test_round_commit stale(samp_lease, samp_stage, samp_window, memory,
                        samp_batch.lease_generation(), samp_batch.reference_revision(), pos, 0, J);
                server_lookahead_committed_tokens output;
                const auto ret = stale_cancel ? stale.cancel() : stale.commit();
                if (ret != test_round_commit::result::quarantine || stale.take(output) ||
                        !samp_lease.active() || !samp_lease.poisoned() || samp_lease.abort() || samp_lease.acquire(memory) ||
                        samp_window.has_snapshot() || samp_stage.has_snapshot() ||
                        common_sampler_last(target_sampler.get()) != before) {
                    fprintf(stderr, "stale sampler round was not quarantined and poisoned\n"); return 1;
                }
            }
            std::puts("stale staged round quarantined without output");
            return 0;
        }
        const auto state_revision = state.get_revision();
        const auto before = common_sampler_last(target_sampler.get());
        const auto samples_before = llama_perf_sampler(common_sampler_get(target_sampler.get())).n_sample;
        server_lookahead_window_stage window(state, clone_budget);
        server_lookahead_sampling sampling(target_sampler, params.sampling);
        server_lookahead_round_batch combined(target, llama_n_ctx_seq(target), state, pending, pos, lease);
        const auto & plan = combined.plan();
        if (combined.decode().state != server_lookahead_round_batch::status::ok) return 1;
        if (rounds == 0 && std::getenv("LLAMA_LOOKAHEAD_TEST_TARGET_BOUND")) {
            server_lookahead_sampling capped(target_sampler, params.sampling);
            for (size_t i = 0; i < server_lookahead_sampling::target_capacity; ++i) (void) capped.target(target, 0);
            if (!capped.has_snapshot()) return 1;
            bool rejected = false;
            try { (void) capped.target(target, 0); } catch (const std::overflow_error &) { rejected = true; }
            if (!rejected || capped.has_snapshot() || capped.ready_to_commit() || capped.commit() ||
                    common_sampler_last(target_sampler.get()) != before) {
                fprintf(stderr, "target bound was not enforced without live mutation\n"); return 1;
            }
            test_round_commit failed_round(lease, capped, window, memory,
                    combined.lease_generation(), combined.reference_revision(), pos, 0, J);
            server_lookahead_committed_tokens output;
            if (failed_round.commit() != test_round_commit::result::quarantine || failed_round.take(output) ||
                    !lease.active() || !lease.poisoned() || lease.abort() || lease.acquire(memory) ||
                    window.has_snapshot() || capped.has_snapshot() || state.get_revision() != state_revision ||
                    common_sampler_last(target_sampler.get()) != before) {
                fprintf(stderr, "overflowed sampler round was not quarantined and poisoned\n"); return 1;
            }
            std::puts("target bound overflow quarantined without output");
            return 0;
        }
        std::vector<llama_token> expected_tokens;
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
            expected_tokens.push_back(expected);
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
        test_round_commit completed(lease, sampling, window, memory,
                combined.lease_generation(), combined.reference_revision(), pos, selected, J);
        server_lookahead_committed_tokens output;
        if (completed.take(output) || !sampling.has_snapshot() || !window.has_snapshot() ||
            common_sampler_last(target_sampler.get()) != before ||
            state.get_revision() != state_revision || completed.commit() != test_round_commit::result::committed ||
            sampling.has_snapshot() || window.has_snapshot() ||
            lease.poisoned() || lease.active() || !completed.take(output) || completed.take(output) ||
            output.size != expected_tokens.size() ||
            !std::equal(expected_tokens.begin(), expected_tokens.end(), output.tokens.begin()) ||
            common_sampler_last(target_sampler.get()) != pending || common_sampler_last(serial_sampler.get()) != pending ||
            llama_perf_sampler(common_sampler_get(target_sampler.get())).n_sample != samples_before + round_tokens ||
            sampling.clone_time().count() < 0 || sampling.proposal_time().count() < 0) {
            fprintf(stderr, "KV, sampler, window or output handoff failed at round %d\n", rounds); return 1;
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
