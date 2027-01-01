// Hybrid and recurrent memory checkpoint-and-replay, independent-chain
// single-ubatch verification, sibling-perturbation, and serial-oracle suite.
//
// Exercises llama_memory_hybrid (e.g. granitehybrid, qwen35, lfm2),
// llama_memory_hybrid_iswa (e.g. lfm3, both compact SWA and --swa-full), and
// pure llama_memory_recurrent (e.g. mamba2).
#include "lookahead-test-utils.h"
#include "arg.h"
#include "common.h"
#include "llama.h"
#include "../src/llama-ext.h"
#include "../tools/server/server-lookahead.h"
#include "../tools/server/server-lookahead-budget.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace {

using llama_ctx_ptr = std::unique_ptr<llama_context, decltype(&llama_free)>;

struct ubatch_counter {
    int ubatches = 0;
};

static bool count_ubatch_cb(ggml_tensor * t, bool ask, void * user_data) {
    if (!ask && t && t->op == GGML_OP_GET_ROWS &&
            t->src[0] && std::strcmp(t->src[0]->name, "token_embd.weight") == 0 &&
            t->src[1] && std::strcmp(t->src[1]->name, "inp_tokens") == 0) {
        static_cast<ubatch_counter *>(user_data)->ubatches += 1;
    }
    return true;
}

static llama_tokens build_deterministic_prompt(const llama_vocab * vocab, int n_vocab, int len) {
    llama_tokens out;
    out.reserve(len);
    for (int i = 0; (int) out.size() < len; ++i) {
        const llama_token cand = (llama_token) ((i * 7 + 5) % std::max(1, n_vocab));
        if (!llama_vocab_is_eog(vocab, cand)) {
            out.push_back(cand);
        }
    }
    return out;
}

static llama_token pick_non_eog(const llama_vocab * vocab, int n_vocab, int seed) {
    for (int step = 0; step < n_vocab; ++step) {
        const llama_token t = (llama_token) (((seed + step) % n_vocab + n_vocab) % n_vocab);
        if (!llama_vocab_is_eog(vocab, t)) {
            return t;
        }
    }
    return 0;
}

// Flushes the initial {100 + i} window in `state` with verified non-EOG tokens
// and seeds `target_candidates` (<= W and <= G) distinct non-EOG continuations
// under `out_root`.
static bool seed_reference_candidates(
        server_lookahead_reference & state,
        const llama_vocab * vocab,
        int n_vocab,
        int target_candidates,
        llama_token & out_root) {
    const int W = state.get_width();
    const int J = state.get_ngram_size();
    const int G = state.get_max_ngrams();
    if (target_candidates < 0 || target_candidates > W || target_candidates > G) {
        return false;
    }
    std::vector<llama_token> safe;
    safe.reserve(n_vocab);
    for (int t = 0; t < n_vocab; ++t) {
        if (!llama_vocab_is_eog(vocab, (llama_token) t) && (t < 100 || t >= 100 + W)) {
            safe.push_back((llama_token) t);
        }
    }
    if ((int) safe.size() < 2 + W) {
        return false;
    }
    out_root = safe[0];
    const llama_token filler = safe[1];
    const size_t n_pool = safe.size() - 2;

    const std::vector<llama_token> flush_row(W, filler);
    for (int step = 0; step < J - 1; ++step) {
        state.advance(flush_row, true);
    }

    std::vector<llama_token> key_row(W, filler);
    for (int f = 0; f < target_candidates; ++f) {
        key_row[f] = out_root;
    }
    state.advance(key_row, true);

    for (int step = 0; step < J - 1; ++step) {
        std::vector<llama_token> cont_row(W);
        for (int f = 0; f < W; ++f) {
            cont_row[f] = safe[2 + ((size_t) f + (size_t) step * 17) % n_pool];
        }
        state.advance(cont_row, true);
    }
    return true;
}

struct logit_cmp {
    bool   ok = true;
    double max_abs_diff = 0.0;
    double cos_sim = 1.0;
    int    actual_best = 0;
    int    expected_best = 0;
};

static logit_cmp compare_logits(
        const float * actual,
        const float * expected,
        int n_vocab,
        bool require_greedy_match = true,
        bool quantized_gemm_vs_gemv = false) {
    logit_cmp res;
    if (!actual || !expected || n_vocab <= 0) {
        res.ok = false;
        return res;
    }
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (int k = 0; k < n_vocab; ++k) {
        if (!std::isfinite(actual[k]) || !std::isfinite(expected[k])) {
            res.ok = false;
            return res;
        }
        const double a = (double) actual[k];
        const double b = (double) expected[k];
        dot += a * b;
        na  += a * a;
        nb  += b * b;
        const double diff = std::abs(a - b);
        res.max_abs_diff = std::max(res.max_abs_diff, diff);
        const double tol = quantized_gemm_vs_gemv
            ? (0.35 + 0.02 * std::abs(b))
            : (0.05 + 0.005 * std::abs(b));
        if (diff > tol) {
            res.ok = false;
        }
        if (actual[k] > actual[res.actual_best]) {
            res.actual_best = k;
        }
        if (expected[k] > expected[res.expected_best]) {
            res.expected_best = k;
        }
    }
    res.cos_sim = (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 1.0;
    if (quantized_gemm_vs_gemv) {
        // Across 24+ quantized layers (160+ Q8_0 activation quantizations), 16-col GEMM vs 1-col GEMV
        // can flip +/-1 Q8_0 LSB (~0.2 logit units), including near-tied top-2 tokens, while cosine
        // similarity across the full vocabulary remains > 0.9995.
        if (res.cos_sim < 0.9995) {
            res.ok = false;
        }
    } else if (require_greedy_match && res.actual_best != res.expected_best) {
        res.ok = false;
    }
    return res;
}

static bool eval_serial_history(llama_context * serial, const llama_tokens & prompt, const llama_tokens & suffix) {
    llama_memory_clear(llama_get_memory(serial), true);
    if (suffix.empty()) {
        return lookahead_test_eval_prompt(serial, prompt);
    }
    // Evaluate prompt without requesting intermediate outputs, then step suffix token-by-token.
    const size_t limit = llama_n_batch(serial);
    if (prompt.empty() || limit == 0) {
        return false;
    }
    for (size_t off = 0; off < prompt.size();) {
        const size_t end = std::min(prompt.size(), off + limit);
        common_batch b(serial);
        for (size_t i = off; i < end; ++i) {
            b.add(prompt[i], (llama_pos) i, 0, false);
        }
        if (llama_process(serial, LLAMA_PROCESS_TYPE_DECODE, b.get()) != 0) {
            return false;
        }
        off = end;
    }
    for (size_t i = 0; i < suffix.size(); ++i) {
        common_batch b(serial);
        b.add(suffix[i], (llama_pos) (prompt.size() + i), 0, i + 1 == suffix.size());
        if (llama_process(serial, LLAMA_PROCESS_TYPE_DECODE, b.get()) != 0) {
            return false;
        }
    }
    return true;
}

static bool save_seq_ckpt(llama_context * ctx, llama_seq_id seq_id, llama_state_seq_flags flags, std::vector<uint8_t> & buf) {
    const size_t sz = llama_state_seq_get_size_ext(ctx, seq_id, flags);
    if (sz == 0) {
        return false;
    }
    buf.resize(sz);
    const size_t written = llama_state_seq_get_data_ext(ctx, buf.data(), buf.size(), seq_id, flags);
    return written == sz;
}

static bool load_seq_ckpt(llama_context * ctx, llama_seq_id seq_id, llama_state_seq_flags flags,
                          const std::vector<uint8_t> & buf, llama_pos ckpt_pos_max) {
    if (buf.empty()) {
        return false;
    }
    const size_t rd = llama_state_seq_set_data_ext(ctx, buf.data(), buf.size(), seq_id, flags);
    if (rd != buf.size()) {
        return false;
    }
    // Trim any rejected attention KV suffix past ckpt_pos_max; on mem_recr
    // cell.pos is already restored to ckpt_pos_max, so seq_rm(ckpt_pos_max + 1, -1) is a safe no-op.
    return llama_memory_seq_rm(llama_get_memory(ctx), seq_id, ckpt_pos_max + 1, -1);
}

} // namespace

int main(int argc, char ** argv) {
    bool measure_mode = false;
    std::vector<char *> filtered_argv;
    filtered_argv.reserve(argc);
    for (int i = 0; i < argc; ++i) {
        if (std::strcmp(argv[i], "--measure") == 0) {
            measure_mode = true;
        } else {
            filtered_argv.push_back(argv[i]);
        }
    }
    int filtered_argc = (int) filtered_argv.size();

    common_params params;
    common_init();
    if (!common_params_parse(filtered_argc, filtered_argv.data(), params, LLAMA_EXAMPLE_COMMON)) {
        return 1;
    }
    llama_backend_init();

    // Load model once without allocating an oversized context first.
    auto mparams = common_model_params_to_llama(params);
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
            llama_model_load_from_file(params.model.path.c_str(), mparams), llama_model_free);
    if (!model) {
        fprintf(stderr, "failed to load model '%s'\n", params.model.path.c_str());
        return 1;
    }

    const bool is_recurrent = llama_model_is_recurrent(model.get());
    const bool is_hybrid    = llama_model_is_hybrid(model.get());
    const int32_t n_swa     = llama_model_n_swa(model.get());
    if (!is_recurrent && !is_hybrid) {
        fprintf(stderr, "test-lookahead-hybrid requires a recurrent or hybrid model ('%s' is pure attention)\n",
                params.model.path.c_str());
        return 1;
    }

    char arch_buf[64] = {0};
    llama_model_meta_val_str(model.get(), "general.architecture", arch_buf, sizeof(arch_buf));
    const std::string arch_name = arch_buf;

    // -------------------------------------------------------------------------
    // Suite 1: Pre-load GGUF metadata & fail-closed lookahead capability gates
    // -------------------------------------------------------------------------
    {
        const common_gguf_info info = common_get_gguf_info(params.model.path);
        if (info.is_recurrent != is_recurrent || info.is_hybrid != is_hybrid) {
            fprintf(stderr, "common_get_gguf_info mismatch on '%s': got (rec=%d, hyb=%d), expected (%d, %d)\n",
                    arch_name.c_str(), info.is_recurrent, info.is_hybrid, is_recurrent, is_hybrid);
            return 1;
        }

        for (bool unified : {true, false}) {
            for (bool swa_full : {false, true}) {
                auto cp = common_context_params_to_llama(params);
                cp.n_ctx = 256;
                cp.n_batch = 128;
                cp.n_ubatch = 128;
                cp.n_seq_max = 8;
                cp.n_outputs_max = 32;
                cp.n_rs_seq = 2;
                cp.kv_unified = unified;
                cp.swa_full = swa_full;
                llama_ctx_ptr ctx(llama_init_from_model(model.get(), cp), llama_free);
                if (!ctx) {
                    fprintf(stderr, "context init failed in Suite 1 (unified=%d, swa_full=%d)\n", unified, swa_full);
                    return 1;
                }
                uint32_t total = 77, free_cells = 88;
                if (llama_lookahead_context_supported(ctx.get()) ||
                        llama_get_lookahead_kv_cells(ctx.get(), &total, &free_cells) ||
                        total != 77 || free_cells != 88) {
                    fprintf(stderr, "hybrid/recurrent context failed to fail closed (arch=%s, unified=%d, swa_full=%d)\n",
                            arch_name.c_str(), unified, swa_full);
                    return 1;
                }
                const auto cap = server_lookahead_context_capacity(ctx.get(), llama_n_ctx_seq(ctx.get()));
                server_lookahead_budget budget;
                if (cap.kv_available_known ||
                        server_lookahead_preflight(llama_vocab_n_tokens(llama_model_get_vocab(model.get())),
                                2, 3, 2, 0, cap, budget) != server_lookahead_admission::kv_unknown) {
                    fprintf(stderr, "server_lookahead_preflight did not fail closed with kv_unknown on '%s'\n",
                            arch_name.c_str());
                    return 1;
                }
            }
        }
    }

    const llama_vocab * vocab = llama_model_get_vocab(model.get());
    const int n_vocab = llama_vocab_n_tokens(vocab);
    if (n_vocab < 120) {
        fprintf(stderr, "vocab too small (%d < 120) for reference lookahead state\n", n_vocab);
        return 1;
    }
    char model_desc_buf[128] = {0};
    llama_model_desc(model.get(), model_desc_buf, sizeof(model_desc_buf));
    const std::string model_desc(model_desc_buf);
    const bool is_quant = model_desc.find("F32") == std::string::npos &&
                          model_desc.find("F16") == std::string::npos &&
                          model_desc.find("BF16") == std::string::npos;

    // Choose prompt length past n_swa when n_swa is compact (e.g. n_swa = 32 on synthetic lfm3)
    // so sliding-window eviction is actively exercised on llama_memory_hybrid_iswa.
    const int target_prompt_len = (n_swa > 0 && n_swa <= 96) ? (n_swa + 14) : 20;
    llama_tokens prompt;
    if (!params.prompt.empty()) {
        auto cparams_tmp = common_context_params_to_llama(params);
        cparams_tmp.n_ctx = 512;
        cparams_tmp.n_seq_max = 1;
        llama_ctx_ptr tmp_ctx(llama_init_from_model(model.get(), cparams_tmp), llama_free);
        prompt = common_tokenize(tmp_ctx.get(), params.prompt, true, true);
    }
    if ((int) prompt.size() < target_prompt_len) {
        prompt = build_deterministic_prompt(vocab, n_vocab, target_prompt_len);
    }
    const llama_pos round_start = (llama_pos) prompt.size();

    auto base_cp = common_context_params_to_llama(params);
    base_cp.n_ctx = std::max<uint32_t>(512, (uint32_t) (prompt.size() + 128));
    base_cp.n_batch = std::max<uint32_t>(128, base_cp.n_batch);
    base_cp.n_ubatch = std::max<uint32_t>(128, base_cp.n_ubatch);
    base_cp.kv_unified = true;
    base_cp.n_outputs_max = 64;
    base_cp.n_outputs_max_per_seq = 16;

    auto serial_cp = base_cp;
    serial_cp.n_seq_max = 1;
    serial_cp.n_rs_seq = 0;
    // Serial ground-truth oracle always retains full SWA history so its causal reference is exact.
    serial_cp.swa_full = (n_swa > 0);
    llama_ctx_ptr serial(llama_init_from_model(model.get(), serial_cp), llama_free);
    if (!serial) {
        fprintf(stderr, "failed to create serial oracle context\n");
        return 1;
    }

    // -------------------------------------------------------------------------
    // Suite 2: Linear speculation control + LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY
    //          checkpoint-and-replay parity
    // -------------------------------------------------------------------------
    size_t partial_ckpt_short = 0, full_ckpt_short = 0;
    size_t partial_ckpt_long  = 0, full_ckpt_long  = 0;
    double save_us = 0.0, load_us = 0.0;
    double worst_linear_diff = 0.0;
    {
        auto cp = base_cp;
        cp.n_seq_max = 1;
        cp.n_rs_seq = 0;
        cp.swa_full = params.swa_full;
        llama_ctx_ptr lin(llama_init_from_model(model.get(), cp), llama_free);
        if (!lin) {
            fprintf(stderr, "failed to create linear control context\n");
            return 1;
        }

        // Check O(1) vs O(pos) checkpoint size scaling between short (8 tokens) and full prompt.
        const llama_tokens short_prompt(prompt.begin(), prompt.begin() + 8);
        if (!lookahead_test_eval_prompt(lin.get(), short_prompt)) {
            fprintf(stderr, "short prompt eval failed\n");
            return 1;
        }
        partial_ckpt_short = llama_state_seq_get_size_ext(lin.get(), 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
        full_ckpt_short    = llama_state_seq_get_size_ext(lin.get(), 0, 0);

        llama_memory_clear(llama_get_memory(lin.get()), true);
        if (!lookahead_test_eval_prompt(lin.get(), prompt)) {
            fprintf(stderr, "prompt eval failed in Suite 2\n");
            return 1;
        }
        partial_ckpt_long = llama_state_seq_get_size_ext(lin.get(), 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
        full_ckpt_long    = llama_state_seq_get_size_ext(lin.get(), 0, 0);

        if (is_hybrid && n_swa == 0) {
            // On llama_memory_hybrid (non-SWA), PARTIAL_ONLY skips mem_attn:
            // size must be smaller than full state and constant across prompt lengths,
            // while full state grows with prompt length.
            if (partial_ckpt_short != partial_ckpt_long || partial_ckpt_long >= full_ckpt_long ||
                    full_ckpt_short >= full_ckpt_long) {
                fprintf(stderr, "unexpected PARTIAL_ONLY scaling on non-SWA hybrid '%s': short=%zu/%zu long=%zu/%zu\n",
                        arch_name.c_str(), partial_ckpt_short, full_ckpt_short, partial_ckpt_long, full_ckpt_long);
                return 1;
            }
        } else if (is_hybrid && n_swa > 0 && !params.swa_full && (int) prompt.size() > n_swa) {
            // On compact llama_memory_hybrid_iswa past n_swa, PARTIAL_ONLY excludes kv_base.
            if (partial_ckpt_long >= full_ckpt_long || full_ckpt_short >= full_ckpt_long) {
                fprintf(stderr, "expected PARTIAL_ONLY (%zu) < full (%zu) on compact hybrid_iswa '%s'\n",
                        partial_ckpt_long, full_ckpt_long, arch_name.c_str());
                return 1;
            }
        }

        std::vector<uint8_t> ckpt;
        const int iters = measure_mode ? 12 : 3;
        auto t0 = std::chrono::steady_clock::now();
        for (int it = 0; it < iters; ++it) {
            if (!save_seq_ckpt(lin.get(), 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY, ckpt)) {
                fprintf(stderr, "PARTIAL_ONLY save failed\n");
                return 1;
            }
        }
        auto t1 = std::chrono::steady_clock::now();
        save_us = std::chrono::duration<double, std::micro>(t1 - t0).count() / iters;

        // Decode 4 speculative draft tokens [d0, d1, bad2, bad3] where only [d0, d1] are accepted.
        const llama_token d0   = pick_non_eog(vocab, n_vocab, 11);
        const llama_token d1   = pick_non_eog(vocab, n_vocab, 23);
        const llama_token bad2 = pick_non_eog(vocab, n_vocab, 37);
        const llama_token bad3 = pick_non_eog(vocab, n_vocab, 53);
        const llama_token corr = pick_non_eog(vocab, n_vocab, 71);
        {
            common_batch draft_b(lin.get());
            draft_b.add(d0,   round_start + 0, 0, true);
            draft_b.add(d1,   round_start + 1, 0, true);
            draft_b.add(bad2, round_start + 2, 0, true);
            draft_b.add(bad3, round_start + 3, 0, true);
            if (llama_process(lin.get(), LLAMA_PROCESS_TYPE_DECODE, draft_b.get()) != 0) {
                fprintf(stderr, "linear draft decode failed\n");
                return 1;
            }
        }

        // Restore pre-draft PARTIAL_ONLY checkpoint and time restore latency.
        auto r0 = std::chrono::steady_clock::now();
        if (!load_seq_ckpt(lin.get(), 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY, ckpt, round_start - 1)) {
            fprintf(stderr, "PARTIAL_ONLY restore failed\n");
            return 1;
        }
        auto r1 = std::chrono::steady_clock::now();
        load_us = std::chrono::duration<double, std::micro>(r1 - r0).count();

        // Replay accepted prefix [d0, d1, corr] and continue 4 greedy steps against clean serial oracle.
        llama_tokens accepted_suffix = {d0, d1, corr};
        {
            common_batch rep_b(lin.get());
            for (size_t i = 0; i < accepted_suffix.size(); ++i) {
                rep_b.add(accepted_suffix[i], round_start + (llama_pos) i, 0, i + 1 == accepted_suffix.size());
            }
            if (llama_process(lin.get(), LLAMA_PROCESS_TYPE_DECODE, rep_b.get()) != 0) {
                fprintf(stderr, "linear replay decode failed\n");
                return 1;
            }
        }
        if (!eval_serial_history(serial.get(), prompt, accepted_suffix)) {
            fprintf(stderr, "serial oracle failed in Suite 2\n");
            return 1;
        }
        for (int step = 0; step < 4; ++step) {
            const auto cmp = compare_logits(llama_get_logits_ith(lin.get(), -1),
                                            llama_get_logits_ith(serial.get(), -1), n_vocab, true, is_quant);
            worst_linear_diff = std::max(worst_linear_diff, cmp.max_abs_diff);
            if (!cmp.ok) {
                fprintf(stderr, "Suite 2 continuation mismatch at step %d on '%s' (max_diff=%.8g, cos=%.8f, got=%d, exp=%d)\n",
                        step, arch_name.c_str(), cmp.max_abs_diff, cmp.cos_sim, cmp.actual_best, cmp.expected_best);
                return 1;
            }
            const llama_token next_tok = pick_non_eog(vocab, n_vocab, cmp.expected_best);
            accepted_suffix.push_back(next_tok);
            common_batch b1(lin.get()), b2(serial.get());
            const llama_pos p = round_start + (llama_pos) accepted_suffix.size() - 1;
            b1.add(next_tok, p, 0, true);
            b2.add(next_tok, p, 0, true);
            if (llama_process(lin.get(), LLAMA_PROCESS_TYPE_DECODE, b1.get()) != 0 ||
                    llama_process(serial.get(), LLAMA_PROCESS_TYPE_DECODE, b2.get()) != 0) {
                return 1;
            }
        }
    }

    // -------------------------------------------------------------------------
    // Suite 3: Mode 1 coupled Jacobi + candidate batch vs serial per-history
    //          oracle, split_equal ubatch shattering, and commit/abort paths
    // -------------------------------------------------------------------------
    int coupled_ubatches_342 = 0;
    int coupled_ubatches_15515 = 0;
    double worst_coupled_diff = 0.0;
    int coupled_checked_rows = 0;
    {
        constexpr int W = 3, J = 4, G = 2;
        ubatch_counter ucnt;
        auto cp = base_cp;
        cp.n_seq_max = 1 + W + G;
        // Request n_rs_seq = J so candidate-ubatch rollback behavior can be verified directly.
        cp.n_rs_seq = J;
        cp.swa_full = params.swa_full;
        cp.cb_eval = count_ubatch_cb;
        cp.cb_eval_user_data = &ucnt;

        llama_ctx_ptr coupled(llama_init_from_model(model.get(), cp), llama_free);
        if (!coupled || !lookahead_test_eval_prompt(coupled.get(), prompt)) {
            fprintf(stderr, "coupled context init/prompt failed\n");
            return 1;
        }
        auto * mem = llama_get_memory(coupled.get());

        // Recurrent seq_pos_min tracks tail.pos (> 0 after a multi-token prompt),
        // unlike pure attention KV caches where seq_pos_min remains 0.
        const llama_pos pre_min = llama_memory_seq_pos_min(mem, 0);
        const llama_pos pre_max = llama_memory_seq_pos_max(mem, 0);
        if (pre_max != round_start - 1 || pre_min != round_start - 1) {
            fprintf(stderr, "unexpected pre-round seq_pos bounds [%d, %d] on '%s' (expected %d)\n",
                    (int) pre_min, (int) pre_max, arch_name.c_str(), (int) (round_start - 1));
            return 1;
        }

        std::vector<uint8_t> pre_round_ckpt;
        if (!save_seq_ckpt(coupled.get(), 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY, pre_round_ckpt)) {
            fprintf(stderr, "pre-round PARTIAL_ONLY save failed\n");
            return 1;
        }

        std::vector<llama_seq_id> seq_ids(1 + W + G);
        for (int i = 0; i < 1 + W + G; ++i) {
            seq_ids[i] = i;
            if (i > 0) {
                llama_memory_seq_cp(mem, 0, i, -1, -1);
            }
        }

        llama_token root = 0;
        server_lookahead_reference state(n_vocab, W, J, G);
        if (!seed_reference_candidates(state, vocab, n_vocab, G, root)) {
            fprintf(stderr, "failed to seed %d non-EOG lookahead candidates\n", G);
            return 1;
        }
        const auto plan = state.plan(root, round_start, seq_ids);
        if ((int) plan.candidates.size() != G || (int) plan.window_rows.size() != W) {
            fprintf(stderr, "unexpected plan candidates (%zu) or window_rows (%zu)\n",
                    plan.candidates.size(), plan.window_rows.size());
            return 1;
        }

        common_batch batch(coupled.get());
        for (const auto & row : plan.rows) {
            batch.add(row.token, row.pos, row.seq_ids, row.output);
        }

        ucnt.ubatches = 0;
        const int rc = llama_process(coupled.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get());
        if (is_recurrent) {
            // Pure llama_memory_recurrent passes sequential=true to split_equal, which
            // rejects coupled multi-sequence rows (has_cpl == true).
            if (rc == 0) {
                fprintf(stderr, "pure recurrent '%s' unexpectedly accepted coupled Jacobi batch\n", arch_name.c_str());
                return 1;
            }
        } else {
            if (rc != 0) {
                fprintf(stderr, "coupled hybrid decode failed (rc=%d) on '%s'\n", rc, arch_name.c_str());
                return 1;
            }
            coupled_ubatches_342 = ucnt.ubatches;
            // W=3, J=4 coupled staircase splits into multiple sequential ubatches.
            if (coupled_ubatches_342 < W + 1) {
                fprintf(stderr, "expected coupled batch to split into >= %d ubatches on '%s', got %d\n",
                        W + 1, arch_name.c_str(), coupled_ubatches_342);
                return 1;
            }

            // Compare every output row (root + candidate rows + Jacobi window_rows)
            // against an independently reconstructed serial per-history oracle.
            for (size_t row = 0; row < plan.rows.size(); ++row) {
                if (!plan.rows[row].output) {
                    continue;
                }
                llama_tokens suffix = {plan.rows[0].token};
                bool found = (row == 0);
                for (const auto & cand : plan.candidates) {
                    for (size_t d = 1; d < cand.rows.size(); ++d) {
                        if ((size_t) cand.rows[d] == row) {
                            if (found) {
                                return 1;
                            }
                            suffix.insert(suffix.end(), cand.tokens.begin() + 1, cand.tokens.begin() + d + 1);
                            found = true;
                        }
                    }
                }
                for (size_t i = 0; i < plan.window_rows.size(); ++i) {
                    if ((size_t) plan.window_rows[i] == row) {
                        if (found) {
                            return 1;
                        }
                        for (size_t k = 1; k <= i; ++k) {
                            suffix.push_back(state.window()[0][k]);
                        }
                        for (int level = 1; level < J - 1; ++level) {
                            suffix.push_back(state.window()[level][i]);
                        }
                        found = true;
                    }
                }
                if (!found || plan.rows[row].pos != round_start + (llama_pos) suffix.size() - 1) {
                    fprintf(stderr, "logical history reconstruction failed at row %zu\n", row);
                    return 1;
                }
                if (!eval_serial_history(serial.get(), prompt, suffix)) {
                    fprintf(stderr, "serial history eval failed at row %zu\n", row);
                    return 1;
                }
                const auto cmp = compare_logits(llama_get_logits_ith(coupled.get(), (int32_t) row),
                                                llama_get_logits_ith(serial.get(), -1), n_vocab, true, is_quant);
                worst_coupled_diff = std::max(worst_coupled_diff, cmp.max_abs_diff);
                if (!cmp.ok) {
                    fprintf(stderr, "Suite 3 coupled row %zu mismatch on '%s': max_diff=%.8g cos=%.8f got=%d exp=%d\n",
                            row, arch_name.c_str(), cmp.max_abs_diff, cmp.cos_sim, cmp.actual_best, cmp.expected_best);
                    return 1;
                }
                ++coupled_checked_rows;
            }

            // Check partial seq_rm on cand0_seq (rolling back 2 of its J - 1 = 3 post-root tokens):
            // - Because plan_round places all candidate tokens before the Jacobi staircase, split_equal
            //   packs the G candidates' (J - 1) post-root tokens into one (J - 1)-token ubatch, leaving
            //   cell.rs_max = J - 2 when n_rs_seq >= J - 2, and 0 when n_rs_seq == 0.
            // - Conversely, rolling back all J - 1 post-root tokens (p0 = round_start + 1, rollback = J - 1 > rs_max)
            //   always returns false on cand0_seq because root ran in separate ubatch 0.
            const llama_seq_id cand0_seq = plan.candidates[0].seq_id;
            if (llama_memory_seq_rm(mem, cand0_seq, round_start + 1, -1)) {
                fprintf(stderr, "cross-ubatch rollback to root unexpectedly succeeded on '%s'\n", arch_name.c_str());
                return 1;
            }
            const uint32_t coupled_rs = llama_n_rs_seq(coupled.get());
            const bool cand0_rm_ok = llama_memory_seq_rm(mem, cand0_seq, round_start + 2, -1);
            if (coupled_rs == 0) {
                if (cand0_rm_ok) {
                    fprintf(stderr, "partial seq_rm unexpectedly succeeded with n_rs_seq=0 on '%s'\n", arch_name.c_str());
                    return 1;
                }
            } else {
                if (!cand0_rm_ok) {
                    fprintf(stderr, "expected candidate ubatch rs_rollback (rollback=2 <= J-2) to succeed on '%s'\n",
                            arch_name.c_str());
                    return 1;
                }
                // Verify cand0_seq's rolled-back recurrent state survived the subsequent Jacobi ubatches.
                if (n_swa == 0 || params.swa_full) {
                    const llama_token probe_tok = pick_non_eog(vocab, n_vocab, 77);
                    common_batch probe_b(coupled.get());
                    probe_b.add(probe_tok, round_start + 2, cand0_seq, true);
                    const llama_tokens cand0_part_suffix = {
                        plan.candidates[0].tokens[0], plan.candidates[0].tokens[1], probe_tok
                    };
                    if (llama_process(coupled.get(), LLAMA_PROCESS_TYPE_DECODE, probe_b.get()) != 0 ||
                            !eval_serial_history(serial.get(), prompt, cand0_part_suffix)) {
                        return 1;
                    }
                    const auto cmp_rs = compare_logits(llama_get_logits_ith(coupled.get(), -1),
                                                       llama_get_logits_ith(serial.get(), -1), n_vocab, true, is_quant);
                    worst_coupled_diff = std::max(worst_coupled_diff, cmp_rs.max_abs_diff);
                    if (!cmp_rs.ok) {
                        fprintf(stderr, "coupled candidate rs_rollback corrupted across Jacobi ubatches on '%s' (diff=%.8g)\n",
                                arch_name.c_str(), cmp_rs.max_abs_diff);
                        return 1;
                    }
                }
            }

            auto release_temps = [&]() -> bool {
                for (int i = 1; i < 1 + W + G; ++i) {
                    if (!llama_memory_seq_rm(mem, i, -1, -1)) {
                        return false;
                    }
                }
                return true;
            };

            // Outcome (a): full match (accepted = J - 1 = 3) via seq_cp(cand1_seq -> 0) without replay
            // (valid when non-SWA or --swa-full; on compact SWA past n_swa, test PARTIAL_ONLY + replay below).
            const auto & cand1 = plan.candidates[1];
            if (n_swa == 0 || params.swa_full) {
                if (!llama_memory_seq_rm(mem, 0, -1, -1)) {
                    return 1;
                }
                llama_memory_seq_cp(mem, cand1.seq_id, 0, -1, -1);
                if (!release_temps()) {
                    return 1;
                }
                const llama_token follow = pick_non_eog(vocab, n_vocab, 61);
                common_batch cont_b(coupled.get());
                cont_b.add(follow, round_start + J, 0, true);
                llama_tokens full_suffix = cand1.tokens;
                full_suffix.push_back(follow);
                if (llama_process(coupled.get(), LLAMA_PROCESS_TYPE_DECODE, cont_b.get()) != 0 ||
                        !eval_serial_history(serial.get(), prompt, full_suffix)) {
                    return 1;
                }
                const auto cmp = compare_logits(llama_get_logits_ith(coupled.get(), -1),
                                                llama_get_logits_ith(serial.get(), -1), n_vocab, true, is_quant);
                worst_coupled_diff = std::max(worst_coupled_diff, cmp.max_abs_diff);
                if (!cmp.ok) {
                    fprintf(stderr, "Suite 3 full-match continuation mismatch on '%s' (diff=%.8g)\n",
                            arch_name.c_str(), cmp.max_abs_diff);
                    return 1;
                }
            } else {
                if (!release_temps()) {
                    return 1;
                }
            }

            // Outcome (b): abort back to pre-round state via PARTIAL_ONLY checkpoint restore,
            // then Outcome (c): partial match (accepted = 2 < J - 1) via replay [root, c1, c2, follow].
            if (!load_seq_ckpt(coupled.get(), 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY, pre_round_ckpt, round_start - 1)) {
                fprintf(stderr, "Suite 3 pre-round restore failed\n");
                return 1;
            }
            const llama_token follow = pick_non_eog(vocab, n_vocab, 43);
            const llama_tokens partial_suffix = {
                cand1.tokens[0], cand1.tokens[1], cand1.tokens[2], follow
            };
            common_batch rep_b(coupled.get());
            for (size_t i = 0; i < partial_suffix.size(); ++i) {
                rep_b.add(partial_suffix[i], round_start + (llama_pos) i, 0, i + 1 == partial_suffix.size());
            }
            if (llama_process(coupled.get(), LLAMA_PROCESS_TYPE_DECODE, rep_b.get()) != 0 ||
                    !eval_serial_history(serial.get(), prompt, partial_suffix)) {
                return 1;
            }
            const auto cmp_part = compare_logits(llama_get_logits_ith(coupled.get(), -1),
                                                 llama_get_logits_ith(serial.get(), -1), n_vocab, true, is_quant);
            worst_coupled_diff = std::max(worst_coupled_diff, cmp_part.max_abs_diff);
            if (!cmp_part.ok) {
                fprintf(stderr, "Suite 3 partial-match continuation mismatch on '%s' (diff=%.8g)\n",
                        arch_name.c_str(), cmp_part.max_abs_diff);
                return 1;
            }
        }
    }

    // Measure default Mode 1 (W=15, J=5, G=15 -> 120 rows) split_equal ubatch count and decode latency on hybrids.
    double coupled_15515_ms = 0.0;
    double serial_1tok_ms   = 0.0;
    if (is_hybrid && measure_mode) {
        constexpr int W = 15, J = 5, G = 15;
        ubatch_counter ucnt;
        auto cp = base_cp;
        cp.n_ctx = std::max<uint32_t>(512, (uint32_t) (prompt.size() + 256));
        cp.n_batch = 256;
        cp.n_ubatch = 256;
        cp.n_seq_max = 1 + W + G;
        cp.n_outputs_max = 128;
        cp.n_outputs_max_per_seq = J;
        cp.swa_full = params.swa_full;
        cp.cb_eval = count_ubatch_cb;
        cp.cb_eval_user_data = &ucnt;
        llama_ctx_ptr ctx15(llama_init_from_model(model.get(), cp), llama_free);
        if (!ctx15 || !lookahead_test_eval_prompt(ctx15.get(), prompt)) {
            return 1;
        }
        // Time 1-token baseline step first.
        {
            std::vector<uint8_t> ck;
            if (!save_seq_ckpt(ctx15.get(), 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY, ck)) {
                return 1;
            }
            common_batch b1(ctx15.get());
            b1.add(pick_non_eog(vocab, n_vocab, 10), round_start, 0, true);
            const auto s0 = std::chrono::steady_clock::now();
            if (llama_process(ctx15.get(), LLAMA_PROCESS_TYPE_DECODE, b1.get()) != 0) {
                return 1;
            }
            const auto s1 = std::chrono::steady_clock::now();
            serial_1tok_ms = std::chrono::duration<double, std::milli>(s1 - s0).count();
            if (!load_seq_ckpt(ctx15.get(), 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY, ck, round_start - 1)) {
                return 1;
            }
        }
        auto * m15 = llama_get_memory(ctx15.get());
        std::vector<llama_seq_id> ids(1 + W + G);
        for (int i = 0; i < 1 + W + G; ++i) {
            ids[i] = i;
            if (i > 0) {
                llama_memory_seq_cp(m15, 0, i, -1, -1);
            }
        }
        llama_token root15 = 0;
        server_lookahead_reference st15(n_vocab, W, J, G);
        if (!seed_reference_candidates(st15, vocab, n_vocab, G, root15)) {
            fprintf(stderr, "failed to seed %d candidates for 15/5/15 measurement\n", G);
            return 1;
        }
        const auto pl15 = st15.plan(root15, round_start, ids);
        if ((int) pl15.candidates.size() != G || (int) pl15.rows.size() != (W + G) * (J - 1)) {
            fprintf(stderr, "expected %d candidates / %d rows for 15/5/15 plan, got %zu / %zu\n",
                    G, (W + G) * (J - 1), pl15.candidates.size(), pl15.rows.size());
            return 1;
        }
        common_batch b15(ctx15.get());
        for (const auto & row : pl15.rows) {
            b15.add(row.token, row.pos, row.seq_ids, row.output);
        }
        ucnt.ubatches = 0;
        const auto c0 = std::chrono::steady_clock::now();
        if (llama_process(ctx15.get(), LLAMA_PROCESS_TYPE_DECODE, b15.get()) != 0) {
            return 1;
        }
        const auto c1 = std::chrono::steady_clock::now();
        coupled_ubatches_15515 = ucnt.ubatches;
        coupled_15515_ms = std::chrono::duration<double, std::milli>(c1 - c0).count();
    }

    // -------------------------------------------------------------------------
    // Suite 4: Uncoupled equal-length independent chains in one ubatch,
    //          sibling-sequence perturbation invariance, and rs_rollback vs
    //          hybrid_iswa compact-SWA interaction
    // -------------------------------------------------------------------------
    int indep_ubatches = 0;
    double indep_decode_ms = 0.0;
    double worst_indep_diff = 0.0;
    double worst_perturb_diff = 0.0;
    bool rs_rollback_tested = false;
    bool compact_iswa_corruption_confirmed = false;
    {
        constexpr int K = 4, J = 4; // 4 independent chains, each of length 4: [root, c1, c2, c3]
        ubatch_counter ucnt;
        auto cp = base_cp;
        cp.n_seq_max = 1 + K;
        cp.n_rs_seq = J; // enables direct partial rollback on rs_rollback-capable architectures
        cp.swa_full = params.swa_full;
        cp.cb_eval = count_ubatch_cb;
        cp.cb_eval_user_data = &ucnt;

        llama_ctx_ptr indep(llama_init_from_model(model.get(), cp), llama_free);
        if (!indep || !lookahead_test_eval_prompt(indep.get(), prompt)) {
            fprintf(stderr, "indep context init/prompt failed\n");
            return 1;
        }
        auto * mem = llama_get_memory(indep.get());
        const uint32_t effective_rs = llama_n_rs_seq(indep.get());

        const llama_token root = pick_non_eog(vocab, n_vocab, 10);
        const llama_tokens chains_a[K] = {
            {root, pick_non_eog(vocab, n_vocab, 11), pick_non_eog(vocab, n_vocab, 12), pick_non_eog(vocab, n_vocab, 13)},
            {root, pick_non_eog(vocab, n_vocab, 21), pick_non_eog(vocab, n_vocab, 22), pick_non_eog(vocab, n_vocab, 23)},
            {root, pick_non_eog(vocab, n_vocab, 31), pick_non_eog(vocab, n_vocab, 32), pick_non_eog(vocab, n_vocab, 33)},
            {root, pick_non_eog(vocab, n_vocab, 41), pick_non_eog(vocab, n_vocab, 42), pick_non_eog(vocab, n_vocab, 43)},
        };
        // Perturbed chains: chain index 1 (seq_id = 2) is unchanged while sibling chains 0, 2, 3 are modified.
        const llama_tokens chains_b[K] = {
            {pick_non_eog(vocab, n_vocab, 91), pick_non_eog(vocab, n_vocab, 92), pick_non_eog(vocab, n_vocab, 93), pick_non_eog(vocab, n_vocab, 94)},
            chains_a[1],
            {pick_non_eog(vocab, n_vocab, 81), pick_non_eog(vocab, n_vocab, 82), pick_non_eog(vocab, n_vocab, 83), pick_non_eog(vocab, n_vocab, 84)},
            {pick_non_eog(vocab, n_vocab, 61), pick_non_eog(vocab, n_vocab, 62), pick_non_eog(vocab, n_vocab, 63), pick_non_eog(vocab, n_vocab, 64)},
        };

        // Fork seq 0 -> 1..K without mutating seq 0.
        for (int s = 1; s <= K; ++s) {
            llama_memory_seq_cp(mem, 0, s, -1, -1);
        }
        common_batch b_a(indep.get());
        for (int s = 0; s < K; ++s) {
            for (int d = 0; d < J; ++d) {
                b_a.add(chains_a[s][d], round_start + d, (llama_seq_id) (1 + s), true);
            }
        }
        ucnt.ubatches = 0;
        const auto t0 = std::chrono::steady_clock::now();
        if (llama_process(indep.get(), LLAMA_PROCESS_TYPE_DECODE, b_a.get()) != 0) {
            fprintf(stderr, "independent-chain decode failed on '%s'\n", arch_name.c_str());
            return 1;
        }
        const auto t1 = std::chrono::steady_clock::now();
        indep_ubatches = ucnt.ubatches;
        indep_decode_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

        // All K equal-length disjoint chains must execute in a single ubatch across
        // llama_memory_hybrid, llama_memory_hybrid_iswa, and llama_memory_recurrent.
        if (indep_ubatches != 1) {
            fprintf(stderr, "expected independent equal-length chains to run in 1 ubatch on '%s', got %d\n",
                    arch_name.c_str(), indep_ubatches);
            return 1;
        }
        // Owner seq 0 remains untouched at round_start - 1 so aborts require no checkpoint restore.
        if (llama_memory_seq_pos_max(mem, 0) != round_start - 1) {
            fprintf(stderr, "owner seq 0 was unexpectedly mutated during independent-chain round\n");
            return 1;
        }

        // Save chain 1 (seq_id = 2) logits from run A and compare all K * J = 16 rows against serial oracle.
        std::vector<std::vector<float>> chain1_logits_a(J, std::vector<float>(n_vocab));
        for (int s = 0; s < K; ++s) {
            for (int d = 0; d < J; ++d) {
                const int row = s * J + d;
                const float * actual = llama_get_logits_ith(indep.get(), row);
                if (s == 1) {
                    std::copy(actual, actual + n_vocab, chain1_logits_a[d].begin());
                }
                if (n_swa == 0 || params.swa_full) {
                    const llama_tokens suffix(chains_a[s].begin(), chains_a[s].begin() + d + 1);
                    if (!eval_serial_history(serial.get(), prompt, suffix)) {
                        return 1;
                    }
                    const auto cmp = compare_logits(actual, llama_get_logits_ith(serial.get(), -1), n_vocab, true, is_quant);
                    worst_indep_diff = std::max(worst_indep_diff, cmp.max_abs_diff);
                    if (!cmp.ok) {
                        fprintf(stderr, "Suite 4 independent row (s=%d, d=%d) mismatch on '%s': diff=%.8g cos=%.8f\n",
                                s, d, arch_name.c_str(), cmp.max_abs_diff, cmp.cos_sim);
                        return 1;
                    }
                }
            }
        }

        // Zero-checkpoint abort: drop temporary sequences 1..K because seq 0 was not mutated.
        for (int s = 1; s <= K; ++s) {
            if (!llama_memory_seq_rm(mem, s, -1, -1)) {
                fprintf(stderr, "failed to drop temporary sequence %d on abort\n", s);
                return 1;
            }
        }

        // Re-fork from clean seq 0 and run perturbed batch B (siblings 0, 2, 3 mutated; chain 1 unchanged).
        for (int s = 1; s <= K; ++s) {
            llama_memory_seq_cp(mem, 0, s, -1, -1);
        }
        common_batch b_b(indep.get());
        for (int s = 0; s < K; ++s) {
            for (int d = 0; d < J; ++d) {
                b_b.add(chains_b[s][d], round_start + d, (llama_seq_id) (1 + s), true);
            }
        }
        ucnt.ubatches = 0;
        if (llama_process(indep.get(), LLAMA_PROCESS_TYPE_DECODE, b_b.get()) != 0 || ucnt.ubatches != 1) {
            fprintf(stderr, "perturbed independent-chain decode failed on '%s'\n", arch_name.c_str());
            return 1;
        }
        for (int d = 0; d < J; ++d) {
            const float * actual_b = llama_get_logits_ith(indep.get(), 1 * J + d);
            const auto cmp = compare_logits(actual_b, chain1_logits_a[d].data(), n_vocab);
            worst_perturb_diff = std::max(worst_perturb_diff, cmp.max_abs_diff);
            if (!cmp.ok) {
                fprintf(stderr, "Suite 4 sibling perturbation contaminated chain 1 at depth %d on '%s' (diff=%.8g)\n",
                        d, arch_name.c_str(), cmp.max_abs_diff);
                return 1;
            }
        }

        // Test partial commit of chain 1 (seq_id = 2, accepting [root, c1], rolling back c2, c3 at round_start + 2):
        // - When effective_rs >= J - 1 and (n_swa == 0 || params.swa_full), direct in-place seq_rm succeeds
        //   without checkpoint restore or replay, matching the serial oracle.
        // - When effective_rs >= J - 1 and (n_swa > 0 && !params.swa_full) past n_swa, mem_recr rolls back,
        //   while compact kv_swa requires --swa-full or replay once the SWA ring wraps.
        const llama_seq_id target_seq = 2;
        if (effective_rs >= (uint32_t) (J - 1)) {
            const bool rm_ok = llama_memory_seq_rm(mem, target_seq, round_start + 2, -1);
            if (n_swa == 0 || params.swa_full) {
                if (!rm_ok) {
                    fprintf(stderr, "expected direct rs_rollback seq_rm to succeed on 1-ubatch chain for '%s'\n",
                            arch_name.c_str());
                    return 1;
                }
                // Materialize any lazy sequence-keyed rs_idx[target_seq] rollback by decoding
                // the continuation token on target_seq before promoting target_seq -> 0 via seq_cp
                // (llama_memory_recurrent::seq_cp copies cell.tail/rs_pend, not rs_idx[seq_id]).
                const llama_token next_tok = pick_non_eog(vocab, n_vocab, 55);
                common_batch cont_b(indep.get());
                cont_b.add(next_tok, round_start + 2, target_seq, true);
                const llama_tokens expected_suffix = {
                    chains_b[1][0], chains_b[1][1], next_tok
                };
                if (llama_process(indep.get(), LLAMA_PROCESS_TYPE_DECODE, cont_b.get()) != 0 ||
                        !eval_serial_history(serial.get(), prompt, expected_suffix)) {
                    return 1;
                }
                const auto cmp = compare_logits(llama_get_logits_ith(indep.get(), -1),
                                                llama_get_logits_ith(serial.get(), -1), n_vocab, true, is_quant);
                worst_indep_diff = std::max(worst_indep_diff, cmp.max_abs_diff);
                if (!cmp.ok) {
                    fprintf(stderr, "Suite 4 post-rs_rollback continuation mismatch on '%s' (diff=%.8g cos=%.8f)\n",
                            arch_name.c_str(), cmp.max_abs_diff, cmp.cos_sim);
                    return 1;
                }
                // Promote target_seq -> seq 0 after rs_idx[target_seq] has materialized into its cell.
                if (!llama_memory_seq_rm(mem, 0, -1, -1)) {
                    return 1;
                }
                llama_memory_seq_cp(mem, target_seq, 0, -1, -1);
                for (int s = 1; s <= K; ++s) {
                    if (!llama_memory_seq_rm(mem, s, -1, -1)) {
                        return 1;
                    }
                }
                rs_rollback_tested = true;
            } else {
                // Pre-wrap check on compact hybrid_iswa when size_swa still retains pre-round cells.
                if (rm_ok) {
                    const llama_token next_tok = pick_non_eog(vocab, n_vocab, 55);
                    common_batch cont_b(indep.get());
                    cont_b.add(next_tok, round_start + 2, target_seq, true);
                    const llama_tokens expected_suffix = {
                        chains_b[1][0], chains_b[1][1], next_tok
                    };
                    if (llama_process(indep.get(), LLAMA_PROCESS_TYPE_DECODE, cont_b.get()) != 0 ||
                            !eval_serial_history(serial.get(), prompt, expected_suffix)) {
                        return 1;
                    }
                    const auto cmp = compare_logits(llama_get_logits_ith(indep.get(), -1),
                                                    llama_get_logits_ith(serial.get(), -1), n_vocab, true, is_quant);
                    worst_indep_diff = std::max(worst_indep_diff, cmp.max_abs_diff);
                    if (!cmp.ok) {
                        fprintf(stderr, "Suite 4 compact pre-wrap continuation mismatch on '%s' (diff=%.8g)\n",
                                arch_name.c_str(), cmp.max_abs_diff);
                        return 1;
                    }
                    for (int s = 1; s <= K; ++s) {
                        llama_memory_seq_rm(mem, s, -1, -1);
                    }
                }
            }
        } else {
            // Non-rs_rollback architectures (e.g. granitehybrid / mamba2): replay accepted tokens onto clean seq 0.
            for (int s = 1; s <= K; ++s) {
                if (!llama_memory_seq_rm(mem, s, -1, -1)) {
                    return 1;
                }
            }
            const llama_token next_tok = pick_non_eog(vocab, n_vocab, 55);
            const llama_tokens expected_suffix = {
                chains_b[1][0], chains_b[1][1], chains_b[1][2], next_tok
            };
            common_batch rep_b(indep.get());
            for (size_t i = 0; i < expected_suffix.size(); ++i) {
                rep_b.add(expected_suffix[i], round_start + (llama_pos) i, 0, i + 1 == expected_suffix.size());
            }
            if (llama_process(indep.get(), LLAMA_PROCESS_TYPE_DECODE, rep_b.get()) != 0 ||
                    !eval_serial_history(serial.get(), prompt, expected_suffix)) {
                return 1;
            }
            const auto cmp = compare_logits(llama_get_logits_ith(indep.get(), -1),
                                            llama_get_logits_ith(serial.get(), -1), n_vocab, true, is_quant);
            worst_indep_diff = std::max(worst_indep_diff, cmp.max_abs_diff);
            if (!cmp.ok) {
                fprintf(stderr, "Suite 4 post-replay continuation mismatch on '%s' (diff=%.8g)\n",
                        arch_name.c_str(), cmp.max_abs_diff);
                return 1;
            }
        }

        // Post-ring-wrap check on compact llama_memory_hybrid_iswa (n_swa == 32, size_swa == 256 < size_base == 512):
        // once pos = 260 > size_swa = 256 wraps the SWA ring:
        //   (a) speculative writes exceeding ring slack overwrite masked SWA cells, causing either
        //       seq_rm rejection or logit drift if rolled back in place;
        //   (b) restoring a pre-round PARTIAL_ONLY checkpoint and replaying accepted tokens
        //       preserves serial-oracle parity across the wrapped SWA ring.
        if (is_hybrid && n_swa > 0 && n_swa <= 64 && !params.swa_full) {
            const llama_tokens wrap_prompt = build_deterministic_prompt(vocab, n_vocab, 260);
            auto wrap_cp = base_cp;
            wrap_cp.n_ctx = 512;
            wrap_cp.n_batch = 64;
            wrap_cp.n_ubatch = 64;
            wrap_cp.n_seq_max = 4; // 512 % 4 == 0 and GGML_PAD(32*4 + 64, 256) == 256 < 512
            wrap_cp.n_rs_seq = J;
            wrap_cp.swa_full = false;
            llama_ctx_ptr wrap_ctx(llama_init_from_model(model.get(), wrap_cp), llama_free);
            if (!wrap_ctx || !lookahead_test_eval_prompt(wrap_ctx.get(), wrap_prompt)) {
                fprintf(stderr, "post-wrap hybrid_iswa prompt eval failed on '%s'\n", arch_name.c_str());
                return 1;
            }
            std::vector<uint8_t> wrap_ckpt;
            if (!save_seq_ckpt(wrap_ctx.get(), 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY, wrap_ckpt)) {
                return 1;
            }
            const size_t wrap_full_sz = llama_state_seq_get_size_ext(wrap_ctx.get(), 0, 0);
            if (wrap_ckpt.size() >= wrap_full_sz) {
                fprintf(stderr, "expected post-wrap PARTIAL_ONLY (%zu) < full (%zu) on '%s'\n",
                        wrap_ckpt.size(), wrap_full_sz, arch_name.c_str());
                return 1;
            }
            // (a) Multi-ubatch speculative advance exceeding compact SWA ring slack (size_swa - n_swa = 224):
            //     advancing seq 0 across 58 x 4-token ubatches (232 > 224 tokens) overwrites [230..255] in kv_swa,
            //     so in-place seq_rm(0, 261, -1) either fails or produces SWA window drift.
            for (int step = 0; step < 58; ++step) {
                common_batch spec4(wrap_ctx.get());
                for (int d = 0; d < J; ++d) {
                    spec4.add(chains_a[1][d], 260 + step * J + d, 0, d + 1 == J);
                }
                if (llama_process(wrap_ctx.get(), LLAMA_PROCESS_TYPE_DECODE, spec4.get()) != 0) {
                    return 1;
                }
            }
            auto * wmem = llama_get_memory(wrap_ctx.get());
            const llama_token probe_tok = pick_non_eog(vocab, n_vocab, 55);
            const llama_tokens wrap_acc = {chains_a[1][0], probe_tok};
            if (!eval_serial_history(serial.get(), wrap_prompt, wrap_acc)) {
                return 1;
            }
            if (llama_memory_seq_rm(wmem, 0, 261, -1)) {
                common_batch pb(wrap_ctx.get());
                pb.add(probe_tok, 261, 0, true);
                if (llama_process(wrap_ctx.get(), LLAMA_PROCESS_TYPE_DECODE, pb.get()) != 0) {
                    return 1;
                }
                const auto drift_cmp = compare_logits(llama_get_logits_ith(wrap_ctx.get(), -1),
                                                      llama_get_logits_ith(serial.get(), -1), n_vocab, false);
                compact_iswa_corruption_confirmed = (drift_cmp.max_abs_diff > 1e-4);
            } else {
                compact_iswa_corruption_confirmed = true;
            }
            if (!compact_iswa_corruption_confirmed) {
                fprintf(stderr, "expected post-wrap compact hybrid_iswa in-place rollback failure/drift on '%s'\n",
                        arch_name.c_str());
                return 1;
            }
            // (b) Restore PARTIAL_ONLY checkpoint and verify 3 independent chains + replay match serial oracle.
            if (!load_seq_ckpt(wrap_ctx.get(), 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY, wrap_ckpt, 259)) {
                return 1;
            }
            for (int s = 1; s <= 3; ++s) {
                llama_memory_seq_cp(wmem, 0, s, -1, -1);
            }
            common_batch wb(wrap_ctx.get());
            for (int s = 0; s < 3; ++s) {
                for (int d = 0; d < J; ++d) {
                    wb.add(chains_a[s][d], 260 + d, (llama_seq_id) (1 + s), true);
                }
            }
            if (llama_process(wrap_ctx.get(), LLAMA_PROCESS_TYPE_DECODE, wb.get()) != 0) {
                return 1;
            }
            for (int s = 1; s <= 3; ++s) {
                llama_memory_seq_rm(wmem, s, -1, -1);
            }
            if (!load_seq_ckpt(wrap_ctx.get(), 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY, wrap_ckpt, 259)) {
                return 1;
            }
            common_batch wrep(wrap_ctx.get());
            for (size_t i = 0; i < wrap_acc.size(); ++i) {
                wrep.add(wrap_acc[i], 260 + (llama_pos) i, 0, i + 1 == wrap_acc.size());
            }
            if (llama_process(wrap_ctx.get(), LLAMA_PROCESS_TYPE_DECODE, wrep.get()) != 0) {
                return 1;
            }
            const auto wcmp = compare_logits(llama_get_logits_ith(wrap_ctx.get(), -1),
                                             llama_get_logits_ith(serial.get(), -1), n_vocab, true, is_quant);
            worst_indep_diff = std::max(worst_indep_diff, wcmp.max_abs_diff);
            if (!wcmp.ok) {
                fprintf(stderr, "post-wrap hybrid_iswa PARTIAL_ONLY replay mismatch on '%s' (diff=%.8g)\n",
                        arch_name.c_str(), wcmp.max_abs_diff);
                return 1;
            }
        }
    }

    size_t mem_seq1 = 0, mem_seq5 = 0, mem_seq31 = 0;
    if (measure_mode) {
        auto measure_ctx_mem = [&](uint32_t n_seq_max) -> size_t {
            auto cp = base_cp;
            cp.n_ctx = 4096;
            cp.n_batch = 256;
            cp.n_ubatch = 256;
            cp.n_seq_max = n_seq_max;
            cp.swa_full = params.swa_full;
            llama_ctx_ptr c(llama_init_from_model(model.get(), cp), llama_free);
            if (!c) {
                return 0;
            }
            size_t total = 0;
            for (const auto & [buft, bd] : llama_get_memory_breakdown(c.get())) {
                (void) buft;
                total += bd.context;
            }
            return total;
        };
        mem_seq1  = measure_ctx_mem(1);
        mem_seq5  = measure_ctx_mem(5);
        mem_seq31 = measure_ctx_mem(31);
    }

    printf("LOOKAHEAD_HYBRID_SUMMARY arch=%s mem=%s swa_full=%d prompt=%zu "
           "ckpt_partial_short=%zu ckpt_partial_long=%zu ckpt_full_long=%zu "
           "save_us=%.1f load_us=%.1f "
           "coupled_ubatches_342=%d coupled_ubatches_15515=%d coupled_rows=%d "
           "indep_ubatches_4x4=%d rs_rollback=%d compact_iswa_drift=%d "
           "max_diff_linear=%.3e max_diff_coupled=%.3e max_diff_indep=%.3e max_diff_perturb=%.3e "
           "serial_1tok_ms=%.2f indep_4x4_ms=%.2f coupled_15515_ms=%.2f "
           "mem_ctx4k_seq1=%zu mem_ctx4k_seq5=%zu mem_ctx4k_seq31=%zu\n",
           arch_name.c_str(),
           is_recurrent ? "recurrent" : (n_swa > 0 ? "hybrid_iswa" : "hybrid"),
           params.swa_full ? 1 : 0,
           prompt.size(),
           partial_ckpt_short, partial_ckpt_long, full_ckpt_long,
           save_us, load_us,
           coupled_ubatches_342, coupled_ubatches_15515, coupled_checked_rows,
           indep_ubatches, rs_rollback_tested ? 1 : 0, compact_iswa_corruption_confirmed ? 1 : 0,
           worst_linear_diff, worst_coupled_diff, worst_indep_diff, worst_perturb_diff,
           serial_1tok_ms, indep_decode_ms, coupled_15515_ms,
           mem_seq1, mem_seq5, mem_seq31);

    return 0;
}
