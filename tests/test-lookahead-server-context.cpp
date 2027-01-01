// Model-backed server context, route, parity, startup-validation, and quarantine tests for lookahead decoding.
#include "arg.h"
#include "common.h"
#include "gguf.h"
#include "llama.h"
#include "../src/llama-ext.h"
#include "../src/llama-cparams.h"
#include "../tools/server/server-context.h"
#include "../tools/server/server-http.h"
#include "../tools/server/server-lookahead-budget.h"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <functional>
#include <string>
#include <thread>
#include <vector>

namespace {

struct abort_control {
    std::atomic<bool> enabled{false};
    std::atomic<int>  target_call{0};
    std::atomic<int>  seen_ops{0};
    std::atomic<bool> fired{false};
};

// Aborts on the first graph compute op after `enabled` is set and `target_call` threshold is reached.
static bool lookahead_abort_cb(void * user_data) {
    auto * ctl = static_cast<abort_control *>(user_data);
    if (!ctl->enabled.load(std::memory_order_acquire)) {
        return false;
    }
    const int n = ctl->seen_ops.fetch_add(1, std::memory_order_acq_rel) + 1;
    if (n >= ctl->target_call.load(std::memory_order_acquire)) {
        bool expected = false;
        if (ctl->fired.compare_exchange_strong(expected, true, std::memory_order_acq_rel)) {
            return true;
        }
    }
    return false;
}

static server_http_req make_req(const std::string & path, const std::string & body, const std::function<bool()> & should_stop) {
    return server_http_req{
        /* params       = */ {},
        /* headers      = */ {},
        /* path         = */ path,
        /* query_string = */ "",
        /* body         = */ body,
        /* files        = */ {},
        /* should_stop  = */ should_stop,
    };
}

} // namespace

int main(int argc, char ** argv) {
    common_params params;
    common_init();
    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_COMMON)) {
        return 1;
    }
    llama_backend_init();
    params.n_parallel = 1;
    params.n_seq_capacity = 5;
    params.kv_unified = true;
    params.kv_unified_per_slot = 32;
    params.speculative.types.clear();

    // 1. Existing internal-capacity + fit initialization coverage
    for (bool fit : {false, true}) {
        auto p = params;
        p.fit_params = fit;
        server_context server;
        if (!server.load_model(p)) {
            fprintf(stderr, "server load failed (fit=%d)\n", fit);
            return 1;
        }
        auto * ctx = server.get_llama_context();
        uint32_t total = 0, per_seq = 0;
        if (!ctx || llama_n_seq_max(ctx) != 5 || !llama_get_output_limits(ctx, &total, &per_seq) || total < 5) {
            fprintf(stderr, "incorrect server resource limits (fit=%d)\n", fit);
            return 1;
        }
        const auto meta = server.get_meta();
        const auto cap = server_lookahead_context_capacity(ctx, meta.slot_n_ctx);
        server_lookahead_budget budget;
        if (meta.slot_n_ctx != 32 || cap.context_positions != 32 || cap.per_seq_outputs_limited ||
                server_lookahead_preflight(meta.model_vocab_n_tokens, 1, 3, 1, 29, cap, budget) != server_lookahead_admission::ok ||
                server_lookahead_preflight(meta.model_vocab_n_tokens, 1, 3, 1, 30, cap, budget) != server_lookahead_admission::position_capacity ||
                server_lookahead_context_capacity(ctx, 0).context_positions != 0) {
            fprintf(stderr, "slot-limited server preflight failed (fit=%d)\n", fit);
            return 1;
        }
        auto bad = common_context_params_to_llama(p);
        bad.n_outputs_max = 4;
        bad.n_seq_max = 5;
        auto * invalid = llama_init_from_model(const_cast<llama_model *>(llama_get_model(ctx)), bad);
        if (invalid) {
            llama_free(invalid);
            fprintf(stderr, "invalid output limit accepted\n");
            return 1;
        }
    }
    for (int which : {0, 1}) {
        auto p = params;
        if (which == 0) {
            p.n_seq_capacity = p.n_batch + 1;
        } else {
            p.n_batch = LLAMA_MAX_SEQ + 2;
            p.n_seq_capacity = LLAMA_MAX_SEQ + 1;
        }
        server_context server;
        if (server.load_model(p)) {
            fprintf(stderr, "invalid server capacity accepted\n");
            return 1;
        }
    }

    // 2. Startup validation rejection matrix for --lookahead-mode reference
    {
        common_params base_la = params;
        base_la.fit_params = false;
        base_la.n_seq_capacity = 0;
        base_la.kv_unified_per_slot = 0;
        base_la.n_ctx = 256;
        base_la.n_batch = 128;
        base_la.n_ubatch = 128;
        base_la.lookahead.mode = COMMON_LOOKAHEAD_MODE_REFERENCE;
        base_la.lookahead.window = 4;
        base_la.lookahead.ngram_size = 4;
        base_la.lookahead.ngram_pool = 4;

        // Verify server_prepare_lookahead_params populates measure/load capacities up front
        {
            auto p = base_la;
            p.n_parallel = -1;
            p.kv_unified = false;
            p.kv_unified_explicit = false;
            p.n_seq_capacity = 0;
            p.n_outputs_max = 0;
            p.n_outputs_max_per_seq = 1;
            if (!server_prepare_lookahead_params(p) ||
                    p.n_parallel != 1 || !p.kv_unified ||
                    p.n_seq_capacity != 9 || p.n_outputs_max != 17 || p.n_outputs_max_per_seq != 4) {
                fprintf(stderr, "server_prepare_lookahead_params returned unexpected capacities (seq=%d, out=%d, per_seq=%d)\n",
                        p.n_seq_capacity, p.n_outputs_max, p.n_outputs_max_per_seq);
                return 1;
            }
        }

        for (int bad_case = 0; bad_case < 11; ++bad_case) {
            auto p = base_la;
            switch (bad_case) {
                case 0:  p.n_parallel = 2; break;
                case 1:  p.kv_unified_explicit = true; p.kv_unified = false; break;
                case 2:  p.ctx_shift = true; break;
                case 3:  p.sampling.backend_sampling = true; break;
                case 4:  p.embedding = true; break;
                case 5:  p.pooling_type = LLAMA_POOLING_TYPE_RANK; break;
                case 6:  p.speculative.types = {COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE}; break;
                case 7:  p.n_batch = 16; p.n_ubatch = 16; break; // < (4 + 4) * (4 - 1) = 24
                case 8:  p.n_cache_reuse = 64; break;
                case 9:  p.lora_adapters.push_back({"adapter.gguf", 1.0f, "", "", nullptr}); break;
                case 10: // Exceeds 256 MiB estimated_payload_bytes on Qwen3 vocab (~151,936 tokens)
                    p.lookahead.window = 128;
                    p.lookahead.ngram_size = 32;
                    p.lookahead.ngram_pool = 128;
                    p.n_ctx = 16384;
                    p.n_batch = 8192;
                    p.n_ubatch = 8192;
                    break;
            }
            server_context server;
            if (server.load_model(p)) {
                fprintf(stderr, "expected lookahead startup rejection for bad_case=%d\n", bad_case);
                return 1;
            }
        }

        // Context too small for preflight at pos = 0 (J=4 needs pos + J - 1 < n_ctx => n_ctx >= 4, plus KV cells >= 1 + 24 = 25)
        {
            auto p = base_la;
            p.n_ctx = 16;
            server_context server;
            if (server.load_model(p)) {
                fprintf(stderr, "expected lookahead preflight rejection for tiny n_ctx\n");
                return 1;
            }
        }

        // On SWA models (passed with --swa-full), omitting --swa-full must fail closed at startup
        if (params.swa_full) {
            auto p = base_la;
            p.swa_full = false;
            server_context server;
            if (server.load_model(p)) {
                fprintf(stderr, "expected lookahead startup rejection for SWA model without --swa-full\n");
                return 1;
            }
        }

        // Recurrent, hybrid, encoder-decoder, diffusion, draft, and decision GGUFs must fail closed
        // before mutating params or inflating n_seq_capacity, whether or not --swa-full is set.
        {
            const auto tmp_dir = std::filesystem::temp_directory_path();
            struct header_case {
                const char * name;
                const char * arch;
                bool         decision;
            };
            const header_case cases[] = {
                {"la-hyb-qwen35.gguf",  "qwen35",        false},
                {"la-hyb-granite.gguf", "granitehybrid", false},
                {"la-hyb-lfm3.gguf",    "lfm3",          false},
                {"la-rec-mamba2.gguf",  "mamba2",        false},
                {"la-encdec-t5.gguf",   "t5",            false},
                {"la-enc-t5enc.gguf",   "t5encoder",     false},
                {"la-diff-dream.gguf",  "dream",         false},
                {"la-dft-dflash.gguf",  "dflash",        false},
                {"la-dec-llama.gguf",   "llama",         true },
            };
            for (const auto & hc : cases) {
                const auto path = (tmp_dir / hc.name).string();
                std::unique_ptr<gguf_context, decltype(&gguf_free)> gctx(gguf_init_empty(), gguf_free);
                gguf_set_val_str(gctx.get(), "general.architecture", hc.arch);
                if (hc.decision) {
                    gguf_set_val_str(gctx.get(), (std::string(hc.arch) + ".decision.type").c_str(), "vllm-d3");
                }
                if (!gguf_write_to_file(gctx.get(), path.c_str(), true)) {
                    fprintf(stderr, "failed to write minimal GGUF header '%s'\n", path.c_str());
                    return 1;
                }
                for (bool swa_full : {false, true}) {
                    auto p = base_la;
                    p.model.path     = path;
                    p.swa_full       = swa_full;
                    p.n_parallel     = -1;
                    p.kv_unified     = false;
                    p.n_seq_capacity = 0;
                    if (server_prepare_lookahead_params(p) ||
                            p.n_parallel != -1 || p.kv_unified || p.n_seq_capacity != 0) {
                        std::filesystem::remove(path);
                        fprintf(stderr,
                                "expected pre-load lookahead rejection without param mutation for arch='%s' "
                                "(swa_full=%d, n_parallel=%d, kv_unified=%d, seq_cap=%d)\n",
                                hc.arch, swa_full, p.n_parallel, p.kv_unified, p.n_seq_capacity);
                        return 1;
                    }
                    server_context server;
                    if (server.load_model(p)) {
                        std::filesystem::remove(path);
                        fprintf(stderr, "expected load_model rejection for arch='%s' (swa_full=%d)\n", hc.arch, swa_full);
                        return 1;
                    }
                }
                std::filesystem::remove(path);
            }
        }
    }

    // 3. In-process baseline vs lookahead parity, multi-request session reset, and real decode-abort quarantine
    const std::function<bool()> never_stop = []() { return false; };
    const std::string prompt_rep = "alpha beta gamma delta alpha beta gamma delta alpha beta gamma delta alpha beta gamma delta";
    const std::string prompt_2   = "The capital of France is";

    std::string baseline_out_1;
    std::string baseline_out_2;
    {
        auto p = params;
        p.fit_params = false;
        p.n_seq_capacity = 0;
        p.kv_unified_per_slot = 0;
        p.n_ctx = 256;
        p.n_batch = 128;
        p.n_ubatch = 128;
        p.n_parallel = 1;
        p.kv_unified = true;

        server_context server;
        if (!server.load_model(p)) {
            fprintf(stderr, "baseline server load failed\n");
            return 1;
        }
        server_routes routes(p, server);
        routes.update_meta(server);
        std::thread loop_thread([&]() { server.start_loop(); });

        auto req1 = make_req("/completion", json{
            {"prompt", prompt_rep}, {"n_predict", 28}, {"temperature", 0.0}, {"top_k", 1}, {"seed", 7}
        }.dump(), never_stop);
        auto res1 = routes.post_completions(req1);
        auto req2 = make_req("/completion", json{
            {"prompt", prompt_2}, {"n_predict", 12}, {"temperature", 0.0}, {"top_k", 1}, {"seed", 7}
        }.dump(), never_stop);
        auto res2 = routes.post_completions(req2);

        server.terminate();
        loop_thread.join();

        if (!res1 || res1->status != 200 || !res2 || res2->status != 200) {
            fprintf(stderr, "baseline completion failed\n");
            return 1;
        }
        baseline_out_1 = json::parse(res1->data).at("content").get<std::string>();
        baseline_out_2 = json::parse(res2->data).at("content").get<std::string>();
    }

    {
        auto p = params;
        p.fit_params = false;
        p.n_seq_capacity = 0;
        p.kv_unified_per_slot = 0;
        p.n_ctx = 256;
        p.n_batch = 128;
        p.n_ubatch = 128;
        p.n_parallel = -1; // verify auto-default to 1
        p.sleep_idle_seconds = 1; // verify quarantine survives idle sleep + wake
        p.lookahead.mode = COMMON_LOOKAHEAD_MODE_REFERENCE;
        p.lookahead.window = 4;
        p.lookahead.ngram_size = 4;
        p.lookahead.ngram_pool = 4;

        server_context server;
        // Register routes before load_model so sleep callbacks snapshot cached props/models cleanly
        server_routes routes(p, server);
        if (!server.load_model(p)) {
            fprintf(stderr, "lookahead server load failed\n");
            return 1;
        }
        if (p.n_parallel != 1 || !p.kv_unified || server.is_quarantined()) {
            fprintf(stderr, "unexpected lookahead normalized params or initial quarantine state\n");
            return 1;
        }

        abort_control abort_ctl;
        llama_set_abort_callback(server.get_llama_context(), lookahead_abort_cb, &abort_ctl);

        routes.update_meta(server);
        std::thread loop_thread([&]() { server.start_loop(); });

        auto health_ok = routes.get_health(make_req("/health", "", never_stop));
        if (!health_ok || health_ok->status != 200) {
            server.terminate();
            loop_thread.join();
            fprintf(stderr, "expected HTTP 200 from /health before quarantine\n");
            return 1;
        }

        auto req1 = make_req("/completion", json{
            {"prompt", prompt_rep}, {"n_predict", 28}, {"temperature", 0.0}, {"top_k", 1}, {"seed", 7}
        }.dump(), never_stop);
        auto res1 = routes.post_completions(req1);

        // Also pass per-request n_cache_reuse to verify it is ignored cleanly without KV shift corruption
        auto req2 = make_req("/completion", json{
            {"prompt", prompt_2}, {"n_predict", 12}, {"temperature", 0.0}, {"top_k", 1}, {"seed", 7},
            {"n_cache_reuse", 4}
        }.dump(), never_stop);
        auto res2 = routes.post_completions(req2);

        if (!res1 || res1->status != 200 || !res2 || res2->status != 200) {
            server.terminate();
            loop_thread.join();
            fprintf(stderr, "lookahead completions failed (s1=%d, s2=%d)\n",
                    res1 ? res1->status : -1, res2 ? res2->status : -1);
            return 1;
        }

        const auto j1 = json::parse(res1->data);
        const auto j2 = json::parse(res2->data);
        if (j1.at("content").get<std::string>() != baseline_out_1 ||
                j2.at("content").get<std::string>() != baseline_out_2) {
            server.terminate();
            loop_thread.join();
            fprintf(stderr, "in-process lookahead parity mismatch\n");
            return 1;
        }
        const int total_draft_n = j1.at("timings").value("draft_n", 0) + j2.at("timings").value("draft_n", 0);
        const int total_accepted = j1.at("timings").value("draft_n_accepted", 0) + j2.at("timings").value("draft_n_accepted", 0);
        if (total_draft_n <= 0 || total_accepted <= 0) {
            server.terminate();
            loop_thread.join();
            fprintf(stderr, "expected positive draft_n and draft_n_accepted (draft_n=%d, accepted=%d)\n",
                    total_draft_n, total_accepted);
            return 1;
        }

        // Now arm real backend abort so prompt decode succeeds (~few ops) and lookahead round decode aborts!
        // Measure ops in a 1-token prompt-only request first so target_call lands inside the lookahead round decode.
        abort_ctl.seen_ops.store(0, std::memory_order_release);
        abort_ctl.target_call.store(100000000, std::memory_order_release);
        abort_ctl.fired.store(false, std::memory_order_release);
        abort_ctl.enabled.store(true, std::memory_order_release);

        auto warmup_req = make_req("/completion", json{
            {"prompt", "Calibration prompt for op count"}, {"n_predict", 1}, {"temperature", 0.0}, {"top_k", 1}
        }.dump(), never_stop);
        auto warmup_res = routes.post_completions(warmup_req);
        abort_ctl.enabled.store(false, std::memory_order_release);
        const int prompt_ops = abort_ctl.seen_ops.load(std::memory_order_acquire);
        if (!warmup_res || warmup_res->status != 200 || prompt_ops <= 0) {
            server.terminate();
            loop_thread.join();
            fprintf(stderr, "calibration completion failed (ops=%d)\n", prompt_ops);
            return 1;
        }

        // Arm abort right after the prompt decode finishes, inside the first exclusive lookahead round decode!
        abort_ctl.seen_ops.store(0, std::memory_order_release);
        abort_ctl.target_call.store(prompt_ops + 2, std::memory_order_release);
        abort_ctl.fired.store(false, std::memory_order_release);
        abort_ctl.enabled.store(true, std::memory_order_release);

        auto abort_req = make_req("/completion", json{
            {"prompt", "Calibration prompt for aborting round"}, {"n_predict", 8}, {"temperature", 0.0}, {"top_k", 1}, {"cache_prompt", false}
        }.dump(), never_stop);
        auto abort_res = routes.post_completions(abort_req);
        abort_ctl.enabled.store(false, std::memory_order_release);

        if (!abort_ctl.fired.load(std::memory_order_acquire) || !abort_res || abort_res->status != 500 || !server.is_quarantined()) {
            server.terminate();
            loop_thread.join();
            fprintf(stderr, "expected lookahead decode abort to quarantine context and return 500 (fired=%d, status=%d, quarantined=%d)\n",
                    (int) abort_ctl.fired.load(), abort_res ? abort_res->status : -1, (int) server.is_quarantined());
            return 1;
        }

        // Verify /health now reports HTTP 500
        auto health_bad = routes.get_health(make_req("/health", "", never_stop));
        if (!health_bad || health_bad->status != 500) {
            server.terminate();
            loop_thread.join();
            fprintf(stderr, "expected HTTP 500 from /health after quarantine (got %d)\n",
                    health_bad ? health_bad->status : -1);
            return 1;
        }

        // Verify subsequent completion requests are immediately refused with HTTP 500
        auto post_quarantine_req = make_req("/completion", json{
            {"prompt", prompt_2}, {"n_predict", 4}, {"temperature", 0.0}, {"top_k", 1}
        }.dump(), never_stop);
        auto post_quarantine_res = routes.post_completions(post_quarantine_req);
        if (!post_quarantine_res || post_quarantine_res->status != 500) {
            server.terminate();
            loop_thread.join();
            fprintf(stderr, "expected HTTP 500 on request after quarantine (got %d)\n",
                    post_quarantine_res ? post_quarantine_res->status : -1);
            return 1;
        }

        // Release completed response generators so queue_tasks inflight count drops to 0 for idle sleep
        res1.reset();
        res2.reset();
        warmup_res.reset();
        abort_res.reset();
        post_quarantine_res.reset();

        // Wait for idle sleep, verify /health stays 500 while sleeping, then wake and verify quarantine persists
        bool entered_sleep = false;
        for (int attempt = 0; attempt < 50; ++attempt) {
            auto props_res = routes.get_props(make_req("/props", "", never_stop));
            if (props_res && props_res->status == 200 &&
                    json::parse(props_res->data).value("is_sleeping", false)) {
                entered_sleep = true;
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
        if (!entered_sleep) {
            server.terminate();
            loop_thread.join();
            fprintf(stderr, "server did not enter idle sleep within timeout\n");
            return 1;
        }

        auto health_sleeping = routes.get_health(make_req("/health", "", never_stop));
        if (!health_sleeping || health_sleeping->status != 500) {
            server.terminate();
            loop_thread.join();
            fprintf(stderr, "expected HTTP 500 from /health during sleep after quarantine (got %d)\n",
                    health_sleeping ? health_sleeping->status : -1);
            return 1;
        }

        auto wake_req = make_req("/completion", json{
            {"prompt", prompt_2}, {"n_predict", 4}, {"temperature", 0.0}, {"top_k", 1}
        }.dump(), never_stop);
        auto wake_res = routes.post_completions(wake_req);
        auto props_awake = routes.get_props(make_req("/props", "", never_stop));
        auto health_awake = routes.get_health(make_req("/health", "", never_stop));
        if (!wake_res || wake_res->status != 500 || !server.is_quarantined() ||
                !props_awake || json::parse(props_awake->data).value("is_sleeping", true) ||
                !health_awake || health_awake->status != 500) {
            server.terminate();
            loop_thread.join();
            fprintf(stderr, "quarantine did not persist across sleep/wake cycle (wake_status=%d, quarantined=%d, health=%d)\n",
                    wake_res ? wake_res->status : -1,
                    (int) server.is_quarantined(),
                    health_awake ? health_awake->status : -1);
            return 1;
        }

        server.terminate();
        loop_thread.join();
    }

    printf("server context lookahead initialization, parity, and quarantine tests passed\n");
    llama_backend_free();
    return 0;
}
