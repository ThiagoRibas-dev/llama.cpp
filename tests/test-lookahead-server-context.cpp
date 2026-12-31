// Model-backed server initialization coverage; not a lookahead endpoint test.
#include "arg.h"
#include "common.h"
#include "llama.h"
#include "../src/llama-ext.h"
#include "../src/llama-cparams.h"
#include "../tools/server/server-context.h"
#include "../tools/server/server-lookahead-budget.h"

#include <cstdio>

int main(int argc, char ** argv) {
    common_params params;
    common_init();
    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_COMMON)) return 1;
    llama_backend_init();
    params.n_parallel = 1;
    params.n_seq_capacity = 5;
    params.kv_unified = true;
    params.kv_unified_per_slot = 32;
    params.speculative.types.clear();

    // Exercise fitting too: it creates contexts before the final server one.
    for (bool fit : {false, true}) {
        auto p = params;
        p.fit_params = fit;
        server_context server;
        if (!server.load_model(p)) { fprintf(stderr, "server load failed (fit=%d)\n", fit); return 1; }
        auto * ctx = server.get_llama_context();
        uint32_t total = 0, per_seq = 0;
        if (!ctx || llama_n_seq_max(ctx) != 5 || !llama_get_output_limits(ctx, &total, &per_seq) || total < 5) {
            fprintf(stderr, "incorrect server resource limits (fit=%d)\n", fit); return 1;
        }
        const auto meta = server.get_meta();
        const auto cap = server_lookahead_context_capacity(ctx, meta.slot_n_ctx);
        server_lookahead_budget budget;
        if (meta.slot_n_ctx != 32 || cap.context_positions != 32 || cap.per_seq_outputs_limited ||
            server_lookahead_preflight(meta.model_vocab_n_tokens, 1, 3, 1, 29, cap, budget) != server_lookahead_admission::ok ||
            server_lookahead_preflight(meta.model_vocab_n_tokens, 1, 3, 1, 30, cap, budget) != server_lookahead_admission::position_capacity ||
            server_lookahead_context_capacity(ctx, 0).context_positions != 0) {
            fprintf(stderr, "slot-limited server preflight failed (fit=%d)\n", fit); return 1;
        }
        // A direct API caller with an inconsistent explicit output limit gets
        // a clean initialization error, not GGML_ASSERT/process termination.
        auto bad = common_context_params_to_llama(p);
        bad.n_outputs_max = 4;
        bad.n_seq_max = 5;
        auto * invalid = llama_init_from_model(const_cast<llama_model *>(llama_get_model(ctx)), bad);
        if (invalid) { llama_free(invalid); fprintf(stderr, "invalid output limit accepted\n"); return 1; }
    }
    for (int which : {0, 1}) {
        auto p = params;
        if (which == 0) p.n_seq_capacity = p.n_batch + 1;
        else { p.n_batch = LLAMA_MAX_SEQ + 2; p.n_seq_capacity = LLAMA_MAX_SEQ + 1; }
        server_context server;
        if (server.load_model(p)) { fprintf(stderr, "invalid server capacity accepted\n"); return 1; }
    }
    printf("server context internal-capacity initialization passed\n");
    llama_backend_free();
    return 0;
}
