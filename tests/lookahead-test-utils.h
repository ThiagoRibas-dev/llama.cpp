#pragma once

#include "common.h"
#include "llama.h"

#include <algorithm>
#include <cstdio>

// Evaluate a prompt in logical batches and request logits only for its final
// token. This deliberately avoids aborting common_batch on a long prompt.
inline bool lookahead_test_eval_prompt(llama_context * ctx, const llama_tokens & prompt) {
    const size_t limit = llama_n_batch(ctx);
    if (prompt.empty() || limit == 0) return false;
    if (prompt.size() > limit) {
        fprintf(stderr, "chunked prompt: %zu tokens, batch %zu\n", prompt.size(), limit);
    }
    for (size_t off = 0; off < prompt.size();) {
        const size_t end = std::min(prompt.size(), off + limit);
        common_batch batch(ctx);
        for (size_t i = off; i < end; ++i) {
            batch.add(prompt[i], (llama_pos) i, 0, i + 1 == prompt.size());
        }
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) return false;
        off = end;
    }
    return true;
}
