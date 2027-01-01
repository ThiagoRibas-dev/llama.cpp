# Phase 1 implementation plan: reference lookahead in llama-server

**Status:** implementation authorized and underway. Single-slot pure non-SWA causal attention integration in `llama-server` (`WP0`-`WP4`) is implemented and validated on CPU; co-equal gated SWA/ISWA (`WP5.A`) and hybrid/recurrent (`WP5.B`) feasibility tracks plus GPU/server benchmarking (`WP6` / section 8) remain. See [progress](LOOKAHEAD_PHASE1_PROGRESS.md).

**Parent design:** [LOOKAHEAD_SERVER_DESIGN.md](LOOKAHEAD_SERVER_DESIGN.md).

**Objective:** port the fork's existing standalone Jacobi/lookahead algorithm into `llama-server`, behind an opt-in setting, before implementing either top-N mode or a shared tree verifier.

## 1. Deliverable and boundaries

Phase 1 is complete when a user can opt in to **reference lookahead** in `llama-server` and obtain correct, bounded, observable generation for the explicitly supported configuration. The algorithm must preserve the reference's Jacobi window, trajectory n-gram generation, pooled-candidate verification and update order. It must not silently turn into ordinary n-gram lookup, a linear-only draft, or the later Cartesian top-N design.

**Initial functional target:** one text-generation request, one server request slot, validated pure **non-SWA** causal attention models (`llama_kv_cache` with `swa_type == LLAMA_SWA_TYPE_NONE`), unified KV, greedy host sampling, no simultaneous speculative method, no context shift, and bounded W/J/G. All other behavior is either explicitly rejected or falls back **before** speculative state is changed, with a reason. Keep ordinary server decoding unchanged when the feature is off.

**Sliding-window attention (SWA / ISWA) and hybrid/recurrent memory are included as co-equal gated feasibility and expansion milestones**, at the same level of architectural importance, after the pure non-SWA attention port passes (`WP0`-`WP4`). In this codebase, any model with `hparams.swa_type != LLAMA_SWA_TYPE_NONE` (including major pure-attention families such as Gemma 2/3/3n/4, GPT-OSS / `openai-moe`, Llama 4 chunked SWA, Mistral SWA, Cohere 2, Phi-3-small, OLMo 2, Exaone 4, and Step 3.5) allocates `llama_kv_cache_iswa` - even under `--swa-full` - rather than `llama_kv_cache`, while models combining recurrent/conv layers with attention allocate `llama_memory_hybrid` or `llama_memory_hybrid_iswa`. SWA splits into a checkpoint-free Tier 1 (`--swa-full` / `swa_keep_all = true`) and a ring-recycling Tier 2 (`swa_full = false`), whereas hybrid/recurrent memory requires checkpoint-and-replay and independent-sequence state investigation because checkpoints alone do not validate a coupled Jacobi window on recurrent layers. Neither track is an automatic promise of universal support; unsupported tiers remain deterministically gated. See [LOOKAHEAD_SERVER_DESIGN.md](LOOKAHEAD_SERVER_DESIGN.md) section 6.3-section 6.4, `WP5` (section 6), and section 9.

**Out of scope:** per-position top-N, Cartesian path expansion, a shared bounded tree verifier, performance optimization before correctness, custom tree-attention kernels, new draft models, and broad concurrent speculative serving. The architecture should not prevent later phases, but phase 1 must not depend on them.

## 2. Baseline and current workspace

- The existing remote document branch is `lookahead-speculative-decoding`. Its document commit is `d70495042a9c58d1b9ff3a9b8c04db3fd465f24d`; its parent is the local experimental branch's code baseline `719e022947a32afd969f72d85c3f580f0b31ccf2`.
- The current local `feat/lookahead-tree` checkout has uncommitted example/test changes and two untracked prototype files. They are incomplete; the post-edit example rebuild was interrupted. **Do not build or copy those edits as the reference algorithm without a separate review.** Isolate, archive or intentionally discard them only with approval.
- The broader design used a dated snapshot, `5fe8319bd73670e70f1ca373366e95abd6af2180`, because the local baseline commit is timestamped after the research cutoff. The original lookahead example was compared and is the same in those two revisions; the server differs substantially. The current worktree uses `719e022...` as its code baseline; the server anchors below refer to it and must be rechecked after a rebase. The historical research snapshot remains a distinct point-in-time source, not the implementation base.
- Preserve the working branch and remote design document. Do the implementation in a clean worktree/branch; commit small, reviewable changes. No code changes are made by this plan.

### Source map at `719e022...`

| File/area | Existing role and integration concern |
|---|---|
| [`examples/lookahead/lookahead.cpp`](https://github.com/ThiagoRibas-dev/llama.cpp/blob/719e022947a32afd969f72d85c3f580f0b31ccf2/examples/lookahead/lookahead.cpp#L23-L60) | Reference `W=15`, n-gram size `N=5`, `G=15`, unified KV and `W+G+1` sequence capacity. Use `git show <commit>:...` or a clean worktree, not the modified file. |
| [Reference batch, verification and window update](https://github.com/ThiagoRibas-dev/llama.cpp/blob/719e022947a32afd969f72d85c3f580f0b31ccf2/examples/lookahead/lookahead.cpp#L185-L435) | Defines the actual batch ordering/memberships, active-candidate filtering, sampled window shift and per-token ring buffer. |
| [`tools/server/server-context.cpp`](https://github.com/ThiagoRibas-dev/llama.cpp/blob/719e022947a32afd969f72d85c3f580f0b31ccf2/tools/server/server-context.cpp#L733-L785) | `handle_last_sampled_token` currently adds either one pending token or one **linear** draft per slot and adjusts prompt bookkeeping. Reference lookahead needs its own batch and result bookkeeping. |
| [Server scheduler and verification](https://github.com/ThiagoRibas-dev/llama.cpp/blob/719e022947a32afd969f72d85c3f580f0b31ccf2/tools/server/server-context.cpp#L5385-L5502) | Existing `spec_i_batch`/`spec_draft` acceptance expects one linear chain. It cannot represent the Jacobi window plus multiple n-grams. Preserve this path unchanged while the feature is off. |
| [`common/speculative.h`](https://github.com/ThiagoRibas-dev/llama.cpp/blob/719e022947a32afd969f72d85c3f580f0b31ccf2/common/speculative.h) | Draft interface returns a linear token vector; a naive adapter is insufficient for reference lookahead's combined target batch. |
| [`common/common.cpp:2418`](https://github.com/ThiagoRibas-dev/llama.cpp/blob/719e022947a32afd969f72d85c3f580f0b31ccf2/common/common.cpp#L2418) | Context `n_seq_max` currently follows `n_parallel`. Decouple physical internal sequence capacity from the number of request slots. Audit context sizing, output limits and batch allocation at the chosen baseline. |
| `src/llama-model.cpp`, `src/llama-kv-cache-iswa.cpp`, `src/llama-kv-cache.cpp`, `src/llama-memory-hybrid*.cpp` | Memory dispatch: non-SWA pure attention uses `llama_kv_cache`; any `swa_type != LLAMA_SWA_TYPE_NONE` allocates `llama_kv_cache_iswa` (`kv_base` + `kv_swa`, where `swa_full` sets `size_swa = size_base` and `swa_keep_all = true`, while compact unified SWA sizes `size_swa = GGML_PAD(min(size_base, n_swa * n_seq_max + n_ubatch), 256)`, recycles masked cells in `find_slot`, purges `kv_swa` `seq_pos_min` in `apply_ubatch`, and supports `LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY` SWA-only snapshots); recurrent/hybrid models use `llama_memory_hybrid` or `llama_memory_hybrid_iswa`. |
| `tools/server/server-context.cpp`: `server_slot::release`, prompt caching and KV preemption | Slot cleanup, shared prefix cells and cache/preemption change assumptions compared with a standalone program. Either support and test them or gate them out for the initial milestone. |


### 2.1 Repository guidance and applicability

The source for these references is this checkout's root [AGENTS.md](AGENTS.md), read at the baseline above, together with the linked files. It explicitly says its rules apply to `ggml-org/llama.cpp` and **forks are exempt**. Therefore the following are useful fork development and upstream-compatibility guidance, not a claim that upstream PR restrictions bind this fork. If an upstream contribution is later considered, re-read the then-current upstream rules and obtain the user's approval for any proposed public action. `AGENTS.local.md` was absent in this worktree when this plan was updated; check again in the actual implementation worktree before coding, because it is local and may differ between worktrees.

| Resource | Relevant guidance for this phase | Where used |
|---|---|---|
| [AGENTS.md](AGENTS.md) and [CONTRIBUTING.md](CONTRIBUTING.md) | Search existing work before coding; keep the user in control of a large design, prefer existing mechanisms and focused changes, and follow the project's C++/naming/style guidance. The upstream document requests explicit confirmation before each commit/push/PR action and an `Assisted-by` trailer for AI-assisted commits; do not treat that upstream-only policy as a claim about this fork. No public issue or PR is authorized by this plan. | WP0, all implementation packages, review. |
| [Server development README](tools/server/README-dev.md) | Check server feature scope: basic inference and context checkpointing are in scope; model-specific API features and exposing internal model activations are not. Keep model-agnostic behavior. It describes one shared slot batch, the dedicated `server_context` thread, and HTTP/task boundaries; avoid expensive per-token work on the context thread and keep JSON handling in the HTTP layer. | WP0, WP2-WP5, performance. |
| [Server usage README](tools/server/README.md) and [speculative decoding docs](docs/speculative.md) | Check existing configuration, request behavior, speculative options and user-facing documentation conventions. Document reference lookahead accurately rather than presenting it as an existing server mode. | WP0, WP6. |
| [Lookahead example README](examples/lookahead/README.md) and [clean reference source](examples/lookahead/lookahead.cpp) | Build/run and understand the actual reference algorithm; the clean source at the chosen baseline, not the locally modified prototype, is the behavioral authority. | WP0-WP3. |
| [Build documentation](docs/build.md) | Use the documented CMake/backend build options appropriate to the selected checkout; record exact commands and flags rather than assuming generated build artifacts persist. | WP0, WP5-WP6. |
| [Server test README](tools/server/tests/README.md) and [server tests](tools/server/tests/) | Use the existing pytest harness for actual HTTP, streaming and lifecycle behavior. Its optional speculative method suite can require multiple GiB of models: inspect requirements and obtain approval before large downloads; report skipped tests. | WP3-WP5. |
| [Debugging tests](docs/development/debugging-tests.md) and [CI README](ci/README.md) | Use the repository's test discovery/debugging and local CI instructions where applicable; inspect commands first and report unavailable hardware/dependencies rather than claiming a full CI run. | WP0, WP3-WP6. |
| [Server benchmark tools](tools/server/bench/README.md) and [generation performance tips](docs/development/token_generation_performance_tips.md) | Reuse existing server benchmarking and profiling guidance where practical. Record hardware/backend, build, model and quantization; do not generalize one result. k6/data setup may require extra tooling or downloads. | WP6 and section 8. |

### 2.2 Skills to consult at the relevant gate

The root `AGENTS.md` points to [skills/](skills/). These are repository workflows, not completed work or automatic proof of correctness:

- **[code-review](skills/code-review/SKILL.md):** before implementation, read its approach, security, server, tests and general checklists; before a proposed push or PR, review the actual diff. In particular, examine resource bounds and lifetime, justify new abstractions/API surface, reuse existing infrastructure, keep `server.cpp` high-level, and assess model-agnostic scope. The skill recommends extending existing test files where appropriate: small server helpers belong in [`tests/test-server-component.cpp`](tests/test-server-component.cpp); use the costlier HTTP pytest suite for behavior that truly needs end-to-end coverage. Run applicable style/editorconfig checks; do not claim they passed until run. The skill's review output is private feedback, not authorization to post comments.
- **[slice-model](skills/slice-model/SKILL.md):** conditional tool for obtaining a small real-model fixture when needed to test shared/model-dependent behavior. Ask for model, features to retain, size budget and output location; inspect model layout, preserve each hybrid layer type and verify the slice before relying on it. A synthetic model or slice does not replace testing a full production model where that matters.
- **[test-backend-ops](skills/test-backend-ops/SKILL.md):** conditional on changes to ggml operators or backend implementations, not a required new kernel for this server-only phase. Use focused correctness/backend tests and follow [CONTRIBUTING.md](CONTRIBUTING.md) for cross-backend consistency and new-op tests if the scope changes. If no ggml op is changed, do not describe running this skill as a prerequisite already completed.

The `add-new-model`, UI and fusion-table skills are not normally applicable to this model-agnostic server port; revisit only if the actual diff expands into those areas. For an upstream submission, follow the current contribution/AI-disclosure and testing guidance separately; plan/notes files intentionally kept on the user's fork may need to be excluded from an upstream code PR without deleting the user's documents.

## 3. Reference semantics to preserve

Use `J` in this document for the reference code's n-gram-size variable `N`, to avoid confusion with the later top-N feature.

1. The example maintains a Jacobi window of width `W` across `J-1` stored levels, initialized to the token IDs `100+i` for each level, as the active branch of the clean reference specifies. Its prompt/history initialization branch is disabled. Consequently the faithful initial implementation requires a vocabulary containing all IDs through `100+W-1`; changing this rule requires an explicitly documented behavioral difference. It indexes trajectory n-grams by a key token and retains at most `G` unique `J-1`-token continuations per key using a ring.
2. A round batches the already sampled pending token, zero to `G` independent verification n-grams keyed by that token, and the Jacobi-window rows. The pending/root row is shared across the reference's sequence IDs. Preserve positions, membership lists, logits flags, row ordering, and the window/candidate offsets before optimizing them.
3. Sample the target at the currently matched prefix. Keep active only n-grams whose next token matches; on a mismatch stop following the candidate paths but retain the target's sampled token as the pending next token. Follow matching paths until none remain, a terminal condition applies, or the reference's bound is reached. Unlike the later top-N proposal, this is verification of stored trajectory n-grams.
4. Shift/update the window and n-gram pool at the same points as the example, including its special behavior after the first sampled token versus subsequent accepted tokens. Preserve deduplication and ring eviction order.
5. Commit only the owning request's evaluated path and remove speculative state. The final sampled but not-yet-evaluated token remains pending. Apply the **server's** EOS, stop-string, output-count, streaming and cancellation rules at each emitted token; do not reproduce standalone CLI printing or an output-count off-by-one merely for literal parity.

**Sampler caveat:** the reference uses `common_sampler_sample` for both target decisions and window proposals. For non-greedy sampling this can consume sampler/RNG state. Splitting out a private proposal sampler is a potentially desirable correctness change, but it is **not automatically bit-for-bit faithful**. Phase 1's first gate is greedy-only; establish exact window and accept-decision parity there. Before enabling stochastic sampling, explicitly decide whether to preserve the reference RNG behavior or adopt an independent proposal RNG with documented changed seeded sequences; test target-distribution correctness, grammar/penalty state and proposal independence. Do not claim seed-identical stochastic output or general sampler support without those tests.

## 4. Configuration, capability checks and budgets

**Proposed names only:**

```text
--lookahead-mode off|reference       # default: off
--lookahead-window W                 # reference example: 15
--lookahead-ngram-size J             # reference example: 5, includes key token
--lookahead-ngram-pool G             # reference example: 15 per key
```

Actual names and integration with `common/arg.cpp`/`common/common.h` are subject to implementation review. The original defaults describe the reference; they are **not** assumed to fit every server or be optimal. Set conservative hard ceilings and document the effective configuration at startup. Initially use startup-level configuration, not arbitrary HTTP request overrides.

### Startup checks

- Require `W >= 1`, `J >= 3`, `G >= 1` for the initial reference port. Although two-token n-grams seem plausible, the reference batch loop supplies no last-level window output rows for `J=2`; do not enable it without defining and testing changed semantics. Check every product and sum for integer overflow before allocation.
- Require `--parallel 1` for the first milestone, a supported pure non-SWA causal target (`llama_kv_cache`, `swa_type == LLAMA_SWA_TYPE_NONE`), unified KV, a supported host-sampling path, and sufficient context/batch/output capacity. Require other speculative methods disabled. Gate `llama_kv_cache_iswa`, `llama_memory_hybrid`, and `llama_memory_hybrid_iswa` closed until their respective `WP5` checks pass (note that passing `--swa-full` still constructs `llama_kv_cache_iswa` and therefore remains gated until `WP5.A` enables it explicitly). For unsupported model/backend/configuration, choose one deterministic policy: startup error where incompatibility is known; per-request visible fallback or rejection where only the request reveals it. Never silently run an untested path.
- Keep **request slot count** and **internal sequence-ID capacity** separate. With one slot the standalone reference needs IDs equivalent to `W+G+1` in its dedicated context. Reserve W Jacobi IDs and G verification IDs in addition to the owning slot; audit any additional reserved IDs imposed by the selected context implementation (including `llama_kv_cache_iswa` unified `size_swa = GGML_PAD(min(size_base, n_swa * n_seq_max + n_ubatch), 256)`, where inflating `n_seq_max` to `1 + W + G` scales compact SWA allocation by `1 + W + G` unless decoupled). Never borrow IDs from another request slot. `--parallel` remains the count of request slots.
- The example's worst-case round contains `1 + (W-1) + W*(J-2) + G*(J-1) = (W+G)*(J-1)` input rows. Its requested logits rows are at most `1 + G*(J-1) + W`, assuming the exact reference layout. For the example defaults these are **120 input rows** and **76 logits rows**, respectively. The actual server integration must count real rows and reserve per-row membership capacity up to the size of `seq_id_all`, not just batch tokens. Check `n_batch`, `n_ubatch`, `n_outputs_max`, maximum membership per row, memory allocations, and how batch splitting treats coupled sequences. Treat the entire round as an indivisible verification unit initially; if a backend cannot process it safely, reject or fall back before mutation.
- The dense reference pool holds approximately `vocab_size * G * (J-1) * sizeof(llama_token)` bytes, excluding indexing/metadata and allocator overhead. The helper now bounds estimated state, worst-case one-plan payload and one verifier candidate copy, including the token pool, index arrays and plan vectors; it is not a hard cap on allocator overhead, concurrent plans, KV/logits, or process-wide allocations. The server must additionally enforce aggregate allocation budgets and handle allocation failure before mutating request state. Use checked arithmetic. Do not switch to sparse storage until a test proves identical pool ordering, deduplication and eviction behavior.
- Reserve KV cells and position space for the lookahead window and verification paths, plus any prompt-cache constraints. Static startup estimates are not sufficient: check remaining per-request context and actual availability each round. An ordinary decode fallback must not partially update the window, sampler, prompt tokens or KV.

The first implementation may require the whole experimental server to have one slot. Later expansion to ordinary concurrent slots and then multiple lookahead sessions requires a separate sequence-ID allocator, scheduler budget and isolation tests; merely increasing `--parallel` is not that expansion.

## 5. Proposed components and interfaces

The following are proposed boundaries, not claims about existing classes or exact filenames.

### 5.1 Per-request reference session

Create a small `lookahead_reference_session` with ownership tied to the server slot/request epoch:

```text
begin(prompt_tokens, config, owned_seq_ids)
plan_round(pending_token, base_position, available_budgets) -> round_plan | fallback
consume_outputs(round_plan, target_logits, target_sampler, stop_policy) -> decision
commit(decision, memory_adapter) -> success | failure
reset(reason)
```

Session state: Jacobi token levels and previous level; per-key n-gram pool including counts/heads; owned lookahead and verification IDs; per-round n-gram tokens, active flags, per-row logits mappings and selected-path ID; committed/pending position; and metrics. `plan_round` produces an explicit, validated row plan rather than relying on unreviewed arithmetic embedded in server scheduling. Session must not hold references to a task or sampler after slot release. Add RAII cleanup and an epoch check to prevent stale IDs from being reused across requests.

Factor algorithmic state transitions into a testable helper, preferably under `common/`, and put server lifecycle/scheduling integration under `tools/server/`. Keep exact ownership and helper naming flexible until the baseline is confirmed. Avoid coupling the reference session to the linear-only `common_speculative_draft` API; reuse shared sampler and batch/memory primitives where they actually fit.

### 5.2 Server integration

- Add a distinct `reference` path in the existing slot update loop: after normal prompt processing and the first target sample, reserve internal resources and ask the session for one combined reference round.
- Allocate a batch that can hold each row's complete sequence-membership list. Confirm whether `server_batch`/`common_batch` constructors and `add` overloads support the required membership count. Do not assume changing `n_seq_max` alone changes per-row storage.
- Preserve all logits until consumption: map **logical reference rows** to actual batch/ubatch outputs. Existing server code remaps `spec_i_batch` around sub-batches and handles preemption; implement an equivalent validated mapping for lookahead. First gate on one whole compatible round so no unsupported split can invalidate rows.
- After `llama_process`/decode, pass the selected target logits through the **existing server sampler** and normal `process_token` machinery. Prevent the ordinary single-token sampler and existing linear-speculative sampler from also processing lookahead rows. Each emitted token enters the server's prompt, sampler, counters, stop handling and stream exactly once.
- Maintain evaluated tokens versus pending sampled token explicitly, consistent with the baseline server's `slot.sampled` and prompt bookkeeping. Verify context positions after full match, no match, stop, and rollback.
- Disable coexistence with prompt sharing, preemption, context shifting, adapter changes and prompt-cache reuse for the first milestone unless their interactions are proven. Gating must not disable ordinary requests when lookahead is off. Later add each feature with targeted tests.

### 5.3 Request isolation and cleanup

Standalone operations such as `llama_memory_seq_rm(mem, -1, ...)` and `llama_memory_seq_keep` affect more than one sequence. They **must not** be used as a server cleanup recipe. Track all session-owned IDs, use slot-scoped removal/copy with verified semantics, preserve other request slots and shared prompt cells, and check failures.

Before output is streamed, ensure the accepted decisions and target state can be committed safely; document how errors are handled once bytes are published. On EOS, token budget, stop string, cancellation, disconnect, decode error, KV exhaustion, context reset, or server shutdown: invalidate the session, remove all owned temporary memberships/state, reset pool/window and release IDs. A cleanup failure must not return a contaminated slot to the pool.

## 6. Ordered work packages and gates

Each package is an independent reviewable commit or small commit series; do not jump to later features until its exit checks pass.

### WP0 - confirm baseline and establish controls

1. Confirm target base commit and create a clean worktree; preserve the uncommitted prototype separately. Recheck `AGENTS.local.md`, relevant existing work, and the guidance and skills in sections 2.1-2.2. Inventory existing build/test dependencies and use the repository's own build instructions.
2. Build the **clean** standalone lookahead and server for CPU. Run a normal server completion with a known small, compatible GGUF. Record exact commit, build flags, model SHA-256, sampler settings and prompt tokens. Existing synthetic models are only candidates until their architecture/tokenizer compatibility is validated.
3. Record normal server tests and the reference example's greedy output/acceptance trace under fixed conditions. Instrument a test-only trace if needed: window inputs, position and membership lists, generated logits-row indices, pool insert/evict, target samples and accepted path. Never make logging private prompts a default production behavior.

**Gate:** reproducible baseline commands, working ordinary server and clean reference example. A prior unmodified example build alone is not this gate.

### WP1 - isolate and test reference state transitions

1. Extract or carefully mirror reference data structures and update order in a helper without touching server behavior. Keep `W/J/G` configurable within validated bounds.
2. Unit-test startup/prompt initialization, empty pool, duplicate detection, ring wraparound and eviction, sampled-window update for `v=0` versus later accepted positions, and mapping from logical positions to batch rows.
3. Prefer existing component test files and harnesses where they fit (see the code-review skill); add a new test file only when justified. Add a differential harness against the clean reference at identical greedy inputs; either share the extracted helper with the example after proving equivalence or compare traces from separate runs. Do not quietly repair behavior in one path without recording the difference.

**Gate:** identical logical greedy trace for multiple prompts/rounds under deterministic controlled settings, except documented server-specific stop/count handling.

### WP2 - reserve internal sequences and construct reference batches

1. Add opt-in configuration validation and a separate internal sequence capacity in context creation without changing request-slot count. Trace all dependent sizes: KV mode, per-row membership lists, batch/logits allocation, `n_ctx` and output capacity. With feature off, preserve existing values and behavior.
2. Implement the row-plan builder and owned ID mapping. Test the batch against hand-checked diagrams and reference trace, including root shared by all owned IDs and correct candidate/lookahead positions.
3. Implement server-safe initialization from the owning slot's committed prefix and cleanup; prove a fallback happens before mutation on insufficient capacity. Initially enforce one slot and one whole supported batch/ubatch.

**Gate:** backend batch execution succeeds, row/membership/position trace matches the reference, and no global sequence cleanup is used. Off-mode regression tests pass.

### WP3 - sample, commit and stream

1. Integrate one reference round into the slot scheduler. Filter active verification n-grams using target decisions and use the correct logits row for each matched prefix.
2. Track the accepted evaluated path and final pending token. Commit only owned state; update server prompt tokens, sampler and counters exactly once. Apply normal server EOS, output limit, stop-string, stream and cancellation handling at every emitted token.
3. Compare greedy output and intermediate traces with the standalone reference. Compare to ordinary server decoding from the same prompt and sampling settings; investigate all differences at the first divergent position. Run a serial/batched numerical control so floating-point effects are measured rather than used to excuse an unexplained error.
4. Add injected failures before/after decode and during cleanup, and prove that fallback/retry neither duplicates streamed tokens nor leaks state.

**Gate:** matching greedy reference behavior and correct server semantics for supported models, including zero-match, partial-match, full-match and early-stop rounds. Off-mode and existing linear-speculation regressions pass.

### WP4 - capability, lifecycle and bounded fallback

1. Cover validation for all unsupported parameters and server tasks; return actionable errors/fallback reason counters. Confirm no unbounded allocation from W/J/G, vocabulary size, batch dimensions or context length.
2. Exercise slot release/reuse with two unrelated prompts sequentially, prompt reset, immediate and mid-round cancellation, restart, output limits, and simulated capacity/decode errors. Verify state from request A cannot influence request B.
3. Test prompt reuse/cache, context shift, preemption, adapters, grammars, non-greedy sampling and multimodal requests only when implementing each explicitly; otherwise assert the gate or safe fallback. Add concurrent ordinary-slot isolation before lifting the single-slot restriction.

**Gate:** no stale branch state, no hidden fallback after irreversible mutation, and clear supported/unsupported matrix.

### WP5 - SWA/ISWA and hybrid/recurrent memory feasibility (co-equal gated tracks)

Treat sliding-window attention (`llama_kv_cache_iswa`) and hybrid/recurrent state (`llama_memory_hybrid`) at the same level of priority and rigor. Either track may ship an explicit fail-closed gate where a tier or backend fails parity or budget checks, and `llama_memory_hybrid_iswa` requires **both** tracks to pass.

#### WP5.A - SWA / ISWA cache feasibility and parity (`llama_kv_cache_iswa`)

1. **SWA baseline and tier controls:** Select at least one causal `LLAMA_SWA_TYPE_STANDARD` `llama_kv_cache_iswa` GGUF (and, where available, a `LLAMA_SWA_TYPE_CHUNKED` fixture; keep non-causal `LLAMA_SWA_TYPE_SYMMETRIC` excluded). Record ordinary server decoding and existing linear-speculation controls under both `--swa-full` (`swa_keep_all = true`) and default compact SWA (`swa_full = false`), exercising prompt/generation positions both `< n_swa` and well past `n_swa` and `size_swa` (ring wrap-around).
2. **Tier 1 (`--swa-full` / `swa_keep_all = true`) bring-up and serial-oracle parity:** Extend `llama_get_lookahead_kv_cells` and `llama_lookahead_context_supported` to accept `llama_kv_cache_iswa` when causal `swa_type` is `STANDARD` or `CHUNKED`, `kv_base` satisfies existing non-SWA single-stream/unshifted/non-shared invariants, and `kv_swa` has `swa_keep_all == true`, reporting `min(free_cells(kv_base), free_cells(kv_swa))` and requiring explicit `--swa-full` at startup (failing closed with an actionable error when omitted). Run `test-lookahead-serial` and `test-lookahead-rounds` past `pos > n_swa` (and on `CHUNKED` fixtures) to prove that `set_input_attn_mask_impl` (`ubatch->seq_id[i][0]` query indexing and `seq_idxs` `p0 + n_swa + 32 >= seq_pos_min[seq_id]` mask reuse) and `get_kv_rows_slices` match token-by-token serial logits row-for-row across coupled Jacobi/candidate memberships, and verify lossless `server_lookahead_sequences` `commit`, `abort`, and sequential-request reuse without checkpoints.
3. **Tier 2 (`swa_full = false` compact ring) empirical feasibility study:** Quantify unified `size_swa` inflation (`(1 + W + G) * n_swa + n_ubatch` vs `size_base`) versus slot-decoupled `size_swa`, measure post-wrap (`pos >= size_swa`) coupled logit parity, `find_slot` `seq_pos_max(s) + 1 == round_start` boundary behavior, `kv_swa->seq_pos_min` advancement under `apply_ubatch`, and `LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY` `O(n_swa)` checkpoint size and latency. Keep compact SWA (`swa_full = false`) gated closed in Phase 1 and schedule its four coupled invariants together in the posterior follow-up phase (`WP-SWA-Tier2` below).
4. **Fail-closed policy:** Ship Tier 1 (`--swa-full`) only for verified causal `STANDARD`/`CHUNKED` pure-attention `llama_kv_cache_iswa` models; keep compact SWA (`swa_full = false`), non-causal `SYMMETRIC` SWA, draft/assistant block-uniform SWA (`LLM_ARCH_DFLASH`), and `llama_memory_hybrid_iswa` visibly gated at startup.

#### WP5.B - Hybrid / recurrent checkpoint feasibility (`llama_memory_hybrid`)

1. Establish a hybrid **linear-speculation control** on the selected baseline: test model, checkpoint capability, rejected-suffix restore/replay and ordinary decoding parity. Account for per-round speculative checkpoints separately from longer-lived prompt checkpoints.
2. Build a serial oracle for the reference's candidate and Jacobi histories by restoring a pre-round checkpoint and evaluating the corresponding linear histories. Check attention KV, recurrent and convolution state, row positions and next-token logits after accepted-path replay. Use the oracle to test visibility of reference window rows, not just n-gram verifier chains.
3. Investigate whether independently initialized recurrent sequences can be submitted together in a batch. Explicitly test copying/restoring to distinct internal IDs, shared-root membership, coupled batch splitting and per-sequence state. Compare every row to the serial oracle and perturb sibling sequences. Batched independent chains may duplicate prefixes; they are not equivalent to shared-prefix recurrent tree execution.
4. Only enable a hybrid configuration when the **entire reference round**, including coupled Jacobi updates, produces correct results and isolated cleanup on the chosen backend/model. Restore and replay the selected accepted path if needed, preserving already-selected sampler decisions and not streaming twice. Otherwise fall back or reject with a visible reason. Measure checkpoint bytes, transfers and replay cost. For `llama_memory_hybrid_iswa` models, require both `WP5.A` (starting with `swa_full = true`) and `WP5.B` before enabling.

**Gate:** capability matrix and documented evidence across both `WP5.A` (SWA/ISWA) and `WP5.B` (hybrid/recurrent); an explicit fail-closed gate for unsupported tiers (e.g. compact ring SWA, coupled Jacobi on hybrid/recurrent models) is required for Phase 1 release. **Completed outcome (`WP5.B`):** `test-lookahead-hybrid` verified linear `PARTIAL_ONLY` checkpoint/replay, coupled Mode 1 `split_equal` shattering (`18` sequential ubatches on `120`-row `15/5/15` = `31.6x-44.1x` Q4_0 1-token latency and up to `9.59x` recurrent-state inflation at `n_seq_max = 31` -> Coupled Mode 1 permanently gated closed at GGUF preflight before `n_seq_capacity` inflation), and single-ubatch uncoupled `K x J` independent chains (`1` ubatch across `hybrid`, `hybrid_iswa`, and `recurrent`, `0.0` Q4_0 sibling-perturbation drift, owner-pinned zero-checkpoint abort/commit, and the `rs_idx[seq_id]` materialization rule before `seq_cp` when `rs_replay == false`), scheduling server integration of uncoupled hybrid/recurrent chains as posterior `WP-Hybrid-Chains` alongside multi-branch/draft modes.

### WP6 - comparison and documentation

1. Run the benchmark matrix in section 8 using the same build/settings and report both gains and losses.
2. Document CLI and server response behavior, settings, model/backend scope, capacity requirements, fallback reasons, known differences from the standalone example and reproduction steps. Do not expose metrics by default if they risk logging prompt content.
3. Review the complete diff against the applicable security, design, server, tests and general checklists in the code-review skill; record actually-run and skipped style, test and CI checks. If later preparing an upstream contribution, separately check current upstream scope, issue/PR and AI-disclosure guidance.
4. Review readiness for posterior phases: Phase 1 remains greedy reference lookahead on pure-attention (`llama_kv_cache` and Tier 1 `--swa-full` `llama_kv_cache_iswa`). Once `WP6` closes Phase 1, posterior work proceeds in dependency order:
   - **`Stage 2A` - Bounded shared-prefix tree verifier** (greedy parity first on append-only pure attention + Tier 1 `--swa-full`);
   - **`Stage 2B` - Stochastic sampling (`temperature > 0`) + zero-clone raw-logit proposal fast path** (pulled ahead of the top-N generators so both Mode 1 and Stage 2A trees inherit lossless multi-seed stochastic target sampling and zero-RNG raw-logit proposals before tuning top-N trees);
   - **`Stage 3` (reordered) - `Mode 3: window-topn`** (simpler position-window top-N generator first, validating the full tree + stochastic pipeline end-to-end without 2D trajectory alignment state);
   - **`Stage 4` (reordered) - `Mode 2: trajectory-topn`** (Jacobi trajectory candidate harvesting/alignment layered onto the proven tree + stochastic stack);
   - **Memory-class & concurrency expansions:** compact-ring SWA (`Stage 5C` / `WP-SWA-Tier2` below), uncoupled `1 + K` hybrid/recurrent chain verification (`WP-Hybrid-Chains` below, reusing top-K candidate paths and `Stage 2B` stochastic sampling), and `--parallel > 1` concurrency (`Stage 6`).

**Gate:** correctness first, bounded resource use, transparent limitations, reproducible real-server results, feature off by default.

### Posterior follow-up phase - `WP-Hybrid-Chains` (uncoupled `K x J` chain verification for hybrid & recurrent models)

Because `WP5.B` proved that Coupled Mode 1 (`reference` / `pure`) shatters `120`-row `15/5/15` rounds into `18` sequential forward passes (`31.6x-44.1x` Q4_0 1-token decode cost; `20.6x-24.1x` on synthetic F32) and inflates matrix-valued recurrent state up to `9.59x` at `n_seq_max = 31`, Coupled Mode 1 remains permanently excluded on recurrent and hybrid models. Posterior draft/n-gram/top-N chain modes (`draft_only`, `draft_plus_lookahead` chain fallback, or top-N flattened chains) should instead integrate the empirically validated **owner-pinned single-ubatch `K x J` chain verifier**:

1. **Bounded `1 + K` sequence budget (`K = 2..4`, `J = 3..5`):** Size internal sequence capacity to `1 + K` instead of `1 + W + G` (`144.3 MiB` vs `645.2 MiB` on `Qwen3.5-0.8B` at `n_ctx = 4096`; `+0.31 MiB` on `LFM2-350M`), emitting `K` equal-length uncoupled chains (`n_seq_id == 1`) on temporary sequences `1..K` so `llama_sbatch::split_equal` executes all `K x J` tokens in **1 single ubatch** across `llama_memory_hybrid`, `llama_memory_hybrid_iswa`, and `llama_memory_recurrent`.
2. **Owner-pinned (`seq 0` untouched) zero-checkpoint abort & full-accept commit:** Keep owner `seq 0` untouched at `round_start - 1` during candidate decode (`seq_cp(0, 1..K)`). On `0` accepted tokens (`seq_rm(1..K)`) or full `J` accepted tokens (`seq_rm(0)` + `seq_cp(selected, 0)` + `seq_rm(1..K)`), commit in `O(1)` with **zero `PARTIAL_ONLY` checkpoint serialization and zero replay**.
3. **Two-tier partial acceptance (`1 <= m < J`) and `rs_idx` invariant:**
   - When `llama_n_rs_seq(ctx) >= J - 1` and `(n_swa == 0 || swa_full)`: roll back in-place via `llama_memory_seq_rm(mem, selected, round_start + m, -1)`. **Mandatory invariant (`src/llama-memory-recurrent.cpp:256, 324`):** on `rs_replay == false` architectures (`LFM2`, `LFM3`, `Nemotron-H`), `seq_rm` records a lazy rollback index in `rs_idx[selected]` keyed by `seq_id` rather than on the cell, so either extend `llama_memory_recurrent::seq_cp(src, dst)` to copy `rs_idx[dst] = rs_idx[src]` (clearing `rs_idx` on `rm_all`) or decode the continuation token on `selected` before `seq_cp(selected, 0)`.
   - Otherwise (`n_rs_seq == 0` like `Granite-Hybrid` / `Mamba-2`, or compact `llama_memory_hybrid_iswa` without `--swa-full`): `seq_rm(1..K)` and replay `[acc_0..acc_{m-1}, bonus]` in one `(m + 1)`-token ubatch onto clean `seq 0` without needing per-round state serialization.

### Posterior follow-up phase - `WP-SWA-Tier2` (compact-ring SWA `swa_full = false` coupled 4-part enablement)

Compact SWA (`swa_full = false`) is intentionally kept gated closed in Phase 1 (`WP5.A`) because its four runtime/sizing mechanisms are mutually dependent and **must be implemented and verified together as a single atomic follow-up work package** after Phase 1 (`WP5.A` Tier 1 + `WP5.B` + `WP6`):

1. **Slot-decoupled `size_swa` allocation (`src/llama-kv-cache-iswa.cpp:74`):** Size unified compact `kv_swa` from active request-slot concurrency (`n_parallel`) plus bounded speculative round headroom (`max_round_rows` / `n_ubatch`) instead of multiplying `n_swa` by internal `n_seq_max` (`1 + W + G`). Without this change, `size_swa` already saturates at `size_base` whenever `n_ctx_seq <= (1 + W + G) * n_swa + n_ubatch` (e.g. up to `16,384` on `n_swa = 512` and `131,072` on `n_swa = 4096`), eliminating compact-ring memory savings in common contexts.
2. **Masked-recyclable `kv_swa` preflight (`src/llama-context.cpp`, `src/llama-kv-cache.cpp`):** Keep `kv_base` on physical empty cells while updating `kv_swa` preflight to count `empty_cells + masked_recyclable_cells` (cells where every attached sequence `s` satisfies `is_masked_swa(n_swa, swa_type, pos_cell, cells.seq_pos_max(s) + 1)`) or run a non-mutating `prepare()` dry-run. Without this change, `free_swa` drops to `0` at `pos >= size_swa` and disables lookahead for the rest of generation.
3. **Split `kv_base` / `kv_swa` lease-floor invariants (`tools/server/server-lookahead-sequences.h:42, 74, 96`):** Validate `kv_base->seq_pos_min(owner) == owner_base_min_` (strict append-only prompt origin) separately from `kv_swa->seq_pos_min(owner)` (`owner_swa_min_ <= kv_swa_min <= round_start - n_swa + 1` for `STANDARD`, or `(round_start / n_swa) * n_swa` for `CHUNKED`). Without this change, `apply_ubatch` purging recycled masked prefix cells advances `llama_kv_cache_iswa::seq_pos_min(owner)` and triggers false prefix-loss quarantine on the first post-wrap round.
4. **Single-ubatch atomicity lock and compact-SWA `do_checkpoint` / LCP slot-reuse integration (`tools/server/server-context.cpp:1507, 5128`):** Enforce `n_ubatch >= round_rows` as a hard invariant whenever compact SWA is active (ensuring `find_slot` evaluates `seq_pos_max(s) + 1 == round_start` once before `apply_ubatch` so active-window cells `[round_start - n_swa + 1, round_start - 1]` are never overwritten, or pair multi-ubatch execution with `LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY` `O(n_swa)` checkpoints), and verify end-to-end compatibility with `llama-server` compact-SWA prompt checkpoints (`do_checkpoint`, `n_swa > 0`) and LCP prefix reuse across sequential requests.

**Posterior gate (`WP-SWA-Tier2`):** All four items land together with post-wrap (`pos > size_swa`) C++, router, and HTTP/SSE parity tests across 0-accepted, partial-accepted, full-accepted, mid-round abort, and sequential LCP slot-reuse cases on both `STANDARD` and `CHUNKED` SWA models before relaxing `--swa-full` in `llama_lookahead_context_supported()` / `server_context::load_model()`.

## 7. Test matrix

| Area | Required cases and pass conditions |
|---|---|
| Reference trajectory | Identical fixed-input greedy window states, candidate selection, pool contents/evictions and accept lengths against the clean example. Include initialization, repeated n-grams and ring wrap. |
| Batch/mask | Correct root membership, every lookahead and verifier row's sequence IDs and positions; no sibling or unrelated-slot visibility. Compare a row to serial evaluation; change a rejected candidate and show no influence on the selected row within an independently measured numerical tolerance. |
| Token lifecycle | No-match, partial and full matches; pending versus evaluated token; EOS on first/accepted/bonus token; exact requested max output; stop strings spanning token boundaries; streaming ordering and no duplicate emission. |
| Memory/isolation | Request A then B in same slot; reset, cancellation, exception, insufficient KV/output capacity, repeated fallback and shutdown. No owned ID or state survives release; unrelated slot unaffected when concurrency is later enabled. |
| Config/bounds | Minimum and maximum W/J/G, integer overflow, pool-memory cap, too-small `n_batch`/`n_ubatch`, logits-output limits, prompt at context boundary and invalid option combinations. |
| Sampling | Phase-1 gate is greedy host sampling. Stochastic, penalties, grammar, backend sampling and RNG state require separate tests and explicit enablement. Compare distributions over many seeds, not only one output. |
| SWA / ISWA | Separate Tier 1 (`--swa-full` / `swa_keep_all = true`) and Tier 2 (`swa_full = false` compact ring) tests on real `llama_kv_cache_iswa` models (`STANDARD` and, where enabled, `CHUNKED`). Verify coupled multi-membership SWA mask/slice parity (`seq_id[i][0]`, `seq_idxs`, `get_kv_rows_slices`) against serial histories past `pos > n_swa`; `min(free(kv_base), free(kv_swa))` preflight for Tier 1; and post-wrap (`pos >= size_swa`) recyclable preflight, `kv_swa` `seq_pos_min` purge handling, `round_start + 1 - n_swa` boundary rollback, and `LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY` checkpoint recovery (if used) for Tier 2. |
| Hybrid / recurrent | `test-lookahead-hybrid` across `llama_memory_hybrid` (`qwen35`, `granitehybrid`, real `LFM2-350M-Q4_0`, real `Qwen3.5-0.8B-Q4_0`), `llama_memory_hybrid_iswa` (`lfm2`/`lfm3` compact + `--swa-full`), and pure `llama_memory_recurrent` (`mamba2`), plus `test-lookahead-server-context` GGUF-preflight fail-closed tests before `n_seq_capacity` inflation: verify `PARTIAL_ONLY` checkpoint constant-size scaling & replay, coupled `split_equal` ubatch shattering, single-ubatch `K x J` uncoupled chain parity, sibling-perturbation invariance, `rs_rollback` (`rs_replay` vs sequence-keyed `rs_idx`), and post-wrap compact `hybrid_iswa` recovery. |
| Backend/model | At least CPU and the intended accelerator on known supported pure non-SWA causal attention models (`llama_kv_cache`). SWA/ISWA only after `WP5.A`; hybrid/recurrent only after `WP5.B` (`Coupled Mode 1` permanently gated closed; uncoupled `K x J` chains via posterior `WP-Hybrid-Chains`), with restore/replay and sibling isolation; `llama_memory_hybrid_iswa` only after both; no universal architecture claim. |
| Off/regression | Ordinary text completions, existing linear speculative paths, prompt handling and existing server tests remain unchanged when disabled. |

A functional test should also exercise the actual HTTP endpoint and stream, not only a standalone helper. Document exact commands once the new flags exist; do not present speculative flag names above as runnable today.

## 8. Performance experiment

Benchmark ordinary decoding and reference lookahead using the **same server build**, model hash and quantization, context and KV options, sampler settings, prompt tokenization, prompt corpus, output limits and hardware. Start with one client because that is the initial supported configuration. Include short/long contexts and code, prose, structured and repetitive workloads. Warm up and run repeated, interleaved trials; report distributions, not a single best run.

Capture:

- end-to-end latency, TTFT, decode tokens/s, inter-token latency and total generated tokens;
- lookahead target rounds, input/logits rows, candidate pool occupancy, proposals matched, accepted depth and fallbacks;
- time in target decode, sampling, window/pool work, KV copy/cleanup and checkpoint/replay;
- host/device peak memory, KV use, logits bytes transferred and failures.

Sweep W/J/G subject to hard limits and record actual evaluated rows. For SWA/ISWA feasibility (`WP5.A`), measure `kv_base` and `kv_swa` memory breakdown (`--swa-full` vs compact unified `size_swa` with `n_seq_max = 1 + W + G` vs branch-decoupled `size_swa`), decode/mask latency both below and past `n_swa` and `size_swa`, and `LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY` SWA checkpoint bytes/restore time where applicable. For hybrid feasibility (`WP5.B`), additionally measure per-sequence state copies, checkpoint/restore time and bytes, repeated prefix work, replay, and compare serial and batched-chain approaches where valid. Higher acceptance does not prove speedup. Avoid comparing acceptance alone when numerical differences cause outputs to diverge; include fixed-prefix or teacher-forced diagnostics.

## 9. Main risks and mitigations

1. **Faithful versus safe sampler behavior.** Reference window sampling can advance RNG; first ship/test greedy, then specify and statistically validate stochastic behavior.
2. **Capacity hidden behind `--parallel`.** Allocate separate internal IDs, per-row memberships and logits budgets; one server slot still needs many model-context sequences.
3. **SWA / ISWA cache is not ordinary non-SWA KV.** Every `swa_type != LLAMA_SWA_TYPE_NONE` model uses `llama_kv_cache_iswa`. In compact mode (`swa_full = false`), unified `n_seq_max = 1 + W + G` inflates `size_swa` by `1 + W + G`, post-wrap `kv_swa` reports zero physically empty cells, `apply_ubatch` advances `kv_swa->seq_pos_min` (breaking naive append-only `owner_min_` lease checks), and multi-ubatch splits or lagging shared-prefix slots can evict or pin boundary SWA cells. Mitigate via `WP5.A`: separate checkpoint-free Tier 1 (`--swa-full` / `swa_keep_all = true`) from Tier 2 (compact ring), and validate multi-sequence SWA masking and ring wrap-around against a serial oracle before lifting gates.
4. **Hybrid state is not ordinary KV.** Use the checkpoint plan in `WP5.B`; do not assume copying sequence tags clones recurrent/conv state or that one checkpoint implements a tree graph, and gate `llama_memory_hybrid_iswa` behind both `WP5.A` and `WP5.B`.
5. **Server-side cross-request state leakage.** Per-request ownership, explicit cleanup, failure injection and slot-reuse tests are release blockers. Never use global sequence keep/remove from the standalone example.
6. **Batch splitting and row mapping.** Start with whole-round single-ubatch compatibility checks, compare logical row plans and logits against serial/reference, and only relax when tested.
7. **Algorithmic equivalence diluted by premature changes.** Preserve exact Jacobi update order and pooled n-gram verifier first; defer top-N and tree sharing.
8. **Performance regressions even when correct.** Include proposal/sampling/KV overhead and real server workload; ship opt-in and publish negative results.

## 10. Completion checklist

- [x] Implementation baseline explicitly chosen; clean worktree; original local prototype untouched or separately archived.
- [x] Relevant root/local guidance and the sections 2.1-2.2 resources checked; applicable code-review findings and skipped checks recorded.
- [x] CPU server and clean standalone reference built and baseline traces recorded.
- [x] Reference state and round-plan tests pass, including ring eviction and row/membership mapping.
- [x] Separate slot/internal sequence capacity and all relevant hard limits verified.
- [x] Reference mode runs through server scheduler, sampler, stop handling, prompt bookkeeping and streaming (validated on CPU pure non-SWA causal attention).
- [x] Greedy target/reference parity and ordinary-server correctness demonstrated on supported CPU pure non-SWA models, with first-divergence analysis (`ggml-cpu` Flash Attention `M >= 64` tiling).
- [x] Slot cleanup, cancellation, sleep/wake quarantine, error/fallback and isolation tests pass on CPU; feature-off paths unchanged.
- [x] SWA / ISWA capability (`WP5.A`) completed on CPU: Tier 1 (`--swa-full` / `swa_keep_all = true`) shipped and verified past `pos > n_swa` (`STANDARD` and `CHUNKED`); Tier 2 (`swa_full = false` compact ring) empirically quantified, kept gated closed in Phase 1, and documented as an atomic 4-part posterior follow-up (`WP-SWA-Tier2`).
- [x] Hybrid / recurrent capability (`WP5.B`, plus `llama_memory_hybrid_iswa` intersection) completed on CPU: `test-lookahead-hybrid` verified `PARTIAL_ONLY` checkpoint/replay, coupled Mode 1 `split_equal` shattering (`18` ubatches on `120`-row `15/5/15` = `31.6x-44.1x` Q4_0 1-token cost and up to `9.59x` state inflation -> Coupled Mode 1 permanently gated closed at GGUF preflight before `n_seq_capacity` inflation), and single-ubatch uncoupled `K x J` chain parity/isolation across `hybrid`, `hybrid_iswa` (`swa_full = false|true`), and `recurrent` (`WP-Hybrid-Chains` documented for posterior chain modes).
- [ ] GPU accelerator validation and section 8 benchmark matrix results and limitations published (`WP6`); no speedup assumed.
- [x] No top-N/tree behavior represented as implemented.
