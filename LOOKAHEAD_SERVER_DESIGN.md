# Design: three lookahead modes for llama-server

**Status:** architectural design and source review; Phase 1 (`reference` mode on single-slot pure non-SWA causal attention) is implemented on CPU (see [LOOKAHEAD_PHASE1_IMPLEMENTATION_PLAN.md](LOOKAHEAD_PHASE1_IMPLEMENTATION_PLAN.md) and [LOOKAHEAD_PHASE1_PROGRESS.md](LOOKAHEAD_PHASE1_PROGRESS.md)), while Modes 2-3, SWA/ISWA, hybrid/recurrent caches, concurrency, and GPU performance claims remain gated follow-up stages.
**Research cutoff:** 3 December 2026, Sao Paulo time.
**Scope:** opt-in Jacobi lookahead and two bounded top-N tree modes, with ordinary decoding as the control.

## 1. Executive decision

Build, in order:

1. **Reference lookahead:** port the fork's existing Jacobi window, trajectory n-gram pool, and multi-candidate verification faithfully into `llama-server`.
2. **Trajectory top-N:** retain multiple candidates from the existing Jacobi trajectories, form position-wise proposal sets, and verify a bounded tree.
3. **Position-window top-N:** use a simpler window of future-position guesses, produce position-wise proposal sets, and use the *same* bounded tree verifier.

All are experimental and off by default. Compare all three to ordinary server decoding and, optionally, the server's existing linear n-gram speculation. Do not presume a speedup: these approaches deliberately spend additional target-model compute and memory to reduce sequential target steps.

The most important architectural constraint is that `--parallel` counts **request slots**, not disposable tree branches. Branch IDs must be allocated separately inside the model context and isolated from every live request. Checking `N <= --parallel` alone neither guarantees that those IDs are available nor accounts for the potentially much larger tree. Preserve `--parallel` as the concurrency limit; expose a separate internal branch budget.

### Revision and evidence caveat

The existing local experimental branch is based on `719e022947a32afd969f72d85c3f580f0b31ccf2`, whose Git commit timestamp is **31 December 2026**. That is later than the research cutoff. It is not treated as a representation of the fork as of today. For reproducible line references this document instead uses fork commit [`5fe8319bd73670e70f1ca373366e95abd6af2180`](https://github.com/ThiagoRibas-dev/llama.cpp/commit/5fe8319bd73670e70f1ca373366e95abd6af2180), the last first-parent `master` commit found at the cutoff. The checked-out example and speculative API are identical to this reference in the files compared; `tools/server/server-context.cpp` differs substantially. **Before implementation, explicitly choose the intended baseline and redo the server-specific audit against it; do not transplant the line numbers blindly.**

The existing uncommitted standalone edits and planner are incomplete experiments; the post-edit build was interrupted. They are not a server port or evidence of correctness. This design does not modify them.

## 2. Terminology and observable behavior

Avoid overloading the reference's `N`:

| Symbol | Meaning |
|---|---|
| `W` | Jacobi window width in the original example. |
| `J` | Reference n-gram size, called `N` in the example. Its default is 5 **including the key token**, so it stores four following tokens. |
| `G` | Maximum stored/verifiable n-grams per key token in the reference. |
| `N` | User-requested number of candidates retained at each future position in modes 2 and 3. |
| `Y` | Number of future proposal positions in modes 2 and 3. |
| `B_nodes`, `B_paths` | Independently configured hard limits on verified nodes and live internal branch sequences. |

For candidate sets `C1 ... CY`, `|Ci| <= N`, the intended proposal space is the Cartesian product `C1 x ... x CY`: at most `N^Y` chains, **not permutations**. Example: `N=2, Y=5` produces up to 32 distinct length-five chains and, if all tokens are distinct and every chain is retained, `2+4+8+16+32=62` proposal nodes, excluding the common pending-root row. Duplicate tokens reduce this count. The builder must not enumerate an unbounded product before applying limits.

A candidate set at a later position comes from a guessed Jacobi/window context. Recombining it with another prefix does **not** turn it into that prefix's actual conditional top-N distribution. It is a heuristic proposal. Correctness comes from scoring the resulting node with its actual parent path and sampling the target distribution, not from claiming the proposal scores are exact probabilities.

## 3. What the fork already does

### 3.1 Original standalone lookahead

At the pinned revision, [`examples/lookahead/lookahead.cpp`](https://github.com/ThiagoRibas-dev/llama.cpp/blob/5fe8319bd73670e70f1ca373366e95abd6af2180/examples/lookahead/lookahead.cpp):

- [Lines 24-38](https://github.com/ThiagoRibas-dev/llama.cpp/blob/5fe8319bd73670e70f1ca373366e95abd6af2180/examples/lookahead/lookahead.cpp#L24-L38): a vocabulary-indexed, per-key ring buffer stores at most `G` distinct `J-1`-token continuations.
- [Lines 52-60](https://github.com/ThiagoRibas-dev/llama.cpp/blob/5fe8319bd73670e70f1ca373366e95abd6af2180/examples/lookahead/lookahead.cpp#L52-L60): hardcoded `W=15, J=5, G=15`; context configured for `W+G+1` sequences and unified KV. Those are example defaults, not recommended production defaults.
- [Lines 185-263](https://github.com/ThiagoRibas-dev/llama.cpp/blob/5fe8319bd73670e70f1ca373366e95abd6af2180/examples/lookahead/lookahead.cpp#L185-L263): one target batch combines the pending token, independently tagged verification n-grams, and a multi-sequence Jacobi window. Sequence memberships realize the intended visibility pattern.
- [Lines 268-333](https://github.com/ThiagoRibas-dev/llama.cpp/blob/5fe8319bd73670e70f1ca373366e95abd6af2180/examples/lookahead/lookahead.cpp#L268-L333): sample the target at the current matched prefix, accept the sampled token, eliminate nonmatching n-grams and continue while one remains. These are not independently sampled proposed paths.
- [Lines 356-435](https://github.com/ThiagoRibas-dev/llama.cpp/blob/5fe8319bd73670e70f1ca373366e95abd6af2180/examples/lookahead/lookahead.cpp#L356-L435): shift the Jacobi history; sample **one** token for each new window output; form, deduplicate and retain observed trajectory n-grams. Thus top-N retention is new behavior, not a configuration of the example.
- [Lines 444-456](https://github.com/ThiagoRibas-dev/llama.cpp/blob/5fe8319bd73670e70f1ca373366e95abd6af2180/examples/lookahead/lookahead.cpp#L444-L456): globally trim/keep/copy sequences in a standalone single-request context. **Never copy `seq_rm(mem, -1, ...)` or `seq_keep` into a concurrent server** without a proven isolation layer: these operations can affect other requests.

A faithful port means matching the reference's window update order, pool indexing/ring policy, verification semantics and initialization for equivalent supported settings. It does **not** mean reproducing unsafe global cleanup or silently inheriting standalone output-limit quirks. Document and test every intentional difference.

### 3.2 Existing server and draft interface

At the pinned revision:

- [`common/speculative.h:56-96`](https://github.com/ThiagoRibas-dev/llama.cpp/blob/5fe8319bd73670e70f1ca373366e95abd6af2180/common/speculative.h#L56-L96) returns a **linear** `llama_tokens` result, with optional per-token draft distributions. It has no parent array, branch rows, or accepted-node path.
- [`server-context.cpp:631-675`](https://github.com/ThiagoRibas-dev/llama.cpp/blob/5fe8319bd73670e70f1ca373366e95abd6af2180/tools/server/server-context.cpp#L631-L675) builds a slot's pending-token-plus-linear-draft batch. The server calls the shared speculative drafter around [lines 3830-3970](https://github.com/ThiagoRibas-dev/llama.cpp/blob/5fe8319bd73670e70f1ca373366e95abd6af2180/tools/server/server-context.cpp#L3830-L3970).
- [Lines 4890-4990](https://github.com/ThiagoRibas-dev/llama.cpp/blob/5fe8319bd73670e70f1ca373366e95abd6af2180/tools/server/server-context.cpp#L4890-L4990) expect `spec_i_batch.size() == n_draft + 1`, run linear match or probabilistic-rejection logic, and use checkpoint/replay where required. Tree rows cannot simply be pushed into this vector and handed to the existing linear verifier.
- [`common/common.cpp:1749`](https://github.com/ThiagoRibas-dev/llama.cpp/blob/5fe8319bd73670e70f1ca373366e95abd6af2180/common/common.cpp#L1749) sets context `n_seq_max` from `params.n_parallel`; server initialization creates that many slots. Decouple internal sequence capacity from slot count before branching.
- [`examples/speculative/speculative.cpp`](https://github.com/ThiagoRibas-dev/llama.cpp/blob/5fe8319bd73670e70f1ca373366e95abd6af2180/examples/speculative/speculative.cpp#L530-L630) illustrates shared-prefix sequence tagging and batched target branches. It is a useful **mechanical reference**, not a drop-in server verifier or proof that all samplers, memory types and concurrent cases work.

## 4. Proposed mode contracts

### Mode 1 - `reference`

Retain the original two-dimensional window, n-gram ring, and combined lookahead/verification batch. Initially restrict to one active lookahead request on a pure non-SWA causal attention model (`llama_kv_cache` with `swa_type == LLAMA_SWA_TYPE_NONE`), with explicit capability checks, then expand along the two co-equal memory tracks in section 6.3 (hybrid/recurrent) and section 6.4 (sliding-window attention / ISWA). Preserve normal server slot behavior for all other requests. Port sampling and state transitions first, without changing the algorithm to a shared trie; this supplies the requested reference comparison. For deterministic replay tests, control initialization and use a private proposal RNG rather than process-global `rand()`; record this as an implementation difference where necessary.

Reference staging must account for W lookahead sequence IDs, up to G verification IDs, batch rows, output rows, KV and context positions. `J`, `W`, and `G` should be configurable but bounded. Pool storage should be per request/session, not shared between unrelated users; the dense `vocab x G x (J-1)` layout may be large and should be budgeted or replaced by a bounded sparse map only after reference equivalence is demonstrated.

### Mode 2 - `trajectory-topn`

Use the same Jacobi update and retain the `N` highest-scoring **unique token IDs** from each selected Jacobi output row. For the first experiment, define candidate sets at each of the next `Y` relative positions from an explicitly documented alignment of trajectory observations to the current pending root. Keep per-position observations with their original guessed-context/position metadata, clear or age them when the committed prefix advances, and compare an identical workload against mode 1. An optional bounded aggregation across recent trajectory rows can be evaluated later; specify aggregation and eviction before claiming equivalence.

Candidate ranking for the first implementation: raw finite target logits from the guessed-context row, descending with token-ID tie break. This is a **proposal heuristic**, not the final server sampler and not a probability suitable for rejection sampling. N can be larger than the surviving nonduplicate set. Do not mutate the live sampler, grammar or RNG merely to collect candidates. If logits for a desired row are unavailable, truncate/fallback and count the event.

### Mode 3 - `window-topn`

Construct a simple length-`Y` guessed future window, initialized deterministically from recent committed tokens or another documented fixed rule. For each round, evaluate known placeholder tokens under a causal guessed window, extract raw-logit top-N at the corresponding future positions, then advance or refresh the window as the committed prefix changes. This is still a **Jacobi-style guessed-context window**, but without the reference trajectory n-gram pool and its trajectory-harvesting policy. It does not predict unknown tokens in parallel from nothing.

Specify the exact row-to-position mapping with a test fixture before coding. Discard stale window entries after context shifts, changes to adapters, prompt-cache restore or request reuse. Window setup and refresh costs are included in benchmarks. If a context needs `Y` guessed positions that cannot be constructed with the active backend's memory interface, fall back to ordinary decoding.

### Shared integration choices

The combined reference batch and the two tree generators have different lifecycle needs. Prefer a small server-facing `lookahead_session` per slot with explicit `begin/prepare/consume/commit/reset` and an optional proposal-tree result. Reuse the existing scheduling, token streaming, stop handling, prompt accounting and sampler; add a tree-aware verification interface rather than masquerading a tree as `spec_draft`. Mode 1 may initially retain its reference verifier; modes 2-3 share one tree verifier. Do not activate an independent draft model or n-gram speculator simultaneously in the first version; reject incompatible options explicitly.

## 5. Shared tree representation and verification

### 5.1 Planner

A node contains `token`, `parent_index`, `depth`, target batch-row index, and its assigned path memberships. The root is the already sampled pending token that will be evaluated in this round; depth-one nodes are proposals predicted from that root. A node's logits predict its **children**, not itself. Store a unique child per `(parent, token)`. Each tree node must be evaluated before using its output logits to choose the next token.

Use a bounded, deterministic breadth-first or best-first expansion and score only as a *ranking heuristic*. Expand parent-first, prune before allocation, use overflow-safe arithmetic and reserve room for the pending root. Leaf/sequence count and shared-node count are different resources; use explicit limits on both. Expose pruning counters. An admissible first policy is depth-first spine plus alternatives ranked by score, provided the ordering is documented and reproducible; breadth-first and best-first can be benchmarked later. Stop-token candidates are terminal and must not receive descendants.

### 5.2 Visibility, positions and batch mapping

For node `v`, attention may see the request's committed prefix and the nodes on `root -> v`, including `v` itself; it must not see siblings, cousins, future descendants, or any other request. Position is `root_position + depth(v)`. All ancestor nodes shared by multiple paths get the corresponding path sequence memberships. A CPU logical mask fixture should verify the exact ancestry relation independently of model output.

**Initial option:** derive the mask from `llama_batch` multi-sequence IDs and unified KV, as illustrated by [upstream #3624](https://github.com/ggml-org/llama.cpp/pull/3624), rather than immediately writing custom kernels. This is a design hypothesis, not a guarantee that every backend, attention variant, microbatch split, sliding window or model supports it. In `llama_kv_cache`, `set_input_attn_mask_impl` keys each query token's visibility by its *first* sequence ID (`ubatch->seq_id[i][0]`), reuses prior mask columns outside `p0 + n_swa + 32 >= seq_pos_min[seq_id]`, and pairs with `get_kv_rows_slices` for SWA row-range pruning: every ancestor cell on `root -> v` must carry `v`'s `seq_id[i][0]`, and no sibling or unrelated branch may carry that ID at a position `<= pos(v)`. Verify the actual fork's `common_batch` allocation supports the required `n_seq_id` per row; increase both sequence capacity and per-row membership capacity. Do not allow a split to lose ancestors, row mappings, SWA boundary protection (section 6.4), or logits; initially require the whole speculative unit to fit in a supported single batch/ubatch or fall back. A custom explicit tree mask/parent-aware graph is a later optimization with substantially greater backend scope.

### 5.3 Exact target-sample-and-follow policy

For initial exact sampling, **do not use draft-q acceptance ratios** for deterministic top-N lists. Proposal ranks are not proposal sampling probabilities. Given correctly computed target logits for each true prefix:

```text
node = pending_root
loop:
    t = target_sampler.sample(logits[node], live accepted-prefix state)
    target_sampler.accept(t)            # exactly once; maintain normal server semantics
    emit t, subject to normal stop, EOS, and token-limit handling
    if stopped: break
    child = node.find_child(t)
    if child is absent: break           # t is the pending token for the next round
    node = child                        # already evaluated with its true ancestry
```

If the sampled token matches an evaluated child, the next iteration uses that child's logits. If no child matches, the sampled token is still emitted and becomes the next pending token. At a leaf, sampling once produces the normal bonus token. Keep the distinction between **emitted** and **already evaluated / committed to KV**: the final sampled token is pending until decoded next round, unless the request ends. Do not sample or emit a bonus after EOS, a stop condition or the requested output limit.

Why this is distribution-preserving in the ideal arithmetic model: at every visited prefix the token is drawn from the same configured target sampler; the tree changes only whether the following logits were computed in advance. Induct over emitted tokens. This assumes correct prefix-specific logits, the complete target sampler/grammar/repetition state, identical stopping rules, no RNG consumed by proposal creation, and correct context/KV. Floating-point batching can change logits, ties and kernel selection; exact mathematical distribution is not the same as guaranteed byte-identical seeded output on all hardware. The [batch-invariance draft #32081](https://github.com/ggml-org/llama.cpp/pull/32081) specifically identifies this issue.

Use the live sampler only for the actually traversed path. For proposal sampling or temporary grammar evaluation use a fully independent clone with its own RNG/state, or raw logits. Check cloning semantics for every supported stateful sampler, grammar, penalties, reasoning budget and backend sampler. Initially disable unsupported sampling features with an explicit reason or fall back before mutating state; add them only after parity tests. Existing `common_sampler_sample_and_accept_n` handles a chain; write and test tree traversal separately. Do not claim equivalence to rejection-sampling policies, synthetic acceptance, or top-logprob APIs until implemented and tested.

## 6. Memory, concurrency and failure handling

### 6.1 Resource reservation

At context creation separate `request_slots = --parallel` from `internal_seq_capacity`. Reserve a fixed range or allocator-managed pool with unique ownership `(slot, generation epoch)`. Potential design: `n_seq_max = request_slots + total_internal_seq_budget`, with per-active-request quotas and fair reservation. A node can belong to many leaf sequences, so also bound row-membership storage. `N <= --parallel` is neither required nor sufficient: `N` is per-position width; `--parallel` is request concurrency; the planner must satisfy actual `B_paths`, `B_nodes`, KV, batch, output-logits and memory limits. For a user's preference, a *separate optional policy* may cap N by an explicitly configured branch budget, but never by reusing other slots.

Validate `N >= 1`, `Y >= 1`, vocab bounds, W/J/G ranges, and numeric products with checked arithmetic. Check context remaining, requested output remaining, `n_batch`, microbatch constraints, `n_outputs_max`, per-row sequence memberships, physical KV capacity and estimated logits memory (`rows x vocab x bytes`). Configure hard process-wide ceilings and request-level quotas; no unbounded `N^Y` allocation. A reservation failure falls back before any irreversible mutation. Log effective tree size and fallback reasons without logging private prompt content.

### 6.2 Atomic state lifecycle

1. Reserve IDs and budget; checkpoint necessary target/sampler state before speculative mutation.
2. Copy/tag the committed prefix into owned branch IDs; stage root and descendants; verify no other slot is referenced.
3. Decode and traverse; commit accepted path and normal sampler/stream state exactly once.
4. Remove rejected and temporary owned sequence memberships; copy/retain the winning path only with slot-scoped operations. Keep the final sampled but unevaluated token pending.
5. Release all branch IDs on success, no-match, error, cancellation, timeout, EOS, stop string, context shift, adapter change, prompt-cache save/restore and slot reset. Zero/clear per-request pool/window metadata. If cleanup fails, invalidate the slot/context rather than returning it to the pool.

Only publish tokens after the relevant state is safely committed, or define an explicit rollback/error strategy for already streamed tokens. Test cancellation and partial writes at each transition. Distinguish the server's normal prompt cache from temporary speculative state; never persist internal branches as user prompt data.

The unmerged [ik_llama.cpp #2610](https://github.com/ikawrakow/ik_llama.cpp/pull/2610) is a particularly relevant warning: a reviewer reported that a second request could see stale prior-request context until branch sequences were cleared. It is a different fork, not proof of a bug here, but makes cross-request isolation a release blocker.

### 6.3 Hybrid/recurrent models: checkpoints and batched chain verification

**Decision:** checkpoint-and-replay is the initial correctness foundation for hybrid/recurrent support, subject to capability tests. It is not necessary to assume a separate target forward call for every candidate path. First investigate whether this fork can evaluate multiple **independent linear branch sequences in one batch** from correctly initialized recurrent states. This differs from a shared-prefix, parent-aware tree graph and may duplicate shared-prefix computation and recurrent state.

**What existing linear speculation does (source fact).** The pinned server [batches the pending token followed by the linear draft](https://github.com/ThiagoRibas-dev/llama.cpp/blob/5fe8319bd73670e70f1ca373366e95abd6af2180/tools/server/server-context.cpp#L661-L676), then uses target outputs to select an accepted prefix. If the context requires it, it [takes a speculative target checkpoint](https://github.com/ThiagoRibas-dev/llama.cpp/blob/5fe8319bd73670e70f1ca373366e95abd6af2180/tools/server/server-context.cpp#L3938-L3950). On partial acceptance it can [restore the checkpoint, restore sampler state, and arrange replay of the accepted decisions](https://github.com/ThiagoRibas-dev/llama.cpp/blob/5fe8319bd73670e70f1ca373366e95abd6af2180/tools/server/server-context.cpp#L4938-L4971). Its bounded recurrent-snapshot path can avoid a full checkpoint for drafts within supported limits; longer drafts can use checkpoint recovery. The target processes a linear chain in a batch while maintaining its recurrent dependencies. If the whole draft is accepted, partial-rejection recovery may not be needed. A speculative per-round checkpoint is distinct in purpose and lifetime from a longer-lived prompt/context-cache checkpoint; verify exactly which state each saves.

**Why a tree is different.** A checkpoint supplies a known initial state and makes recovery possible, but it does not by itself make a single recurrent state simultaneously follow two different parent paths. Each evaluated branch must start with the state of its actual parent and maintain isolated attention KV **and** recurrent/conv state. Token rows from siblings cannot simply be appended to the existing linear draft batch.

**First hybrid milestone - batched independent chains (proposal; unverified):**

1. Save the request's pre-verification target checkpoint and the sampler/other state required for failure recovery. Reserve distinct, slot-owned internal sequence IDs and budget for each retained path.
2. For each bounded candidate chain, initialize an independent sequence from the same correct starting state using a supported sequence copy or checkpoint restore. If the API cannot safely initialize state for a distinct sequence ID, do not assume it can: test the behavior or use the serial fallback. Flatten each chain in parent-first order, duplicating shared-prefix tokens/state as needed, and submit multiple chains together **only if the hybrid memory implementation and batch splitter support independent recurrent sequences correctly**.
3. Capture and map each target logits row to its precise chain and prefix, then apply the shared target-sample-and-follow traversal. Equivalent prefixes duplicated across chains must agree within the independently measured batching tolerance; sibling and cross-request isolation must hold. The proposal stage must not consume live target sampler RNG.
4. Commit exactly one accepted path. Initially prefer restore of the original checkpoint followed by replay of the already-selected accepted inputs to establish correct recurrent and attention state. Preserve the original decisions and sampler/RNG state; do not resample or emit tokens twice. An accepted final sampled token that has not been evaluated stays pending. An implementation may skip replay on a verified all-accepted path only when it has safely retained or promoted the corresponding final branch state.
5. Clear all temporary branch state and release owned IDs on success, cancellation, fallback and failure. Test with another active request and slot reuse before enabling concurrency. Include checkpoint, clone, restore, duplicated-chain decoding and replay costs in timing and memory accounting.

The checkpoint-only design is a correctness strategy, **not evidence that batched hybrid branches are already supported**. Test actual sequence-copy/checkpoint semantics, per-sequence recurrent and convolution state, attention KV, microbatch splitting, scheduler behavior, and backend/model compatibility. If independent paths cannot be safely batched, evaluate them serially from the restored checkpoint as a correctness/reference path where feasible, or fall back to ordinary decoding. Both may lose performance. Mode 1's coupled Jacobi batch also needs separate hybrid capability and parity tests; successful linear speculation alone does not prove its multi-sequence window is valid.

**Later optimization - shared-prefix parent-aware trees.** Evaluate each distinct prefix once and explicitly supply each recurrent node's parent state or snapshot. This could eliminate duplicated chain work but requires suitable model/backend operations and accepted-path state selection; neither ordinary checkpointing nor the existing linear verifier establishes that capability.

[Upstream #19493](https://github.com/ggml-org/llama.cpp/pull/19493) discusses checkpoint plus shorter replay for partial rejection; [draft #28118](https://github.com/ggml-org/llama.cpp/pull/28118) reports substantial checkpoint transfer costs and a fragmentation caveat. These are other contributors' reports, not guarantees for this fork.

**Stage 5B (`WP5.B`) empirical findings and architectural decision (verified on synthetic F32 `qwen35`, `granitehybrid`, `lfm2`, `lfm3`, `mamba2` and real `LFM2-350M-Q4_0` + `Qwen3.5-0.8B-Q4_0`):**

1. **Permanent exclusion of Coupled Mode 1 (`reference` / `pure`) on recurrent and hybrid models, enforced before `n_seq_capacity` inflation:**
   - **Pure recurrent (`llama_memory_recurrent`, e.g. `mamba2`):** `llama_sbatch::split_equal` hard-rejects any batch row with `n_seq_id > 1` (`sequential split is not supported when there are coupled sequences`).
   - **Hybrid (`llama_memory_hybrid` / `llama_memory_hybrid_iswa`, e.g. `qwen35`, `granitehybrid`, `lfm2`, `lfm3`):** Although `llama_memory_hybrid::init_batch` routes coupled batches through `split_equal` with exact causal isolation (`max_abs_logit_diff = 0.0` on Q4_0 and `<= 4.62e-7` on F32 against a serial oracle), `split_equal` requires homogeneous sequence sets and equal sequence lengths per ubatch, **shattering every coupled Mode 1 round into 18 sequential forward passes** at default `W=15, J=5, G=15` (`120` rows with all `15` candidates seeded). Empirically, one full `120`-row `15/5/15` round costs **31.6x** a single-token decode on `LFM2-350M-Q4_0` (`1,239.7 ms` vs `39.2 ms`) and **44.1x** on `Qwen3.5-0.8B-Q4_0` (`4,155.6 ms` vs `94.2 ms`), guaranteeing a **> 6.3x-8.8x throughput regression even at 100% `J = 5` oracle acceptance**.
   - **Matrix-valued recurrent memory explosion at `n_seq_max = 31`:** While short-conv hybrids (`LFM2-350M`) hold only `80.3 KiB`/sequence of recurrent state (`48.1 MiB -> 50.4 MiB` at `n_ctx = 4096` from `seq = 1` to `31`), matrix-state hybrids (`Qwen3.5-0.8B` Gated DeltaNet: `19.27 MiB`/sequence) balloon from **`67.3 MiB` (`seq = 1`) to `645.2 MiB` (`seq = 31`, `9.59x`)** on a `0.8B` model alone. Both router GGUF preflight (`resolve_slot_context_length` via `common_gguf_info`) and `server_prepare_lookahead_params` / `server_context::load_model` therefore fail closed **before** mutating `params`, inflating `n_seq_capacity`, or loading weights (also gating encoder/encoder-decoder, diffusion, draft, and decision models pre-load).
2. **Validated single-ubatch viability of Uncoupled Independent Chains (`K` disjoint chains of length `J` on temporary sequences `1..K`, owner `seq 0` pinned at `round_start - 1`) for posterior n-gram/draft chain verification:**
   - Submitting `K` equal-length uncoupled chains (`n_seq_id == 1` per row, e.g. `K = 4, J = 4` -> `16` rows) executes in **exactly 1 ubatch** across **all three** memory classes (`llama_memory_hybrid`, `llama_memory_hybrid_iswa`, and pure `llama_memory_recurrent`), with **zero sibling-perturbation leakage** (`0.0` Q4_0 GEMM-vs-GEMM diff; `<= 1.49e-7` F32 serial parity) at `3.53x-3.54x` CPU 1-token latency on Q4_0 (`1.16x-1.53x` on synthetic F32 and expected in bandwidth-bound GPU regimes) while capping state allocation to `1 + K` sequences (`48.4 MiB` on `LFM2-350M`, `144.3 MiB` vs `645.2 MiB` on `Qwen3.5-0.8B`).
   - **Owner-pinned (`seq 0` untouched) zero-checkpoint abort & two-tier partial commit:** Because `seq 0` stays untouched at `round_start - 1` while candidates decode on `1..K`, both `0`-accepted abort (`seq_rm(1..K)`) and full `J`-accepted promotion (`seq_rm(0)` + `seq_cp(selected, 0)`) require **zero checkpoint serialization and zero replay (`0.00 ms`)** on every recurrent/hybrid model, avoiding `~6.0 ms` (`~40 MiB` round-trip memcpy) per round on `Qwen3.5-0.8B`. On partial acceptance (`1 <= m < J` tokens):
     - **Fast path (`n_rs_seq >= J - 1` and `(n_swa == 0 || swa_full)` - e.g. `Qwen3.5` `rs_replay`, non-SWA `LFM2`, `LFM3 --swa-full`):** Direct in-place `llama_memory_seq_rm(mem, selected, round_start + m, -1)` requires zero checkpoint restore. **Critical `llama_memory_recurrent` invariant discovered in `WP5.B`:** when `rs_replay == false` (`LFM2`, `LFM3`, `Nemotron-H`), `llama_memory_recurrent::seq_rm` records a lazy rollback index in `rs_idx[selected]` keyed by `seq_id`, which `llama_memory_recurrent::seq_cp(selected, 0)` does **not** copy (`src/llama-memory-recurrent.cpp:256, 324`). A chain verifier must either materialize `rs_idx[selected]` by decoding the next token on `selected` before `seq_cp(selected, 0)`, or extend `llama_memory_recurrent::seq_cp(src, dst)` to propagate `rs_idx`.
     - **Universal fallback (`n_rs_seq == 0` such as `Granite-Hybrid` / `Mamba-2`, or compact `llama_memory_hybrid_iswa` without `--swa-full`):** Drop `1..K` and replay the `m` accepted tokens (+ bonus) in a single `(m + 1)`-token ubatch onto the untouched owner `seq 0` - still requiring zero `PARTIAL_ONLY` state serialization (`LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY` remains verified and constant-size in `n_ctx` on non-SWA hybrids - `80.3 KiB` / `91 us` on `LFM2-350M`, `19.27 MiB` / `5.99 ms` on `Qwen3.5-0.8B` - if single-sequence `K = 1` in-place speculation on `seq 0` is ever used).

### 6.4 Sliding-window attention (SWA / ISWA) models: full-cache vs compact ring

**Decision:** treat sliding-window attention (`llama_kv_cache_iswa`) as a first-class architectural track at the **same priority level as hybrid/recurrent support (section 6.3)**, split into two explicitly gated tiers: **Tier 1 (`--swa-full` / non-evicting SWA)** as a near-term checkpoint-free path and **Tier 2 (compact evicting ring SWA)** for ultra-long contexts.

**Why SWA has co-equal importance - and different mechanics from section 6.3.** A large share of modern dense and MoE causal models (`gemma2`, `gemma3`, `gemma3n`, `gemma4`, `openai-moe` / GPT-OSS, `cohere2` / `cohere2moe`, `phi3`, `olmo2`, `exaone4`, `step35`, `granite-swa`, Mistral SWA with `LLAMA_SWA_TYPE_STANDARD`, and `llama4` with `LLAMA_SWA_TYPE_CHUNKED`) have no recurrent state at all, yet set `hparams.swa_type != LLAMA_SWA_TYPE_NONE`. In `llama_model::create_memory_attn`, every such model allocates `llama_kv_cache_iswa` - pairing a non-SWA `kv_base` (`size_base = n_ctx_seq`) for global-attention layers with an SWA `kv_swa` (`size_swa`, `n_swa`, `swa_type`) for local-window layers - even when `--swa-full` is passed. Models combining recurrent/SSM layers with SWA layers (e.g. `lfm2`, `gemma4` variants) allocate `llama_memory_hybrid_iswa`, sitting at the intersection of section 6.3 and section 6.4. Non-causal `LLAMA_SWA_TYPE_SYMMETRIC` encoders remain out of scope.

Unlike recurrent state in section 6.3, SWA layers still store positional KV cells indexed by `(pos, seq_id_set)` and enforce locality via `llama_hparams::is_masked_swa(n_swa, swa_type, p0, p1)` inside `set_input_attn_mask_impl` and `get_kv_rows_slices`. Consequently, **SWA preserves shared-prefix multi-sequence visibility without duplicating candidate chains** - both in Mode 1's coupled Jacobi/verification batch and in Modes 2-3's shared-prefix tree verifier. The engineering boundary is instead governed by cell recycling, ring sizing, and lease/preflight invariants:

**Tier 1 - Full-size non-evicting SWA (`--swa-full` / `swa_keep_all = true`):**

1. **Lossless `seq_cp` / `seq_rm` without checkpoints:** When `swa_full = true`, `llama_kv_cache_iswa` sizes `kv_swa` to `size_base = n_ctx_seq` and sets `kv_swa->set_swa_keep_all(true)`. `llama_kv_cache::find_slot` disables SWA masked-cell recycling (`!swa_keep_all`), while `set_input_attn_mask_impl` and `get_kv_rows_slices` preserve the exact `LLAMA_SWA_TYPE_STANDARD` (`p1 - p0 >= n_swa`) or `LLAMA_SWA_TYPE_CHUNKED` (`p0 < (p1 / n_swa) * n_swa`) attention mask. No committed prefix cell is ever overwritten during a speculative round, `llama_kv_cache_iswa::seq_pos_min` remains stable, and sequence-scoped `seq_cp` / `seq_rm` rollback across `kv_base` and `kv_swa` requires no `spec_ckpt` snapshots.
2. **Near-zero memory delta under unified `n_seq_max`:** `llama_kv_cache_iswa` sizes compact unified SWA to `size_swa = GGML_PAD(min(size_base, n_swa * (unified ? n_seq_max : 1) + n_ubatch), 256)`. Because lookahead sets `unified = true` and expands `n_seq_max = request_slots + internal_seq_budget` (e.g. `31` at Mode 1 defaults `W=15, G=15`, or `slots + B_paths` in Modes 2-3), compact unified SWA *already* clamps `size_swa` to `size_base` whenever `n_ctx_seq <= n_seq_max * n_swa + n_ubatch` (e.g. up to ~32k-128k context for `n_swa = 1024..4096`). Tier 1 therefore costs zero additional KV memory in common single-slot regimes and also matches `llama-server`'s existing requirement of `--swa-full` for multi-slot prompt sharing when `n_swa > 0`.
3. **Admission and parity gates:** Extend the context snapshot/capability check (`llama_get_lookahead_kv_cells` / `llama_lookahead_context_supported` on the implementation branch) to accept `llama_kv_cache_iswa` when causal `swa_type` is `STANDARD` or `CHUNKED`, `kv_base` satisfies non-SWA single-stream invariants, and `kv_swa` has `swa_keep_all == true` (reporting `min(free_cells(kv_base), free_cells(kv_swa))`). Require explicit `--swa-full` at startup (failing closed with an actionable error when omitted so full-SWA KV growth at long contexts is always opt-in). Verify row-for-row logit parity against a serial token-by-token oracle past `pos > n_swa` and across `CHUNKED` boundaries to validate `ubatch->seq_id[i][0]` query lookup, `seq_idxs` (`p0 + n_swa + 32 >= seq_pos_min[seq_id]`) mask reuse, and `get_kv_rows_slices` pruning for coupled multi-membership rows.

**Tier 2 - Compact evicting ring SWA (`swa_full = false`, `size_swa < size_base`):**

1. **Decouple `size_swa` from internal branch sequences:** Multiplying `n_swa` by `n_seq_max` treats disposable speculative sequences as independent full-window user slots, inflating `size_swa` by `1 + W + G` or `1 + B_paths` even though all internal branches share the owning slot's prefix via `seq_cp` and add at most one round's speculative rows (`<= n_ubatch`). Preserving compact SWA memory savings at long `n_ctx_seq` requires sizing `size_swa` from active request-slot capacity plus the bounded speculative row budget rather than raw `n_seq_max`.
2. **SWA-recyclable preflight or non-mutating `prepare()` dry-run:** Once `pos >= size_swa`, `kv_swa` has zero physically empty cells (`cells.get_used() == cells.size()`); `find_slot` instead recycles cells where `is_masked_swa(n_swa, swa_type, pos_cell, cells.seq_pos_max(s) + 1)` holds for *every* sequence `s` in `cells.seq_get_all(idx)`. Empty-cell preflight alone will falsely reject every post-wrap round; preflight must either count empty plus SWA-recyclable cells under the post-`acquire` shared `seq_set` or validate placement through a non-mutating `prepare()` pass.
3. **Split `kv_base` and `kv_swa` lease-bound invariants:** When `apply_ubatch` overwrites recycled SWA cells, it purges `[seq_pos_min(s), seq_pos_max_rm[s]]` from `kv_swa` so `kv_swa` maintains contiguous `[pos_min, pos_max]` membership. Because `llama_kv_cache_iswa::seq_pos_min` delegates to `kv_swa`, `seq_pos_min(owner)` advances on ring wrap while `kv_base->seq_pos_min(owner)` stays at the prompt origin. Sequence-lease `commit` and `abort` checks must validate `kv_base` append-only bounds separately from `kv_swa`'s sliding window floor rather than treating an advancing `kv_swa->seq_pos_min` as prefix corruption.
4. **Eviction-safe rollback, single-ubatch atomicity, and `do_checkpoint` / `LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY` integration:** In a strict **single-ubatch** round (`n_ubatch >= batch_rows`) where `acquire` copies the prefix up to `round_start - 1` onto all round sequences before `find_slot` runs, `find_slot` tests `is_masked_swa(..., pos_cell, cells.seq_pos_max(s) + 1)` - i.e., `round_start` - once across all sharing sequences before `apply_ubatch` mutates `seq_pos_max`. Consequently, active-window cells `[round_start - n_swa + 1, round_start - 1]` (or the active chunk for `CHUNKED`) are never recycled during a single-ubatch round, even by depth `J - 1` rows or on 0-accepted/aborted rounds. However, if a round ever splits across multiple ubatches (`apply_ubatch` on ubatch 0 advances `seq_pos_max` to `>= round_start`, letting ubatch 1 test `>= round_start + 1` and overwrite the boundary cell `round_start + 1 - n_swa` needed on abort), if concurrent slots share prefix cells at lagging positions, or when `llama-server` enables compact-SWA prompt checkpoints (`n_swa > 0`, `do_checkpoint` using `LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY` `O(n_swa)` snapshots) and LCP prefix reuse across sequential requests, compact SWA must enforce strict single-ubatch atomicity (or per-round `PARTIAL_ONLY` checkpoint recovery) and validate end-to-end slot-checkpoint compatibility.

**Coupled 4-part enablement rule (posterior follow-up phase):** Compact SWA (`swa_full = false`) must remain gated closed until **all four Tier 2 pieces land together atomically** in a dedicated posterior follow-up phase (`Stage 5C` below). Partial delivery is either ineffective or broken: shipping (2)+(3)+(4) without (1) yields zero memory savings whenever `n_ctx_seq <= n_seq_max * n_swa + n_ubatch`; shipping (1) without (2) disables lookahead as soon as `pos >= size_swa` (`free_swa == 0`); shipping (1)+(2) without (3) falsely quarantines the context on the first post-wrap round when `kv_swa->seq_pos_min` advances; and shipping (1)+(2)+(3) without (4) leaves multi-ubatch boundary cells and compact-SWA `do_checkpoint` / LCP slot reuse unguarded.

**Intersection - Hybrid + SWA (`llama_memory_hybrid_iswa`):** Architectures combining recurrent/conv layers with SWA attention layers require **both** section 6.3 and section 6.4 gates to pass. Bring them up with `swa_full = true` plus section 6.3 recurrent checkpoints first so SWA ring recycling cannot confound recurrent replay verification.

Model-agnostic means no model-specific draft head or training is assumed; it does **not** mean every architecture supports branch state copies or rollback. Bring up pure non-SWA attention (`llama_kv_cache`) first, then enable the parallel SWA/ISWA (section 6.4) and hybrid/recurrent (section 6.3) tracks only after architecture- and backend-specific gates pass. Likewise, gate multimodal inputs, embeddings, non-causal/diffusion models, special positional encodings, quantized KV, prompt-cache reuse, context shifting, LoRA switching, backend sampling, and simultaneous speculation until their exact semantics are tested. Safe default: ordinary decoding with a visible reason, not silent output corruption.

## 7. Proposed interface (names, not existing flags)

```text
--lookahead-mode off|reference|trajectory-topn|window-topn    # default off
--lookahead-window W
--lookahead-ngram-size J
--lookahead-ngram-pool G
--lookahead-top-n N
--lookahead-depth Y
--lookahead-max-nodes B_nodes
--lookahead-max-paths B_paths
--lookahead-max-active-requests R
```

Treat these as **proposed spellings**, not usable commands. Server startup should print effective limits, supported cache mode, max speculative concurrency and disabled combinations. Per-request overrides, if added, may only lower startup limits. Initial defaults for experimental mode should be conservative, e.g. `N=2, Y=3` with a much smaller bounded node/path budget than the full Cartesian product; validate through benchmarks rather than presenting these as optimal.

On invalid configuration, fail startup with an actionable error. At runtime, distinguish `unsupported`, `budget_exhausted`, `ubatch_split`, `insufficient_kv`, `missing_logits`, `cleanup_failed` and ordinary no-match; count each. Reservation and fallback must not advance the target sampler or contaminate another request.

## 8. Implementation stages and acceptance gates

**Stage 0 - baseline and harness.** Select the actual implementation commit; preserve the existing uncommitted experiments separately. Build unmodified server and example, record build flags and model hashes. Verify synthetic fixtures before using them. Establish baseline ordinary decode, slot lifecycle and existing speculative regression suites. No changes to normal behavior when mode is off.

**Stage 1 - faithful single-request port.** Extract/reference Jacobi state and n-gram logic; reserve owned internal sequences; adapt to server pending-token and stop semantics. Compare intermediate window rows, pool entries, selected n-grams, accept lengths and token output to the standalone reference under controlled greedy settings. Test multiple rounds, no match, full match, duplicates, EOS and prompt lengths. Require ordinary decode comparison and demonstrate server cleanup. This stage is not complete merely because the original example builds.

**Stage 2 - bounded shared tree verifier.** Add planner and internal-sequence ownership; verify known hand-constructed trees without the new generators. Test the ancestry mask, logits row mapping and accepted-path commit. Instrument rejected-sibling perturbation: changing a sibling or its descendants must not affect the accepted path beyond an independently measured normal batch-numerics tolerance. Compare endpoint and the **next token after commit** against serial replay. Test all-miss, all-match, root-only, duplicate siblings, noncontiguous winning rows, leaf bonus and stop handling.

**Stage 3 - trajectory top-N.** Add raw-logit collection and alignment, bounded candidate sets and tree generation. Unit-test `N=2, Y=5` full enumeration (32 paths/62 nodes where no pruning and no duplicates), pruning before allocation, deterministic ordering, score ties, overflow, top-N=1, `Y=1`, unavailable logits and context boundaries. Demonstrate that branch recombinations use the verifier, not guessed logits as target truth.

**Stage 4 - simple window top-N.** Implement the separately specified position-window generator and reuse stage 2 unchanged. Test stale-window invalidation and exact position mapping. Both modes use the same sampler, tree budgets and acceptance instrumentation.

**Stage 5A - SWA / ISWA Tier 1 (`--swa-full`) support and Tier 2 feasibility.** Following pure non-SWA attention bring-up, implement the SWA track in section 6.4 at co-equal priority with Stage 5B. Ship production Tier 1 (`llama_kv_cache_iswa` with explicit `--swa-full` / `swa_keep_all = true` for causal `LLAMA_SWA_TYPE_STANDARD` and `LLAMA_SWA_TYPE_CHUNKED`, failing closed when `--swa-full` is omitted): verify `min(free(kv_base), free(kv_swa))` preflight, lossless `seq_cp` / `seq_rm` commit/abort/reuse, and row-for-row logit parity against a serial oracle past `pos > n_swa` and across chunk boundaries for both Mode 1 and the shared-prefix tree verifier. Execute an empirical prototype study quantifying Tier 2 (`swa_full = false` compact ring) memory, post-wrap logit parity, `find_slot` boundary behavior, and `LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY` checkpoint cost while keeping compact SWA gated closed in Phase 1.

**Stage 5B - hybrid/recurrent checkpoint feasibility and parity (empirical feasibility & fail-closed gate completed; uncoupled chain verifier scheduled for posterior multi-branch stage).** Implemented `test-lookahead-hybrid` across `llama_memory_hybrid`, `llama_memory_hybrid_iswa` (`swa_full = false|true`), and pure `llama_memory_recurrent` against a serial per-path oracle. Proved that Coupled Mode 1 (`pure` / `reference`) is algebraically non-viable on hybrid/recurrent architectures (`split_equal` hard-rejects coupled recurrent batches and shatters `120`-row `15/5/15` hybrid rounds into `18` sequential ubatches = `31.6x-44.1x` Q4_0 1-token cost while inflating matrix-valued recurrent state up to `9.59x`), and hardened GGUF preflight + `server_context` startup to reject recurrent, hybrid, encoder/encoder-decoder, diffusion, draft, and decision models before mutating `params` or inflating `n_seq_capacity`. Simultaneously proved that `K` equal-length uncoupled chains (`1..K`, owner `seq 0` pinned at `round_start - 1`) execute in **1 single ubatch** with zero sibling contamination and zero-checkpoint abort/commit across all three memory classes, defining the exact posterior `WP-Hybrid-Chains` path for draft/n-gram/top-N chain verification (including the `rs_idx[seq_id]` lazy-materialization rule before `seq_cp` when `rs_replay == false`). Parent-aware shared-prefix recurrent verification remains a later optimization.

**Stage 5C (posterior follow-up phase) - compact-ring SWA (`swa_full = false`) coupled 4-part enablement.** After Phase 1 (`Stage 5A` Tier 1 + `Stage 5B` hybrid feasibility) stabilizes, lift the compact-SWA gate only by landing **all four coupled section 6.4 Tier 2 components together in a single follow-up phase**: (1) decouple `size_swa` in `llama_kv_cache_iswa` from internal lookahead `n_seq_max` so `size_swa` scales with active request slots (`n_parallel`) plus bounded speculative round headroom rather than `1 + W + G` / `1 + B_paths`; (2) replace empty-only `kv_swa` preflight with `empty + SWA-recyclable` cell counting (`is_masked_swa(n_swa, swa_type, pos_cell, seq_pos_max(s) + 1)` across all attached sequences) or a non-mutating `prepare()` dry-run so post-wrap rounds (`pos >= size_swa`) remain eligible; (3) split `kv_base` (append-only prompt origin) and `kv_swa` (advancing sliding floor under `apply_ubatch` purges) position-min checks in `server_lookahead_sequences` so post-wrap recycling does not trigger false prefix-loss quarantine while active-window loss still quarantines; and (4) lock single-ubatch atomicity (`n_ubatch >= round_rows`, or `LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY` `O(n_swa)` checkpoint fallback if multi-ubatch execution is ever permitted) and verify end-to-end compatibility with `llama-server` compact-SWA prompt checkpoints (`do_checkpoint`, `n_swa > 0`) and LCP slot reuse across sequential requests.

**Stage 6 - concurrency and correctness.** First enable multiple ordinary requests while only one lookahead request owns a reservation; then multiple lookahead requests if capacity and isolation are proven. Test slot reuse with distinct prompts, mixed long/short prompts, simultaneous cancellation, context shift, prompt cache, SWA shared-cell ring pinning (`--swa-full` vs compact SWA across lagging slots), ID exhaustion, partial failures and injected decode/cleanup failures. Normal slots must not change. Run ASan/UBSan/TSan where applicable, backend tests on CPU then CUDA and other backends actually used. Validate model-by-model before lifting gates.

**Sampling gate:** compare against a simple serial reference with known logits and exact transition distributions; statistically test multi-token output distributions over many seeds (temperature, top-k, top-p, min-p and combinations), with confidence bounds and multiple-test correction. Add grammar, penalties, prompt history, RNG clone and stop semantics only as each is supported. Greedy tokens should match on a deterministic reference backend under controlled numerics; when they differ elsewhere, compare per-position logits, mask and ordinary batch-vs-single control before attributing it to harmless numerical noise. A mismatch is investigated, not automatically excused.

**Release gate:** feature off by default, no regressions in normal/linear speculative paths, no cross-request leakage, explicit unsupported/fallback behavior, bounded memory, all correctness tests passing, and published real-server benchmark data. Correct but slower is a valid experimental result.

## 9. Benchmark plan

Same server binary/build, model file/hash and quantization, target sampling chain, prompt corpus, output lengths, context/KV configuration, warm-up and hardware for each arm. Compare:

1. ordinary autoregressive server;
2. reference lookahead;
3. trajectory top-N tree;
4. window top-N tree;
5. optional existing linear n-gram speculation and deeper linear budgets as practical baselines.

Sweep `N`, `Y`, W/J/G, node and path budgets, batch/ubatch sizes and concurrency. Use single-client and concurrent loads; short and long contexts (specifically spanning `< n_swa`, `> n_swa`, and `> size_swa` for SWA models); prose, code, structured output and repetitive versus high-entropy tasks; at least one non-SWA dense model, one supported MoE model, and one SWA/ISWA model (plus a hybrid model once section 6.3 gates pass). Measure CPU and relevant accelerator configurations separately. Report median and tail request latency, TTFT, inter-token latency, decode tokens/s, aggregate throughput, memory peak and failures, not only accepted-token percentage.

Collect proposal construction, target decode, top-N/logit transfer, sampler, KV copy/cleanup and checkpoint timings; target rows and output-logit bytes per round; for SWA/ISWA models, `kv_base` versus `kv_swa` allocation (`--swa-full` vs compact `size_swa`), SWA mask/slice overhead past `n_swa`, and `LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY` checkpoint bytes/restore time where used; for hybrids, independent chain count, duplicated prefix rows, checkpoint/restore bytes and replay time; tree depth/width, pruned candidates, branch hit and accepted-depth histogram; fallbacks and slot queue time. Compute total end-to-end time per delivered token. More accepted tokens can still mean worse throughput. MoE trees can activate more distinct experts; offloaded experts and longer contexts can dominate. Compare on fixed token histories where possible as well as free-running requests; otherwise different outputs confound acceptance-rate comparisons.

Relevant external evidence: the original [lookahead PR #4207](https://github.com/ggml-org/llama.cpp/pull/4207) reported mixed hardware results and suggested shared-prefix verification as a TODO, not a guaranteed free speedup. [Discussion #8374](https://github.com/ggml-org/llama.cpp/discussions/8374) reports significant sampling/logit costs. In [ik_llama.cpp #2610](https://github.com/ikawrakow/ik_llama.cpp/pull/2610), participants reported additional acceptance without reliable throughput gain, and observed a batch-size/kernel threshold on one CPU setup; these are workload-specific observations from another codebase, not predictions for this fork.

## 10. Prior work and what to reuse

| Work | Status at cutoff / evidence | Relevance and limitation |
|---|---|---|
| [llama.cpp #4207](https://github.com/ggml-org/llama.cpp/pull/4207) | Merged 2023 | Original lookahead example and proposal for tree verification. Use as reference, not proof of server integration. |
| [llama.cpp #3624](https://github.com/ggml-org/llama.cpp/pull/3624) | Merged 2023 | Shared-prefix batches and sequence memberships; useful masking mechanics, but examples are not server lifecycle implementations. |
| [llama.cpp #18730](https://github.com/ggml-org/llama.cpp/pull/18730) | Closed without merge in Jan 2026 | Sequence capacity and unified-cache pitfalls for the example. The pinned fork already sets both; server allocation remains separate work. |
| [llama.cpp #30095](https://github.com/ggml-org/llama.cpp/pull/30095) | Merged Oct 2026 | Fixes sampling/rejection in the standalone speculative example. Reviewer reports distribution tests and notes prompt-penalty and non-unified-KV caveats. Do not assume it establishes correctness of our new server verifier. |
| [ik_llama.cpp #2610](https://github.com/ikawrakow/ik_llama.cpp/pull/2610) | Closed unmerged Oct 2026 | Closest server tree RFC found: bounded sequence-ID branches, KV ownership, greedy traversal, reported slot leakage and mixed performance. Different fork/API; do not cherry-pick blindly. |
| [llama.cpp #28110](https://github.com/ggml-org/llama.cpp/pull/28110) | Closed unmerged Dec 1 | Optional top-k rank/coverage instrumentation without constructing a tree. Author says runtime reporting was not exercised on master. Adapt the measurement idea, not its MTP-specific assumptions. |
| [llama.cpp #32081](https://github.com/ggml-org/llama.cpp/pull/32081) | Draft; opened Nov 2026 | Batch-shape numerical variation and optional invariance. Not a substitute for path/mask correctness. |
| [llama.cpp #28118](https://github.com/ggml-org/llama.cpp/pull/28118) | Draft; opened Aug 2026 | On-device recurrent checkpoint proposal; author reports transfer cost and an existing fragmentation hazard. Architecture-specific and not a branch-state solution. |
| [llama.cpp #32458](https://github.com/ggml-org/llama.cpp/pull/32458) | Opened Nov 2026; later page status must not be projected back to cutoff | Top-k logits optimization; useful performance study, but its fast-path conditions and sampled candidates differ from our proposal extractor. |

**Research limitations:** GitHub's API returned a rate-limit error, and mutable PR pages can include edits or events after the cutoff. Status above is supported by dated events where available; the current edited description is not assumed to reflect the original submission. In particular, the current head of #33583 was rewritten after the cutoff, so it was not treated as a verified as-of-date implementation. No PR was applied, built or independently tested for this design. This is a targeted search, not an exhaustive catalog.

## 11. Decisions to make before coding

1. **Baseline:** explicitly choose the dated commit or another intended fork commit, reconcile server differences, and preserve or discard the unfinished prototype separately.
2. **Mode 2 alignment:** choose and freeze how trajectory rows at different guessed contexts become one `Ci` per future position, including staleness and ranking.
3. **Mode 3 window:** freeze exact initialization, refresh, row/position mapping and behavior after multi-token acceptance.
4. **Initial support surface and memory expansion tracks:** begin with pure non-SWA causal attention (`llama_kv_cache` with `swa_type == LLAMA_SWA_TYPE_NONE`), unified KV, one active experimental request and CPU host sampling. Treat SWA/ISWA support (section 6.4: Phase 1 Stage 5A Tier 1 `--swa-full` + feasibility study, followed by posterior Stage 5C coupled 4-part Tier 2 compact-ring SWA enablement) and checkpoint-based hybrid/recurrent support (section 6.3: Stage 5B batched-chain feasibility and parity) as co-equal tracks, gating `llama_memory_hybrid_iswa` on both; list exact supported models, request options and fallback policy.
5. **Numerical contract:** decide tolerance controls and whether any tested batch-invariant backend is required for strict greedy token identity.
6. **Budgets and rollout:** settle per-request/process memory ceilings, max active tree requests, observability and benchmark hardware before selecting defaults.

These are design choices for review, not claims that the feature has been implemented.
