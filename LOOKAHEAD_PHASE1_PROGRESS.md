# Phase 1 progress

## Current status (Phase 1 pure non-SWA `llama-server` integration complete on CPU; `WP5.A`/`WP5.B`/`WP6` open)

Phase 1 single-slot, pure **non-SWA** causal attention (`llama_kv_cache` with `swa_type == LLAMA_SWA_TYPE_NONE`), greedy self-speculative lookahead decoding (`--lookahead-mode reference`) is now integrated end-to-end into `llama-server` (`common/common.h`, `common/arg.cpp`, `tools/server/server.cpp`, `tools/server/server-models.cpp`, `tools/server/server-context.h`, `tools/server/server-context.cpp`, and `tools/server/server-lookahead-stop.h`) and validated on CPU across unit, component, `server_context`, HTTP/SSE loopback, router `--models-preset`, no-tools, and standalone ASan+UBSan suites (`WP0`-`WP4`). Co-equal gated SWA/ISWA (`WP5.A`) and hybrid/recurrent (`WP5.B`) feasibility tracks plus GPU accelerator validation and the section 8 benchmark matrix (`WP6`) remain open. See the **Phase 1 `llama-server` integration** section at the end of this document for CLI flags, runtime gates, SWA/hybrid technical status, verification results, precision notes, and GPU validation/benchmark commands. Historical sections below preserve the step-by-step groundwork and audit trail.

## Baseline

Worktree: `lookahead-speculative-decoding`, starting at `d70495042a9c58d1b9ff3a9b8c04db3fd465f24d` (code parent `719e022947a32afd969f72d85c3f580f0b31ccf2`). The earlier experimental checkout remains untouched. The initial helper, plan, tests and this progress note were committed as `668761336bff3e0b5744717c025cb639359dfd1b`.

Built the clean CPU `llama-server`, `llama-lookahead`, and `test-server-component` with CMake/Ninja Release, `GGML_NATIVE=OFF`, `GGML_OPENMP=OFF`, and `LLAMA_CURL=OFF`. A normal `/completion` request returned HTTP 200 and 16 tokens with `tiny-llama-8L.gguf`, a synthetic random-weight model (SHA-256 `97d954b75fe0fd454a95fd5bd2bc269a2799a901e40da2159e3819aa04a08c14`). The clean lookahead example also ran. With `-n 16`, that standalone example reported 17 predicted tokens; this confirms that server output-limit handling must not blindly reproduce the example's limit condition.

## Implemented so far

`tools/server/server-lookahead.h` contains an experimental, bounded, standalone reference state/round planner. It is **not wired into `llama-server`**. It models the reference Jacobi window, n-gram deduplication and ring replacement, row tokens/positions/sequence memberships/output flags, and candidate-to-row mapping. `tests/test-server-component.cpp` has focused state, batch-plan, ring and validation tests. There is no CLI mode, capacity reservation, sampler integration, commit/cleanup, checkpoint handling or fallback yet.

The initial planner rejects `J < 3`: inspection shows that the reference loop produces no last-level lookahead output rows for `J=2`. This tightens the implementation-plan minimum; `J=2` needs separate semantics before it can be supported.

## Validation actually run

- Full `test-server-component`: 110 tests, 1,450 assertions, 0 failures after the helper and tests were built.
- A separate, locally instrumented copy of the unchanged reference example compared each round's actual batch tokens, positions, memberships, output flags, window and n-gram candidates against the new helper. With forced greedy token 100 and the synthetic GGUF, these settings matched: `W/J/G=1/3/2` (23 rounds, 42 accepted); `2/3/2` (23, 42); `5/4/2` (17, 48); `8/6/3` (16, 49); `15/5/15` (14, 51). A non-forced greedy prompt at default parameters matched over 55 rounds with 6 accepted. These are functional tests, not benchmarks or proof for other models/backends. The instrumented source is `/home/user/lookahead-reference-differential.cpp`; it is not part of the checked-in server.
- The isolated C++ header smoke test compiled with `-Wall -Wextra -Werror` and passed.

## Remaining work

Complete phase 1 WP2-WP6: allocate independent sequence IDs and output/batch capacity, integrate real server scheduling and sampler/stream handling, commit and safely clean the chosen path, gate unsupported settings, test errors and request isolation, investigate hybrid checkpoint semantics, and benchmark. Expand the new differential harness and randomized/adversarial tests, and add real model/backend coverage. Until then, **the requested port is incomplete and must not be presented as usable**. The initial helper was committed and pushed, but that does not make the server feature usable.

## Audit follow-up

- The helper now calculates a bounded estimate for state plus one worst-case plan and one verifier candidate copy, including the dense pool, both index arrays, windows, rows, memberships and candidate payloads. The 256 MiB estimate is not a hard process or aggregate server allocation cap; allocator overhead, multiple plans/requests, KV, logits and allocation failure still require integration-level handling.
- The exact representable-position boundary is covered for both `W=1` and `W>1`.
- A deterministic in-repository independent state/batch oracle (`tests/test-server-lookahead-oracle.h`) compares every vocabulary key, physical ring contents exposed through candidates, windows, rows, positions, memberships, output flags and candidate row indices across varied dimensions and collision-heavy scripted inputs. It uses no model. It does not test the example's sampler, verification decisions, selected path, server/KV semantics or real model logits; WP1's full reference-trace gate is still open. The earlier external instrumented comparison uses the standalone example's samples and verification logic and therefore does not establish independent verification or server correctness.
- There is still no server setting or scheduler integration. The single-slot, pure-attention, greedy and resource gates must be implemented before exposing one.
- Added a model-independent candidate selector mirroring the reference's first-active-path selection and filtering. Scripted unit tests cover no match, partial and full matches, switching between matching candidates, an early stop and invalid rows. These do not establish real model/sampler behavior, KV commit, independent standalone trace parity, or server integration.
- Added `tests/lookahead-reference-differential.py` and its test-only patch. On Linux with an existing shared-library build and local compatible GGUF, run `python3 tests/lookahead-reference-differential.py --build-dir build-phase1 --model /path/to/model.gguf`. It verifies the pinned example SHA-256, instruments a temporary copy and compares actual batch rows and candidate-selector picks against the example. Five W/J/G configurations passed with both ordinary and strongly biased greedy sampling on the synthetic fixture. This uses the example's own samples, and is not an independent target-logit or server correctness test; it is not part of automatic CTest because it requires a model, compiler and `patch`.
- Current full component suite: 113 tests, 1,470 assertions, no failures. A separate synthetic helper/oracle exercise passed AddressSanitizer and UndefinedBehaviorSanitizer; it is not a sanitizer run of the server or full suite. At that point no server code, HTTP integration, hybrid tests or performance benchmark had been added.

## Real-model serial-oracle batch

The optional `test-lookahead-serial` executable derives each expected history from logical candidate/window state rather than the tested row memberships, then decodes each history token by token in a separate context and compares every output logit and greedy token with the coupled batch. It currently covers one round (`W=2, J=3, G=2`), one n-gram candidate, and five root/candidate/window output rows on pure-attention causal models. It does not test server scheduling, commit/cleanup, multiple rounds, hybrid state, all contexts or all backends. It is built when tests are enabled, but is not an unconditional CTest because it requires a local GGUF.

Build and run, for example:

```sh
cmake --build build-phase1 --target test-lookahead-serial -j 2
./build-phase1/bin/test-lookahead-serial -m /path/to/model.gguf -p 'The capital of France is' -c 512 -b 128 -ub 128 -t 2
```

The user-provided `unsloth/Qwen3-0.6B-GGUF` Q4_0 file had SHA-256 `33bcc57074ec7b6eada5a90651ee546ec0c2b271002c22baf9f1b2dd1e8f75cb`. Two prompts passed on the CPU build, checking five output rows each; the maximum observed absolute logit difference was zero in these runs. The small synthetic model also passed, with maximum difference `0.0069122314`; the test requires matching greedy tokens and `abs(diff) <= 0.05 + 0.005*abs(reference logit)`. A separately compiled, intentionally mutated Qwen batch failed the logit comparison, as expected. These are correctness checks, not representative performance results.

### Restoring the Qwen test model and rerunning model-backed tests

The exact user-specified GGUF used for these checks is **Qwen3-0.6B-Q4_0.gguf** from `unsloth/Qwen3-0.6B-GGUF`:

<https://huggingface.co/unsloth/Qwen3-0.6B-GGUF/resolve/main/Qwen3-0.6B-Q4_0.gguf?download=true>

The link follows the repository's `main` branch, not an immutable revision. Verify the SHA-256 after downloading; if it differs, it is not the same artifact that produced the results recorded here. The model is not stored in this Git repository and no build or test downloads it automatically.

From the repository root on a Linux CPU machine with CMake, Ninja, a C/C++ compiler, Python 3 and curl installed:

```sh
mkdir -p "$HOME/models"
curl -fL 'https://huggingface.co/unsloth/Qwen3-0.6B-GGUF/resolve/main/Qwen3-0.6B-Q4_0.gguf?download=true' \
  -o "$HOME/models/Qwen3-0.6B-Q4_0.gguf"
printf '%s  %s\n' '33bcc57074ec7b6eada5a90651ee546ec0c2b271002c22baf9f1b2dd1e8f75cb' \
  "$HOME/models/Qwen3-0.6B-Q4_0.gguf" | sha256sum -c -

cmake -S . -B build-lookahead-tests -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=OFF -DGGML_OPENMP=OFF \
  -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=ON -DLLAMA_BUILD_TOOLS=ON \
  -DLLAMA_BUILD_SERVER=ON \
  -DLLAMA_LOOKAHEAD_TEST_MODEL="$HOME/models/Qwen3-0.6B-Q4_0.gguf"
cmake --build build-lookahead-tests --target \
  test-server-component test-lookahead-serial test-lookahead-rounds test-lookahead-sampling -j 2
ctest --test-dir build-lookahead-tests --output-on-failure \
  -R '^(test-server-component|lookahead-model-.*)$'
```

The model-backed cases check serial logits, ordinary and biased multi-round greedy parity, staged common-sampler behavior, and long-prompt chunking. They are correctness checks, not benchmarks or end-to-end server tests. The reference differential script also passed all five settings on Qwen in ordinary and strongly biased greedy modes. A normal unmodified server completion returned HTTP 200 and eight output tokens on this model. Neither validates a lookahead-enabled server, which still does not exist.

## Server batch representation batch

`server_batch`, `server_media`, and `server_mbatch` are now in `tools/server/server-batch.h`, with their existing ordinary-row behavior preserved. A new internal `add_shared` stores request-slot ownership separately from explicit sequence memberships, validates context ID bounds, duplicate/empty IDs and batch capacity before insertion, and renders memberships through the existing `common_batch` multi-ID API. Removing a slot removes its owned rows rather than matching branch memberships. The caller is still responsible for proving it owns the IDs; no ID allocator, sequence-capacity expansion, lookahead scheduler, public setting or active server mode is implemented.

The model-backed serial-oracle test now constructs the coupled rows via `server_batch::add_shared` and `render`, then compares to independently constructed serial histories. Qwen Q4_0 passed all five output rows in the small fixture. The full component suite passed 114 tests / 1,502 assertions, including membership rendering, invalid inputs, batch capacity, truncation and owner-scoped removal. A normal Qwen server completion after the refactor exactly matched the eight baseline token IDs from before it. Multimodal and broader HTTP regression suites were not run; they remain necessary before release.

## Context sequence-capacity foundation

`common_params::n_seq_capacity` is an internal, opt-in lower bound on context sequence capacity. Its default zero preserves the old `n_parallel` mapping; a positive value is clamped to at least `n_parallel` without changing the latter. No CLI or request option sets it, and the server does not yet reserve or allocate branch IDs. The model-backed oracle now requests one logical parallel slot and five physical sequence IDs via this setting, asserts the resulting context capacity, builds the coupled rows through `server_batch`, and passed on Qwen Q4_0 against serial histories. The component suite passed 115 tests / 1,508 assertions; an ordinary Qwen server request again matched the pre-change greedy token baseline.

Before any server lookahead setting uses this field, enforce one-slot/greedy/pure-attention and unified-KV gates; check arithmetic, model compatibility and context/batch/ubatch/output/logit/KV and aggregate memory capacity. Implement ownership, initialization, scoped cleanup, failure handling and an independent server lifecycle test. The server's existing output-limit calculation still follows ordinary/linear speculation and is not yet sized for lookahead. This foundation is not a functional lookahead mode.

## Single-slot sequence lease groundwork

`server_lookahead_sequences` validates one request slot and reserves the fixed ID layout `[owner=0, W lookahead IDs, G verification IDs]` within the actual context capacity. Acquisition checks that the owner has a prefix and that every temporary ID is empty before copying; it verifies copied bounds. Release removes only the owned temporary IDs and leaves a failed lease active so its caller can quarantine/retry rather than reuse contaminated IDs. This helper is not connected to the server: the integration must serialize access, enforce pure-attention/capability and unified-KV gates, ensure explicit release while the memory is alive, and handle failure/quarantine. There is no implicit destructor cleanup or concurrent/multi-slot allocator.

The Qwen Q4_0 model-backed test exercises acquire, double-acquire rejection, branch cleanup, repeated release/reuse, and stale-ID rejection. It preserves a separate sentinel sequence and verifies both the owner and sentinel by comparing post-cleanup continuation logits against serial decoding. The synthetic fixture also passed; the component suite passed 116 tests / 1,517 assertions. These tests do not cover server request cancellation, streaming, decode errors, true concurrent slots, hybrid/recurrent memory or GPU backends.

## Scoped accepted-path commit groundwork

The single-slot lease now has an explicit `commit(selected, round_start, end)` for validated pure-attention test contexts. It accepts the owner root (no match) or an owned verification sequence, transfers only the evaluated interval to the owner using sequence-scoped removal/copy, and cleans the temporary IDs. It rejects invalid selections/positions before mutation. If a mutation or cleanup check fails, the lease is marked poisoned; a future server integration must quarantine that context and must not stream the decision before safe commit. This is not transactional rollback and is not wired into a request or streaming path.

The model-backed test checks no-match, partial-match and full-match path commits. For partial and full commits, it compares post-commit continuation logits with independent token-by-token serial histories; it checks an unrelated sentinel sequence remains present and invalid selections fail before mutation. Qwen Q4_0 passed for two prompts, and the synthetic fixture passed. The component suite passed 116 tests / 1,519 assertions. Hybrid/recurrent caches, backend failures, real concurrent slots, cancellation/streaming and end-to-end server lookahead remain untested.

## Multi-round assembled greedy check

`test-lookahead-rounds` combines the actual helper window/pool, sequence lease, `server_batch` multi-membership rendering, candidate selector and scoped KV commit. It compares every generated token against a separate ordinary decode context using raw greedy logits with an optional fixed logit bias. This is an executable assembly test, **not** a server endpoint, a full server sampler/grammar/penalty test, or proof of backend-invariant greedy results. It requires a local pure-attention GGUF and is not registered as an unconditional CTest.

```sh
cmake --build build-phase1 --target test-lookahead-rounds -j 2
./build-phase1/bin/test-lookahead-rounds -m /path/to/model.gguf -p 'The capital of France is' -n 32 -c 512 -b 128 -ub 128 -t 2
```

With the documented Qwen Q4_0 file on CPU, ordinary greedy parity passed for 32 tokens over 20 rounds with 11 accepted verification tokens. A strong fixed token-100 bias passed for 32 tokens over 11 rounds with 20 accepted; a 30-token biased run stopped within an accepted path. The 1-token limit and an initial forced-EOG stop also passed. The synthetic fixture passed 32 tokens over 31 rounds with zero accepted. The component suite remained at 116 tests / 1,519 assertions. These are correctness checks, not performance benchmarks. End-to-end scheduler, real sampler/streaming, failure and cancellation safety, hybrid behavior, and GPU tests are still outstanding.

## Conservative round-resource preflight

`server-lookahead-budget.h` calculates worst-case sequence IDs, input rows, logits rows, per-sequence outputs, maximum position offset, and estimated helper payload for the reference round. Its preflight rejects invalid dimensions or insufficient sequence, batch, ubatch, output, context, or KV capacity. It requires an explicitly known available-KV-cell count and fails closed when that count is unknown. Its output-capacity inputs must be resolved effective limits rather than raw zero/default API values. Tests cover exact boundaries and each rejection path.

This pure helper is not connected to server startup or scheduling. The current public memory API does not expose an obvious general free-KV-cell getter; a future integration must establish a reliable, conservative source or a safe transactional fallback. Preflight does not by itself gate model type, sampling, slot ownership, KV fragmentation, allocator overhead or concurrency. The full component suite passed 117 tests / 1,539 assertions. The Qwen assembled greedy comparison also passed 24 tokens with six accepted.

## Four-commit audit fixes

The audit's four findings were addressed in the groundwork, not in a new server mode:

- The lease records the owner's pre-round bounds. A plain release refuses an advanced owner; an explicit abort removes the appended owner suffix, verifies the saved bounds, then removes temporary IDs. A failed mutation/cleanup or exception poisons the lease so the context can be quarantined. This is **not** a checkpoint: min/max bounds cannot detect holes or changed content in the original prefix. Abort requires an append-only, unmodified saved prefix; callers must also restore sampler, window, prompt and other request state and must quarantine fatal backend errors as appropriate.
- Both model tests evaluate prompts in chunks no larger than the logical batch size. An opt-in long-prompt CTest asserts that chunking actually occurs and runs both model tests with batch/ubatch 32.
- CMake no longer creates mtmd/server-context-dependent test targets when those libraries are absent. Standalone mtmd can still supply the lookahead test targets. Lookahead plans/preflight also reject a maximum position of `INT32_MAX`, whose exclusive end cannot be represented.
- Fault-injection tests cover rejected commits followed by rollback, owner/temporary removal failures, partial-copy exceptions and commit-copy exceptions. The model-backed serial test additionally checks rollback/replay and quarantine after prefix loss.

At this stage, four model CTests were registered with `-DLLAMA_LOOKAHEAD_TEST_MODEL=/path/to/model.gguf`. With the Qwen Q4_0 file above on CPU, all four passed (serial, ordinary rounds, biased rounds, and chunked long prompts); the full component suite passed 123 tests / 1,565 assertions. The complete no-tools/no-mtmd build and `test-sampling` run passed; the standalone-mtmd configuration built both lookahead targets and all three mtmd test targets, and its C API and implementation tests passed (35 tests / 959 assertions for the latter). These checks do not establish server scheduling, sampler/streaming/cancellation correctness, true concurrency, hybrid/recurrent support, GPU behavior or performance; lookahead remains unintegrated into llama-server.

## Staged common-sampler groundwork

`server-lookahead-sampling.h` stages target sampling and accepted-token history on a cloned `common_sampler`; proposal sampling uses separate clones so it cannot advance the staged target sampler. The live sampler is swapped only after the caller commits the selected KV path, and a failed or discarded stage leaves it untouched. The caller must serialize access, keep the live sampler alive and unchanged throughout the stage, disable backend sampling, and not retain pointers to the replaced sampler. If a sampler commit fails after KV commit, the caller must quarantine or fully restore the combined state; the helper is not a complete KV/window/prompt transaction. Sampler clones and candidate buffers also require separate memory accounting. Nothing is streamed by this helper.

The new model-backed assembly test compares staged sampling with an ordinary serial `common_sampler` at every target decision. It exercises discarded and failed stages, sampler replacement rejection, and commit after scoped KV selection. On the documented Qwen Q4_0 CPU build, ordinary greedy sampling passed 24 tokens (6 accepted), configured repetition penalty plus bias passed 24 tokens, strong bias passed 30 tokens (18 accepted), and a small grammar reached EOG after seven tokens. A synthetic fixture also passed 12 tokens. These checks exercise selected sampler configurations, not all sampler chains or stochastic equivalence. The grammar test does **not** enable grammar support in a server lookahead mode. An ordinary Qwen server completion still matched the eight-token baseline, but this is an off-mode regression only.

The sampler stage is not connected to `server-context.cpp`. Server admission, atomic KV/window/prompt/sampler lifecycle, request stop/stream/cancellation handling, failure recovery and an actual opt-in endpoint remain to be implemented and tested. Do not treat the staged helper as a usable lookahead server feature.

## Sampler audit follow-up

The staged test now samples and accepts the root before deriving Jacobi proposals, and does not sample proposals after an immediate stop. The pinned-reference differential harness compares each staged target decision and window proposal with the actual example, as well as its existing batch, selector, window and pool checks. The Qwen CPU run passed five W/J/G settings under ordinary greedy, strong bias, and repetition penalty plus bias: 15/15 cases. The test still uses the same coupled logits as the example, and does not prove independent model logits or server integration.

The stage now requires an explicitly supplied matching sampler configuration and rejects chains outside its conservative greedy gate, including adaptive-p, stochastic XTC, Mirostat, backend sampling and probability output. The caller must still perform all other model, task and server admission checks. Adaptive-p's underlying clone now preserves RNG, seed, pending probabilities and adaptation state; model-independent tests cover fixed and default seeds, clone-before-accept and continued sampling. On Qwen, a same-context clone check now selected the same next token as the original (`27868`); the earlier adaptive-p test request is explicitly rejected by the lookahead gate. This is not stochastic server lookahead support.

A stage is terminal after any failed or successful commit; resetting the owner cannot revive it. Sampler chain and common-sampler clones preserve accumulated performance counters, and the stage exposes clone and proposal time separately so a future integration can aggregate overhead. Those counters are not yet connected to server metrics and are not benchmarks. Common-sampler clone/copy also retain the candidate-array offset in their independent buffers. The accepted-token and EOG CTests now enforce their requirements in the executable instead of using `PASS_REGULAR_EXPRESSION`, so a nonzero exit cannot be masked by a success marker.

Validation on the documented Qwen Q4_0 CPU build: 10/10 selected CTests passed (sampling, the full component suite, and eight opt-in model cases); the component suite passed 124 tests / 1,574 assertions. The full no-tools build and sampling test passed. The existing speculative-rejection test and its generated-model fixture passed. An ordinary server response matched the stored baseline prefix, and an existing same-model `draft-simple` server returned the same 16 greedy tokens as the ordinary server, with 11/11 draft tokens accepted. These server checks are off-mode/linear-speculation regressions, not lookahead endpoint tests. The first speculative test attempt lacked its generated-model fixture executable; after building `test-llama-archs`, both the fixture and test passed.

Lookahead remains unintegrated into the server scheduler. Streaming, cancellation, atomic KV/window/prompt/sampler commit, concurrency, hybrid models and GPU behavior remain unverified.

## Capacity snapshot groundwork (post-sampler audit)

- Added staging-only queries for resolved output limits and physical empty KV
  cells, plus a helper that feeds real context limits into the existing
  conservative lookahead preflight. The KV query accepts only an ordinary,
  unified, single-stream `llama_kv_cache` without SWA, a shared/mirrored
  cache, an indexer, pending stream copies, or pending shifts. Unsupported
  memory types and configurations fail closed; failure leaves outputs intact.
- This is a point-in-time observation, **not a reservation or proof that a
  decode will succeed**. It is only valid on the serialized context thread;
  intervening cache mutation can invalidate it. The context's sequence count
  is a total capacity, not a count of free branch IDs. Correct scheduling
  still requires exclusive ID leasing, whole-round coordination with other
  requests, and failure handling. Model/task/sampler and lifecycle gates are
  not supplied by this query. SWA, recurrent/hybrid and non-unified execution
  are not enabled for lookahead.
- The ordinary cache's `find_slot` currently uses non-contiguous allocation
  (`find_slot(ubatch, false)`); physical empty cells give a conservative count
  under the narrow eligibility conditions, but allocator, graph, output,
  context or backend errors can still cause failure.
- Tests after recovering the interrupted workspace: CPU Release build of the
  server and lookahead tests; 10/10 selected component, sampling and Qwen
  lookahead CTests passed, including the long prompt and grammar cases. The
  serial test also checked real free counts after prompt evaluation, shared
  prefix copy and release, fragmented-cell refill, a complete coupled round,
  insufficient capacity, non-unified configuration and pending shift. The
  `test-kv-cache` synthetic unit test passed with explicit SWA, multistream,
  and shared-cache rejection checks. A normal HTTP completion produced 16
  greedy tokens; its first eight matched the recorded baseline. This is an
  ordinary-server smoke test, not a lookahead endpoint test.
- The interruption removed the local checkout metadata/build and model from
  the restored snapshot; the branch was recloned at pushed commit `77657217`
  and the model redownloaded and SHA-256 verified. The temporary build tools
  and model may again need restoring in a fresh environment.
- **Still not implemented:** an opt-in lookahead server mode, request/model
  eligibility, scheduler ownership and atomic round coordination, streaming
  and stop handling, end-to-end server parity, benchmarks, and hybrid support.

## Capacity-audit fix, batch 1: context initialization

- Server output reservation now covers internal sequence capacity as well as
  request-slot output needs, before fitting/loading the model. Impossible
  explicit internal capacity beyond the logical batch or `LLAMA_MAX_SEQ`
  fails cleanly. This is initial reservation only: a future lookahead mode
  must still size the complete round's logits and other resources explicitly.
- A core context whose resolved output capacity is less than its sequence
  count now returns an initialization error instead of reaching a fatal output
  reservation assertion. This applies to direct callers as well as the server.
- Added optional model-backed `server_context` tests: one request slot and
  five internal sequences, with and without fit; a direct invalid-output
  context; and batch/sequence-limit rejection. CPU Qwen build and 12/12
  selected CTests passed. No lookahead endpoint has been enabled.

## Capacity-audit fix, batch 2: slot and sampler limits

- Capacity collection now requires the target slot's effective position limit;
  it clamps against that limit, the context limit and training context, and
  fails closed on unknown/invalid limits. A real Qwen server-context test
  covers a 32-position slot inside a 512-position context and both boundary
  sides. This is still not an endpoint or stop/shift lifecycle test.
- A context-thread sampler-presence snapshot distinguishes CPU-logits rounds
  from contexts with attached backend samplers. CPU-logits preflight no
  longer rejects solely on the backend per-sequence output limit. If any
  backend sampler is attached, or sampler state is unknown, the conservative
  per-sequence check remains. This snapshot is not a sampler compatibility
  gate and must not be invalidated by intervening attachment changes.
- Added full-cache fragmented-hole allocation coverage, invalid sampler query,
  attached/detached sampler tests, pure slot/context/training limit tests,
  and a model-backed CPU-logits coupled-round check with per-sequence limit
  one. Selected CPU regressions: 12/12 CTests passed. A no-tools build of the
  `test-sampling` target and its test passed; the ordinary Qwen HTTP smoke test
  returned 16 tokens with the first eight matching the saved baseline.
- Snapshots remain non-reserving. Server scheduler orchestration, exclusive ID
  leases at the integration site, request/stop/stream gates, lookahead HTTP
  parity, hybrid support and performance evidence remain outstanding.

## Exclusive round submission seam (not server integration)

- Added a standalone, single-use `server_lookahead_round_batch` that validates
  and stages one whole reference plan as a shared-sequence batch, then
  rechecks context eligibility, lease generation, reference-window revision,
  append position, and resource preflight before one decode submission. It
  cannot be used through this API to split, mix slots, or retry a round.
- The conservative context/model gate rejects unsupported context modes and
  attached backend samplers; it is **not** a task, sampler-configuration or
  request-lifecycle gate. Lease generations prevent a staged submission from
  being reused after an abort and reacquisition of the same IDs. Window
  revisions likewise reject an intervening state advance.
- This seam depends on caller-held context-thread exclusivity and on the
  context, lease and reference state remaining alive; checks are snapshots,
  not reservations or protection against concurrent mutation. The caller must
  manage KV and sampler/window commit or rollback, output/stop handling and
  cancellation. Decode failure/exception requires context quarantine. No
  production caller or opt-in server mode was added.
- CPU Qwen tests exercised ordinary and accepted multi-round greedy token
  parity against an independent serial context, stale context/window/lease
  rejection, post-staging KV exhaustion, and an injected CPU abort without
  retry. These do not establish exact logit equivalence for every row, model,
  batch shape or backend. 14/14 selected CTests passed; 15/15 combinations of
  the separate pinned-reference differential passed; and the no-tools
  `test-sampling` build/test passed. The differential checks the reference
  planner/sampler trace and is not a server endpoint test.
- Production scheduler ownership, fallbacks, sampler/stop/stream lifecycle,
  lookahead HTTP parity and performance evidence remain outstanding.

## Exclusive-round audit fixes

- Round staging now checks that the lease's exact window/verification partition
  matches the reference state, not merely the total sequence-ID count. Equal-size
  mismatches on either side are rejected before decode. Model-backed tests
  verify rejection without changing owner bounds or physical KV usage and then
  abort/reacquire the lease; component tests exercise partition boundaries.
- Round construction now rejects direct temporary reference-state and lease
  arguments, including const rvalues, at compile time. This prevents the audited
  temporary use-after-scope; it is not general lifetime ownership. The caller
  must still keep lvalue state, lease, and context alive and hold exclusivity.
- The serial oracle now decodes its first combined round through the new seam,
  comparing every output row with independent serial histories. On CPU Qwen,
  14/14 selected component/model/sampler/KV CTests passed, including the
  accepted-round, KV-race, abort and long-prompt cases. The original temporary
  reproducer now fails compilation as intended. No production server mode or
  scheduler integration was added.

## Staged reference-window groundwork

- Added a single-use window stage which clones the reference state, applies
  advances to the clone and publishes by no-throw swaps only if the live
  revision is unchanged. Discard, invalid updates, stale revisions, empty
  commits and repeated use have component coverage against an independent
  window/plan oracle. The constructor requires an explicit conservative
  logical clone-payload budget; this is **not** a process-memory cap and a
  second full state may be resident until commit or discard.
- Updated the real-model sampler test to combine the exclusive decode seam,
  staged sampler and staged window. It tests a decoded round that is discarded
  and whose lease is aborted, then reacquires and compares multiple rounds
  against ordinary serial sampling, including penalty, forced-acceptance and
  grammar/EOG fixtures. These are tests of isolated helpers, not HTTP tests.
- This is **not** an atomic KV/sampler/window transaction: the test commits
  them sequentially, and a production coordinator must prevent exposure until
  all commits succeed and quarantine on a partial commit or backend failure.
  It must also retain ownership/exclusivity, enforce real process memory
  budgets, and implement stop, cancellation, streaming and scheduler rules.
  No production caller or opt-in lookahead server mode was added.
- CPU Qwen regressions: 14/14 selected CTests and 15/15 separate pinned-example
  differential configurations passed. The latter checks the reference trace,
  not the staged-window integration. No performance or GPU claim is made.

## Staged-window audit fixes

- A successful window-stage commit now copies the fixed-size token rows into
  the existing live window storage instead of swapping and destroying that
  storage. Borrowed row and token-element views therefore survive that commit
  and observe its new values. The view still must not outlive the reference
  state; callers must serialize access and must not assume this guarantee for
  other state mutations. An AddressSanitizer/UBSan rerun of the audited
  borrowed-row reproducer completed without an error.
- A failed stage advance or rejected stale commit now releases the stage clone
  immediately while leaving the live state unchanged; repeated use remains
  rejected. Component tests verify actual clone ownership before and after
  each path, without depending on RSS. The original memory repro also showed
  the clone released before destruction on this Linux build (RSS is allocator-
  and platform-dependent).
- 14/14 selected CPU Qwen/component/sampling/KV CTests passed; an additional
  ASan/UBSan randomized oracle check passed 900 staged cases across 36 W/J/G
  configurations. This does not prove correctness on other models or backends.
  Scheduler integration, request lifecycle, and atomic KV/sampler/window
  coordination remain unimplemented.

## Isolated round commit and token handoff

- Added a non-owning, test-only finalization seam for an already-decoded
  reference round. It validates the batch-captured lease generation, staged
  sampler/window readiness, token-count and position bounds; commits KV,
  sampler and window in order; and permits one bounded token handoff only
  after all three succeed. Sampled tokens are recorded by the sampler stage,
  with a maximum of 32 targets per round. They remain visible to the caller
  during verification: the caller must not stream them before finalization.
- Recoverable explicit cancellation aborts the lease and discards stages;
  stale ownership/window/sampler, a failed abort, any failed/throwing partial
  commit, or an explicitly unsafe backend outcome reports quarantine without
  handing out output. Quarantine is a result, **not** an enforced server
  invalidation. The seam cannot verify that the supplied stages and selected
  path actually belong to the same request/round; the caller must pair them,
  choose the verifier/stop boundary, own all dependencies, and serialize the
  full lifecycle. Pointer checks do not detect in-place sampler changes.
- The model-backed sampler test now exercises this handoff and recoverable
  cancellation against serial greedy sampling, including forced acceptance,
  penalties, grammar/EOG, stale commit/cancel and the 32-target bound. Pure
  failure injection covers ordering, stale/reacquired leases, invalid bounds,
  failed cleanup, and partial KV/sampler/window commit; synthetic memory also
  exercises real lease commit/abort and preserves an unrelated sequence.
- CPU validation: 18/18 selected CTests, 15/15 separate pinned-reference
  differential configurations, a no-tools build/test of the commit seam, and
  an ASan/UBSan failure-injection run passed. The differential checks the
  reference planner/sampler trace, not this handoff. The checkout and Qwen
  model were restored from the pushed branch/fixture after snapshot loss; the
  model's SHA-256 matched the earlier fixture.
- No production scheduler, request cancellation/stop/streaming integration,
  lookahead HTTP mode, process-memory reservation, GPU validation or benchmark
  was added. Separate commit calls are not atomic; a real coordinator must
  enforce quarantine and lifecycle ownership before exposing any response.

## Audit fixes for round commit handoff

- Added generation-scoped poisoning (`poison(generation)`) on
  `server_lookahead_sequences` and invoked it from `server_lookahead_round_commit`
  whenever quarantine occurs on an owned lease, including post-KV partial
  commit failures (`sampler`/`window` commit failure after `lease.commit()`
  released temporary IDs) and explicit `quarantine()`. Unowned or reacquired
  generations and mismatched memories are never poisoned. Context-level server
  invalidation remains the caller's responsibility.
- Exposed `reference_revision()` on `server_lookahead_round_batch` and
  `base_revision()` / `matches_revision()` on `server_lookahead_window_stage`,
  requiring `batch_window_revision` in `server_lookahead_round_commit` so
  window mutations between batch creation/decode and stage construction
  quarantine both `commit()` and `cancel()` instead of committing cross-revision
  n-grams or claiming recoverability. Updated the model sampler test to
  construct stages before decoding.
- Released `server_lookahead_sampling`'s cloned/swapped-out `common_sampler`
  immediately on successful `commit()`, failed `commit()`, and exceptions in
  `proposal()` / `target()`, exposing `has_snapshot()` for deterministic checks.
- Expanded unit and model-backed tests to pair real `server_lookahead_sequences`
  with real `server_lookahead_window_stage` across commit, cancel, reject,
  post-KV partial failure, explicit quarantine, pre/post-stage stale windows,
  replaced samplers, and overflowed sampler rounds, plus temporary-argument
  `static_assert`s in `test-server-component`.
- Validation: 18/18 selected CPU CTests, the no-tools `test-lookahead-commit`
  build/test, 15/15 pinned-reference differential configurations, ASan/UBSan
  verification of all three audit reproducers, and 2,000 randomized ASan/UBSan
  state-machine iterations passed.

## Phase 1 `llama-server` integration (`--lookahead-mode reference`)

### CLI flags and environment variables

- `--lookahead-mode <off|reference>` (`LLAMA_ARG_LOOKAHEAD_MODE`, default: `off`)
- `--lookahead-window N` (`LLAMA_ARG_LOOKAHEAD_WINDOW`, `W` in `[1..128]`, default: `15`)
- `--lookahead-ngram-size N` (`LLAMA_ARG_LOOKAHEAD_NGRAM_SIZE`, `J` in `[3..32]`, default: `5`)
- `--lookahead-ngram-pool N` (`LLAMA_ARG_LOOKAHEAD_NGRAM_POOL`, `G` in `[1..128]`, default: `15`)

Note: `tools/server/README.md` CLI tables are auto-generated by `llama-gen-docs`, so manual CLI notes are recorded here.

### Startup admission, per-request gates, and failure quarantine

- **Startup admission (`server_prepare_lookahead_params` + `server_context::load_model`):**
  - Shared `server_prepare_lookahead_params(params)` normalizes default `--parallel -1` to `n_parallel = 1` and `kv_unified = true`, reserves `n_seq_capacity >= 1 + W + G`, `n_outputs_max >= 1 + G * (J - 1) + W`, and `n_outputs_max_per_seq >= J` before both model loading and router `SERVER_ROLE_MEASURE` memory measurement, and fails cleanly on `--parallel != 1` or `--no-kv-unified` (`kv_unified_explicit`).
  - Rejects linear speculative decoding (`--model-draft`, `--spec-type`, synth), `--embedding`, `--reranking`, `--mmproj`, `--context-shift`, `--cache-reuse`, `--lora`, `--backend-sampling`, TTS/decision contexts, pure-attention SWA models launched without `--swa-full`, `!llama_lookahead_context_supported(ctx_tgt)` (recurrent, hybrid, compact SWA, `SYMMETRIC` SWA, draft/assistant block-uniform architectures, non-unified, multistream, shared KV), `1 + W + G > LLAMA_MAX_SEQ`, `n_batch < (W + G) * (J - 1)`, `n_ubatch < (W + G) * (J - 1)`, and failed `server_lookahead_preflight` at `pos = 0` against `n_ctx_slot()` (including `estimated_payload_bytes > 256 MiB`).
- **Per-request runtime gates & graceful fallback (`can_use_lookahead` / `try_run_lookahead_round`):**
  - Per-request `server_lookahead_session` is stored on `server_slot` and destroyed in `slot.reset()`, preventing cross-request window/n-gram leakage.
  - Ineligible requests (non-greedy `temp > 0` with `top_k != 1`, `n_probs > 0`, per-request `backend_sampling`, `t_max_predict_ms > 0`, reasoning budget/control, LoRA/media/realtime/parent-child tasks) or late-generation capacity boundaries (`round_start + W + J - 2 >= slot.n_ctx` or insufficient free KV cells) cleanly fall through to ordinary 1-token decoding without error; per-request `"n_cache_reuse"` is ignored in lookahead mode.
  - Pre-decode capacity rejections (`server_lookahead_round_batch::status::resource_rejected` before `llama_process`) cancel cleanly via `server_lookahead_round_commit::cancel()` and fall back to ordinary decoding for the remainder of the request.
- **Pre-commit stop simulation & quarantine:**
  - `server_lookahead_stop_probe` (`tools/server/server-lookahead-stop.h`) mirrors `process_token()` UTF-8 buffering, partial/full stop words, context/token limits, indentation limits, and EOG tokens before `window_stage->advance()` and before `round_commit.commit()`, ensuring no post-stop tokens are committed, accepted into the live sampler, or streamed over SSE.
  - Any non-zero `llama_process` return or unrecoverable decode, verification, commit, or post-commit emission failure latches `lookahead_quarantined` (`std::atomic<bool>`), preserves the quarantine latch across idle sleep/wake cycles, clears host prompt caches without attempting unsafe KV repair, fails active requests with HTTP 500 `ERROR_TYPE_SERVER`, and transitions `/health` to HTTP 500.
  - Candidate draft/accept counts (`n_draft_tokens`, `n_draft_accepted`, `n_draft_verif_steps`, `n_accepted_per_pos`) populate standard `/completion` `timings` and `/metrics` Prometheus counters.

### CPU validation performed

- **`build/` (tools + server + Qwen3-0.6B Q4_0 fixture):** 22/22 CTests passed sequentially (`test-server-component` 126/126 suites, `test-arg-parser`, `test-lookahead-commit`, `test-generate-models`, `test-llama-context`, `test-llama-context-model`, `test-download-model`, `lookahead-model-server-context`, `lookahead-model-serial`, `lookahead-model-rounds*`, `lookahead-model-sampler*`, `lookahead-model-commit-stale`, `lookahead-model-cancel-stale`, `lookahead-model-long-prompt`, and `lookahead-model-server-http`).
- **`lookahead-model-server-http` (`tests/test-lookahead-server-http.py`):** Verified 9 invalid CLI startup rejections, default `W=15, J=5, G=15` `/props` + `/metrics` + greedy `/completion` token parity (`draft_n_accepted > 0`), `repeat_penalty`/`frequency_penalty`/`presence_penalty` parity (`draft_n_accepted > 0`), `logit_bias` parity (`draft_n_accepted > 0`), multi-token stop-word truncation (`stop: ["gamma delta"]`) on non-streaming and SSE `/completion`, `/v1/chat/completions` non-streaming + SSE parity, `n_probs > 0` / non-greedy / `backend_sampling` per-request fallbacks, mid-stream SSE client disconnect recovery, and near-`n_ctx` fallback.
- **`build-nontools/` (`-DLLAMA_BUILD_TOOLS=OFF`):** 6/6 CTests passed (`test-generate-models`, `test-llama-context`, `test-download-model`, `test-llama-context-model`, `test-arg-parser`, `test-lookahead-commit`).
- **Standalone ASan + UBSan (`-fsanitize=address,undefined`):** Passed on `tests/test-lookahead-commit.cpp` and `tools/server/server-lookahead-stop.h` (multi-token stop words, split multi-byte UTF-8 + indentation stop, and context-limit stop) with 0 sanitizer/leak findings.
- **CPU batch-size precision note (`M >= 64`):** On `ggml-cpu` with Flash Attention enabled (`-fa auto`/`on`), `ggml_compute_forward_flash_attn_ext_f16` switches at `neq1 >= GGML_FA_TILE_Q` (`64`) from `one_chunk` (`FP16 Q * FP16 K`) to `tiled` (`FP32 Q * FP32 K`), introducing ~0.35 logit drift across 28 quantized layers when a round batch reaches `>= 64` rows (for example `W=15, J=5` once `>= 1` n-gram candidate is active). On prompts with near-tied top-2 logits (`< 0.1` gap), this backend kernel switch can flip a greedy tie; with `-fa off` or `M < 64` (`W=4, J=4, G=4`), `one_chunk`/GEMM precision stays aligned.

## `WP5.A` - SWA / ISWA Tier 1 (`--swa-full`) implementation & Tier 2 empirical study

### Production changes (`Tier 1`: `--swa-full` / `swa_keep_all = true`)

- **`llama_kv_cache::supports_lookahead_cell_snapshot()` (`src/llama-kv-cache.cpp:1404-1411`):** Extended from `n_swa == 0` to allow either `(n_swa == 0 && swa_type == LLAMA_SWA_TYPE_NONE)` or `(n_swa > 0 && swa_keep_all && (swa_type == LLAMA_SWA_TYPE_STANDARD || swa_type == LLAMA_SWA_TYPE_CHUNKED))` while keeping compact evicting SWA (`!swa_keep_all`), non-causal `LLAMA_SWA_TYPE_SYMMETRIC` (even when `swa_keep_all = true`), multistream (`n_stream != 1`), cross-context shared caches, speculative checkpoints (`!sc_info.empty()`), and pending shifts (`get_has_shift()`) rejected.
- **`llama_get_lookahead_kv_cells()` & `llama_lookahead_context_supported()` (`src/llama-context.cpp:5641-5687`, `src/llama-ext.h:59-68`):** Added `llama_kv_cache_iswa` support requiring both `get_base()` and `get_swa()` to satisfy `supports_lookahead_cell_snapshot()` with matching capacities (`cells_base.size() == cells_swa.size()`), reporting `*free_cells = std::min(free_base, free_swa)`. Explicitly rejected draft/assistant-only architectures (`LLM_ARCH_EAGLE3`, `LLM_ARCH_DFLASH` including `VARIANT_DSPARK` block-uniform SWA, `LLM_ARCH_HY_V4_NEXT_DFLY`, `LLM_ARCH_GEMMA4_ASSISTANT`).
- **Explicit `--swa-full` server policy (`tools/server/server-context.cpp:1544-1569`):** Pure-attention SWA models launched with `--lookahead-mode reference` without `--swa-full` fail closed at startup with `lookahead reference mode on sliding-window attention (SWA) models requires --swa-full`; startup readiness logs now record `swa_full = 'true'|'false'`.

### `WP5.A` CPU validation performed

- **Fixtures:** Real SWA fixture `gemma-3-270m-it-Q4_0.gguf` (`unsloth/gemma-3-270m-it-GGUF`, 231 MB, SHA-256 `e479ea2962bdcdc7e6321b91148b9ac2f516f649e0921412561d4936aadef158`, `LLAMA_SWA_TYPE_STANDARD`, `n_swa = 512`, 18 layers = 3 global + 15 SWA, `n_vocab = 262144`) plus synthetic F32 `test-llama-archs` fixtures (`gemma3-dense.gguf`, `gemma4-dense.gguf`, `gemma4-moe.gguf`, `llama4-moe.gguf`, `lfm2-dense.gguf`).
- **`build/` CTests (`-j 1`):** 23/23 passed (`test-kv-cache` direct `llama_kv_cache` + `llama_kv_cache_iswa` assertions across `STANDARD`/`CHUNKED`/`SYMMETRIC` and `swa_full = false|true`, `test-lookahead-commit`, all 15 `lookahead-model-*` tests on `Qwen3-0.6B-Q4_0.gguf`, and all 6 `lookahead-swa-model-*` tests on `gemma-3-270m-it-Q4_0.gguf`, including `lookahead-swa-model-long-prompt` past `n_swa = 512` and `lookahead-swa-model-server-http` covering startup rejection without `--swa-full`, default/compact parity, SSE, stop words, grammar, cancellation, and post-window `pos > 512` sequential LCP prefix reuse).
- **`build-nontools/` (`-DLLAMA_BUILD_TOOLS=OFF`):** 2/2 passed (`test-kv-cache`, `test-lookahead-commit`).
- **Post-window (`pos = 562 > n_swa = 512`) coupled serial oracle on `gemma-3-270m-it-Q4_0.gguf`:** Both `-fa off` and `-fa on` passed across all 5 coupled output rows (`max_abs_logit_diff = 0`).
- **Synthetic architecture matrix (`pos = 45 > n_swa = 32`):** `gemma3-dense.gguf` (`7.45e-8` `-fa off`, `1.04e-7` `-fa on`), `gemma4-dense.gguf` (`8.79e-5` / `7.59e-5`), `gemma4-moe.gguf` (`1.11e-4` / `1.06e-4`), and `llama4-moe.gguf` (`CHUNKED`, `1.19e-5` `-fa off`/`on`) all passed `test-lookahead-serial --swa-full`; `lfm2-dense.gguf` (`llama_memory_hybrid_iswa` + `--swa-full`) deterministically failed closed at startup.
- **Router `--models-preset` check:** Verified on `gemma-3-270m-it-Q4_0.gguf` that a preset with `swa-full = true` + `lookahead-mode = reference` serves HTTP 200 with `draft_n_accepted > 0`, while omitting `swa-full` fails closed cleanly with `requires --swa-full`.

### Tier 2 (`swa_full = false` compact evicting ring) empirical study

Measured on `gemma-3-270m-it-Q4_0.gguf` (`n_swa = 512`, 3 global + 15 SWA layers, 1,024 B/cell/layer, Mode 1 defaults `W=15, J=5, G=15`, `n_seq_max = 31`, `n_ubatch = 512`) and synthetic `gemma3-dense.gguf` (`n_swa = 32`, `size_base = 512`, `size_swa = 256`):

| `n_ctx` | 1-slot compact (`seq=1`) | Current unified (`seq=31`, `swa_full=false`) | Tier 1 (`--swa-full`) | Hypothetical Tier 2 decoupled ring |
|---:|---:|---:|---:|---:|
| 2,048 | 21.00 MiB (`1024`) | 36.00 MiB (`2048`) | **36.00 MiB (`2048`)** | 24.75 MiB (`1280`) |
| 8,192 | 39.00 MiB (`1024`) | 144.00 MiB (`8192`) | **144.00 MiB (`8192`)** | 42.75 MiB (`1280`) |
| 16,384 | 63.00 MiB (`1024`) | 288.00 MiB (`16384`) | **288.00 MiB (`16384`)** | 66.75 MiB (`1280`) |
| 32,768 | 111.00 MiB (`1024`) | 336.00 MiB (`16384`) | 576.00 MiB (`32768`) | **114.75 MiB (`1280`)** |
| 65,536 | 207.00 MiB (`1024`) | 432.00 MiB (`16384`) | 1,152.00 MiB (`65536`) | **210.75 MiB (`1280`)** |

- **Zero overhead in common regimes:** Up to `n_ctx = 16,384` on `n_swa = 512` (and up to `n_ctx = 131,072` on `n_swa = 4096`), upstream's unified `size_swa = GGML_PAD(min(size_base, n_swa * n_seq_max + n_ubatch), 256)` already saturates at `size_base`, so Tier 1 (`--swa-full`) uses the exact same KV memory as `swa_full = false`; real savings at `64k` (`210.75 MiB` vs `1,152.00 MiB`, `5.47x` smaller) require decoupling `size_swa` from internal `n_seq_max`.
- **Post-wrap coupled oracle & `find_slot` boundary proof:** At `pos = 260 > size_swa = 256` on `gemma3-dense.gguf`, `free_swa = 0` (`free_base = 252`), and a single-ubatch coupled lookahead round recycled 4 shared masked prefix cells (`swa_pos_min: 4 -> 8`, `base_pos_min = 0`) while matching the `--swa-full` serial oracle across all output rows (`max_abs_logit_diff = 5.07e-7`). Because `llama_kv_cache::find_slot()` (`src/llama-kv-cache.cpp:1231, 1244`) tests `is_masked_swa(n_swa, swa_type, pos_cell, cells.seq_pos_max(seq) + 1)` - i.e., `round_start` - once before `apply_ubatch()` in a single-ubatch round (`n_ubatch >= batch_rows`), active-window cells `[round_start - n_swa + 1, round_start - 1]` are never overwritten even by depth `J - 1` rows or on 0-accepted/aborted rounds.
- **`LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY` SWA checkpoint cost:** At `pos = 600` on `gemma-3-270m-it-Q4_0.gguf`, `PARTIAL_ONLY` serialized `7.51 MiB` (`save = 612.3 us`, `restore = 720.3 us` on CPU) versus `9.27 MiB` full sequence state.

### Posterior follow-up phase: `WP-SWA-Tier2` (atomic 4-part compact-ring SWA enablement)

Compact SWA (`swa_full = false`) remains **gated closed** in Phase 1 and is scheduled as a dedicated posterior follow-up work package (`WP-SWA-Tier2` / `LOOKAHEAD_SERVER_DESIGN.md` Stage 5C) where **all four coupled components must land together atomically**:

1. **Slot-decoupled `size_swa` (`src/llama-kv-cache-iswa.cpp:74`):** Size compact unified `kv_swa` from active request slots (`n_parallel`) plus bounded speculative round headroom (`max_round_rows` / `n_ubatch`) instead of `n_swa * n_seq_max`. (Without this, `size_swa` already equals `size_base` up to `(1 + W + G) * n_swa + n_ubatch`.)
2. **Masked-recyclable `kv_swa` preflight (`src/llama-context.cpp`, `src/llama-kv-cache.cpp`):** Count `empty_cells + masked_recyclable_cells` on `kv_swa` (`is_masked_swa(n_swa, swa_type, pos_cell, cells.seq_pos_max(s) + 1)` across all attached sequences) while keeping `kv_base` on physical empty cells. (Without this, `free_swa == 0` disables lookahead once `pos >= size_swa`.)
3. **Split `kv_base` / `kv_swa` lease-floor bounds (`tools/server/server-lookahead-sequences.h:42, 74, 96`):** Check `kv_base->seq_pos_min(owner) == owner_base_min_` separately from `kv_swa->seq_pos_min(owner)` (`owner_swa_min_ <= kv_swa_min <= round_start - n_swa + 1` for `STANDARD` or `(round_start / n_swa) * n_swa` for `CHUNKED`). (Without this, `apply_ubatch`'s masked-cell purge advances `seq_pos_min(owner)` and triggers false prefix-loss quarantine.)
4. **Single-ubatch atomicity lock + compact-SWA `do_checkpoint` / LCP slot-reuse integration (`tools/server/server-context.cpp:1507, 5128`):** Enforce `n_ubatch >= round_rows` as a hard invariant for compact SWA (or pair multi-ubatch execution with `LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY` `O(n_swa)` checkpoints), and verify end-to-end compatibility with `llama-server` compact-SWA prompt checkpoints (`do_checkpoint`, `n_swa > 0`) and LCP prefix reuse across sequential requests.

## `WP5.B` - Hybrid / Recurrent Memory Feasibility, Pre-Load Fail-Closed Hardening & Empirical Parity Study

### Production pre-load & startup fail-closed hardening

- **Architecture predicates exported (`src/llama-arch.h`, `src/llama-arch.cpp`, `src/llama-ext.h`, `src/llama-model.cpp`, `src/llama-context.cpp`):** Added `llm_arch_is_draft`, `llm_arch_has_encoder`, and `llm_arch_has_decoder` alongside `llm_arch_is_recurrent`, `llm_arch_is_hybrid`, and `llm_arch_is_diffusion`, exported the `llama_arch_*` wrappers in `src/llama-ext.h`, replaced the hardcoded draft-arch switch in `llama_lookahead_context_supported` with `llm_arch_is_draft`, and populated `common_gguf_info.{has_encoder, has_decoder, is_enc_dec, is_recurrent, is_hybrid, is_diffusion, is_draft}` (`common/common.h`, `common/common.cpp`).
- **Zero-allocation GGUF preflight rejection (`tools/server/server-models.h`, `tools/server/server-models.cpp`, `tools/server/server-context.cpp`):** Router slot-context resolution (`resolve_slot_context_length` via `server_model_meta`) and standalone `server_prepare_lookahead_params` inspect the GGUF header and reject recurrent, hybrid, encoder/encoder-decoder, diffusion, draft, and decision models **before** mutating `params`, loading model weights, or inflating `params.n_seq_capacity = 1 + W + G` (`31` sequences), preventing a `645 MiB` (`9.59x`) recurrent-state allocation spike on matrix-state hybrids like `Qwen3.5-0.8B` (or multi-GiB spikes on `27B`-`35B` hybrids) prior to failure. `server_context::load_model` retains defense-in-depth post-load checks (`llama_lookahead_context_supported`, `common_get_decision_type`, and `--swa-full` for SWA models).
- **Dedicated `WP5.B` test suite (`tests/test-lookahead-hybrid.cpp`, `tests/test-lookahead-server-context.cpp`, `tests/CMakeLists.txt`):**
  - `test-lookahead-server-context` verifies GGUF-header pre-load rejection without `params` mutation (`n_parallel == -1`, `kv_unified == false`, `n_seq_capacity == 0`) and `server.load_model` fail-closed rejection across synthetic GGUF headers for `qwen35`, `granitehybrid`, `lfm3`, `mamba2`, `t5`, `t5encoder`, `dream`, `dflash`, and `llama` decision models under `swa_full = {false, true}`.
  - `test-lookahead-hybrid` (wired into CTest via `test-generate-lookahead-hybrid-models` across `qwen35`, `granitehybrid`, `lfm2`, `mamba2`, `lfm3` compact, and `lfm3 --swa-full`, plus optional `-DLLAMA_LOOKAHEAD_HYBRID_TEST_MODEL=...` without requiring `mtmd` or tools) executes four suites against a fresh serial single-token oracle:
    1. Fail-closed `llama_lookahead_context_supported`, `llama_get_lookahead_kv_cells`, and `server_lookahead_preflight` (`kv_unknown`).
    2. Linear-speculation `LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY` checkpoint size scaling (`O(1)` in `n_ctx` on non-SWA `llama_memory_hybrid`, `< full` state on `llama_memory_hybrid_iswa`) and partial-acceptance restore + replay parity.
    3. Coupled Mode 1 (`W=3, J=4, G=2` with `2` seeded non-EOG candidates and `--measure` `W=15, J=5, G=15` with all `15` candidates / `120` rows seeded) execution: proves pure `llama_memory_recurrent` deterministically rejects coupled batches (`n_seq_id > 1`) while `llama_memory_hybrid` / `llama_memory_hybrid_iswa` preserve exact row-for-row causal parity via `split_equal` at the cost of shattering into `6` (`5` on `granitehybrid`) sequential forward passes at `3/4/2` (`10` output rows verified) and `18` sequential forward passes at `15/5/15` (`120` rows).
    4. Uncoupled equal-length `K x J` (`4 x 4 = 16` rows) independent chains on temporary sequences `1..K` with owner `seq 0` pinned at `round_start - 1`: proves **1 single ubatch** across all three memory classes (`hybrid`, `hybrid_iswa`, `recurrent`), zero sibling-perturbation leakage, zero-checkpoint abort, direct `rs_rollback` (`rs_replay` and lazy `rs_idx`), and post-wrap (`pos = 260 > size_swa = 256`) compact `hybrid_iswa` multi-ubatch corruption versus `PARTIAL_ONLY` checkpoint recovery.

### Empirical measurements across synthetic F32 and real trained Q4_0 fixtures (2 CPU threads, full `120`-row `15/5/15`)

| Fixture / Arch | Memory Class | `PARTIAL_ONLY` vs Full Ckpt | Save / Load (`us`) | Coupled `3/4/2` / `15/5/15` Ubatches | Indep `4x4` Ubatches | `1`-Tok / Indep `4x4` / Coupled `15/5/15` (`ms`) | `n_ctx=4096` Mem: `seq=1` / `seq=5` / `seq=31` | Max Diff (Coupled / Indep / Perturb) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Real `LFM2-350M-Q4_0`** (`lfm2`, short-conv) | `hybrid` (`rs_idx`) | `80.3 KiB` (`O(1)`) vs `320.7 KiB` | `9.1` / `81.8` | `6` / **`18`** | **`1`** | `39.2` / **`138.5` (`3.5x`)** / `1239.7` (`31.6x`) | `48.1` / **`48.4`** / `50.4 MiB` | `0.0` / `2.38e-6` / `0.0` |
| **Real `Qwen3.5-0.8B-Q4_0`** (`qwen35`, Gated DeltaNet) | `hybrid` (`rs_replay`) | `19.27 MiB` (`O(1)`) vs `19.50 MiB` | `2645` / `3349` | `6` / **`18`** | **`1`** | `94.2` / **`332.3` (`3.5x`)** / `4155.6` (`44.1x`) | `67.3` / **`144.3`** / **`645.2 MiB` (`9.6x`)** | `0.0` / `0.276`* / `0.0` |
| Synth `qwen35` (F32) | `hybrid` (`rs_replay`) | `137.1 KiB` (`O(1)`) vs `157.6 KiB` | `12.9` / `98.7` | `6` / `18` | `1` | `3.56` / `5.45` (`1.5x`) / `82.3` (`23.1x`) | `4.13` / `4.67` / `8.15 MiB` | `1.19e-7` / `1.49e-7` / `7.45e-8` |
| Synth `granitehybrid` (F32) | `hybrid` (`n_rs=0`) | `268.1 KiB` (`O(1)`) vs `288.3 KiB` | `19.4` / `78.7` | `5` / `18` | `1` | `3.56` / `5.37` (`1.5x`) / `85.9` (`24.1x`) | `4.26` / `5.31` / `12.11 MiB` | `2.53e-7` / `2.40e-6` / `8.94e-8` |
| Synth `lfm2` (F32, SWA=32) | `hybrid_iswa` (`swa=0`) | `34.5 KiB` vs `35.0 KiB` | `11.7` / `90.3` | `6` / `18` | `1` | `2.83` / `3.39` (`1.2x`) / `58.5` (`20.7x`) | `0.50` / `0.51` / `1.31 MiB` | `2.38e-7` / `0.0` / `8.94e-8` |
| Synth `lfm3` (F32, SWA=32) | `hybrid_iswa` (`swa=0`) | `34.5 KiB` vs `81.1 KiB` | `6.7` / `110.6` | `6` / `18` | `1` | `4.83` / `5.65` (`1.2x`) / `105.3` (`21.8x`) | `4.50` / `4.51` / `5.31 MiB` | `4.62e-7` / `0.0` / `1.60e-7` |
| Synth `lfm3 --swa-full` (F32) | `hybrid_iswa` (`swa=1`) | `48.6 KiB` vs `95.2 KiB` | `10.1` / `95.0` | `6` / `18` | `1` | `4.81` / `5.56` (`1.2x`) / `98.9` (`20.6x`) | `8.00` / `8.01` / `8.06 MiB` | `4.62e-7` / `1.34e-6` / `1.04e-7` |
| Synth `mamba2` (F32) | `recurrent` (`n_rs=0`) | `536.1 KiB` (`== full`) | `40.7` / `127.3` | **rejected** (`0`) | **`1`** | n/a / `5.38` / n/a | `0.52` / `2.62` / `16.23 MiB` | n/a / `1.23e-7` / `8.94e-8` |

*\*On `Qwen3.5-0.8B-Q4_0`, `0.276` is pure `Q4_0 x Q8_0` 16-column GEMM vs 1-column GEMV rounding across 24 layers (`cosine_sim > 0.9995`), whereas 16-row `chains_a` vs 16-row `chains_b` sibling perturbation had `0.0` difference, and F32 `qwen35-dense` matched serial to `1.49e-7`.*

- **Live `llama-server` verification on real `LFM2-350M-Q4_0.gguf` and `Qwen3.5-0.8B-Q4_0.gguf`:**
  - `--lookahead-mode reference` failed closed at GGUF preflight in `36 ms` (`LFM2-350M`) and `157 ms` (`Qwen3.5-0.8B`) with `lookahead reference mode is unsupported on recurrent and hybrid attention/recurrent models` before mutating `params`, loading weights, or inflating `n_seq_capacity`.
  - `--lookahead-mode off` booted cleanly and served coherent `HTTP 200` `/v1/completions` responses on both real hybrid models.
- **Key `WP5.B` discoveries for posterior `WP-Hybrid-Chains`:**
  1. **Coupled Mode 1 is permanently non-viable on hybrids/recurrents:** `18` sequential ubatches on `120`-row `15/5/15` (`31.6x-44.1x` Q4_0 1-token latency; `>6.3x-8.8x` slower than serial even at 100% `J = 5` acceptance) cannot break even, and `n_seq_max = 31` inflates matrix-valued recurrent states (`Qwen3.5`, `Mamba-2`, `Granite-Hybrid`) by up to `9.59x`.
  2. **Owner-pinned `K x J` uncoupled chains eliminate per-round checkpoint copies:** Running `K` equal-length chains on temporary sequences `1..K` while keeping `seq 0` untouched at `round_start - 1` executes in **1 single ubatch** across `hybrid`, `hybrid_iswa`, and `recurrent`, bounds memory to `1 + K` sequences, and achieves **zero-checkpoint (`0.00 ms`) abort and full-accept commit**, avoiding `~6.0 ms` (`~40 MiB` memcpy) per round on `Qwen3.5-0.8B`.
  3. **Sequence-keyed `rs_idx` lazy rollback invariant (`src/llama-memory-recurrent.cpp:256, 324`):** When `rs_replay == false` (`LFM2`, `LFM3`, `Nemotron-H`), `llama_memory_recurrent::seq_rm(s, p0, -1)` stores the rollback offset in `rs_idx[s]` (keyed by `seq_id`), whereas `llama_memory_recurrent::seq_cp(src, dst)` copies cell state (`tail`, `rs_pend`) without copying `rs_idx[src]`. Posterior `WP-Hybrid-Chains` must either materialize `rs_idx[selected]` on `selected` before `seq_cp(selected, 0)` or extend `seq_cp` to copy `rs_idx`.

### End-to-end roadmap status (`<<< WE ARE HERE`)

1. **[DONE] Phase 1 `WP0`-`WP4` (`Stage 0`-`Stage 1`):** Baseline differential traces, Jacobi window/n-gram pool helpers, internal sequence reservation (`1 + W + G`), pre-commit stop probe, and `--lookahead-mode reference` integration on CPU pure non-SWA causal attention.
2. **[DONE] Phase 1 `WP5.A` (`Stage 5A`):** Production Tier 1 (`--swa-full`) `llama_kv_cache_iswa` support (`STANDARD` and `CHUNKED`) verified past `pos > n_swa`, plus Tier 2 compact-ring empirical study (gated closed in Phase 1).
3. **[DONE] Phase 1 `WP5.B` (`Stage 5B`):** `test-lookahead-hybrid` empirical study across `hybrid`, `hybrid_iswa`, and `recurrent` + zero-allocation GGUF preflight fail-closed gates (`Coupled Mode 1` permanently excluded on hybrids/recurrents; `1`-ubatch owner-pinned `K x J` uncoupled chain design proven).
4. **[IN PROGRESS] Phase 1 `WP6` - GPU validation, benchmarks & user docs `<<< WE ARE HERE`:** Run accelerator (CUDA/Vulkan/Metal) parity and multi-workload `W/J/G` throughput/acceptance sweeps (starting with `Gemma 4 26B-A4B` SWA MoE on CPU + GPU), add `--lookahead-mode reference` docs to `docs/speculative.md`, and close Phase 1.
5. **[NEXT] `Stage 2A` - Bounded shared-prefix tree verifier:** Tree planner (`B_nodes`, `B_paths`), multi-sequence ancestry mask, sibling-perturbation invariance, and greedy commit/bonus verification on pure attention + Tier 1 `--swa-full`.
6. **[NEXT] `Stage 2B` - Stochastic sampling (`temperature > 0`) & zero-clone raw-logit proposals (pulled forward):** Switch `proposal()` / top-N extraction to raw finite logits (`0` RNG draws, `0` per-row sampler clones) and validate lossless staged stochastic `target()` draws (`temp`, `top_k`, `top_p`, `min_p`, penalties, `DRY`, grammar) across multi-seed statistical distribution tests on both Mode 1 and Stage 2A trees before building the top-N generators.
7. **[NEXT] `Stage 3` (reordered) - `Mode 3: window-topn`:** Simpler guessed-future-window top-N generator validating the full `raw-logit top-N -> tree planner -> Stage 2A/2B verifier -> greedy/stochastic commit` pipeline end-to-end.
8. **[NEXT] `Stage 4` (reordered) - `Mode 2: trajectory-topn`:** Jacobi trajectory candidate harvesting and alignment layered onto the proven Stage 2A/2B/3 tree and stochastic stack; A/B comparison against Modes 1 and 3.
9. **[PARALLEL EXPANSIONS] `Stage 5C` (`WP-SWA-Tier2`) & `WP-Hybrid-Chains`:** Atomic 4-part compact-ring SWA (`swa_full = false`) enablement, and `1 + K` single-ubatch uncoupled chain verification (`rs_idx`-safe) for hybrid/recurrent models reusing top-K candidate paths and Stage 2B stochastic sampling.
10. **[LATER] `Stage 6` - `--parallel > 1` concurrency:** Ordinary multi-slot coexistence with a lookahead reservation first, followed by pooled multi-session lookahead isolation and sanitizer/GPU stress tests.

### Reproducible CPU & GPU validation / benchmark commands

**CPU CTest validation (pure non-SWA + Tier 1 SWA + `WP5.B` hybrid/recurrent):**

```sh
cmake -S . -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=OFF -DGGML_OPENMP=OFF \
  -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=ON -DLLAMA_BUILD_TOOLS=ON -DLLAMA_BUILD_SERVER=ON \
  -DLLAMA_LOOKAHEAD_TEST_MODEL=/path/to/Qwen3-0.6B-Q4_0.gguf \
  -DLLAMA_LOOKAHEAD_SWA_TEST_MODEL=/path/to/gemma-3-270m-it-Q4_0.gguf \
  -DLLAMA_LOOKAHEAD_HYBRID_TEST_MODEL=/path/to/LFM2-350M-Q4_0.gguf
cmake --build build --target \
  llama-server test-llama-archs test-kv-cache test-server-component test-arg-parser \
  test-lookahead-commit test-lookahead-hybrid test-lookahead-server-context \
  test-lookahead-serial test-lookahead-rounds test-lookahead-sampling -j 2
ctest --test-dir build -j 1 --output-on-failure \
  -R "^(test-kv-cache$|test-lookahead-commit$|test-generate-lookahead-hybrid-models$|test-lookahead-hybrid-|lookahead-model-|lookahead-swa-model-|lookahead-hybrid-model$)"
```

**GPU validation & throughput benchmark (CUDA / Vulkan / Metal host; not executed in this CPU-only sandbox):**

```sh
cmake -S . -B build-cuda -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON \
  -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=ON -DLLAMA_BUILD_TOOLS=ON -DLLAMA_BUILD_SERVER=ON \
  -DLLAMA_LOOKAHEAD_TEST_MODEL=/path/to/Qwen3-0.6B-Q4_0.gguf
cmake --build build-cuda --target \
  llama-server llama-lookahead test-lookahead-server-context test-lookahead-serial \
  test-lookahead-rounds test-lookahead-sampling -j 4
ctest --test-dir build-cuda -j 1 --output-on-failure -R "^lookahead-model-"

# Compare baseline (-np 1) vs lookahead (--lookahead-mode reference) wall-clock TPS & acceptance on GPU:
./build-cuda/bin/llama-server -m /path/to/model.gguf -ngl 99 -c 4096 -b 512 -ub 512 -np 1 --port 8081 --metrics
./build-cuda/bin/llama-server -m /path/to/model.gguf -ngl 99 -c 4096 -b 512 -ub 512 --lookahead-mode reference --port 8082 --metrics
```
