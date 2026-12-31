# Phase 1 progress

## Baseline

Worktree: `lookahead-speculative-decoding`, starting at `d70495042a9c58d1b9ff3a9b8c04db3fd465f24d` (code parent `719e022947a32afd969f72d85c3f580f0b31ccf2`). The earlier experimental checkout remains untouched. The phase 1 plan is currently untracked, as are the new helper and this progress note.

Built the clean CPU `llama-server`, `llama-lookahead`, and `test-server-component` with CMake/Ninja Release, `GGML_NATIVE=OFF`, `GGML_OPENMP=OFF`, and `LLAMA_CURL=OFF`. A normal `/completion` request returned HTTP 200 and 16 tokens with `tiny-llama-8L.gguf`, a synthetic random-weight model (SHA-256 `97d954b75fe0fd454a95fd5bd2bc269a2799a901e40da2159e3819aa04a08c14`). The clean lookahead example also ran. With `-n 16`, that standalone example reported 17 predicted tokens; this confirms that server output-limit handling must not blindly reproduce the example's limit condition.

## Implemented so far

`tools/server/server-lookahead.h` contains an experimental, bounded, standalone reference state/round planner. It is **not wired into `llama-server`**. It models the reference Jacobi window, n-gram deduplication and ring replacement, row tokens/positions/sequence memberships/output flags, and candidate-to-row mapping. `tests/test-server-component.cpp` has focused state, batch-plan, ring and validation tests. There is no CLI mode, capacity reservation, sampler integration, commit/cleanup, checkpoint handling or fallback yet.

The initial planner rejects `J < 3`: inspection shows that the reference loop produces no last-level lookahead output rows for `J=2`. This tightens the implementation-plan minimum; `J=2` needs separate semantics before it can be supported.

## Validation actually run

- Full `test-server-component`: 110 tests, 1,450 assertions, 0 failures after the helper and tests were built.
- A separate, locally instrumented copy of the unchanged reference example compared each round's actual batch tokens, positions, memberships, output flags, window and n-gram candidates against the new helper. With forced greedy token 100 and the synthetic GGUF, these settings matched: `W/J/G=1/3/2` (23 rounds, 42 accepted); `2/3/2` (23, 42); `5/4/2` (17, 48); `8/6/3` (16, 49); `15/5/15` (14, 51). A non-forced greedy prompt at default parameters matched over 55 rounds with 6 accepted. These are functional tests, not benchmarks or proof for other models/backends. The instrumented source is `/home/user/lookahead-reference-differential.cpp`; it is not part of the checked-in server.
- The isolated C++ header smoke test compiled with `-Wall -Wextra -Werror` and passed.

## Remaining work

Complete phase 1 WP2-WP6: allocate independent sequence IDs and output/batch capacity, integrate real server scheduling and sampler/stream handling, commit and safely clean the chosen path, gate unsupported settings, test errors and request isolation, investigate hybrid checkpoint semantics, and benchmark. Expand the new differential harness and randomized/adversarial tests, and add real model/backend coverage. Until then, **the requested port is incomplete and must not be presented as usable**. No changes have been committed or pushed in this worktree.

## Audit follow-up

- The helper now calculates a bounded estimate for state plus one worst-case plan and one verifier candidate copy, including the dense pool, both index arrays, windows, rows, memberships and candidate payloads. The 256 MiB estimate is not a hard process or aggregate server allocation cap; allocator overhead, multiple plans/requests, KV, logits and allocation failure still require integration-level handling.
- The exact representable-position boundary is covered for both `W=1` and `W>1`.
- A deterministic in-repository independent state/batch oracle (`tests/test-server-lookahead-oracle.h`) compares every vocabulary key, physical ring contents exposed through candidates, windows, rows, positions, memberships, output flags and candidate row indices across varied dimensions and collision-heavy scripted inputs. It uses no model. It does not test the example's sampler, verification decisions, selected path, server/KV semantics or real model logits; WP1's full reference-trace gate is still open. The earlier external instrumented comparison uses the standalone example's samples and verification logic and therefore does not establish independent verification or server correctness.
- There is still no server setting or scheduler integration. The single-slot, pure-attention, greedy and resource gates must be implemented before exposing one.
- Added a model-independent candidate selector mirroring the reference's first-active-path selection and filtering. Scripted unit tests cover no match, partial and full matches, switching between matching candidates, an early stop and invalid rows. These do not establish real model/sampler behavior, KV commit, independent standalone trace parity, or server integration.
- Added `tests/lookahead-reference-differential.py` and its test-only patch. On Linux with an existing shared-library build and local compatible GGUF, run `python3 tests/lookahead-reference-differential.py --build-dir build-phase1 --model /path/to/model.gguf`. It verifies the pinned example SHA-256, instruments a temporary copy and compares actual batch rows and candidate-selector picks against the example. Five W/J/G configurations passed with both ordinary and strongly biased greedy sampling on the synthetic fixture. This uses the example's own samples, and is not an independent target-logit or server correctness test; it is not part of automatic CTest because it requires a model, compiler and `patch`.
- Current full component suite: 113 tests, 1,470 assertions, no failures. A separate synthetic helper/oracle exercise passed AddressSanitizer and UndefinedBehaviorSanitizer; it is not a sanitizer run of the server or full suite. No server code, HTTP integration, hybrid tests or performance benchmark were added.
