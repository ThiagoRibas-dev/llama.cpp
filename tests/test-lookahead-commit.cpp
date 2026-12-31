// Pure failure-injection tests for the test-only lookahead commit seam.
#include "../tools/server/server-lookahead-round-commit.h"
#include "../tools/server/server-lookahead-sequences.h"
#include "../tools/server/server-lookahead-window-stage.h"
#include "lookahead-test-memory.h"

#include <cstdio>
#include <limits>

#define CHECK(c) do { if (!(c)) { std::fprintf(stderr, "failed at line %d: %s\n", __LINE__, #c); return false; } } while (false)

struct trace {
    std::array<int, 8> values{};
    size_t size = 0;
    void add(int x) noexcept { if (size < values.size()) values[size++] = x; }
};
struct fake_lease {
    trace & events;
    llama_memory_t memory;
    bool active = true, poisoned = false, allow_commit = true, allow_abort = true, throw_commit = false;
    uint64_t generation_ = 8;
    int commits = 0, aborts = 0;
    llama_seq_id selected = -1;
    llama_pos start = -1, end = -1;
    uint64_t generation() const { return generation_; }
    bool owns(llama_memory_t m, uint64_t g) const { return active && !poisoned && m == memory && g == generation_; }
    void poison(uint64_t g) noexcept { if (g != 0 && g == generation_) poisoned = true; }
    bool commit(llama_seq_id id, llama_pos from, llama_pos to) {
        ++commits; events.add(1); selected = id; start = from; end = to;
        if (throw_commit) throw 1;
        if (allow_commit) active = false;
        return allow_commit;
    }
    bool abort() {
        if (poisoned) return false;
        ++aborts; events.add(4);
        if (allow_abort) active = false;
        return allow_abort;
    }
};
struct fake_sampling {
    trace & events;
    bool ready = true, allow_commit = true, terminal = false, same_live = true, throw_commit = false;
    size_t count = 2;
    int commits = 0, discards = 0;
    bool same_live_sampler() const { return same_live; }
    bool ready_to_commit() const { return ready && same_live && !terminal && count > 0; }
    size_t staged_target_count() const { return count; }
    llama_token staged_target_at(size_t i) const { return (llama_token) (40 + i); }
    bool commit() {
        ++commits; events.add(2); terminal = true;
        if (throw_commit) throw 2;
        return allow_commit;
    }
    void discard() noexcept { ++discards; events.add(5); terminal = true; }
};
struct fake_window {
    trace & events;
    bool ready = true, allow_commit = true, terminal = false, throw_commit = false;
    uint64_t base_rev = 4, live_rev = 4;
    int commits = 0, discards = 0;
    uint64_t base_revision() const noexcept { return base_rev; }
    bool same_live_revision() const noexcept { return live_rev == base_rev; }
    bool matches_revision(uint64_t expected) const noexcept { return base_rev == expected && same_live_revision(); }
    bool ready_to_commit() const { return ready && same_live_revision() && !terminal; }
    bool commit() {
        ++commits; events.add(3); terminal = true;
        if (throw_commit) throw 3;
        return allow_commit;
    }
    void discard() noexcept { ++discards; events.add(6); terminal = true; }
};
using round_commit = server_lookahead_round_commit<fake_lease, fake_sampling, fake_window>;
static auto memory() { return reinterpret_cast<llama_memory_t>(uintptr_t(1)); } // compared only, never dereferenced
static auto other_memory() { return reinterpret_cast<llama_memory_t>(uintptr_t(2)); }

static bool successful_commit() {
    trace t; fake_lease l{t, memory()}; fake_sampling s{t}; fake_window w{t};
    round_commit c(l, s, w, memory(), l.generation(), w.base_revision(), 10, 3, 3);
    server_lookahead_committed_tokens out;
    CHECK(!c.take(out));
    CHECK(c.commit() == round_commit::result::committed);
    CHECK(t.size == 3 && t.values[0] == 1 && t.values[1] == 2 && t.values[2] == 3);
    CHECK(l.selected == 3 && l.start == 10 && l.end == 12 && l.aborts == 0 && !l.poisoned);
    CHECK(c.cancel() == round_commit::result::already_finished);
    out.size = 1; out.tokens[0] = 99;
    CHECK(!c.take(out) && out.size == 1 && out.tokens[0] == 99);
    out.size = 0;
    CHECK(c.take(out) && out.size == 2 && out.tokens[0] == 40 && out.tokens[1] == 41);
    CHECK(!c.take(out) && c.commit() == round_commit::result::already_finished);
    return true;
}

static bool rejected_and_cancelled() {
    for (int failure = 0; failure < 4; ++failure) {
        trace t; fake_lease l{t, memory()}; fake_sampling s{t}; fake_window w{t};
        llama_pos start = failure == 2 ? std::numeric_limits<llama_pos>::max() : failure == 3 ? -1 : 10;
        int max = failure == 0 ? 1 : failure == 1 ? 33 : 3;
        round_commit c(l, s, w, memory(), l.generation(), w.base_revision(), start, 3, max);
        server_lookahead_committed_tokens out;
        CHECK(c.commit() == round_commit::result::rejected);
        CHECK(l.aborts == 1 && l.commits == 0 && !l.active && !l.poisoned && s.discards == 1 && w.discards == 1);
        CHECK(s.commits == 0 && w.commits == 0 && !c.take(out));
    }
    {
        trace t; fake_lease l{t, memory()}; fake_sampling s{t}; fake_window w{t};
        round_commit c(l, s, w, memory(), l.generation(), w.base_revision(), 10, 3, 3);
        CHECK(c.cancel() == round_commit::result::cancelled);
        CHECK(l.aborts == 1 && !l.poisoned && s.discards == 1 && w.discards == 1);
        CHECK(c.commit() == round_commit::result::already_finished);
    }
    {
        trace t; fake_lease l{t, memory()}; fake_sampling s{t}; fake_window w{t};
        l.allow_abort = false;
        round_commit c(l, s, w, memory(), l.generation(), w.base_revision(), 10, 3, 3);
        CHECK(c.cancel() == round_commit::result::quarantine);
        CHECK(l.aborts == 1 && l.active && l.poisoned && s.discards == 1 && w.discards == 1);
    }
    {
        trace t; fake_lease l{t, memory()}; fake_sampling s{t}; fake_window w{t};
        l.allow_abort = false;
        round_commit c(l, s, w, memory(), l.generation(), w.base_revision(), 10, 3, 1); // two sampled tokens exceed bound
        server_lookahead_committed_tokens out;
        CHECK(c.commit() == round_commit::result::quarantine);
        CHECK(l.aborts == 1 && l.commits == 0 && l.poisoned && s.discards == 1 && w.discards == 1 && !c.take(out));
    }
    {
        trace t; fake_lease l{t, memory()}; fake_sampling s{t}; fake_window w{t};
        round_commit c(l, s, w, memory(), l.generation(), w.base_revision(), 10, 3, 3);
        ++l.generation_; // another lease acquisition must never be aborted or poisoned
        CHECK(c.cancel() == round_commit::result::quarantine);
        CHECK(l.aborts == 0 && l.active && !l.poisoned && s.discards == 1 && w.discards == 1);
    }
    {
        trace t; fake_lease l{t, memory()}; fake_sampling s{t}; fake_window w{t};
        round_commit c(l, s, w, other_memory(), l.generation(), w.base_revision(), 10, 3, 3);
        CHECK(c.quarantine() == round_commit::result::quarantine);
        CHECK(l.aborts == 0 && l.active && !l.poisoned && s.discards == 1 && w.discards == 1);
    }
    {
        trace t; fake_lease l{t, memory()}; fake_sampling s{t}; fake_window w{t};
        const auto batch_generation = l.generation();
        ++l.generation_; // reacquired before the finalizer itself is constructed
        round_commit c(l, s, w, memory(), batch_generation, w.base_revision(), 10, 3, 3);
        CHECK(c.commit() == round_commit::result::quarantine);
        CHECK(l.aborts == 0 && l.commits == 0 && l.active && !l.poisoned);
    }
    for (int which = 0; which < 3; ++which) {
        trace t; fake_lease l{t, memory()}; fake_sampling s{t}; fake_window w{t};
        const uint64_t batch_rev = w.base_revision();
        if (which == 0) s.same_live = false;
        else if (which == 1) ++w.live_rev; // post-stage window mutation
        else { ++w.base_rev; ++w.live_rev; } // pre-stage window mutation relative to batch
        round_commit c(l, s, w, memory(), l.generation(), batch_rev, 10, 3, 3);
        CHECK(c.cancel() == round_commit::result::quarantine);
        CHECK(l.aborts == 0 && l.active && l.poisoned && s.discards == 1 && w.discards == 1);
    }
    return true;
}

static bool quarantine_paths() {
    for (int failure = 0; failure < 11; ++failure) {
        trace t; fake_lease l{t, memory()}; fake_sampling s{t}; fake_window w{t};
        const uint64_t batch_rev = w.base_revision();
        if (failure == 8) { ++w.base_rev; ++w.live_rev; } // window changed between batch and stage
        round_commit c(l, s, w, memory(), l.generation(), batch_rev, 10, 3, 3);
        if (failure == 0) ++l.generation_; // never abort or poison a reacquired lease
        if (failure == 1) l.allow_commit = false;
        if (failure == 2) s.allow_commit = false;
        if (failure == 3) w.allow_commit = false;
        if (failure == 4) l.throw_commit = true;
        if (failure == 6) s.ready = false;
        if (failure == 7) w.ready = false;
        if (failure == 9) s.throw_commit = true;
        if (failure == 10) w.throw_commit = true;
        const auto ret = failure == 5 ? c.quarantine() : c.commit();
        CHECK(ret == round_commit::result::quarantine);
        CHECK(l.aborts == 0 && s.discards == 1 && w.discards == 1);
        CHECK(l.poisoned == (failure != 0));
        CHECK(w.commits == (failure == 3 || failure == 10 ? 1 : 0));
        server_lookahead_committed_tokens out;
        CHECK(!c.take(out) && c.commit() == round_commit::result::already_finished);
    }
    return true;
}

static bool real_lease_and_window_paths() {
    using real_commit = server_lookahead_round_commit<
            server_lookahead_sequences, fake_sampling, server_lookahead_window_stage>;
    constexpr int V = 256, W = 2, J = 3, G = 2;
    const auto budget = server_lookahead_reference::estimated_payload_bytes(V, W, J, G);

    for (int path = 0; path < 9; ++path) {
        trace t;
        lookahead_test_memory m;
        m.positions[0] = {0, 1, 2, 3};
        m.positions[5] = {0, 1, 2, 3}; // unrelated sequence
        server_lookahead_sequences l(1, 6, 2, 2);
        CHECK(l.acquire(&m));
        const auto batch_generation = l.generation();
        m.positions[0].insert(4); // root evaluated
        m.positions[3].insert(4);
        m.positions[3].insert(5); // selected candidate evaluated

        server_lookahead_reference live_window(V, W, J, G);
        const auto batch_window_rev = live_window.get_revision();
        if (path == 6 || path == 7) {
            live_window.advance({120, 121}, true); // untracked mutation before stage construction
        }
        const auto pre_stage_rev = live_window.get_revision();
        server_lookahead_window_stage w(live_window, budget);
        w.advance({130, 131}, true);

        fake_sampling s{t};
        if (path == 4) s.allow_commit = false; // partial commit after KV commit succeeds
        if (path == 8) CHECK(l.abort() && l.acquire(&m)); // reacquired lease before coordinator

        const int32_t max_tokens = path == 2 ? 1 : J; // path 2 rejects count (2) > max_tokens (1)
        real_commit c(l, s, w, &m, batch_generation, batch_window_rev, 4, 3, max_tokens);
        server_lookahead_committed_tokens out;

        if (path == 0) {
            CHECK(c.commit() == real_commit::result::committed && c.take(out));
            CHECK(out.size == 2 && out.tokens[0] == 40 && out.tokens[1] == 41);
            CHECK(!w.has_snapshot() && live_window.get_revision() == 1);
            CHECK(!l.active() && !l.poisoned() && m.seq_pos_max(0) == 5);
            CHECK(l.acquire(&m) && l.abort());
        } else if (path == 1) {
            CHECK(c.cancel() == real_commit::result::cancelled && !c.take(out));
            CHECK(!w.has_snapshot() && live_window.get_revision() == 0);
            CHECK(!l.active() && !l.poisoned() && m.seq_pos_max(0) == 3);
            CHECK(l.acquire(&m) && l.abort());
        } else if (path == 2) {
            CHECK(c.commit() == real_commit::result::rejected && !c.take(out));
            CHECK(!w.has_snapshot() && live_window.get_revision() == 0);
            CHECK(!l.active() && !l.poisoned() && m.seq_pos_max(0) == 3);
            CHECK(l.acquire(&m) && l.abort());
        } else if (path == 3) {
            m.fail_remove = 0; // injected failure during selected-path KV commit
            CHECK(c.commit() == real_commit::result::quarantine && !c.take(out));
            CHECK(!w.has_snapshot() && live_window.get_revision() == 0 && s.commits == 0);
            CHECK(l.active() && l.poisoned() && !l.abort() && !l.release() && !l.acquire(&m));
        } else if (path == 4) {
            CHECK(c.commit() == real_commit::result::quarantine && !c.take(out));
            CHECK(m.seq_pos_max(0) == 5 && !w.has_snapshot() && live_window.get_revision() == 0);
            CHECK(!l.active() && l.poisoned() && !l.abort() && !l.release() && !l.acquire(&m));
        } else if (path == 5) {
            CHECK(c.quarantine() == real_commit::result::quarantine && !c.take(out));
            CHECK(!w.has_snapshot() && live_window.get_revision() == 0);
            CHECK(l.active() && l.poisoned() && !l.owns(&m) && !l.abort() && !l.release() && !l.acquire(&m));
        } else if (path == 6 || path == 7) {
            const auto ret = path == 6 ? c.commit() : c.cancel();
            CHECK(ret == real_commit::result::quarantine && !c.take(out));
            CHECK(!w.has_snapshot() && live_window.get_revision() == pre_stage_rev && s.commits == 0);
            CHECK(l.active() && l.poisoned() && !l.abort() && !l.acquire(&m));
        } else {
            CHECK(c.commit() == real_commit::result::quarantine && !c.take(out));
            CHECK(!w.has_snapshot() && live_window.get_revision() == 0 && s.commits == 0);
            CHECK(l.active() && !l.poisoned() && l.owns(&m, l.generation()) && m.seq_pos_max(0) == 3);
        }
        CHECK(m.positions[5] == std::set<llama_pos>({0, 1, 2, 3}));
        if (path < 3) for (llama_seq_id id = 1; id <= 4; ++id) CHECK(m.seq_pos_max(id) == -1);
    }
    return true;
}

int main() {
    if (!successful_commit() || !rejected_and_cancelled() || !quarantine_paths() || !real_lease_and_window_paths()) {
        return 1;
    }
    std::puts("lookahead commit failure-injection tests passed");
    return 0;
}
