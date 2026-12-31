// Pure failure-injection tests for the test-only lookahead commit seam.
#include "../tools/server/server-lookahead-round-commit.h"
#include "../tools/server/server-lookahead-sequences.h"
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
    bool active = true, allow_commit = true, allow_abort = true, throw_commit = false;
    uint64_t generation_ = 8;
    int commits = 0, aborts = 0;
    llama_seq_id selected = -1;
    llama_pos start = -1, end = -1;
    uint64_t generation() const { return generation_; }
    bool owns(llama_memory_t m, uint64_t g) const { return active && m == memory && g == generation_; }
    bool commit(llama_seq_id id, llama_pos from, llama_pos to) {
        ++commits; events.add(1); selected = id; start = from; end = to;
        if (throw_commit) throw 1;
        if (allow_commit) active = false;
        return allow_commit;
    }
    bool abort() {
        ++aborts; events.add(4);
        if (allow_abort) active = false;
        return allow_abort;
    }
};
struct fake_sampling {
    trace & events;
    bool ready = true, allow_commit = true, terminal = false, same_live = true;
    size_t count = 2;
    int commits = 0, discards = 0;
    bool same_live_sampler() const { return same_live; }
    bool ready_to_commit() const { return ready && same_live && !terminal && count > 0; }
    size_t staged_target_count() const { return count; }
    llama_token staged_target_at(size_t i) const { return (llama_token) (40 + i); }
    bool commit() { ++commits; events.add(2); terminal = true; return allow_commit; }
    void discard() noexcept { ++discards; events.add(5); terminal = true; }
};
struct fake_window {
    trace & events;
    bool ready = true, allow_commit = true, terminal = false, same_live = true;
    int commits = 0, discards = 0;
    bool same_live_revision() const { return same_live; }
    bool ready_to_commit() const { return ready && same_live && !terminal; }
    bool commit() { ++commits; events.add(3); terminal = true; return allow_commit; }
    void discard() noexcept { ++discards; events.add(6); terminal = true; }
};
using round_commit = server_lookahead_round_commit<fake_lease, fake_sampling, fake_window>;
static auto memory() { return reinterpret_cast<llama_memory_t>(uintptr_t(1)); } // compared only, never dereferenced

static bool successful_commit() {
    trace t; fake_lease l{t, memory()}; fake_sampling s{t}; fake_window w{t};
    round_commit c(l, s, w, memory(), l.generation(), 10, 3, 3);
    server_lookahead_committed_tokens out;
    CHECK(!c.take(out));
    CHECK(c.commit() == round_commit::result::committed);
    CHECK(t.size == 3 && t.values[0] == 1 && t.values[1] == 2 && t.values[2] == 3);
    CHECK(l.selected == 3 && l.start == 10 && l.end == 12 && l.aborts == 0);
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
        round_commit c(l, s, w, memory(), l.generation(), start, 3, max);
        server_lookahead_committed_tokens out;
        CHECK(c.commit() == round_commit::result::rejected);
        CHECK(l.aborts == 1 && l.commits == 0 && !l.active && s.discards == 1 && w.discards == 1);
        CHECK(s.commits == 0 && w.commits == 0 && !c.take(out));
    }
    {
        trace t; fake_lease l{t, memory()}; fake_sampling s{t}; fake_window w{t};
        round_commit c(l, s, w, memory(), l.generation(), 10, 3, 3);
        CHECK(c.cancel() == round_commit::result::cancelled);
        CHECK(l.aborts == 1 && s.discards == 1 && w.discards == 1);
        CHECK(c.commit() == round_commit::result::already_finished);
    }
    {
        trace t; fake_lease l{t, memory()}; fake_sampling s{t}; fake_window w{t};
        l.allow_abort = false;
        round_commit c(l, s, w, memory(), l.generation(), 10, 3, 3);
        CHECK(c.cancel() == round_commit::result::quarantine);
        CHECK(l.aborts == 1 && l.active && s.discards == 1 && w.discards == 1);
    }
    {
        trace t; fake_lease l{t, memory()}; fake_sampling s{t}; fake_window w{t};
        l.allow_abort = false;
        round_commit c(l, s, w, memory(), l.generation(), 10, 3, 1); // two sampled tokens exceed this round's bound
        server_lookahead_committed_tokens out;
        CHECK(c.commit() == round_commit::result::quarantine);
        CHECK(l.aborts == 1 && l.commits == 0 && s.discards == 1 && w.discards == 1 && !c.take(out));
    }
    {
        trace t; fake_lease l{t, memory()}; fake_sampling s{t}; fake_window w{t};
        round_commit c(l, s, w, memory(), l.generation(), 10, 3, 3);
        ++l.generation_; // another lease acquisition must never be aborted
        CHECK(c.cancel() == round_commit::result::quarantine);
        CHECK(l.aborts == 0 && l.active && s.discards == 1 && w.discards == 1);
    }
    {
        trace t; fake_lease l{t, memory()}; fake_sampling s{t}; fake_window w{t};
        const auto batch_generation = l.generation();
        ++l.generation_; // reacquired before the finalizer itself is constructed
        round_commit c(l, s, w, memory(), batch_generation, 10, 3, 3);
        CHECK(c.commit() == round_commit::result::quarantine);
        CHECK(l.aborts == 0 && l.commits == 0 && l.active);
    }
    for (int which = 0; which < 2; ++which) {
        trace t; fake_lease l{t, memory()}; fake_sampling s{t}; fake_window w{t};
        round_commit c(l, s, w, memory(), l.generation(), 10, 3, 3);
        if (which == 0) s.same_live = false; else w.same_live = false;
        CHECK(c.cancel() == round_commit::result::quarantine);
        CHECK(l.aborts == 0 && l.active && s.discards == 1 && w.discards == 1);
    }
    return true;
}
static bool quarantine_paths() {
    for (int failure = 0; failure < 8; ++failure) {
        trace t; fake_lease l{t, memory()}; fake_sampling s{t}; fake_window w{t};
        round_commit c(l, s, w, memory(), l.generation(), 10, 3, 3);
        if (failure == 0) ++l.generation_; // never abort a reacquired lease
        if (failure == 1) l.allow_commit = false;
        if (failure == 2) s.allow_commit = false;
        if (failure == 3) w.allow_commit = false;
        if (failure == 4) l.throw_commit = true;
        if (failure == 6) s.ready = false;
        if (failure == 7) w.ready = false;
        const auto ret = failure == 5 ? c.quarantine() : c.commit();
        CHECK(ret == round_commit::result::quarantine);
        CHECK(l.aborts == 0 && s.discards == 1 && w.discards == 1);
        CHECK(w.commits == (failure == 3 ? 1 : 0));
        server_lookahead_committed_tokens out;
        CHECK(!c.take(out) && c.commit() == round_commit::result::already_finished);
    }
    return true;
}
static bool real_lease_paths() {
    using real_commit = server_lookahead_round_commit<server_lookahead_sequences, fake_sampling, fake_window>;
    for (int path = 0; path < 4; ++path) {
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
        fake_sampling s{t}; fake_window w{t};
        if (path == 3) CHECK(l.abort() && l.acquire(&m)); // different generation before construction
        real_commit c(l, s, w, &m, batch_generation, 4, 3, 3);
        server_lookahead_committed_tokens out;
        if (path == 0) {
            CHECK(c.commit() == real_commit::result::committed && c.take(out));
            CHECK(out.size == 2 && out.tokens[0] == 40 && out.tokens[1] == 41);
            CHECK(!l.active() && !l.poisoned() && m.seq_pos_max(0) == 5);
        } else if (path == 1) {
            CHECK(c.cancel() == real_commit::result::cancelled && !c.take(out));
            CHECK(!l.active() && !l.poisoned() && m.seq_pos_max(0) == 3);
        } else if (path == 2) {
            m.fail_remove = 0; // injected failure during selected-path commit
            CHECK(c.commit() == real_commit::result::quarantine && !c.take(out));
            CHECK(l.active() && l.poisoned() && s.commits == 0 && w.commits == 0);
        } else {
            CHECK(c.commit() == real_commit::result::quarantine && !c.take(out));
            CHECK(l.active() && !l.poisoned() && m.seq_pos_max(0) == 3 && s.commits == 0 && w.commits == 0);
        }
        CHECK(m.positions[5] == std::set<llama_pos>({0, 1, 2, 3}));
        if (path < 2) for (llama_seq_id id = 1; id <= 4; ++id) CHECK(m.seq_pos_max(id) == -1);
    }
    return true;
}
int main() {
    if (!successful_commit() || !rejected_and_cancelled() || !quarantine_paths() || !real_lease_paths()) return 1;
    std::puts("lookahead commit failure-injection tests passed");
    return 0;
}
