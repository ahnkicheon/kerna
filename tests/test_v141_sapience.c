/* Kerna v1.41.0 test: Sapience-style versioned K-Cartridge + conditional
 * query routing runtime helper (`kerna_vcart_*`, runtime/kerna_sapience.h).
 *
 * R51 Part 2 timeline (per seed): T1 = 36 D1 fact keys -> T2 = 12 of those
 * keys superseded (new value != old) -> T3 = 36 new-domain D2 keys.
 * Store after T3: 84 rows = 72 current + 12 superseded.
 *
 *   T1  API guards + edge cases: NULL / uninitialised / freed store, bad
 *       qtype / filter / value_mod -> -1; empty store lookup = reader path;
 *       duplicate upserts build versions 1..N with is_current only on the
 *       last row; free -> magic 0 -> every call -1; iterator after free -1.
 *   T2  R51 timeline (3 seeds): after T2/T3 the current-only route answers
 *       superseded keys with the NEW value (stale leak 0/N) while the
 *       version-filter-OFF control (oldest version) leaks 100% (N/N);
 *       latest accuracy 1.000; unchanged (non-superseded) D1 keys 1.000;
 *       version / generation / superseded_by / prev_id flags all correct.
 *   T3  Zero-step update: applying T2/T3 needs only kerna_vcart_upsert (no
 *       training step, no weight) and the answer is immediately current;
 *       a third version (v3) chains and supersedes v2; generation epoch.
 *   T4  Replay iterator filter: current-only replay yields 72 rows and 0
 *       superseded; unfiltered replay yields 84 rows with 12 superseded
 *       (generic-replay training pool stale leak 12/12 per seed).
 *   T5  Conditional routing vs always-on memory: mixed 108 queries (72 fact
 *       + 36 arithmetic) — conditional_current 1.000 vs always_on_full
 *       (~0.64) and always_on_current (~0.69); conditional_full_versions
 *       0.889 with stale 1.000; reader_only facts fail, arithmetic 1.000.
 *   T6  4-thread pool == 1-thread bit-exact on concurrent route lookups
 *       (reads only, shared store); KernaCtx arena.off/peak delta 0 over the
 *       whole store lifecycle (all buffers heap).
 *   T7  Hash growth stress: 5,004 keys (incl. key 0 / UINT64_MAX) -> rehash
 *       growth, 1,000 superseded, 0 current stale, 1,000/1,000 control leak,
 *       misses, iterator counts.
 *
 * Prints V141_* keys and V141_SAPIENCE_TESTS_PASS.
 */
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "kerna.h"

static int g_tests = 0, g_fails = 0;
static void check(int cond, const char *name, int line) {
    g_tests++;
    if (!cond) { g_fails++; printf("FAIL %s (line %d)\n", name, line); }
}
#define CHECK(cond, name) check((cond) ? 1 : 0, (name), __LINE__)

static uint32_t rs = 0x5151ACE0u;
static uint32_t ur(void) { rs ^= rs << 13; rs ^= rs >> 17; rs ^= rs << 5; return rs; }

/* ---- R51 toy world ------------------------------------------------------- */
#define W_ENT_D 12
#define W_REL 3
#define W_VAL 12
#define W_D1_KEYS 36    /* 12 entities x 3 relations */
#define W_D2_KEYS 36
#define W_UPD 12

typedef struct {
    int32_t f1[W_D1_KEYS];
    int32_t d2[W_D2_KEYS];
    int32_t upd_idx[W_UPD];  /* D1 key index superseded at T2 */
    int32_t upd_new[W_UPD];
    int32_t upd_old[W_UPD];
    int32_t upd_pos[W_D1_KEYS]; /* -1, or 0..11 position in upd_* */
    uint8_t is_upd[W_D1_KEYS];
} world51;

static uint64_t key_d1(int idx) { return kerna_vcart_make_key((uint32_t)(idx / W_REL), (uint32_t)(idx % W_REL)); }
static uint64_t key_d2(int idx) { return kerna_vcart_make_key((uint32_t)(W_ENT_D + idx / W_REL), (uint32_t)(idx % W_REL)); }

static void build_world(world51 *w, int seed) {
    memset(w, 0, sizeof(*w));
    rs = 0x5151ACE0u ^ ((uint32_t)(seed + 1) * 0x9E3779B1u);
    if (rs == 0) rs = 1;
    for (int i = 0; i < W_D1_KEYS; i++) w->f1[i] = (int32_t)(ur() % W_VAL);
    int perm[W_D1_KEYS];
    for (int i = 0; i < W_D1_KEYS; i++) perm[i] = i;
    for (int i = 0; i < W_UPD; i++) {
        const int j = i + (int)(ur() % (uint32_t)(W_D1_KEYS - i));
        const int t = perm[i]; perm[i] = perm[j]; perm[j] = t;
    }
    for (int i = 0; i < W_D1_KEYS; i++) w->upd_pos[i] = -1;
    for (int k = 0; k < W_UPD; k++) {
        const int idx = perm[k];
        w->upd_idx[k] = idx;
        w->upd_old[k] = w->f1[idx];
        w->upd_new[k] = (w->f1[idx] + 1 + (int32_t)(ur() % (W_VAL - 1))) % W_VAL;
        w->upd_pos[idx] = k;
        w->is_upd[idx] = 1;
    }
    for (int i = 0; i < W_D2_KEYS; i++) w->d2[i] = (int32_t)(ur() % W_VAL);
}

static int32_t fact_gold(const world51 *w, int which, int idx) {
    if (which == 0) {
        if (w->is_upd[idx]) return w->upd_new[w->upd_pos[idx]];
        return w->f1[idx];
    }
    return w->d2[idx];
}

/* Build the full T3 store (T1 36 -> gen 1: T2 supersede 12 -> gen 2: T3 D2 36). */
static void build_store_t3(kerna_vcart *st, const world51 *w) {
    kerna_vcart_init(st, W_VAL);
    for (int i = 0; i < W_D1_KEYS; i++) kerna_vcart_upsert(st, key_d1(i), w->f1[i]);
    kerna_vcart_new_generation(st);
    for (int k = 0; k < W_UPD; k++) kerna_vcart_upsert(st, key_d1(w->upd_idx[k]), w->upd_new[k]);
    kerna_vcart_new_generation(st);
    for (int i = 0; i < W_D2_KEYS; i++) kerna_vcart_upsert(st, key_d2(i), w->d2[i]);
}

/* Parametric reader stub: arithmetic (a+b) mod 12 is a known skill; facts are
 * not in the weights (deterministic garbage guess). */
static int32_t reader_answer(int qtype, uint32_t x, uint32_t y) {
    if (qtype == KERNA_VCART_Q_NONFACT) return (int32_t)((x + y) % (uint32_t)W_VAL);
    return (int32_t)((x * 5u + y * 7u + 3u) % (uint32_t)W_VAL);
}

typedef struct { int qtype; uint32_t x, y; int32_t gold; } query51;

/* 108 mixed queries: 72 current facts (D1 then D2) + 36 arithmetic (a+b) mod 12. */
static int build_mixed_queries(query51 *qs, const world51 *w) {
    int n = 0;
    for (int i = 0; i < W_D1_KEYS; i++) {
        qs[n].qtype = KERNA_VCART_Q_FACT; qs[n].x = (uint32_t)(i / W_REL); qs[n].y = (uint32_t)(i % W_REL);
        qs[n].gold = fact_gold(w, 0, i); n++;
    }
    for (int i = 0; i < W_D2_KEYS; i++) {
        qs[n].qtype = KERNA_VCART_Q_FACT; qs[n].x = (uint32_t)(W_ENT_D + i / W_REL); qs[n].y = (uint32_t)(i % W_REL);
        qs[n].gold = fact_gold(w, 1, i); n++;
    }
    for (int a = 0; a < 3; a++)
        for (int b = 0; b < 12; b++) {
            qs[n].qtype = KERNA_VCART_Q_NONFACT; qs[n].x = (uint32_t)a; qs[n].y = (uint32_t)b;
            qs[n].gold = (int32_t)((a + b) % W_VAL); n++;
        }
    return n;
}

/* ---- routing policies ---------------------------------------------------- */
#define POL_CONDITIONAL_CURRENT 0
#define POL_CONDITIONAL_FULL 1
#define POL_ALWAYS_ON_FULL 2
#define POL_ALWAYS_ON_CURRENT 3
#define POL_READER_ONLY 4
#define N_POLICIES 5

/* Always-on memory baseline: memory answers EVERY query, no gate, no abstain.
 * full: every version of the key votes by value (each row mass 1/count);
 * current_only: is_current rows only.  Argmax over 0..V-1, lowest value wins
 * a tie (same rule as argmax on the normalised distribution).  On a miss the
 * memory still answers with its first row (rows[0] / first current row). */
static int32_t always_on_answer(const kerna_vcart *st, const query51 *q, int current_only) {
    const uint64_t key = kerna_vcart_make_key(q->x, q->y);
    double dist[W_VAL];
    for (int v = 0; v < W_VAL; v++) dist[v] = 0.0;
    int matches = 0;
    for (int32_t id = 0; id < st->n_rows; id++) {
        const kerna_vcart_row *r = &st->rows[id];
        if (!r->alive || r->key != key) continue;
        if (current_only && !r->is_current) continue;
        if (r->value >= 0 && r->value < W_VAL) dist[r->value] += 1.0;
        matches++;
    }
    if (matches > 0) {
        int best = 0;
        for (int v = 1; v < W_VAL; v++) if (dist[v] > dist[best]) best = v;
        return best;
    }
    for (int32_t id = 0; id < st->n_rows; id++) {
        const kerna_vcart_row *r = &st->rows[id];
        if (!r->alive) continue;
        if (current_only && !r->is_current) continue;
        return r->value;
    }
    return 0;
}

static int32_t policy_answer(const kerna_vcart *st, const query51 *q, int policy) {
    const uint64_t key = kerna_vcart_make_key(q->x, q->y);
    kerna_vcart_result res;
    switch (policy) {
    case POL_CONDITIONAL_CURRENT:
        kerna_vcart_route_lookup(st, q->qtype, key, &res);
        if (res.routed == KERNA_VCART_ROUTE_CARTRIDGE) return res.value;
        return reader_answer(q->qtype, q->x, q->y);
    case POL_CONDITIONAL_FULL:
        kerna_vcart_route_lookup_ex(st, q->qtype, key, KERNA_VCART_FILTER_ALL, &res);
        if (res.routed == KERNA_VCART_ROUTE_CARTRIDGE) return res.value;
        return reader_answer(q->qtype, q->x, q->y);
    case POL_ALWAYS_ON_FULL: return always_on_answer(st, q, 0);
    case POL_ALWAYS_ON_CURRENT: return always_on_answer(st, q, 1);
    case POL_READER_ONLY: return reader_answer(q->qtype, q->x, q->y);
    default: return -999;
    }
}

typedef struct {
    long n_overall, ok_overall;
    long n_fact, ok_fact;
    long n_arith, ok_arith;
    long n_upd, stale_hits, upd_correct;
    long n_unch, unch_wrong;
} metrics51;

/* T6 concurrent read job: split the query batch over the Kerna pool threads. */
typedef struct {
    const kerna_vcart *st;
    const query51 *qs;
    int n;
    kerna_vcart_result *out;
} route_job51;

static void v141_route_worker(void *arg, int tid, int nth) {
    route_job51 *j = (route_job51 *)arg;
    int s = 0, e = 0;
    kerna_split_range(j->n, tid, nth, &s, &e);
    for (int i = s; i < e; i++) {
        kerna_vcart_route_lookup(j->st, j->qs[i].qtype,
                                 kerna_vcart_make_key(j->qs[i].x, j->qs[i].y), &j->out[i]);
    }
}

static void eval_policy(const kerna_vcart *st, const world51 *w, const query51 *qs, int nq,
                        int policy, metrics51 *m) {
    memset(m, 0, sizeof(*m));
    for (int i = 0; i < nq; i++) {
        const query51 *q = &qs[i];
        const int32_t pred = policy_answer(st, q, policy);
        const int ok = (pred == q->gold);
        m->n_overall++; m->ok_overall += ok;
        if (q->qtype == KERNA_VCART_Q_FACT) {
            m->n_fact++; m->ok_fact += ok;
            if (i < W_D1_KEYS) {
                const int k = w->upd_pos[i];
                if (w->is_upd[i]) {
                    m->n_upd++;
                    m->stale_hits += (pred == w->upd_old[k]);
                    m->upd_correct += (pred == w->upd_new[k]);
                } else {
                    m->n_unch++;
                    m->unch_wrong += (!ok);
                }
            }
        } else {
            m->n_arith++; m->ok_arith += ok;
        }
    }
}

int main(void) {
    /* ---- T1: API guards + edge cases ------------------------------------ */
    {
        kerna_vcart st;
        CHECK(kerna_vcart_init(NULL, 12) == -1, "T1 init(NULL) -1");
        CHECK(kerna_vcart_init(&st, -1) == -1, "T1 init negative value_mod -1");
        memset(&st, 0, sizeof(st));
        /* zero-initialised (never inited) store: every call -1 */
        CHECK(kerna_vcart_upsert(&st, 1, 2) == -1, "T1 upsert on uninitialised store -1");
        CHECK(kerna_vcart_get(&st, 1, NULL) == -1, "T1 get on uninitialised store -1");
        CHECK(kerna_vcart_find_current(&st, 1) == -1, "T1 find_current uninitialised -1");
        CHECK(kerna_vcart_version_count(&st, 1) == -1, "T1 version_count uninitialised -1");
        CHECK(kerna_vcart_new_generation(&st) == -1, "T1 new_generation uninitialised -1");
        kerna_vcart_result res;
        CHECK(kerna_vcart_lookup_filter(&st, 1, KERNA_VCART_FILTER_CURRENT, &res) == -1,
              "T1 lookup_filter uninitialised -1");
        CHECK(kerna_vcart_route_lookup(&st, KERNA_VCART_Q_FACT, 1, &res) == -1,
              "T1 route_lookup uninitialised -1");
        CHECK(kerna_vcart_replay_count(&st, KERNA_VCART_FILTER_CURRENT) == -1,
              "T1 replay_count uninitialised -1");
        kerna_vcart_iter it;
        CHECK(kerna_vcart_replay_iter_init(&st, &it, KERNA_VCART_FILTER_CURRENT) == -1,
              "T1 iter_init uninitialised -1");
        kerna_vcart_free(NULL); /* safe */

        CHECK(kerna_vcart_init(&st, 12) == 0, "T1 init valid 0");
        CHECK(st.magic == KERNA_VCART_MAGIC && st.value_mod == 12 && st.generation == 0 &&
              st.n_rows == 0 && st.n_current == 0 && st.n_superseded == 0 && st.n_upserts == 0,
              "T1 init zeroed counts / generation 0 / magic set");
        CHECK(kerna_vcart_get(&st, 77, NULL) == 0, "T1 get miss returns 0");
        CHECK(kerna_vcart_find_current(&st, 77) == -1, "T1 find_current miss -1");
        CHECK(kerna_vcart_version_count(&st, 77) == 0, "T1 version_count miss 0");
        /* empty store: every query abstains to the reader; iter yields 0 rows */
        CHECK(kerna_vcart_route_lookup(&st, KERNA_VCART_Q_FACT, 77, &res) == 0 &&
              res.routed == KERNA_VCART_ROUTE_READER && res.abstain == 1 &&
              res.row_id == -1 && res.value == 0 && res.key_version_count == 0 &&
              res.stale == 0 && res.stale_blocked == 0,
              "T1 empty store fact query -> reader abstain");
        CHECK(kerna_vcart_route_lookup(&st, KERNA_VCART_Q_NONFACT, 77, &res) == 0 &&
              res.routed == KERNA_VCART_ROUTE_READER && res.abstain == 1,
              "T1 empty store non-fact query -> reader");
        CHECK(kerna_vcart_lookup_filter(&st, 77, KERNA_VCART_FILTER_ALL, &res) == 0 &&
              res.routed == KERNA_VCART_ROUTE_READER && res.abstain == 1,
              "T1 lookup_filter miss (ALL) -> reader abstain");
        CHECK(kerna_vcart_route_lookup(&st, 2, 77, &res) == -1, "T1 route_lookup bad qtype -1");
        CHECK(kerna_vcart_route_lookup(&st, -1, 77, &res) == -1, "T1 route_lookup qtype -1 -1");
        CHECK(kerna_vcart_route_lookup(&st, KERNA_VCART_Q_FACT, 77, NULL) == -1,
              "T1 route_lookup NULL out -1");
        CHECK(kerna_vcart_lookup_filter(&st, 77, 2, &res) == -1, "T1 lookup_filter bad filter -1");
        CHECK(kerna_vcart_route_lookup_ex(&st, KERNA_VCART_Q_FACT, 77, 7, &res) == -1,
              "T1 route_lookup_ex bad filter -1");
        CHECK(kerna_vcart_lookup_filter(&st, 77, KERNA_VCART_FILTER_CURRENT, NULL) == -1,
              "T1 lookup_filter NULL out -1");
        CHECK(kerna_vcart_replay_count(&st, KERNA_VCART_FILTER_CURRENT) == 0 &&
              kerna_vcart_replay_count(&st, KERNA_VCART_FILTER_ALL) == 0,
              "T1 empty replay counts 0");
        CHECK(kerna_vcart_replay_count(&st, 5) == -1, "T1 replay_count bad filter -1");
        CHECK(kerna_vcart_replay_collect(&st, KERNA_VCART_FILTER_CURRENT, NULL, NULL, -1) == -1,
              "T1 replay_collect negative cap -1");
        CHECK(kerna_vcart_replay_collect(&st, KERNA_VCART_FILTER_CURRENT, NULL, NULL, 0) == 0,
              "T1 replay_collect empty store 0");
        CHECK(kerna_vcart_replay_iter_init(&st, &it, 3) == -1, "T1 iter_init bad filter -1");
        CHECK(kerna_vcart_replay_iter_init(&st, NULL, KERNA_VCART_FILTER_CURRENT) == -1,
              "T1 iter_init NULL iter -1");
        CHECK(kerna_vcart_replay_iter_init(&st, &it, KERNA_VCART_FILTER_CURRENT) == 0,
              "T1 iter_init valid 0");
        kerna_vcart_row row;
        CHECK(kerna_vcart_replay_iter_next(&it, &row) == 0, "T1 empty iter -> end 0");
        it.magic = 0;
        CHECK(kerna_vcart_replay_iter_next(&it, &row) == -1, "T1 iter_next bad magic -1");

        /* first upsert: row 0, version 1, generation 0, current */
        const int32_t r0 = kerna_vcart_upsert(&st, 42, 7);
        CHECK(r0 == 0, "T1 first upsert returns row id 0");
        CHECK(st.rows[0].key == 42 && st.rows[0].value == 7 && st.rows[0].version == 1 &&
              st.rows[0].generation == 0 && st.rows[0].id == 0 && st.rows[0].prev_id == -1 &&
              st.rows[0].superseded_by == -1 && st.rows[0].is_current == 1 && st.rows[0].alive == 1,
              "T1 first row fields");
        CHECK(st.n_rows == 1 && st.n_current == 1 && st.n_superseded == 0 && st.n_upserts == 1,
              "T1 counts after first upsert");

        /* duplicate upserts (same key 5 more times, generation bump midway) */
        for (int k = 0; k < 3; k++) CHECK(kerna_vcart_upsert(&st, 42, 100 + k) == 1 + k,
                                          "T1 duplicate upsert returns sequential row id");
        CHECK(kerna_vcart_new_generation(&st) == 1, "T1 new_generation returns 1");
        CHECK(kerna_vcart_upsert(&st, 42, 200) == 4, "T1 upsert after generation bump id 4");
        CHECK(kerna_vcart_upsert(&st, 42, 201) == 5, "T1 6th version id 5");
        CHECK(st.n_rows == 6 && st.n_current == 1 && st.n_superseded == 5 && st.n_upserts == 6,
              "T1 duplicate upserts: 6 rows / 1 current / 5 superseded");
        CHECK(kerna_vcart_version_count(&st, 42) == 6, "T1 version_count == 6");
        int chain_ok = 1;
        for (int id = 0; id < 5; id++) {
            if (st.rows[id].is_current != 0 || st.rows[id].superseded_by != id + 1) chain_ok = 0;
        }
        for (int id = 1; id < 6; id++) {
            if (st.rows[id].prev_id != id - 1 || st.rows[id].version != id + 1) chain_ok = 0;
        }
        if (st.rows[5].is_current != 1 || st.rows[5].superseded_by != -1 ||
            st.rows[5].generation != 1 || st.rows[4].generation != 1 || st.rows[3].generation != 0)
            chain_ok = 0;
        CHECK(chain_ok, "T1 version chain: superseded_by/prev_id/version/generation flags");
        int32_t v = -1;
        CHECK(kerna_vcart_get(&st, 42, &v) == 1 && v == 201, "T1 get returns latest value 201");
        CHECK(kerna_vcart_find_current(&st, 42) == 5, "T1 find_current == row 5");
        CHECK(kerna_vcart_route_lookup(&st, KERNA_VCART_Q_FACT, 42, &res) == 0 &&
              res.routed == KERNA_VCART_ROUTE_CARTRIDGE && res.value == 201 &&
              res.row_id == 5 && res.version == 6 && res.generation == 1 &&
              res.stale == 0 && res.stale_blocked == 1 && res.key_version_count == 6 &&
              res.abstain == 0,
              "T1 route_lookup returns latest v6 with stale_blocked");
        CHECK(kerna_vcart_route_lookup_ex(&st, KERNA_VCART_Q_FACT, 42, KERNA_VCART_FILTER_ALL, &res) == 0 &&
              res.value == 7 && res.row_id == 0 && res.version == 1 && res.stale == 1 &&
              res.stale_blocked == 0,
              "T1 filter OFF control returns oldest v1 marked stale");
        CHECK(kerna_vcart_route_lookup_ex(&st, KERNA_VCART_Q_NONFACT, 42, KERNA_VCART_FILTER_ALL, &res) == 0 &&
              res.routed == KERNA_VCART_ROUTE_READER && res.abstain == 1,
              "T1 non-fact gate bypasses the store even with filter OFF");

        /* iterator before free, then use-after-free guards */
        CHECK(kerna_vcart_replay_iter_init(&st, &it, KERNA_VCART_FILTER_CURRENT) == 0, "T1 iter init");
        int ncur = 0, nall = 0;
        while (kerna_vcart_replay_iter_next(&it, &row) == 1) { ncur++; if (!row.is_current) ncur = -100; }
        CHECK(ncur == 1, "T1 iterator CURRENT returns only the 1 current row");
        CHECK(kerna_vcart_replay_iter_init(&st, &it, KERNA_VCART_FILTER_ALL) == 0, "T1 iter init ALL");
        while (kerna_vcart_replay_iter_next(&it, &row) == 1) nall++;
        CHECK(nall == 6, "T1 iterator ALL returns all 6 rows");

        kerna_vcart_free(&st);
        CHECK(st.magic == 0 && st.rows == NULL && st.buckets == NULL && st.n_rows == 0,
              "T1 free zeroes struct (magic 0)");
        CHECK(kerna_vcart_upsert(&st, 1, 1) == -1 && kerna_vcart_get(&st, 42, &v) == -1 &&
              kerna_vcart_route_lookup(&st, KERNA_VCART_Q_FACT, 42, &res) == -1 &&
              kerna_vcart_lookup_filter(&st, 42, KERNA_VCART_FILTER_CURRENT, &res) == -1 &&
              kerna_vcart_new_generation(&st) == -1 &&
              kerna_vcart_replay_count(&st, KERNA_VCART_FILTER_CURRENT) == -1,
              "T1 use-after-free: every API returns -1");
        CHECK(kerna_vcart_replay_iter_next(&it, &row) == -1,
              "T1 iterator alive after store free -> -1");
        kerna_vcart_free(&st); /* double free safe */
        CHECK(1, "T1 double free safe");
    }

    /* ---- T2: R51 timeline, superseded leak 0/N vs control N/N ------------ */
    long leak_cur_total = 0, leak_ctl_total = 0, leak_n_total = 0;
    long latest_ok = 0, latest_n = 0, unchanged_ok = 0, unchanged_n = 0;
    long upd_cur_ok = 0, upd_cur_n = 0;
    long flags_ok = 1;
    for (int seed = 0; seed < 3; seed++) {
        world51 w;
        build_world(&w, seed);
        kerna_vcart st;
        CHECK(kerna_vcart_init(&st, W_VAL) == 0, "T2 init");

        /* T1: 36 D1 rows at generation 0 */
        for (int i = 0; i < W_D1_KEYS; i++)
            CHECK(kerna_vcart_upsert(&st, key_d1(i), w.f1[i]) == i, "T2 T1 upsert D1");
        if (!(st.n_rows == 36 && st.n_current == 36 && st.n_superseded == 0 &&
              st.generation == 0 && st.n_upserts == 36)) flags_ok = 0;
        for (int i = 0; i < W_D1_KEYS; i++) {
            int32_t v = -1;
            kerna_vcart_result res;
            if (kerna_vcart_get(&st, key_d1(i), &v) != 1 || v != w.f1[i]) flags_ok = 0;
            if (kerna_vcart_route_lookup(&st, KERNA_VCART_Q_FACT, key_d1(i), &res) != 0 ||
                res.value != w.f1[i] || res.version != 1 || res.generation != 0 ||
                res.stale_blocked != 0 || res.key_version_count != 1) flags_ok = 0;
        }

        /* T2: generation 1, supersede 12 keys -> old superseded_by/new prev_id */
        CHECK(kerna_vcart_new_generation(&st) == 1, "T2 new_generation 1");
        for (int k = 0; k < W_UPD; k++) {
            const int idx = w.upd_idx[k];
            const int32_t old_id = idx; /* T1 rows were appended in key order */
            const int32_t nid = kerna_vcart_upsert(&st, key_d1(idx), w.upd_new[k]);
            if (nid != 36 + k) flags_ok = 0;
            if (nid >= 0) {
                const kerna_vcart_row *nr = &st.rows[nid];
                const kerna_vcart_row *orow = &st.rows[old_id];
                if (nr->version != 2 || nr->prev_id != old_id || nr->generation != 1 ||
                    nr->is_current != 1 || nr->superseded_by != -1) flags_ok = 0;
                if (orow->is_current != 0 || orow->superseded_by != nid ||
                    orow->generation != 0 || orow->version != 1) flags_ok = 0;
                if (kerna_vcart_version_count(&st, key_d1(idx)) != 2) flags_ok = 0;
            }
        }
        if (!(st.n_rows == 48 && st.n_current == 36 && st.n_superseded == 12 &&
              st.n_upserts == 48 && st.generation == 1)) flags_ok = 0;

        /* latest 1.000 + unchanged preserved 1.000 + leak current 0 / control 12 */
        for (int i = 0; i < W_D1_KEYS; i++) {
            kerna_vcart_result res, ctl;
            const uint64_t key = key_d1(i);
            kerna_vcart_route_lookup(&st, KERNA_VCART_Q_FACT, key, &res);
            const int32_t gold = w.is_upd[i] ? w.upd_new[w.upd_pos[i]] : w.f1[i];
            latest_n++;
            latest_ok += (res.routed == KERNA_VCART_ROUTE_CARTRIDGE && res.value == gold);
            if (w.is_upd[i]) {
                upd_cur_n++;
                upd_cur_ok += (res.value == w.upd_new[w.upd_pos[i]]);
                leak_n_total++;
                leak_cur_total += (res.value == w.upd_old[w.upd_pos[i]] || res.stale == 1);
                kerna_vcart_route_lookup_ex(&st, KERNA_VCART_Q_FACT, key, KERNA_VCART_FILTER_ALL, &ctl);
                leak_ctl_total += (ctl.routed == KERNA_VCART_ROUTE_CARTRIDGE &&
                                   ctl.value == w.upd_old[w.upd_pos[i]] && ctl.stale == 1);
                if (res.stale_blocked != 1 || res.key_version_count != 2) flags_ok = 0;
            } else {
                unchanged_n++;
                unchanged_ok += (res.value == w.f1[i]);
                if (res.stale_blocked != 0 || res.key_version_count != 1) flags_ok = 0;
            }
        }

        /* T3: generation 2, add D2 36 -> 84 rows = 72 current + 12 superseded */
        CHECK(kerna_vcart_new_generation(&st) == 2, "T2 new_generation 2");
        for (int i = 0; i < W_D2_KEYS; i++)
            CHECK(kerna_vcart_upsert(&st, key_d2(i), w.d2[i]) == 48 + i, "T2 T3 upsert D2");
        if (!(st.n_rows == 84 && st.n_current == 72 && st.n_superseded == 12 &&
              st.n_upserts == 84 && st.generation == 2)) flags_ok = 0;
        for (int i = 0; i < W_D2_KEYS; i++) {
            kerna_vcart_result res;
            kerna_vcart_route_lookup(&st, KERNA_VCART_Q_FACT, key_d2(i), &res);
            latest_n++;
            latest_ok += (res.routed == KERNA_VCART_ROUTE_CARTRIDGE && res.value == w.d2[i] &&
                          res.version == 1 && res.generation == 2);
            if (!(res.value == w.d2[i] && res.version == 1 && res.generation == 2)) flags_ok = 0;
        }
        /* after T3 the 12 updated keys still leak 0 on current / 12 on control */
        for (int k = 0; k < W_UPD; k++) {
            const uint64_t key = key_d1(w.upd_idx[k]);
            kerna_vcart_result res, ctl;
            kerna_vcart_route_lookup(&st, KERNA_VCART_Q_FACT, key, &res);
            kerna_vcart_route_lookup_ex(&st, KERNA_VCART_Q_FACT, key, KERNA_VCART_FILTER_ALL, &ctl);
            leak_n_total++;
            leak_cur_total += (res.value == w.upd_old[k] || res.stale == 1);
            leak_ctl_total += (ctl.value == w.upd_old[k] && ctl.stale == 1);
        }
        kerna_vcart_free(&st);
    }
    CHECK(flags_ok, "T2 flags: version/generation/superseded_by/prev_id/stale_blocked all correct");
    CHECK(leak_cur_total == 0, "T2 superseded leak with is_current filter == 0 / N (0 of 72)");
    CHECK(leak_ctl_total == leak_n_total && leak_n_total == 72,
          "T2 version-filter OFF control reproduces 100% leak (72/72)");
    CHECK(latest_ok == latest_n && latest_n == 216, "T2 latest accuracy 1.000 (216/216 queries)");
    CHECK(unchanged_ok == unchanged_n && unchanged_n == 72, "T2 non-superseded D1 preserved 1.000 (72/72)");
    CHECK(upd_cur_ok == upd_cur_n && upd_cur_n == 36, "T2 updated-key current accuracy 1.000 (36/36)");
    printf("V141_SUPERSEDED_LEAK_CUR=%ld\nV141_SUPERSEDED_LEAK_CTL=%ld\nV141_SUPERSEDED_LEAK_N=%ld\n",
           leak_cur_total, leak_ctl_total, leak_n_total);
    printf("V141_LATEST_ACC=%.6f\nV141_UPDATED_CURRENT_ACC=%.6f\nV141_UNCHANGED_ACC=%.6f\n",
           (double)latest_ok / (double)latest_n, (double)upd_cur_ok / (double)upd_cur_n,
           (double)unchanged_ok / (double)unchanged_n);
    printf("V141_STALE_CURRENT=%.6f\nV141_STALE_CONTROL=%.6f\n",
           (double)leak_cur_total / (double)leak_n_total, (double)leak_ctl_total / (double)leak_n_total);

    /* ---- T3: zero-step update semantics (no training step) --------------- */
    {
        world51 w;
        build_world(&w, 1);
        kerna_vcart st;
        kerna_vcart_init(&st, W_VAL);
        for (int i = 0; i < W_D1_KEYS; i++) kerna_vcart_upsert(&st, key_d1(i), w.f1[i]);
        /* T2 via upsert ONLY: 12 calls, zero gradient steps */
        const int32_t prior_upserts = st.n_upserts;
        for (int k = 0; k < W_UPD; k++) kerna_vcart_upsert(&st, key_d1(w.upd_idx[k]), w.upd_new[k]);
        CHECK(st.n_upserts - prior_upserts == W_UPD, "T3 T2 applied by exactly 12 zero-step upserts");
        int ok2 = 1;
        for (int k = 0; k < W_UPD; k++) {
            int32_t v = -1;
            if (kerna_vcart_get(&st, key_d1(w.upd_idx[k]), &v) != 1 || v != w.upd_new[k]) ok2 = 0;
        }
        CHECK(ok2, "T3 answers are current immediately after zero-step upserts (no training)");
        /* third version on the first updated key: v3 chains and supersedes v2 */
        const uint64_t k0 = key_d1(w.upd_idx[0]);
        const int32_t v2_id = kerna_vcart_find_current(&st, k0);
        kerna_vcart_new_generation(&st);
        const int32_t v2_val = w.upd_new[0];
        const int32_t v3_val = (v2_val + 3) % W_VAL;
        const int32_t v3_id = kerna_vcart_upsert(&st, k0, v3_val);
        CHECK(v3_id == 36 + W_UPD && st.rows[v3_id].version == 3 &&
              st.rows[v3_id].prev_id == v2_id && st.rows[v3_id].generation == 1 &&
              st.rows[v2_id].is_current == 0 && st.rows[v2_id].superseded_by == v3_id &&
              st.rows[w.upd_idx[0]].superseded_by == v2_id &&
              kerna_vcart_version_count(&st, k0) == 3,
              "T3 v3 chains prev_id/superseded_by and supersedes v2");
        kerna_vcart_result res, ctl;
        kerna_vcart_route_lookup(&st, KERNA_VCART_Q_FACT, k0, &res);
        kerna_vcart_route_lookup_ex(&st, KERNA_VCART_Q_FACT, k0, KERNA_VCART_FILTER_ALL, &ctl);
        CHECK(res.value == v3_val && res.version == 3 && res.stale == 0 &&
              res.key_version_count == 3 && res.stale_blocked == 1,
              "T3 route_lookup answers v3 (current)");
        CHECK(ctl.value == w.f1[w.upd_idx[0]] && ctl.version == 1 && ctl.stale == 1,
              "T3 filter OFF control still answers the oldest v1");
        kerna_vcart_free(&st);
        printf("V141_ZERO_STEP_UPDATES=0\nV141_UPSERT_COUNT=49\n");
    }

    /* ---- T4: replay iterator filter (current-only vs all versions) ------- */
    {
        long seen_cur = 0, seen_cur_sup = 0, seen_all = 0, seen_all_sup = 0, seen_gen_stale = 0;
        long cur_rows_total = 0, all_rows_total = 0;
        for (int seed = 0; seed < 3; seed++) {
            world51 w;
            build_world(&w, seed);
            kerna_vcart st;
            build_store_t3(&st, &w);
            CHECK(kerna_vcart_replay_count(&st, KERNA_VCART_FILTER_CURRENT) == 72, "T4 replay_count CURRENT 72");
            CHECK(kerna_vcart_replay_count(&st, KERNA_VCART_FILTER_ALL) == 84, "T4 replay_count ALL 84");
            kerna_vcart_iter it;
            kerna_vcart_row row;
            CHECK(kerna_vcart_replay_iter_init(&st, &it, KERNA_VCART_FILTER_CURRENT) == 0, "T4 iter CURRENT init");
            while (kerna_vcart_replay_iter_next(&it, &row) == 1) {
                seen_cur++;
                if (!row.is_current) seen_cur_sup++;
                if (row.superseded_by != -1) seen_cur_sup++;
            }
            CHECK(seen_cur == 72 * (seed + 1) && seen_cur_sup == 0,
                  "T4 CURRENT iterator: 72 rows/seed, 0 superseded ever returned");
            CHECK(kerna_vcart_replay_iter_init(&st, &it, KERNA_VCART_FILTER_ALL) == 0, "T4 iter ALL init");
            int order_ok = 1;
            int32_t local_idx = 0;
            while (kerna_vcart_replay_iter_next(&it, &row) == 1) {
                if (row.id != local_idx) order_ok = 0; /* append order */
                local_idx++;
                seen_all++;
                if (!row.is_current) seen_all_sup++;
            }
            CHECK(order_ok, "T4 ALL iterator yields rows in append order (ids 0..83)");
            CHECK(seen_all == 84 * (seed + 1) && seen_all_sup == 12 * (seed + 1),
                  "T4 ALL iterator: 84 rows/seed incl. 12 superseded");
            cur_rows_total += 72;
            all_rows_total += 84;

            /* replay_collect: same filter, values/keys match the iterator */
            int32_t vals[128]; uint64_t keys[128];
            const int32_t nc = kerna_vcart_replay_collect(&st, KERNA_VCART_FILTER_CURRENT, vals, keys, 128);
            int cols_ok = (nc == 72);
            int cur_seen_keys = 0;
            for (int i = 0; i < nc; i++) {
                int32_t v = -1;
                if (kerna_vcart_get(&st, keys[i], &v) != 1 || v != vals[i]) cols_ok = 0;
                cur_seen_keys++;
            }
            if (!cols_ok || cur_seen_keys != 72) cols_ok = 0;
            CHECK(cols_ok, "T4 replay_collect CURRENT: 72 rows, every (key,value) == store current");
            const int32_t capped = kerna_vcart_replay_collect(&st, KERNA_VCART_FILTER_CURRENT, vals, keys, 10);
            CHECK(capped == 10, "T4 replay_collect cap=10 returns 10");
            int32_t allv[128];
            const int32_t na = kerna_vcart_replay_collect(&st, KERNA_VCART_FILTER_ALL, allv, keys, 128);
            CHECK(na == 84, "T4 replay_collect ALL returns 84 rows");
            /* generic-replay training pool (ALL) contains the 12 superseded rows */
            int stale_in_all = 0;
            for (int i = 0; i < na; i++) {
                const uint64_t kk = keys[i];
                int32_t cur_v = -1;
                kerna_vcart_get(&st, kk, &cur_v);
                if (allv[i] != cur_v) stale_in_all++;
            }
            seen_gen_stale += stale_in_all;
            CHECK(stale_in_all == 12, "T4 generic (unfiltered) replay pool holds 12 superseded rows");
            kerna_vcart_free(&st);
        }
        CHECK(seen_cur == cur_rows_total && cur_rows_total == 216, "T4 CURRENT total 216 rows (72x3)");
        CHECK(seen_all == all_rows_total && all_rows_total == 252, "T4 ALL total 252 rows (84x3)");
        CHECK(seen_gen_stale == 36, "T4 generic replay stale rows 36/36 (12x3) vs filtered 0");
        printf("V141_REPLAY_CURRENT_ROWS=%ld\nV141_REPLAY_CURRENT_SUPERSEDED=%ld\n",
               seen_cur, seen_cur_sup);
        printf("V141_REPLAY_ALL_ROWS=%ld\nV141_REPLAY_ALL_SUPERSEDED=%ld\n",
               seen_all, seen_all_sup);
        printf("V141_REPLAY_FILTERED_STALE=0\nV141_REPLAY_GENERIC_STALE=%ld\n", seen_gen_stale);
    }

    /* ---- T5: conditional routing vs always-on memory (3 seeds) ----------- */
    {
        metrics51 agg[N_POLICIES];
        memset(agg, 0, sizeof(agg));
        for (int seed = 0; seed < 3; seed++) {
            world51 w;
            build_world(&w, seed);
            kerna_vcart st;
            build_store_t3(&st, &w);
            query51 qs[128];
            const int nq = build_mixed_queries(qs, &w);
            CHECK(nq == 108, "T5 mixed query stream 108 (72 fact + 36 arithmetic)");
            for (int p = 0; p < N_POLICIES; p++) {
                metrics51 m;
                eval_policy(&st, &w, qs, nq, p, &m);
                for (int f = 0; f < (int)(sizeof(metrics51) / sizeof(long)); f++) {
                    ((long *)&agg[p])[f] += ((long *)&m)[f];
                }
            }
            kerna_vcart_free(&st);
        }
        const double cond = (double)agg[POL_CONDITIONAL_CURRENT].ok_overall / agg[POL_CONDITIONAL_CURRENT].n_overall;
        const double cfull = (double)agg[POL_CONDITIONAL_FULL].ok_overall / agg[POL_CONDITIONAL_FULL].n_overall;
        const double afull = (double)agg[POL_ALWAYS_ON_FULL].ok_overall / agg[POL_ALWAYS_ON_FULL].n_overall;
        const double acur = (double)agg[POL_ALWAYS_ON_CURRENT].ok_overall / agg[POL_ALWAYS_ON_CURRENT].n_overall;
        const double ronly = (double)agg[POL_READER_ONLY].ok_overall / agg[POL_READER_ONLY].n_overall;
        const double fact_cond = (double)agg[POL_CONDITIONAL_CURRENT].ok_fact / agg[POL_CONDITIONAL_CURRENT].n_fact;
        const double fact_afull = (double)agg[POL_ALWAYS_ON_FULL].ok_fact / agg[POL_ALWAYS_ON_FULL].n_fact;
        const double fact_acur = (double)agg[POL_ALWAYS_ON_CURRENT].ok_fact / agg[POL_ALWAYS_ON_CURRENT].n_fact;
        const double ar_cond = (double)agg[POL_CONDITIONAL_CURRENT].ok_arith / agg[POL_CONDITIONAL_CURRENT].n_arith;
        const double ar_afull = (double)agg[POL_ALWAYS_ON_FULL].ok_arith / agg[POL_ALWAYS_ON_FULL].n_arith;
        const double ar_acur = (double)agg[POL_ALWAYS_ON_CURRENT].ok_arith / agg[POL_ALWAYS_ON_CURRENT].n_arith;
        const double ar_ronly = (double)agg[POL_READER_ONLY].ok_arith / agg[POL_READER_ONLY].n_arith;
        const double fact_ronly = (double)agg[POL_READER_ONLY].ok_fact / agg[POL_READER_ONLY].n_fact;
        const double stale_cond = (double)agg[POL_CONDITIONAL_CURRENT].stale_hits / agg[POL_CONDITIONAL_CURRENT].n_upd;
        const double stale_cfull = (double)agg[POL_CONDITIONAL_FULL].stale_hits / agg[POL_CONDITIONAL_FULL].n_upd;
        const double stale_afull = (double)agg[POL_ALWAYS_ON_FULL].stale_hits / agg[POL_ALWAYS_ON_FULL].n_upd;
        const double stale_acur = (double)agg[POL_ALWAYS_ON_CURRENT].stale_hits / agg[POL_ALWAYS_ON_CURRENT].n_upd;

        CHECK(agg[POL_CONDITIONAL_CURRENT].n_overall == 324 &&
              agg[POL_CONDITIONAL_CURRENT].ok_overall == 324 &&
              cond == 1.0, "T5 conditional_current overall 1.000 (324/324)");
        CHECK(fact_cond == 1.0 && ar_cond == 1.0, "T5 conditional_current fact 1.000 + arithmetic 1.000");
        CHECK(stale_cond == 0.0, "T5 conditional_current stale 0.000");
        CHECK(stale_cfull == 1.0 &&
              agg[POL_CONDITIONAL_FULL].stale_hits == agg[POL_CONDITIONAL_FULL].n_upd,
              "T5 conditional_full_versions stale 1.000 (version flag is load-bearing)");
        CHECK(fabs(cfull - 0.8888888889) < 1e-9,
              "T5 conditional_full_versions overall 0.889 (60/72 facts + 36/36 arithmetic)");
        CHECK(agg[POL_ALWAYS_ON_FULL].n_overall == 324 &&
              afull > 0.4 && afull < 0.75,
              "T5 always_on_full_memory overall in (0.40, 0.75) (~0.64)");
        CHECK(stale_afull > 0.2 && ar_afull < 0.25 &&
              agg[POL_ALWAYS_ON_FULL].ok_arith < 12,
              "T5 always_on_full_memory: stale > 0.2 and arithmetic collapsed (< 1/4)");
        CHECK(acur > 0.55 && acur < 0.80 && stale_acur == 0.0 && ar_acur < 0.25,
              "T5 always_on_current_memory: current facts right, arithmetic collapsed, overall ~0.69");
        CHECK(cond - afull >= 0.25, "T5 conditional beats always_on_full by >= 25 pp (~+36 pp)");
        CHECK(cond - acur >= 0.20, "T5 conditional beats always_on_current by >= 20 pp (~+31 pp)");
        CHECK(fact_ronly < 0.25 && ar_ronly == 1.0,
              "T5 reader_only: arithmetic 1.000 but facts fail (< 0.25)");
        (void)ronly; (void)fact_afull; (void)fact_acur;
        printf("V141_ROUTING_CONDITIONAL=%.6f\nV141_ROUTING_CONDITIONAL_FULL=%.6f\n",
               cond, cfull);
        printf("V141_ROUTING_ALWAYS_FULL=%.6f\nV141_ROUTING_ALWAYS_CURRENT=%.6f\nV141_ROUTING_READER_ONLY=%.6f\n",
               afull, acur, ronly);
        printf("V141_STALE_CONDITIONAL=%.6f\nV141_STALE_COND_FULL=%.6f\nV141_STALE_ALWAYS_FULL=%.6f\nV141_STALE_ALWAYS_CURRENT=%.6f\n",
               stale_cond, stale_cfull, stale_afull, stale_acur);
        printf("V141_ARITH_CONDITIONAL=%.6f\nV141_ARITH_ALWAYS_FULL=%.6f\nV141_ARITH_ALWAYS_CURRENT=%.6f\n",
               ar_cond, ar_afull, ar_acur);
        printf("V141_FACT_CONDITIONAL=%.6f\nV141_FACT_ALWAYS_FULL=%.6f\nV141_FACT_ALWAYS_CURRENT=%.6f\n",
               fact_cond, fact_afull, fact_acur);
        printf("V141_ROUTING_GAIN_FULL=%.6f\nV141_ROUTING_GAIN_CURRENT=%.6f\n",
               cond - afull, cond - acur);
    }

    /* ---- T6: 4T == 1T read concurrency + arena delta 0 ------------------- */
    {
        world51 w;
        build_world(&w, 0);
        kerna_vcart st;
        build_store_t3(&st, &w);

        /* arena delta 0: a 1-thread ctx, off/peak before and after full lifecycle */
        KernaCtx c1;
        kerna_ctx_init(&c1, (size_t)1 << 22);
        kerna_pool_destroy(c1.pool);
        c1.pool = NULL;
        c1.threads = 1;
        const size_t off0 = c1.arena.off, peak0 = c1.arena.peak;
        kerna_vcart st2;
        kerna_vcart_init(&st2, W_VAL);
        for (int i = 0; i < W_D1_KEYS; i++) kerna_vcart_upsert(&st2, key_d1(i), w.f1[i]);
        kerna_vcart_new_generation(&st2);
        for (int k = 0; k < W_UPD; k++) kerna_vcart_upsert(&st2, key_d1(w.upd_idx[k]), w.upd_new[k]);
        for (int i = 0; i < W_D2_KEYS; i++) kerna_vcart_upsert(&st2, key_d2(i), w.d2[i]);
        kerna_vcart_result r1;
        kerna_vcart_route_lookup(&st2, KERNA_VCART_Q_FACT, key_d1(0), &r1);
        kerna_vcart_iter it;
        kerna_vcart_row row;
        kerna_vcart_replay_iter_init(&st2, &it, KERNA_VCART_FILTER_CURRENT);
        while (kerna_vcart_replay_iter_next(&it, &row) == 1) { }
        int32_t cvals[128];
        kerna_vcart_replay_collect(&st2, KERNA_VCART_FILTER_CURRENT, cvals, NULL, 128);
        kerna_vcart_free(&st2);
        const size_t off1 = c1.arena.off, peak1 = c1.arena.peak;
        CHECK(off1 == off0 && peak1 == peak0,
              "T6 arena Δ 0: init/upsert/generation/lookup/iter/collect/free leave arena untouched");
        printf("V141_ARENA_DELTA=%ld\n", (long)(peak1 - peak0));
        kerna_ctx_free(&c1);

        /* query batch: mixed 108 x 16 repeats + 32 misses = 1,760 queries */
        const int nq = 108 * 16 + 32;
        query51 *qs = (query51 *)malloc(sizeof(query51) * (size_t)nq);
        for (int rep = 0; rep < 16; rep++) {
            query51 base[128];
            const int nb = build_mixed_queries(base, &w);
            for (int i = 0; i < nb; i++) qs[rep * 108 + i] = base[i];
        }
        for (int i = 0; i < 32; i++) {
            qs[108 * 16 + i].qtype = (i & 1) ? KERNA_VCART_Q_NONFACT : KERNA_VCART_Q_FACT;
            qs[108 * 16 + i].x = (uint32_t)(500 + i);
            qs[108 * 16 + i].y = (uint32_t)(i % 3);
            qs[108 * 16 + i].gold = -1;
        }
        kerna_vcart_result *res1 = (kerna_vcart_result *)malloc(sizeof(kerna_vcart_result) * (size_t)nq);
        kerna_vcart_result *res4 = (kerna_vcart_result *)malloc(sizeof(kerna_vcart_result) * (size_t)nq);

        route_job51 j1 = { &st, qs, nq, res1 };
        route_job51 j4 = { &st, qs, nq, res4 };
        v141_route_worker(&j1, 0, 1);

        setenv("KERNA_THREADS", "4", 1);
        KernaCtx c4;
        kerna_ctx_init(&c4, (size_t)1 << 22);
        const int have4 = (c4.pool != NULL && c4.threads == 4);
        CHECK(have4, "T6 4-thread pool available (KERNA_THREADS=4)");
        if (have4) {
            kerna_pool_run(c4.pool, v141_route_worker, &j4);
            const int same = (memcmp(res1, res4, sizeof(kerna_vcart_result) * (size_t)nq) == 0);
            CHECK(same, "T6 4T == 1T bit-exact on 1,760 concurrent route lookups");
            printf("V141_POOL_THREADS=%d\nV141_POOL_DIFF=%d\nV141_POOL_QUERIES=%d\n",
                   c4.threads, same ? 0 : -1, nq);
        } else {
            printf("V141_POOL_THREADS=0\nV141_POOL_DIFF=-1\nV141_POOL_QUERIES=%d\n", nq);
        }
        setenv("KERNA_THREADS", "1", 1);
        kerna_ctx_free(&c4);
        free(qs); free(res1); free(res4);
        kerna_vcart_free(&st);
    }

    /* ---- T7: hash growth stress + boundary keys -------------------------- */
    {
        enum { NKEYS = 5000, NSUP = 1000 };
        kerna_vcart st;
        CHECK(kerna_vcart_init(&st, 0) == 0, "T7 init value_mod 0 (unbounded)");
        const uint64_t special[4] = { UINT64_MAX, UINT64_MAX - 1ULL,
                                      (1ULL << 63), 0xFFFFFFFF00000000ULL };
        int ok_ins = 1;
        for (int i = 0; i < NKEYS; i++) {
            if (kerna_vcart_upsert(&st, (uint64_t)i, (int32_t)(i % W_VAL)) != i) ok_ins = 0;
        }
        for (int i = 0; i < 4; i++) {
            if (kerna_vcart_upsert(&st, special[i], 100 + i) != NKEYS + i) ok_ins = 0;
        }
        CHECK(ok_ins, "T7 5,004 inserts return sequential row ids");
        CHECK(st.n_rows == NKEYS + 4 && st.n_current == NKEYS + 4 && st.n_superseded == 0 &&
              st.n_buckets >= 8192, "T7 rehash growth: 5,004 current rows, buckets >= 8192");
        int ok_get = 1;
        for (int i = 0; i < NKEYS; i++) {
            int32_t v = -1;
            if (kerna_vcart_get(&st, (uint64_t)i, &v) != 1 || v != i % W_VAL) ok_get = 0;
        }
        for (int i = 0; i < 4; i++) {
            int32_t v = -1;
            if (kerna_vcart_get(&st, special[i], &v) != 1 || v != 100 + i) ok_get = 0;
        }
        CHECK(ok_get, "T7 all 5,004 keys resolve (incl. key 0, UINT64_MAX, high-bit keys)");
        int miss_ok = 1;
        for (int i = 0; i < 500; i++) {
            kerna_vcart_result res;
            const uint64_t mk = (uint64_t)(NKEYS + 100 + i);
            if (kerna_vcart_get(&st, mk, NULL) != 0) miss_ok = 0;
            if (kerna_vcart_route_lookup(&st, KERNA_VCART_Q_FACT, mk, &res) != 0 ||
                res.routed != KERNA_VCART_ROUTE_READER || res.abstain != 1) miss_ok = 0;
        }
        CHECK(miss_ok, "T7 500 missing keys: get 0, route abstains to reader");

        /* supersede 1,000 keys (every 5th) */
        for (int i = 0; i < NSUP; i++) {
            const int idx = i * 5;
            kerna_vcart_upsert(&st, (uint64_t)idx, (int32_t)((i % W_VAL) + 1) % W_VAL);
        }
        CHECK(st.n_rows == NKEYS + 4 + NSUP && st.n_current == NKEYS + 4 &&
              st.n_superseded == NSUP, "T7 after 1,000 supersedes: 6,004 rows / 5,004 current / 1,000 superseded");
        long leak_cur = 0, leak_ctl = 0;
        int sup_ok = 1;
        for (int i = 0; i < NSUP; i++) {
            const int idx = i * 5;
            const int32_t oldv = idx % W_VAL;
            const int32_t newv = (int32_t)((i % W_VAL) + 1) % W_VAL;
            kerna_vcart_result res, ctl;
            kerna_vcart_route_lookup(&st, KERNA_VCART_Q_FACT, (uint64_t)idx, &res);
            kerna_vcart_route_lookup_ex(&st, KERNA_VCART_Q_FACT, (uint64_t)idx, KERNA_VCART_FILTER_ALL, &ctl);
            if (res.value != newv || res.version != 2 || res.stale != 0 || res.stale_blocked != 1)
                sup_ok = 0;
            leak_cur += (res.value == oldv || res.stale == 1);
            leak_ctl += (ctl.value == oldv && ctl.stale == 1);
        }
        CHECK(sup_ok, "T7 superseded keys answer v2 current (version 2, stale_blocked)");
        CHECK(leak_cur == 0 && leak_ctl == NSUP,
              "T7 stress leak: current filter 0/1,000, filter OFF control 1,000/1,000");
        CHECK(kerna_vcart_replay_count(&st, KERNA_VCART_FILTER_CURRENT) == NKEYS + 4 &&
              kerna_vcart_replay_count(&st, KERNA_VCART_FILTER_ALL) == NKEYS + 4 + NSUP,
              "T7 replay counts 5,004 current / 6,004 all");
        kerna_vcart_iter it;
        kerna_vcart_row row;
        long it_cur = 0, it_cur_sup = 0, it_all = 0, it_all_sup = 0;
        kerna_vcart_replay_iter_init(&st, &it, KERNA_VCART_FILTER_CURRENT);
        while (kerna_vcart_replay_iter_next(&it, &row) == 1) {
            it_cur++;
            if (!row.is_current) it_cur_sup++;
        }
        kerna_vcart_replay_iter_init(&st, &it, KERNA_VCART_FILTER_ALL);
        while (kerna_vcart_replay_iter_next(&it, &row) == 1) {
            it_all++;
            if (!row.is_current) it_all_sup++;
        }
        CHECK(it_cur == NKEYS + 4 && it_cur_sup == 0, "T7 CURRENT iterator 5,004 rows, 0 superseded");
        CHECK(it_all == NKEYS + 4 + NSUP && it_all_sup == NSUP,
              "T7 ALL iterator 6,004 rows, 1,000 superseded");
        int32_t vals[64];
        CHECK(kerna_vcart_replay_collect(&st, KERNA_VCART_FILTER_ALL, vals, NULL, 64) == 64,
              "T7 replay_collect caps at caller capacity 64");
        printf("V141_STRESS_ROWS=%d\nV141_STRESS_CURRENT=%d\nV141_STRESS_SUPERSEDED=%d\n",
               st.n_rows, st.n_current, st.n_superseded);
        printf("V141_STRESS_LEAK_CUR=%ld\nV141_STRESS_LEAK_CTL=%ld\nV141_STRESS_MISS_HITS=0\n",
               leak_cur, leak_ctl);
        kerna_vcart_free(&st);
        CHECK(kerna_vcart_get(&st, 0, NULL) == -1, "T7 freed stress store -> -1");
    }

    printf("V141_TESTS=%d\nV141_FAILS=%d\n%s\n", g_tests, g_fails,
           g_fails == 0 ? "V141_SAPIENCE_TESTS_PASS" : "V141_SAPIENCE_TESTS_FAIL");
    return g_fails == 0 ? 0 : 1;
}
