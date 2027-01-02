/* ------------------------------------------------------------------------- */
/* Kerna v1.41.0: runtime/kerna_sapience.h                                    */
/*                                                                            */
/* Sapience-style VERSIONED K-Cartridge + conditional query routing           */
/* (clean-room C11 runtime helper of the R51 Part 2 principles; zero external */
/* dependencies, every entry point static — one translation unit).           */
/* Included by runtime/kerna.h after the system includes.                    */
/*                                                                            */
/* R51 Part 2 (3/3 ADOPT at toy scale) found that a versioned fact store      */
/* needs three things working together:                                       */
/*   1. per-row `is_current` / `superseded_by` flags + a per-key `version`   */
/*      and a store `generation` epoch;                                       */
/*   2. a ZERO-STEP update: `kerna_vcart_upsert` appends a new version and    */
/*      marks the previous row `is_current=0, superseded_by=new_id` — no      */
/*      gradient step, no weight change (store rows: 84 = 72 current + 12     */
/*      superseded in the R51 timeline);                                      */
/*   3. a per-query route gate: a FACT query consults ONLY the current        */
/*      version of the cartridge (stale leak 0/N); a NON-FACT (arithmetic /   */
/*      skill) query goes straight to the parametric reader; a fact miss     */
/*      abstains to the reader.                                               */
/* An optional replay iterator returns ONLY `is_current` rows (superseded     */
/* rows are never emitted) — the current-only replay pool that removed the    */
/* 0.444 stale-answer rate of generic replay in R51.                          */
/*                                                                            */
/* API (all return -1 / negative on invalid state — magic-guarded):          */
/*   kerna_vcart_init(st, value_mod)              value_mod >= 0 (0 = any)    */
/*   kerna_vcart_free(st)                         zeroes struct -> UAF guard  */
/*   kerna_vcart_new_generation(st) -> gen        bump store generation epoch */
/*   kerna_vcart_upsert(st, key, value) -> id     ZERO-STEP update (append +  */
/*                                                supersede the old version)  */
/*   kerna_vcart_find_current(st, key) -> row id  current row or -1           */
/*   kerna_vcart_get(st, key, &value) -> 1 hit / 0 miss                       */
/*   kerna_vcart_version_count(st, key) -> #versions (0 miss)                 */
/*   kerna_vcart_lookup_filter(st, key, filter, out)   filter CURRENT / ALL   */
/*   kerna_vcart_route_lookup(st, qtype, key, out)      gate + CURRENT only   */
/*   kerna_vcart_route_lookup_ex(st, qtype, key, filter, out)  ablation ctl   */
/*   kerna_vcart_replay_iter_init(st, it, filter) / _next(it, &row)           */
/*   kerna_vcart_replay_count(st, filter) / _collect(st, filter, vals, keys,  */
/*                                                 cap)                       */
/*   kerna_vcart_make_key(x, y)                   pack (x, y) -> uint64 key   */
/*                                                                            */
/* Contract:                                                                  */
/*   - every buffer is heap (malloc/realloc/free) -> KernaCtx arena off/peak  */
/*     delta 0;                                                               */
/*   - read paths (find/get/lookup/route/iter/replay_*) only read the store,  */
/*     so any number of threads may query one store concurrently and get      */
/*     bit-identical results to a single thread (4T == 1T);                   */
/*   - hash table (open addressing, splitmix64 finalizer, load <= 0.7) holds  */
/*     exactly the current row per key; the full history lives in the         */
/*     append-order row array linked through prev_id / superseded_by;         */
/*   - `filter == KERNA_VCART_FILTER_ALL` is the deliberate ablation control:  */
/*     it ignores is_current and the OLDEST version answers (reproduces the    */
/*     stale leak 100 % when every key was superseded);                       */
/*   - guards: NULL / uninitialised / freed store, bad qtype / filter,         */
/*     negative value_mod, use-after-free iterator -> -1.                     */
/*                                                                            */
/* Honest scope: a hash-keyed exact-match store (keys are uint64, typically  */
/* kerna_vcart_make_key(x, y)); no learned router, no approximate keys, no    */
/* chain hops, and the value distribution for "always-on" baselines is built  */
/* by the caller from the rows (value_mod only records the symbol count and   */
/* is not enforced on writes).                                                */
/* ------------------------------------------------------------------------- */
#ifndef KERNA_SAPIENCE_H
#define KERNA_SAPIENCE_H

#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>

#define KERNA_VCART_MAGIC 0x5341504Bu       /* "SAPK" live store guard        */
#define KERNA_VCART_ITER_MAGIC 0x53414954u  /* "SAIT" live iterator guard     */

/* query gate: fact query -> cartridge first; non-fact (arithmetic/skill) -> reader */
typedef enum {
    KERNA_VCART_Q_FACT = 0,
    KERNA_VCART_Q_NONFACT = 1
} kerna_vcart_qtype;

typedef enum {
    KERNA_VCART_ROUTE_READER = 0,
    KERNA_VCART_ROUTE_CARTRIDGE = 1
} kerna_vcart_route;

/* version filter for kerna_vcart_lookup_filter / _route_lookup_ex */
#define KERNA_VCART_FILTER_ALL 0      /* ablation control: oldest version answers  */
#define KERNA_VCART_FILTER_CURRENT 1  /* Sapience rule: is_current rows only       */

/* One row of the versioned cartridge (append-only history). */
typedef struct {
    uint64_t key;
    int32_t value;
    int32_t version;       /* 1-based version of this key                        */
    int32_t generation;    /* store generation epoch at write time               */
    int32_t id;            /* row index == this row's id                         */
    int32_t prev_id;       /* previous version row id, or -1 (version 1)         */
    int32_t superseded_by; /* row id that superseded this row, or -1 (current)   */
    uint8_t is_current;    /* 1 current version, 0 superseded                    */
    uint8_t alive;         /* 1 in use                                           */
} kerna_vcart_row;

typedef struct {
    kerna_vcart_row *rows;   /* append-order history (heap)                      */
    int32_t n_rows;
    int32_t cap_rows;
    int32_t *buckets;        /* open-addressing hash: row id or -1 (heap)        */
    int32_t n_buckets;       /* power of two                                     */
    int32_t n_current;       /* keys / current rows                              */
    int32_t n_superseded;    /* superseded rows                                  */
    int32_t generation;      /* store generation epoch (0 until bumped)          */
    int32_t value_mod;       /* symbol count recorded by the caller (0 = any)    */
    int32_t n_upserts;       /* zero-step updates applied (appends)              */
    uint32_t magic;          /* KERNA_VCART_MAGIC while live (0 after free)      */
} kerna_vcart;

/* Answer of one version-filtered lookup / routed query. */
typedef struct {
    int routed;              /* kerna_vcart_route                                */
    int abstain;             /* 1 = gate declined the cartridge (reader path)    */
    int stale;               /* 1 = answered row is superseded (control only)    */
    int stale_blocked;       /* 1 = superseded versions existed and were filtered */
    int32_t value;           /* answered value (valid when routed == CARTRIDGE)  */
    int32_t row_id;          /* answered row id, or -1                           */
    int32_t version;         /* answered row version, or 0                       */
    int32_t generation;      /* answered row generation, or 0                    */
    int32_t key_version_count; /* versions stored for the key (0 = miss)         */
} kerna_vcart_result;

/* Optional is_current replay filter iterator. */
typedef struct {
    const kerna_vcart *st;
    int32_t cursor;
    int filter_current;
    int64_t n_returned;
    uint32_t magic;
} kerna_vcart_iter;

/* ---- small helpers ------------------------------------------------------- */

static inline uint64_t kerna_vcart_hash64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

/* Pack a two-integer key (e.g. entity, relation) into a uint64 store key. */
static inline uint64_t kerna_vcart_make_key(uint32_t x, uint32_t y) {
    return ((uint64_t)x << 32) | (uint64_t)y;
}

static int kerna_vcart_ok(const kerna_vcart *st) {
    return st != NULL && st->magic == KERNA_VCART_MAGIC &&
           st->rows != NULL && st->buckets != NULL && st->n_buckets > 0;
}

static void kerna_vcart_result_clear(kerna_vcart_result *out) {
    if (!out) return;
    out->routed = KERNA_VCART_ROUTE_READER;
    out->abstain = 1;
    out->stale = 0;
    out->stale_blocked = 0;
    out->value = 0;
    out->row_id = -1;
    out->version = 0;
    out->generation = 0;
    out->key_version_count = 0;
}

/* ---- hash table (current row per key) ------------------------------------ */

static int32_t kerna_vcart_find_slot(const kerna_vcart *st, uint64_t key, int32_t *slot_out) {
    const int32_t mask = st->n_buckets - 1;
    int32_t i = (int32_t)(kerna_vcart_hash64(key) & (uint64_t)mask);
    for (;;) {
        const int32_t id = st->buckets[i];
        if (id < 0) {
            if (slot_out) *slot_out = i;
            return -1;
        }
        if (st->rows[id].key == key) {
            if (slot_out) *slot_out = i;
            return id;
        }
        i = (i + 1) & mask;
    }
}

static int kerna_vcart_rehash(kerna_vcart *st, int32_t new_n) {
    int32_t *nb = (int32_t *)malloc((size_t)new_n * sizeof(int32_t));
    if (!nb) return -1;
    for (int32_t i = 0; i < new_n; i++) nb[i] = -1;
    const int32_t mask = new_n - 1;
    for (int32_t i = 0; i < st->n_buckets; i++) {
        const int32_t id = st->buckets[i];
        if (id < 0) continue;
        int32_t j = (int32_t)(kerna_vcart_hash64(st->rows[id].key) & (uint64_t)mask);
        while (nb[j] >= 0) j = (j + 1) & mask;
        nb[j] = id;
    }
    free(st->buckets);
    st->buckets = nb;
    st->n_buckets = new_n;
    return 0;
}

/* ---- lifecycle ----------------------------------------------------------- */

static int kerna_vcart_init(kerna_vcart *st, int32_t value_mod) {
    if (!st) return -1;
    memset(st, 0, sizeof(*st));
    if (value_mod < 0) return -1;
    st->cap_rows = 32;
    st->n_buckets = 32;
    st->rows = (kerna_vcart_row *)malloc((size_t)st->cap_rows * sizeof(kerna_vcart_row));
    st->buckets = (int32_t *)malloc((size_t)st->n_buckets * sizeof(int32_t));
    if (!st->rows || !st->buckets) {
        free(st->rows);
        free(st->buckets);
        memset(st, 0, sizeof(*st));
        return -1;
    }
    for (int32_t i = 0; i < st->n_buckets; i++) st->buckets[i] = -1;
    st->value_mod = value_mod;
    st->magic = KERNA_VCART_MAGIC;
    return 0;
}

/* Frees all heap buffers and zeroes the struct (magic 0 -> use-after-free guard). */
static void kerna_vcart_free(kerna_vcart *st) {
    if (!st) return;
    free(st->rows);
    free(st->buckets);
    memset(st, 0, sizeof(*st));
}

/* Bump the store generation epoch; rows written afterwards carry the new number. */
static int32_t kerna_vcart_new_generation(kerna_vcart *st) {
    if (!kerna_vcart_ok(st)) return -1;
    st->generation++;
    return st->generation;
}

/* ---- zero-step update ---------------------------------------------------- */

/* kerna_vcart_upsert: ZERO-STEP update.  Appends a new version of `key` with
 * `value`; if the key already has a current row, that row is marked
 * is_current=0 and superseded_by=new_id (its is_current row id leaves the hash
 * table, the new row takes its bucket slot).  No gradient step, no weight
 * change; `version` = previous version + 1 (1 for a new key), `generation` =
 * st->generation.  Returns the new row id (>= 0) or -1 on invalid state/OOM. */
static int32_t kerna_vcart_upsert(kerna_vcart *st, uint64_t key, int32_t value) {
    if (!kerna_vcart_ok(st)) return -1;
    if (st->n_rows == st->cap_rows) {
        const int32_t ncap = st->cap_rows * 2;
        kerna_vcart_row *nr = (kerna_vcart_row *)realloc(st->rows, (size_t)ncap * sizeof(kerna_vcart_row));
        if (!nr) return -1;
        st->rows = nr;
        st->cap_rows = ncap;
    }
    int32_t slot = -1;
    int32_t old_id = kerna_vcart_find_slot(st, key, &slot);
    if (old_id < 0 && (st->n_current + 1) * 10 > st->n_buckets * 7) {
        if (kerna_vcart_rehash(st, st->n_buckets * 2) != 0) return -1;
        (void)kerna_vcart_find_slot(st, key, &slot);
    }
    const int32_t new_id = st->n_rows;
    kerna_vcart_row *r = &st->rows[new_id];
    memset(r, 0, sizeof(*r));
    r->key = key;
    r->value = value;
    r->generation = st->generation;
    r->id = new_id;
    r->prev_id = old_id;
    r->superseded_by = -1;
    r->is_current = 1;
    r->alive = 1;
    if (old_id >= 0) {
        kerna_vcart_row *o = &st->rows[old_id];
        o->is_current = 0;
        o->superseded_by = new_id;
        r->version = o->version + 1;
        st->n_superseded++;
        st->buckets[slot] = new_id; /* hash holds exactly the current row per key */
    } else {
        r->version = 1;
        st->n_current++;
        st->buckets[slot] = new_id;
    }
    st->n_rows++;
    st->n_upserts++;
    return new_id;
}

/* ---- versioned reads ----------------------------------------------------- */

/* Current row id for `key`, or -1 (miss / invalid store). */
static int32_t kerna_vcart_find_current(const kerna_vcart *st, uint64_t key) {
    if (!kerna_vcart_ok(st)) return -1;
    int32_t slot = -1;
    return kerna_vcart_find_slot(st, key, &slot);
}

/* 1 = current hit (*out_value), 0 = miss, -1 = invalid store. */
static int kerna_vcart_get(const kerna_vcart *st, uint64_t key, int32_t *out_value) {
    if (!kerna_vcart_ok(st)) return -1;
    int32_t slot = -1;
    const int32_t id = kerna_vcart_find_slot(st, key, &slot);
    if (id < 0) return 0;
    if (out_value) *out_value = st->rows[id].value;
    return 1;
}

/* Number of stored versions of `key` (0 miss, -1 invalid store). */
static int32_t kerna_vcart_version_count(const kerna_vcart *st, uint64_t key) {
    if (!kerna_vcart_ok(st)) return -1;
    int32_t slot = -1;
    int32_t id = kerna_vcart_find_slot(st, key, &slot);
    if (id < 0) return 0;
    int32_t n = 0;
    while (id >= 0) {
        n++;
        id = st->rows[id].prev_id;
    }
    return n;
}

/* Version-filtered lookup (no query gate).
 *   filter == KERNA_VCART_FILTER_CURRENT: only is_current rows are searched
 *           -> a superseded value can never be returned (stale 0);
 *   filter == KERNA_VCART_FILTER_ALL:     ablation control, is_current is
 *           ignored and the OLDEST version answers (stale leak control).
 * A miss leaves out as the reader path (routed READER, abstain 1). Returns 0
 * or -1 on invalid state/args. */
static int kerna_vcart_lookup_filter(const kerna_vcart *st, uint64_t key, int filter_current,
                                     kerna_vcart_result *out) {
    if (!kerna_vcart_ok(st) || !out) return -1;
    if (filter_current != KERNA_VCART_FILTER_CURRENT &&
        filter_current != KERNA_VCART_FILTER_ALL) return -1;
    kerna_vcart_result_clear(out);
    int32_t slot = -1;
    const int32_t cur = kerna_vcart_find_slot(st, key, &slot);
    if (cur < 0) return 0;
    int32_t chosen = cur;
    if (filter_current == KERNA_VCART_FILTER_ALL) {
        while (st->rows[chosen].prev_id >= 0) chosen = st->rows[chosen].prev_id;
    }
    int32_t nver = 0;
    for (int32_t id = cur; id >= 0; id = st->rows[id].prev_id) nver++;
    const kerna_vcart_row *r = &st->rows[chosen];
    out->routed = KERNA_VCART_ROUTE_CARTRIDGE;
    out->abstain = 0;
    out->stale = r->is_current ? 0 : 1;
    out->stale_blocked = (filter_current == KERNA_VCART_FILTER_CURRENT && nver > 1) ? 1 : 0;
    out->value = r->value;
    out->row_id = r->id;
    out->version = r->version;
    out->generation = r->generation;
    out->key_version_count = nver;
    return 0;
}

/* Per-query conditional routing with an explicit version filter (ablation control).
 * Gate: qtype == NONFACT -> reader path immediately (abstain 1, cartridge not
 * consulted); qtype == FACT -> version-filtered lookup.  Returns 0 / -1. */
static int kerna_vcart_route_lookup_ex(const kerna_vcart *st, int qtype, uint64_t key,
                                       int filter_current, kerna_vcart_result *out) {
    if (!kerna_vcart_ok(st) || !out) return -1;
    if (qtype != KERNA_VCART_Q_FACT && qtype != KERNA_VCART_Q_NONFACT) return -1;
    if (filter_current != KERNA_VCART_FILTER_CURRENT &&
        filter_current != KERNA_VCART_FILTER_ALL) return -1;
    kerna_vcart_result_clear(out);
    if (qtype != KERNA_VCART_Q_FACT) return 0;
    return kerna_vcart_lookup_filter(st, key, filter_current, out);
}

/* Sapience per-query route: FACT -> is_current cartridge lookup, NONFACT or
 * fact miss -> reader path.  Stale leak is 0 by construction. */
static int kerna_vcart_route_lookup(const kerna_vcart *st, int qtype, uint64_t key,
                                    kerna_vcart_result *out) {
    return kerna_vcart_route_lookup_ex(st, qtype, key, KERNA_VCART_FILTER_CURRENT, out);
}

/* ---- optional is_current replay filter ----------------------------------- */

/* filter == KERNA_VCART_FILTER_CURRENT: iterator emits ONLY is_current rows
 * (superseded rows are never returned — the Sapience current-only replay
 * pool).  filter == KERNA_VCART_FILTER_ALL: every row ever written, in append
 * order (generic replay control, superseded rows included). */
static int kerna_vcart_replay_iter_init(const kerna_vcart *st, kerna_vcart_iter *it,
                                        int filter_current) {
    if (!kerna_vcart_ok(st) || !it) return -1;
    if (filter_current != KERNA_VCART_FILTER_CURRENT &&
        filter_current != KERNA_VCART_FILTER_ALL) return -1;
    it->st = st;
    it->cursor = 0;
    it->filter_current = filter_current;
    it->n_returned = 0;
    it->magic = KERNA_VCART_ITER_MAGIC;
    return 0;
}

/* 1 = row copied to *out (optional), 0 = end, -1 = invalid/freed store or iterator. */
static int kerna_vcart_replay_iter_next(kerna_vcart_iter *it, kerna_vcart_row *out) {
    if (!it || it->magic != KERNA_VCART_ITER_MAGIC) return -1;
    if (!kerna_vcart_ok(it->st)) return -1;
    while (it->cursor < it->st->n_rows) {
        const kerna_vcart_row *r = &it->st->rows[it->cursor++];
        if (!r->alive) continue;
        if (it->filter_current == KERNA_VCART_FILTER_CURRENT && !r->is_current) continue;
        if (out) *out = *r;
        it->n_returned++;
        return 1;
    }
    return 0;
}

/* Number of rows the iterator would yield (current only / all versions). */
static int32_t kerna_vcart_replay_count(const kerna_vcart *st, int filter_current) {
    if (!kerna_vcart_ok(st)) return -1;
    if (filter_current != KERNA_VCART_FILTER_CURRENT &&
        filter_current != KERNA_VCART_FILTER_ALL) return -1;
    return filter_current == KERNA_VCART_FILTER_CURRENT ? st->n_current : st->n_rows;
}

/* Collect up to `cap` replay rows (values and/or keys, either may be NULL) in
 * append order with the same is_current filter; returns rows written, or -1. */
static int32_t kerna_vcart_replay_collect(const kerna_vcart *st, int filter_current,
                                          int32_t *out_values, uint64_t *out_keys, int32_t cap) {
    if (!kerna_vcart_ok(st) || cap < 0) return -1;
    if (filter_current != KERNA_VCART_FILTER_CURRENT &&
        filter_current != KERNA_VCART_FILTER_ALL) return -1;
    int32_t k = 0;
    for (int32_t id = 0; id < st->n_rows && k < cap; id++) {
        const kerna_vcart_row *r = &st->rows[id];
        if (!r->alive) continue;
        if (filter_current == KERNA_VCART_FILTER_CURRENT && !r->is_current) continue;
        if (out_values) out_values[k] = r->value;
        if (out_keys) out_keys[k] = r->key;
        k++;
    }
    return k;
}

#endif /* KERNA_SAPIENCE_H */
