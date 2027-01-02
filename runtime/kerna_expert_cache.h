/* ------------------------------------------------------------------------- */
/* Kerna v1.47.0: runtime/kerna_expert_cache.h                                */
/*                                                                            */
/* LRU Temporal Expert Cache — pure C11, static entry points only, fixed      */
/* caller-provided arena (zero malloc, zero KernaCtx arena use -> delta 0).   */
/*                                                                            */
/* Encodes the R62 Part 2 result (ADOPT for analytic bytes): on a shifting-   */
/* regime fine-grained-MoE token stream, a per-layer LRU expert cache of cap  */
/* = 8 of E = 32 experts (top-2) reached hit 0.666 and cut analytic expert    */
/* bytes/token 25,472 -> 8,500 (-66.6 %) with identical accuracy, while a     */
/* CECAR-style reuse-distance predictor (not part of this helper) reached     */
/* only 0.271 hit — pure LRU was the verified policy.                         */
/*                                                                            */
/* Data structure (all inside one caller buffer):                             */
/*   * cap fixed slots, doubly linked LRU list (head = MRU, tail = LRU);      */
/*   * open-addressing hash table (power-of-two size >= 2*cap, load <= 0.5,   */
/*     linear probing, backward-shift deletion -> no tombstones, O(1) lookup  */
/*     and O(1) amortised insert/evict);                                      */
/*   * deterministic counters: accesses / hits / misses / evictions (64-bit), */
/*     per-slot hits + last_tok timestamp, global monotonic access clock.     */
/*                                                                            */
/* Eviction semantics (exact R62 simulate_cache tie-break): LRU order is by   */
/* the access sequence; when several slots share the LRU token timestamp      */
/* (the same token dispatched two experts), the slot with the LOWEST expert   */
/* id is evicted — identical to R62's `min(resident, key=(last_used, id))`.   */
/* Token timestamps should be non-decreasing per cache instance (one cache   */
/* instance = one layer, as in R62 where each layer has its own cache and the */
/* global counters are summed over layers). cap == 0 is the no-cache bypass   */
/* arm (every access misses, no storage, 0 arena bytes), matching R62's       */
/* capacity-0 control (hit 0).                                                */
/*                                                                            */
/* API (all return 0 on success, -1 on invalid input unless stated):          */
/*   kerna_ec_version() -> int (KERNA_EC_VERSION)                            */
/*   kerna_ec_policy_name() -> const char*  ("lru")                           */
/*   kerna_ec_ht_size_for(cap) -> int   (power of two >= 2*cap, min 8; 0 if  */
/*                                       cap <= 0)                            */
/*   kerna_ec_arena_bytes(cap) -> size_t   (0 for cap == 0; 0 invalid)        */
/*   kerna_ec_init(c, cap, mem, bytes) -> int                                 */
/*   kerna_ec_reset(c) -> int   (clears state/counters, keeps cap + memory)   */
/*   kerna_ec_access(c, id, tok) -> 1 hit / 0 miss / -1 invalid              */
/*   kerna_ec_access_batch(c, ids, k, tok) -> hits in batch (or -1)           */
/*   kerna_ec_contains(c, id) -> 1 resident / 0 not resident (no state change)*/
/*   kerna_ec_stats(c, &hits, &misses, &evictions, &hit_rate) -> 0 / -1       */
/*   kerna_ec_resident(c) -> count   kerna_ec_mru(c)/kerna_ec_lru(c) -> id    */
/*   kerna_ec_capacity(c) -> cap                                              */
/* ------------------------------------------------------------------------- */
#ifndef KERNA_EXPERT_CACHE_H
#define KERNA_EXPERT_CACHE_H

#include <stdint.h>
#include <stddef.h>
#include <string.h>

#define KERNA_EC_VERSION 14700
#define KERNA_EC_EMPTY  (-1)   /* empty slot id / empty hash cell            */
#define KERNA_EC_MAX_CAP (1 << 24)

typedef struct {
    int32_t id;        /* expert / unit id, KERNA_EC_EMPTY if slot unused  */
    int32_t prev;      /* LRU list neighbour toward MRU (or -1)            */
    int32_t next;      /* LRU list neighbour toward LRU (or -1)            */
    uint32_t last_tok; /* token timestamp of the last access               */
    uint32_t hits;     /* per-slot hit count                               */
    uint64_t stamp;    /* global access clock of the last access           */
} kerna_ec_slot_t;

typedef struct {
    int32_t cap;       /* capacity (0 = bypass / no-cache)                 */
    int32_t count;     /* resident entries (0..cap)                        */
    int32_t ht_size;   /* hash table cells (power of two) or 0             */
    int32_t head;      /* MRU slot index or -1                             */
    int32_t tail;      /* LRU slot index or -1                             */
    uint64_t clock;    /* monotonic access counter                         */
    uint64_t accesses; /* total valid access() calls                       */
    uint64_t hits;     /* hit count                                        */
    uint64_t misses;   /* miss count                                       */
    uint64_t evictions;/* evicted entries (miss while full)                */
    int32_t *ht;       /* [ht_size] slot index or KERNA_EC_EMPTY           */
    kerna_ec_slot_t *slots; /* [cap] resident slots                        */
} kerna_expert_cache_t;

static inline int kerna_ec_version(void) { return KERNA_EC_VERSION; }
static inline const char *kerna_ec_policy_name(void) { return "lru"; }

static inline int kerna_ec_ht_size_for(int cap)
{
    if (cap <= 0) return 0;
    int n = 8;
    while (n < cap * 2 && n < (1 << 30)) n <<= 1;
    return n;
}

static inline size_t kerna_ec_align8(size_t v) { return (v + 7u) & ~(size_t)7u; }

static inline size_t kerna_ec_arena_bytes(int cap)
{
    if (cap <= 0 || cap > KERNA_EC_MAX_CAP) return 0;
    const size_t slots_b = kerna_ec_align8((size_t)cap * sizeof(kerna_ec_slot_t));
    const size_t ht_b = kerna_ec_align8((size_t)kerna_ec_ht_size_for(cap) * sizeof(int32_t));
    return slots_b + ht_b;
}

static int kerna_ec_init(kerna_expert_cache_t *c, int cap, void *mem, size_t bytes)
{
    if (!c || cap < 0 || cap > KERNA_EC_MAX_CAP) return -1;
    memset(c, 0, sizeof(*c));
    c->cap = cap;
    c->head = -1;
    c->tail = -1;
    if (cap == 0) {
        (void)mem; (void)bytes;
        return 0;   /* bypass mode: every access misses, zero storage */
    }
    if (!mem) return -1;
    const size_t need = kerna_ec_arena_bytes(cap);
    if (need == 0 || bytes < need) return -1;
    const size_t slots_b = kerna_ec_align8((size_t)cap * sizeof(kerna_ec_slot_t));
    c->slots = (kerna_ec_slot_t *)mem;
    c->ht = (int32_t *)((unsigned char *)mem + slots_b);
    c->ht_size = kerna_ec_ht_size_for(cap);
    for (int i = 0; i < c->ht_size; i++) c->ht[i] = KERNA_EC_EMPTY;
    for (int i = 0; i < cap; i++) {
        memset(&c->slots[i], 0, sizeof(c->slots[i]));
        c->slots[i].id = KERNA_EC_EMPTY;
        c->slots[i].prev = -1;
        c->slots[i].next = -1;
    }
    c->count = 0;
    return 0;
}

static int kerna_ec_reset(kerna_expert_cache_t *c)
{
    if (!c) return -1;
    const int cap = c->cap;
    if (cap > 0) {
        if (!c->slots || !c->ht) return -1;
        for (int i = 0; i < c->ht_size; i++) c->ht[i] = KERNA_EC_EMPTY;
        for (int i = 0; i < cap; i++) {
            memset(&c->slots[i], 0, sizeof(c->slots[i]));
            c->slots[i].id = KERNA_EC_EMPTY;
            c->slots[i].prev = -1;
            c->slots[i].next = -1;
        }
    }
    c->count = 0;
    c->head = -1;
    c->tail = -1;
    c->clock = 0;
    c->accesses = 0;
    c->hits = 0;
    c->misses = 0;
    c->evictions = 0;
    return 0;
}

static inline int32_t kerna_ec_hash(int32_t id, int32_t mask)
{
    return (int32_t)(((uint32_t)id * 2654435761u) & (uint32_t)mask);
}

/* O(1) expected lookup: returns slot index or -1 (no state change). */
static int kerna_ec_ht_find(const kerna_expert_cache_t *c, int32_t id)
{
    if (!c->ht || c->ht_size <= 0 || c->count <= 0) return -1;
    const int32_t mask = c->ht_size - 1;
    int32_t i = kerna_ec_hash(id, mask);
    for (int probes = 0; probes < c->ht_size; probes++) {
        const int32_t v = c->ht[i];
        if (v == KERNA_EC_EMPTY) return -1;
        if (v >= 0 && c->slots[v].id == id) return v;
        i = (i + 1) & mask;
    }
    return -1;
}

static void kerna_ec_ht_insert(kerna_expert_cache_t *c, int32_t slot)
{
    const int32_t mask = c->ht_size - 1;
    int32_t i = kerna_ec_hash(c->slots[slot].id, mask);
    while (c->ht[i] != KERNA_EC_EMPTY) i = (i + 1) & mask;
    c->ht[i] = slot;
}

/* Delete id from the hash table with backward-shift deletion (no tombstones). */
static void kerna_ec_ht_delete(kerna_expert_cache_t *c, int32_t id)
{
    if (!c->ht || c->ht_size <= 0) return;
    const int32_t mask = c->ht_size - 1;
    int32_t i = kerna_ec_hash(id, mask);
    int32_t found = -1;
    for (int probes = 0; probes < c->ht_size; probes++) {
        const int32_t v = c->ht[i];
        if (v == KERNA_EC_EMPTY) return;
        if (v >= 0 && c->slots[v].id == id) { found = i; break; }
        i = (i + 1) & mask;
    }
    if (found < 0) return;
    int32_t hole = found;
    int32_t j = (found + 1) & mask;
    while (c->ht[j] != KERNA_EC_EMPTY) {
        const int32_t v = c->ht[j];
        const int32_t home = kerna_ec_hash(c->slots[v].id, mask);
        if (((hole - home) & mask) < ((j - home) & mask)) {
            c->ht[hole] = v;
            hole = j;
        }
        j = (j + 1) & mask;
    }
    c->ht[hole] = KERNA_EC_EMPTY;
}

static inline void kerna_ec_unlink(kerna_expert_cache_t *c, int32_t s)
{
    kerna_ec_slot_t *sl = &c->slots[s];
    if (sl->prev >= 0) c->slots[sl->prev].next = sl->next;
    else c->head = sl->next;
    if (sl->next >= 0) c->slots[sl->next].prev = sl->prev;
    else c->tail = sl->prev;
    sl->prev = -1;
    sl->next = -1;
}

static inline void kerna_ec_push_front(kerna_expert_cache_t *c, int32_t s)
{
    kerna_ec_slot_t *sl = &c->slots[s];
    sl->prev = -1;
    sl->next = c->head;
    if (c->head >= 0) c->slots[c->head].prev = s;
    c->head = s;
    if (c->tail < 0) c->tail = s;
}

/* Access one expert id at token timestamp tok.
 * Returns 1 on hit, 0 on miss, -1 on invalid arguments. */
static int kerna_ec_access(kerna_expert_cache_t *c, int32_t id, uint32_t tok)
{
    if (!c || id < 0) return -1;
    if (c->cap == 0) {
        c->accesses++;
        c->misses++;
        c->clock++;
        return 0;
    }
    if (!c->slots || !c->ht || c->ht_size <= 0) return -1;
    c->clock++;
    c->accesses++;
    const int s = kerna_ec_ht_find(c, id);
    if (s >= 0) {
        kerna_ec_slot_t *sl = &c->slots[s];
        c->hits++;
        sl->hits++;
        sl->last_tok = tok;
        sl->stamp = c->clock;
        if (s != c->head) {
            kerna_ec_unlink(c, s);
            kerna_ec_push_front(c, s);
        }
        return 1;
    }
    c->misses++;
    int32_t idx;
    if (c->count == c->cap) {
        /* R62 tie-break: min (last_tok, id) over residents.  The equal-token
         * entries form one contiguous block at the LRU tail, so scan that
         * block backwards and pick the lowest id. */
        const uint32_t tt = c->slots[c->tail].last_tok;
        int32_t best = c->tail;
        int32_t cur = c->slots[c->tail].prev;
        while (cur >= 0 && c->slots[cur].last_tok == tt) {
            if (c->slots[cur].id < c->slots[best].id) best = cur;
            cur = c->slots[cur].prev;
        }
        idx = best;
        const int32_t evid = c->slots[idx].id;
        kerna_ec_ht_delete(c, evid);
        kerna_ec_unlink(c, idx);
        c->evictions++;
        c->count--;
    } else {
        idx = -1;
        for (int i = 0; i < c->cap; i++) {
            if (c->slots[i].id == KERNA_EC_EMPTY) { idx = i; break; }
        }
        if (idx < 0) return -1;   /* unreachable when invariants hold */
    }
    kerna_ec_slot_t *sl = &c->slots[idx];
    sl->id = id;
    sl->hits = 0;
    sl->last_tok = tok;
    sl->stamp = c->clock;
    kerna_ec_push_front(c, idx);
    c->count++;
    kerna_ec_ht_insert(c, idx);
    return 0;
}

/* Process the dispatched expert ids of one token (e.g. top-2) in slot order,
 * all at timestamp tok.  Returns the number of hits (or -1 invalid). */
static int kerna_ec_access_batch(kerna_expert_cache_t *c, const int32_t *ids,
                                 int k, uint32_t tok)
{
    if (!c || k < 0 || (k > 0 && !ids)) return -1;
    int h = 0;
    for (int i = 0; i < k; i++) {
        const int r = kerna_ec_access(c, ids[i], tok);
        if (r < 0) return -1;
        h += r;
    }
    return h;
}

/* Membership probe without touching counters or recency. */
static int kerna_ec_contains(const kerna_expert_cache_t *c, int32_t id)
{
    if (!c || id < 0 || c->cap == 0) return 0;
    return kerna_ec_ht_find(c, id) >= 0 ? 1 : 0;
}

static int kerna_ec_stats(const kerna_expert_cache_t *c, uint64_t *hits,
                          uint64_t *misses, uint64_t *evictions, double *hit_rate)
{
    if (!c) return -1;
    if (hits) *hits = c->hits;
    if (misses) *misses = c->misses;
    if (evictions) *evictions = c->evictions;
    if (hit_rate)
        *hit_rate = c->accesses ? (double)c->hits / (double)c->accesses : 0.0;
    return 0;
}

static inline int kerna_ec_resident(const kerna_expert_cache_t *c)
{
    return c ? c->count : -1;
}
static inline int kerna_ec_capacity(const kerna_expert_cache_t *c)
{
    return c ? c->cap : -1;
}
static inline int32_t kerna_ec_mru(const kerna_expert_cache_t *c)
{
    return (c && c->head >= 0) ? c->slots[c->head].id : KERNA_EC_EMPTY;
}
static inline int32_t kerna_ec_lru(const kerna_expert_cache_t *c)
{
    return (c && c->tail >= 0) ? c->slots[c->tail].id : KERNA_EC_EMPTY;
}

#endif /* KERNA_EXPERT_CACHE_H */
