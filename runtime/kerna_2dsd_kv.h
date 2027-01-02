/* ------------------------------------------------------------------------- */
/* Kerna v1.48.0: runtime/kerna_2dsd_kv.h                                     */
/*                                                                            */
/* 2DSD Shared-KV Looped-Pass Slot helper — pure C11, static entry points,    */
/* caller-provided memory (zero heap, zero KernaCtx arena use -> arena Δ 0).  */
/* Encodes R64 Part 3 (ADOPT shared-KV; clean-room re-derivation of the 2DSD  */
/* idea — early-pass drafting + deep-pass batched verification over ONE KV    */
/* cache shared by all K looped passes; no external code copied).             */
/*                                                                            */
/* R64 Part 3 measured (toy looped backbone K=4, read-once KV from token      */
/* embeddings, d=32, heads=2, gamma=4, contexts L=32/128/512/2048):           */
/*   - greedy decode parity 100.000 % (token-exact baseline vs 2DSD)          */
/*   - KV cache bytes −(K−1)/K = −75 % at K=4: 1,056,768 -> 264,192 B fp16    */
/*     at L=2048 (+16 generated tokens), no per-pass caches;                  */
/*   - the shared final-pass KV cache is ADOPT (parity 100 %, −75 % memory,   */
/*     zero extra accuracy cost); early-pass speculation is CONDITIONAL —     */
/*     only with acceptance monitoring.                                       */
/*                                                                            */
/* This helper provides the bookkeeping the ADOPT part needs:                 */
/*   - ONE fp16 K/V cache buffer (cap tokens, token-major [cap][d] rows)      */
/*     that backs all K looped passes; a staged draft tail lives inside the   */
/*     SAME buffer at [committed, committed+gamma) — no separate per-pass or  */
/*     per-round draft buffers.                                               */
/*   - deterministic commit / rollback indices for greedy speculative draft   */
/*     verification (kerna_2dsd_plan_greedy): longest matching prefix of the  */
/*     drafts vs the deep-pass argmax chain, then the deep correction token;  */
/*     the plan reports commit_from/commit_to and rollback_from/rollback_to   */
/*     as absolute cache indices.                                             */
/*   - kerna_2dsd_commit_plan applies the plan in place: accepted draft KV is */
/*     already in the committed slots, a mismatching round overwrites the     */
/*     correction slot with the correction token's read-once KV, the rest of  */
/*     the staged tail is rolled back by index (no copy), committed advances. */
/*   - kerna_2dsd_stage_drafts writes gamma draft-token KV rows at the tail;  */
/*     kerna_2dsd_prefill appends committed prompt KV.                        */
/*   - deterministic counters (rounds / draft_tokens / accepted / corrections */
/*     / rollback_tokens / commits) and kerna_2dsd_get_stats.                 */
/*                                                                            */
/* Byte accounting (K and V stored as IEEE binary16, 2 B each):               */
/*   per token = d * 2 (K) + d * 2 (V) = 4*d bytes                            */
/*   shared cache = cap * 4*d bytes                                           */
/*   separate per-pass caches = k_loops * cap * 4*d bytes                     */
/*   saved = (K−1)/K  (0.75 at K=4)                                           */
/* R64 L=2048 + 16 generated tokens, d=32:                                    */
/*   cap = 2064 -> shared 264,192 B, separate(K=4) 1,056,768 B, saved 792,576 B */
/*   (the live run stages gamma extra tail slots: cap = L+gen+gamma = 2068     */
/*    -> 264,704 B, +512 B = +0.19 %; the saving vs separate is 74.95 %).      */
/*                                                                            */
/* API (all static; 0 on success, -1 on invalid input unless stated):         */
/*   kerna_2dsd_version() -> int (KERNA_2DSD_VERSION = 14800)                 */
/*   kerna_2dsd_policy_name() -> const char* ("shared-final-pass-kv")         */
/*   kerna_2dsd_cache_bytes(cap, d) / separate_bytes(cap, d, K)               */
/*   kerna_2dsd_saved_ratio(K) / saved_bytes(cap, d, K)                       */
/*   kerna_2dsd_f32_to_f16(f) / kerna_2dsd_f16_to_f32(h)                      */
/*   kerna_2dsd_init(c, cap, d, k_loops, mem, bytes)                           */
/*   kerna_2dsd_reset(c)                                                       */
/*   kerna_2dsd_prefill(c, k, v, n)       append n committed KV rows         */
/*   kerna_2dsd_stage_drafts(c, k, v, gamma)  write gamma draft KV at tail   */
/*   kerna_2dsd_plan_greedy(committed, gamma, prev_argmax, drafts,            */
/*                          verify_argmax, plan) -> int                        */
/*   kerna_2dsd_commit_plan(c, plan, k_corr, v_corr) -> int                   */
/*   kerna_2dsd_get_stats(c, stats) -> int                                    */
/*   kerna_2dsd_accept_rate(c) -> double                                      */
/*                                                                            */
/* Static data: none mutable; the policy name is a string literal (const).    */
/* No .init_array, no constructor, no heap calls.                             */
/* ------------------------------------------------------------------------- */
#ifndef KERNA_2DSD_KV_H
#define KERNA_2DSD_KV_H

#include <stdint.h>
#include <stddef.h>
#include <string.h>
#include <math.h>

#define KERNA_2DSD_VERSION   14800
#define KERNA_2DSD_MAX_GAMMA 64

static inline int kerna_2dsd_version(void) { return KERNA_2DSD_VERSION; }

static inline const char *kerna_2dsd_policy_name(void)
{
    return "shared-final-pass-kv";
}

/* IEEE 754 binary32 -> binary16 bits (round to nearest, ties to even;
 * saturates to +-Inf, NaN -> qNaN, subnormals exact).  Independent of the
 * compiler's F16C flags so encoder and decoder agree on every build. */
static inline uint16_t kerna_2dsd_f32_to_f16(float f)
{
    uint32_t x;
    memcpy(&x, &f, sizeof(x));
    uint16_t sign = (uint16_t)((x >> 16) & 0x8000u);
    uint32_t ax = x & 0x7FFFFFFFu;
    if (ax > 0x7F800000u) return (uint16_t)(sign | 0x7E00u);   /* NaN        */
    if (ax >= 0x7F800000u) return (uint16_t)(sign | 0x7C00u);  /* Inf        */
    if (ax >= 0x477FF000u) return (uint16_t)(sign | 0x7C00u);  /* >= 65520 -> Inf */
    int e = (int)(ax >> 23) - 127;
    uint32_t m = ax & 0x007FFFFFu;
    uint32_t h;
    if (e > -15) {
        int he = e + 15;
        uint32_t hm = m >> 13;
        uint32_t rem = m & 0x1FFFu;
        if (rem > 0x1000u || (rem == 0x1000u && (hm & 1u))) {
            hm++;
            if (hm == 0x400u) { hm = 0; he++; }
        }
        if (he >= 31) return (uint16_t)(sign | 0x7C00u);
        h = ((uint32_t)he << 10) | hm;
    } else {
        uint32_t m2 = m | 0x00800000u;
        int sh = (-14 - e) + 13;
        if (sh > 24) {
            h = 0;
        } else {
            uint32_t hm = m2 >> sh;
            uint32_t remmask = (1u << sh) - 1u;
            uint32_t rem = m2 & remmask;
            uint32_t half = 1u << (sh - 1);
            if (rem > half || (rem == half && (hm & 1u))) hm++;
            h = hm;
        }
    }
    return (uint16_t)(sign | (uint16_t)h);
}

static inline float kerna_2dsd_f16_to_f32(uint16_t h)
{
    uint32_t sign = ((uint32_t)h & 0x8000u) << 16;
    uint32_t e = ((uint32_t)h >> 10) & 0x1Fu;
    uint32_t m = (uint32_t)h & 0x3FFu;
    uint32_t x;
    if (e >= 1u && e <= 30u) {
        x = sign | ((e + 112u) << 23) | (m << 13);
    } else if (e == 0) {
        if (m == 0) {
            x = sign;
        } else {
            int sh = 0;
            while (!(m & 0x400u)) { m <<= 1; sh++; }
            m &= 0x3FFu;
            x = sign | ((uint32_t)(113 - sh) << 23) | (m << 13);
        }
    } else {
        x = sign | 0x7F800000u | (m << 13);
    }
    float f;
    memcpy(&f, &x, sizeof(f));
    return f;
}

/* ---------------- byte accounting (R64 Part 3) --------------------------- */
/* K and V are fp16: one token = d*2 (K) + d*2 (V) = 4*d bytes. */
static inline size_t kerna_2dsd_per_token_bytes(int d)
{
    if (d <= 0) return 0;
    return (size_t)d * 4u;
}

/* One shared cache for `cap` tokens (K + V, fp16). */
static inline size_t kerna_2dsd_cache_bytes(int cap, int d)
{
    if (cap <= 0 || d <= 0) return 0;
    return (size_t)cap * (size_t)d * 4u;
}

/* Naive looped decoding keeps K separate per-pass caches of `cap` tokens. */
static inline size_t kerna_2dsd_separate_bytes(int cap, int d, int k_loops)
{
    if (k_loops <= 0) return 0;
    return (size_t)k_loops * kerna_2dsd_cache_bytes(cap, d);
}

/* (K-1)/K: 0.75 at K=4. */
static inline double kerna_2dsd_saved_ratio(int k_loops)
{
    if (k_loops <= 1) return 0.0;
    return (double)(k_loops - 1) / (double)k_loops;
}

static inline size_t kerna_2dsd_saved_bytes(int cap, int d, int k_loops)
{
    const size_t sh = kerna_2dsd_cache_bytes(cap, d);
    const size_t sep = kerna_2dsd_separate_bytes(cap, d, k_loops);
    return (sep > sh) ? (sep - sh) : 0;
}

/* ---------------- shared cache state ------------------------------------- */
typedef struct {
    uint16_t *k;       /* [cap][d] fp16 K rows (token-major)                */
    uint16_t *v;       /* [cap][d] fp16 V rows                              */
    int cap;           /* token slots in the single shared cache            */
    int d;             /* K/V width per token (heads * dh)                  */
    int k_loops;       /* K looped passes backed by this one cache          */
    int committed;     /* T: committed history length                       */
    int staged;        /* g: staged draft tail length at [T, T+g)           */
    /* deterministic counters */
    uint64_t rounds;          /* speculative rounds (stage_drafts calls)   */
    uint64_t draft_tokens;    /* drafts offered                            */
    uint64_t accepted;        /* drafts accepted (matching prefix)         */
    uint64_t corrections;     /* mismatch rounds (1 correction token each) */
    uint64_t rollback_tokens; /* staged slots discarded after mismatch     */
    uint64_t commits;         /* prefill + commit_plan calls               */
} kerna_2dsd_cache_t;

/* Commit / rollback plan produced by kerna_2dsd_plan_greedy. */
typedef struct {
    int gamma;              /* drafts offered this round                     */
    int accepted;           /* accepting prefix length (0..gamma)            */
    int mismatch_at;        /* -1 = all accepted, else first mismatching idx */
    int correction;         /* deep argmax correction token (mismatch) else -1 */
    int n_commit;           /* accepted + (mismatch ? 1 : 0)                 */
    int commit_from;        /* absolute cache index where commit starts (T)  */
    int commit_to;          /* exclusive end (T + n_commit)                  */
    int rollback_from;      /* first staged slot not committed (= commit_to) */
    int rollback_to;        /* exclusive end of the staged tail (T + gamma)  */
    int n_rollback;         /* rollback_to - rollback_from                   */
    int needs_deep_step;    /* 1 = one deep single-token pass after correction */
    int correction_pos;     /* absolute slot of the correction token, or -1  */
    int next_argmax;        /* next-token argmax when needs_deep_step == 0   */
} kerna_2dsd_plan_t;

static inline int kerna_2dsd_init(kerna_2dsd_cache_t *c, int cap, int d, int k_loops,
                                  void *mem, size_t bytes)
{
    if (!c || cap <= 0 || d <= 0 || k_loops <= 1 || !mem) return -1;
    const size_t need = kerna_2dsd_cache_bytes(cap, d);
    if (need == 0 || bytes < need) return -1;
    memset(c, 0, sizeof(*c));
    unsigned char *p = (unsigned char *)mem;
    c->k = (uint16_t *)(void *)p;
    c->v = (uint16_t *)(void *)(p + need / 2u);
    c->cap = cap;
    c->d = d;
    c->k_loops = k_loops;
    return 0;
}

static inline int kerna_2dsd_reset(kerna_2dsd_cache_t *c)
{
    if (!c || !c->k || !c->v) return -1;
    c->committed = 0;
    c->staged = 0;
    c->rounds = 0;
    c->draft_tokens = 0;
    c->accepted = 0;
    c->corrections = 0;
    c->rollback_tokens = 0;
    c->commits = 0;
    return 0;
}

/* Copy count KV rows into absolute slots [pos, pos+count). */
static inline int kerna_2dsd_put_kv(kerna_2dsd_cache_t *c, int pos, int count,
                                    const uint16_t *k, const uint16_t *v)
{
    if (!c || !c->k || !c->v || !k || !v) return -1;
    if (pos < 0 || count < 0 || pos > c->cap || count > c->cap - pos) return -1;
    if (count == 0) return 0;
    const size_t n = (size_t)count * (size_t)c->d;
    memcpy(c->k + (size_t)pos * (size_t)c->d, k, n * sizeof(uint16_t));
    memcpy(c->v + (size_t)pos * (size_t)c->d, v, n * sizeof(uint16_t));
    return 0;
}

/* Append n committed KV rows at the committed end (prompt prefill or an
 * explicit non-speculative commit).  Fails while a draft tail is staged. */
static inline int kerna_2dsd_prefill(kerna_2dsd_cache_t *c,
                                     const uint16_t *k, const uint16_t *v, int n)
{
    if (!c || !c->k || !c->v || n < 0) return -1;
    if (c->staged != 0) return -1;
    if (n > c->cap - c->committed) return -1;
    if (kerna_2dsd_put_kv(c, c->committed, n, k, v) != 0) return -1;
    c->committed += n;
    c->commits += 1;
    return 0;
}

/* Write gamma draft-token KV rows into the staged tail [T, T+gamma) of the
 * SAME shared cache (no separate draft buffer).  Only read-once KV (a pure
 * function of the token id) may be staged: the final-pass cache equals the
 * draft-pass cache, which is what makes greedy parity exact. */
static inline int kerna_2dsd_stage_drafts(kerna_2dsd_cache_t *c,
                                          const uint16_t *k, const uint16_t *v, int gamma)
{
    if (!c || !c->k || !c->v || gamma <= 0 || gamma > KERNA_2DSD_MAX_GAMMA) return -1;
    if (c->staged != 0) return -1;            /* finish the previous round first */
    if (gamma > c->cap - c->committed) return -1;
    if (kerna_2dsd_put_kv(c, c->committed, gamma, k, v) != 0) return -1;
    c->staged = gamma;
    c->rounds += 1;
    c->draft_tokens += (uint64_t)gamma;
    return 0;
}

/* Deterministic greedy speculative-verification planner (R64 Part 3):
 *   pred = prev_argmax (deep logits at the last committed position)
 *   for i = 0..gamma-1:
 *     if drafts[i] == pred: accept i; pred = verify_argmax[i]
 *     else: mismatch at i; correction = pred; break
 * verify_argmax[i] = argmax of the deep-pass logits after drafts[i].
 * All accepted: commit gamma tokens, next_argmax = verify_argmax[gamma-1].
 * Mismatch at m: commit drafts[0..m-1] + correction (n_commit = m+1), roll
 * back the staged slots [T+m+1, T+gamma), run one deep single-token pass at
 * correction_pos = T+m to get the next round's argmax. */
static inline int kerna_2dsd_plan_greedy(int committed, int gamma, int prev_argmax,
                                         const int *drafts, const int *verify_argmax,
                                         kerna_2dsd_plan_t *pl)
{
    if (!drafts || !verify_argmax || !pl) return -1;
    if (committed < 0 || gamma <= 0 || gamma > KERNA_2DSD_MAX_GAMMA) return -1;
    memset(pl, 0, sizeof(*pl));
    pl->gamma = gamma;
    pl->commit_from = committed;
    pl->rollback_to = committed + gamma;
    pl->correction_pos = -1;
    pl->next_argmax = -1;
    int acc = 0, mismatch = -1, correction = -1;
    int pred = prev_argmax;
    for (int i = 0; i < gamma; i++) {
        if (drafts[i] == pred) {
            acc++;
            pred = verify_argmax[i];
        } else {
            mismatch = i;
            correction = pred;
            break;
        }
    }
    pl->accepted = acc;
    pl->mismatch_at = mismatch;
    if (mismatch < 0) {
        pl->correction = -1;
        pl->n_commit = gamma;
        pl->commit_to = committed + gamma;
        pl->rollback_from = pl->commit_to;
        pl->n_rollback = 0;
        pl->needs_deep_step = 0;
        pl->correction_pos = -1;
        pl->next_argmax = verify_argmax[gamma - 1];
    } else {
        pl->correction = correction;
        pl->n_commit = acc + 1;
        pl->commit_to = committed + acc + 1;
        pl->rollback_from = pl->commit_to;
        pl->n_rollback = pl->rollback_to - pl->rollback_from;
        pl->needs_deep_step = 1;
        pl->correction_pos = committed + acc;
        pl->next_argmax = -1;
    }
    return 0;
}

/* Apply the plan to the shared cache in place.  Staged slots [commit_from,
 * commit_to) are already the read-once KV of the accepted drafts; on mismatch
 * the correction slot (commit_from+accepted) is overwritten with k_corr/v_corr
 * and the staged tail after commit_to is rolled back by index (no copy). */
static inline int kerna_2dsd_commit_plan(kerna_2dsd_cache_t *c, const kerna_2dsd_plan_t *pl,
                                         const uint16_t *k_corr, const uint16_t *v_corr)
{
    if (!c || !pl || !c->k || !c->v) return -1;
    if (pl->gamma <= 0 || pl->gamma > KERNA_2DSD_MAX_GAMMA) return -1;
    if (c->staged != pl->gamma) return -1;
    if (pl->commit_from != c->committed) return -1;
    if (pl->commit_to < pl->commit_from || pl->commit_to > c->committed + pl->gamma) return -1;
    if (pl->commit_to > c->cap) return -1;
    if (pl->mismatch_at >= 0) {
        if (!k_corr || !v_corr) return -1;
        if (pl->correction_pos != pl->commit_from + pl->accepted) return -1;
        if (pl->correction_pos < 0 || pl->correction_pos >= c->cap) return -1;
        if (kerna_2dsd_put_kv(c, pl->correction_pos, 1, k_corr, v_corr) != 0) return -1;
    }
    c->committed = pl->commit_to;
    c->staged = 0;
    c->commits += 1;
    c->accepted += (uint64_t)pl->accepted;
    if (pl->mismatch_at >= 0) c->corrections += 1;
    c->rollback_tokens += (uint64_t)pl->n_rollback;
    return 0;
}

typedef struct {
    int committed, staged, cap, d, k_loops;
    uint64_t rounds, draft_tokens, accepted, corrections, rollback_tokens, commits;
    double accept_rate;
} kerna_2dsd_stats_t;

static inline double kerna_2dsd_accept_rate(const kerna_2dsd_cache_t *c)
{
    if (!c || c->draft_tokens == 0) return 0.0;
    return (double)c->accepted / (double)c->draft_tokens;
}

static inline int kerna_2dsd_get_stats(const kerna_2dsd_cache_t *c, kerna_2dsd_stats_t *st)
{
    if (!c || !st) return -1;
    memset(st, 0, sizeof(*st));
    st->committed = c->committed;
    st->staged = c->staged;
    st->cap = c->cap;
    st->d = c->d;
    st->k_loops = c->k_loops;
    st->rounds = c->rounds;
    st->draft_tokens = c->draft_tokens;
    st->accepted = c->accepted;
    st->corrections = c->corrections;
    st->rollback_tokens = c->rollback_tokens;
    st->commits = c->commits;
    st->accept_rate = kerna_2dsd_accept_rate(c);
    return 0;
}

#endif /* KERNA_2DSD_KV_H */
