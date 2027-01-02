/* ------------------------------------------------------------------------- */
/* Kerna v1.47.0: runtime/kerna_sdkv.h                                        */
/*                                                                            */
/* Unified LUT Signed-Digit K/V (SD-KV) — pure C11, static entry points only, */
/* caller-provided memory (zero malloc / zero KernaCtx arena use -> arena     */
/* delta 0).  Clean-room re-derivation of the R59 Part 2 idea (                 */
/* arXiv:2608.03229 "unified LUT signed-digit K/V" family; no external code    */
/* copied).                                                                   */
/*                                                                            */
/* What it encodes (R59 Part 2, CONDITIONAL ADOPT — ADOPT for memory peak and */
/* multiplies, REJECT for quality):                                           */
/*   * Signed-digit K/V: every K/V scalar x is stored as P signed ternary     */
/*     digits d_p in {-1, 0, +1} with one scale per (group g, plane p):       */
/*         x ~= sum_p s[g,p] * d_p,        G = 32 scalars per group           */
/*     Greedy Lloyd-refined ternary decomposition per group and plane         */
/*     (4 initial scale grids {0.55, 0.70, 0.85, 1.00} * max|r|, 5 refinement  */
/*     iterations each, best residual kept).  Scales are stored as IEEE       */
/*     binary16 (2 bytes) and the quantizer uses the stored fp16 scale for    */
/*     the next plane's residual so encoder and decoder see the same scale.   */
/*   * Runtime block-code layout: b = 4 trits per block (3^4 = 81 codes) ->   */
/*     1 uint8 byte per block per plane (2 bits/trit; the cold 5-trit 1.60     */
/*     b/w packing of R59 is not part of this runtime layout).                */
/*   * Query-derived LUT attention: for a query q the per-block table         */
/*         LUT[blk][code] = sum_{j=0..3} q[blk*4+j] * digit(code)_j           */
/*     (81 entries, plane-independent -> d/4 * 81 floats = 5,184 B at d=64)   */
/*     is built once per query by a 4-level recursion (80 adds per block —   */
/*     R59's accounting conservatively counted 120).  Every score is then     */
/*         score[key] = sum_p sum_g s^K[key,g,p] * sum_{blk in g} LUT[blk,   */
/*                                                     codeK[key,blk,p]]     */
/*     with NO dense FP16/FP32 K or V buffer ever materialised (peak memory  */
/*     inversion 0 — R59: 2-plane 0.392x fp16, 3-plane 0.548x fp16 at        */
/*     N=256, d=64, G=32, b=4).                                               */
/*   * V accumulation by sign-add: out[j] += sum_key w[key]*s^V[key,g,p]*     */
/*     d[key,j,p] using only + / - of the scaled weight (no digit multiply).  */
/*                                                                            */
/* Bit-exactness contract (verified in tests/test_v147_sdkv_cache.c):        */
/*   kerna_sdkv_scores() / kerna_sdkv_value_accum() are BIT-IDENTICAL to a    */
/*   naive reference that decodes the stored block codes through the static   */
/*   digit table and performs the same scalar accumulation order (0 differing */
/*   bits over all shapes).  The LUT path and the naive path share the exact  */
/*   operation sequence: LUT recursion adds d_0*q_0, d_1*q_1, d_2*q_2, d_3*q_3 */
/*   in order from 0.0f, group sums add blocks in order from 0.0f, the group  */
/*   sum is multiplied once by the decoded fp16 scale, and planes add in     */
/*   order p = 0..P-1.  (A fully dequantised dense dot differs only by fp     */
/*   rounding of the DOT/MUL order.)                                          */
/*                                                                            */
/* Static data (all const -> .rodata): kerna_sdkv_digit_tab[81][4] (324 B),   */
/* kerna_sdkv_pow3[4].  No .init_array, no constructor, no mutable globals.  */
/*                                                                            */
/* Honest arithmetic accounting (R59 Part 2 compute_accounting, per query,    */
/* N keys, d dims, G group, b=4, P planes, ng = d/G, nb = d/4):               */
/*   mul    = N*ng*P (score scale mul) + N*ng*P (value w*scale mul)           */
/*   add    = nb*120 (conservative LUT build; actual recursion 80/block)      */
/*          + N*nb*P (block sums) + N*ng*P (scale adds) + N*d*P (sign-adds)   */
/*   lookup = N*nb*P (block-code table lookups, reported separately)          */
/* At N=256, d=64, G=32: P=2 -> mul 2,048 / add 43,904 / lookups 8,192        */
/* (arith 45,952 = 0.701x fp16 65,536, mul 0.062x);                           */
/* P=3 -> mul 3,072 / add 64,896 / lookups 12,288 (arith 67,968 = 1.037x,     */
/* mul 0.094x) — the 3-plane V sign-add dominates total arithmetic (R59).    */
/*                                                                            */
/* API (all return 0 on success, -1 on invalid input unless stated):          */
/*   kerna_sdkv_version() -> int (KERNA_SDKV_VERSION)                         */
/*   kerna_sdkv_f32_to_f16_bits(f) / kerna_sdkv_f16_bits_to_f32(h)            */
/*       IEEE-754 binary16 round-to-nearest-even / exact decode               */
/*   kerna_sdkv_cache_bytes(N, d, G, P) -> size_t  (0 invalid)                */
/*   kerna_sdkv_lut_bytes(d) -> size_t  (nb * 81 * 4 bytes)                   */
/*   kerna_sdkv_init(cache, N, d, G, P, mem, bytes) -> int                    */
/*   kerna_sdkv_encode(cache, const float *K, const float *V) -> int          */
/*   kerna_sdkv_encode_vec(X, N, d, G, P, codes, scales) -> int               */
/*   kerna_sdkv_decode_block(code, int8_t out[4]) -> int                      */
/*   kerna_sdkv_scale_get(cache, is_v, n, g, p) -> float                      */
/*   kerna_sdkv_lut_build(const float *q, int d, float *lut) -> int            */
/*   kerna_sdkv_scores(cache, q, nq, float *scores) -> int                    */
/*   kerna_sdkv_scores_pool(ctx, cache, q, nq, float *scores) -> int          */
/*   kerna_sdkv_value_accum(cache, w, nq, float *out) -> int                  */
/*   kerna_sdkv_value_accum_pool(ctx, cache, w, nq, float *out) -> int        */
/*   kerna_sdkv_attention(cache, q, nq, logit_scale, out, scores_scratch)     */
/*   kerna_sdkv_mem_account(N, d, G, P, &mem) -> int                          */
/*   kerna_sdkv_arith_account(N, d, G, P, &arith) -> int                      */
/* ------------------------------------------------------------------------- */
#ifndef KERNA_SDKV_H
#define KERNA_SDKV_H

#include <stdint.h>
#include <stddef.h>
#include <string.h>
#include <math.h>

#define KERNA_SDKV_VERSION 14700
#define KERNA_SDKV_BLOCK   4      /* b: signed trits per block code (3^4 = 81)  */
#define KERNA_SDKV_CODES   81     /* 3^KERNA_SDKV_BLOCK                         */
#define KERNA_SDKV_MAX_D   256    /* stack LUT cap: 64 blocks * 81 floats       */
#define KERNA_SDKV_MAX_G   256    /* stack value-group scratch cap              */
#define KERNA_SDKV_MAX_P   3      /* R59 tested P = 2, 3 (1 allowed as control) */

/* 3^j weights of the base-3 block code (least significant digit = j = 0). */
static const uint8_t kerna_sdkv_pow3[KERNA_SDKV_BLOCK] = { 1u, 3u, 9u, 27u };

/* digit table: code c -> digits d_j in {-1, 0, +1}, c = sum_j (d_j+1)*3^j. */
static const int8_t kerna_sdkv_digit_tab[KERNA_SDKV_CODES][KERNA_SDKV_BLOCK] = {
    { -1, -1, -1, -1 }, {  0, -1, -1, -1 }, {  1, -1, -1, -1 },
    { -1,  0, -1, -1 }, {  0,  0, -1, -1 }, {  1,  0, -1, -1 },
    { -1,  1, -1, -1 }, {  0,  1, -1, -1 }, {  1,  1, -1, -1 },
    { -1, -1,  0, -1 }, {  0, -1,  0, -1 }, {  1, -1,  0, -1 },
    { -1,  0,  0, -1 }, {  0,  0,  0, -1 }, {  1,  0,  0, -1 },
    { -1,  1,  0, -1 }, {  0,  1,  0, -1 }, {  1,  1,  0, -1 },
    { -1, -1,  1, -1 }, {  0, -1,  1, -1 }, {  1, -1,  1, -1 },
    { -1,  0,  1, -1 }, {  0,  0,  1, -1 }, {  1,  0,  1, -1 },
    { -1,  1,  1, -1 }, {  0,  1,  1, -1 }, {  1,  1,  1, -1 },
    { -1, -1, -1,  0 }, {  0, -1, -1,  0 }, {  1, -1, -1,  0 },
    { -1,  0, -1,  0 }, {  0,  0, -1,  0 }, {  1,  0, -1,  0 },
    { -1,  1, -1,  0 }, {  0,  1, -1,  0 }, {  1,  1, -1,  0 },
    { -1, -1,  0,  0 }, {  0, -1,  0,  0 }, {  1, -1,  0,  0 },
    { -1,  0,  0,  0 }, {  0,  0,  0,  0 }, {  1,  0,  0,  0 },
    { -1,  1,  0,  0 }, {  0,  1,  0,  0 }, {  1,  1,  0,  0 },
    { -1, -1,  1,  0 }, {  0, -1,  1,  0 }, {  1, -1,  1,  0 },
    { -1,  0,  1,  0 }, {  0,  0,  1,  0 }, {  1,  0,  1,  0 },
    { -1,  1,  1,  0 }, {  0,  1,  1,  0 }, {  1,  1,  1,  0 },
    { -1, -1, -1,  1 }, {  0, -1, -1,  1 }, {  1, -1, -1,  1 },
    { -1,  0, -1,  1 }, {  0,  0, -1,  1 }, {  1,  0, -1,  1 },
    { -1,  1, -1,  1 }, {  0,  1, -1,  1 }, {  1,  1, -1,  1 },
    { -1, -1,  0,  1 }, {  0, -1,  0,  1 }, {  1, -1,  0,  1 },
    { -1,  0,  0,  1 }, {  0,  0,  0,  1 }, {  1,  0,  0,  1 },
    { -1,  1,  0,  1 }, {  0,  1,  0,  1 }, {  1,  1,  0,  1 },
    { -1, -1,  1,  1 }, {  0, -1,  1,  1 }, {  1, -1,  1,  1 },
    { -1,  0,  1,  1 }, {  0,  0,  1,  1 }, {  1,  0,  1,  1 },
    { -1,  1,  1,  1 }, {  0,  1,  1,  1 }, {  1,  1,  1,  1 }
};

static inline int kerna_sdkv_version(void) { return KERNA_SDKV_VERSION; }

/* IEEE 754 binary32 -> binary16 bits (round to nearest, ties to even;
 * saturates to +-Inf, NaN -> qNaN, subnormals exact).  Independent of the
 * compiler's F16C flags so encoder/decoder agree on every build. */
static inline uint16_t kerna_sdkv_f32_to_f16_bits(float f)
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

/* IEEE 754 binary16 bits -> binary32 (exact). */
static inline float kerna_sdkv_f16_bits_to_f32(uint16_t h)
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

/* Fixed-layout packed signed-digit K/V cache (all pointers into one caller
 * buffer of kerna_sdkv_cache_bytes() bytes; no heap, no arena). */
typedef struct {
    int N;              /* keys / values                                    */
    int d;              /* head dimension (multiple of G, G multiple of 4)  */
    int G;              /* group size (multiple of 4, <= KERNA_SDKV_MAX_G)  */
    int P;              /* planes (1..KERNA_SDKV_MAX_P; R59 ADOPT 2 and 3)  */
    int nb;             /* d / 4 block codes per vector per plane           */
    int ng;             /* d / G groups                                     */
    uint8_t  *codesK;   /* [N][P][nb]  uint8 block codes 0..80              */
    uint8_t  *codesV;   /* [N][P][nb]                                       */
    uint16_t *scalesK;  /* [N][ng][P]  IEEE binary16 scales                 */
    uint16_t *scalesV;  /* [N][ng][P]                                       */
} kerna_sdkv_cache_t;

static inline int kerna_sdkv_valid_dims(int N, int d, int G, int P)
{
    if (N <= 0 || d < KERNA_SDKV_BLOCK || d > KERNA_SDKV_MAX_D) return 0;
    if ((d % KERNA_SDKV_BLOCK) != 0) return 0;
    if (G < KERNA_SDKV_BLOCK || G > KERNA_SDKV_MAX_G) return 0;
    if ((G % KERNA_SDKV_BLOCK) != 0 || (d % G) != 0) return 0;
    if (P < 1 || P > KERNA_SDKV_MAX_P) return 0;
    return 1;
}

static inline size_t kerna_sdkv_align4(size_t v) { return (v + 3u) & ~(size_t)3u; }

static inline size_t kerna_sdkv_lut_bytes(int d)
{
    if (d < KERNA_SDKV_BLOCK || d > KERNA_SDKV_MAX_D || (d % KERNA_SDKV_BLOCK) != 0)
        return 0;
    return (size_t)(d / KERNA_SDKV_BLOCK) * (size_t)KERNA_SDKV_CODES * sizeof(float);
}

static inline size_t kerna_sdkv_cache_bytes(int N, int d, int G, int P)
{
    if (!kerna_sdkv_valid_dims(N, d, G, P)) return 0;
    const size_t nb = (size_t)d / KERNA_SDKV_BLOCK;
    const size_t ng = (size_t)d / (size_t)G;
    const size_t codes = kerna_sdkv_align4((size_t)N * (size_t)P * nb);
    const size_t scales = kerna_sdkv_align4((size_t)N * ng * (size_t)P * 2u);
    return 2u * (codes + scales);
}

static int kerna_sdkv_init(kerna_sdkv_cache_t *c, int N, int d, int G, int P,
                           void *mem, size_t bytes)
{
    if (!c || !mem) return -1;
    if (!kerna_sdkv_valid_dims(N, d, G, P)) return -1;
    const size_t need = kerna_sdkv_cache_bytes(N, d, G, P);
    if (need == 0 || bytes < need) return -1;
    memset(c, 0, sizeof(*c));
    c->N = N; c->d = d; c->G = G; c->P = P;
    c->nb = d / KERNA_SDKV_BLOCK;
    c->ng = d / G;
    const size_t nb = (size_t)c->nb;
    const size_t ng = (size_t)c->ng;
    const size_t codes = kerna_sdkv_align4((size_t)N * (size_t)P * nb);
    const size_t scales = kerna_sdkv_align4((size_t)N * ng * (size_t)P * 2u);
    unsigned char *p = (unsigned char *)mem;
    c->codesK = (uint8_t *)p;
    c->codesV = (uint8_t *)(p + codes);
    c->scalesK = (uint16_t *)(p + 2u * codes);
    c->scalesV = (uint16_t *)(p + 2u * codes + scales);
    return 0;
}

static inline int kerna_sdkv_decode_block(uint8_t code, int8_t out[4])
{
    if (!out || code >= KERNA_SDKV_CODES) return -1;
    for (int j = 0; j < KERNA_SDKV_BLOCK; j++) out[j] = kerna_sdkv_digit_tab[code][j];
    return 0;
}

/* Encode X [N, d] (row-major float) into packed block codes + fp16 scales
 * (R59 Part 2 greedy P-plane signed-digit quantizer).  Zero heap. */
static int kerna_sdkv_encode_vec(const float *X, int N, int d, int G, int P,
                                 uint8_t *codes, uint16_t *scales)
{
    if (!X || !codes || !scales) return -1;
    if (!kerna_sdkv_valid_dims(N, d, G, P)) return -1;
    const int nb = d / KERNA_SDKV_BLOCK;
    const int ng = d / G;
    const int bpg = G / KERNA_SDKV_BLOCK;
    float r[KERNA_SDKV_MAX_D];
    int8_t best_d[KERNA_SDKV_MAX_G];
    int8_t cur_d[KERNA_SDKV_MAX_G];
    static const float mults[4] = { 0.55f, 0.70f, 0.85f, 1.00f };

    for (int n = 0; n < N; n++) {
        for (int j = 0; j < d; j++) r[j] = X[(size_t)n * (size_t)d + (size_t)j];
        uint8_t *cn = codes + (size_t)n * (size_t)P * (size_t)nb;
        uint16_t *sn = scales + (size_t)n * (size_t)ng * (size_t)P;
        for (int p = 0; p < P; p++) {
            for (int g = 0; g < ng; g++) {
                float *rg = r + (size_t)g * (size_t)G;
                float M = 0.0f;
                for (int j = 0; j < G; j++) {
                    float a = rg[j] < 0.0f ? -rg[j] : rg[j];
                    if (a > M) M = a;
                }
                float best_res = 3.402823466e38f;   /* finite FLT_MAX (no Inf under -ffast-math) */
                float best_s = 0.0f;
                for (int j = 0; j < G; j++) best_d[j] = 0;
                for (int mi = 0; mi < 4; mi++) {
                    float s = M * mults[mi];
                    for (int it = 0; it < 5; it++) {
                        const float thr = 0.5f * s;
                        int den = 0;
                        float num = 0.0f;
                        for (int j = 0; j < G; j++) {
                            const float v = rg[j];
                            const int8_t dv = (v > thr) ? 1 : ((v < -thr) ? -1 : 0);
                            cur_d[j] = dv;
                            if (dv != 0) { den++; num += dv > 0 ? v : -v; }
                        }
                        float s_new = (den > 0) ? (num / (float)(den > 1 ? den : 1))
                                                : 0.0f;
                        s = (s_new > 0.0f) ? s_new : 0.0f;
                    }
                    float resid = 0.0f;
                    for (int j = 0; j < G; j++) {
                        const float diff = rg[j] - s * (float)cur_d[j];
                        resid += diff * diff;
                    }
                    if (resid < best_res) {
                        best_res = resid;
                        best_s = s;
                        for (int j = 0; j < G; j++) best_d[j] = cur_d[j];
                    }
                }
                const uint16_t s16 = kerna_sdkv_f32_to_f16_bits(best_s);
                const float sf = kerna_sdkv_f16_bits_to_f32(s16);
                sn[(size_t)g * (size_t)P + (size_t)p] = s16;
                /* pack digits of this group into block codes for plane p */
                uint8_t *cg = cn + (size_t)p * (size_t)nb + (size_t)g * (size_t)bpg;
                for (int b = 0; b < bpg; b++) {
                    unsigned code = 0;
                    for (int j = 0; j < KERNA_SDKV_BLOCK; j++) {
                        const int dv = (int)best_d[b * KERNA_SDKV_BLOCK + j];
                        code += (unsigned)(dv + 1) * (unsigned)kerna_sdkv_pow3[j];
                    }
                    cg[b] = (uint8_t)code;
                }
                /* residual for the next plane uses the stored fp16 scale */
                for (int j = 0; j < G; j++)
                    rg[j] = rg[j] - sf * (float)best_d[j];
            }
        }
    }
    return 0;
}

static int kerna_sdkv_encode(kerna_sdkv_cache_t *c, const float *K, const float *V)
{
    if (!c || !c->codesK || !c->codesV || !c->scalesK || !c->scalesV) return -1;
    if (K) {
        if (kerna_sdkv_encode_vec(K, c->N, c->d, c->G, c->P, c->codesK, c->scalesK) != 0)
            return -1;
    }
    if (V) {
        if (kerna_sdkv_encode_vec(V, c->N, c->d, c->G, c->P, c->codesV, c->scalesV) != 0)
            return -1;
    }
    return 0;
}

static inline float kerna_sdkv_scale_get(const kerna_sdkv_cache_t *c, int is_v,
                                         int n, int g, int p)
{
    const uint16_t *s = is_v ? c->scalesV : c->scalesK;
    return kerna_sdkv_f16_bits_to_f32(s[((size_t)n * (size_t)c->ng + (size_t)g)
                                         * (size_t)c->P + (size_t)p]);
}

/* Build the query-derived per-block LUT [nb][81] for one query q [d].
 * lut must hold kerna_sdkv_lut_bytes(d) bytes (nb * 81 floats).
 * 4-level recursion, 2 adds per parent per level = 80 adds per block; the
 * table value equals (((0 +/- q0) +/- q1) +/- q2) +/- q3 in digit order. */
static int kerna_sdkv_lut_build(const float *q, int d, float *lut)
{
    if (!q || !lut) return -1;
    if (d < KERNA_SDKV_BLOCK || d > KERNA_SDKV_MAX_D || (d % KERNA_SDKV_BLOCK) != 0)
        return -1;
    const int nb = d / KERNA_SDKV_BLOCK;
    for (int blk = 0; blk < nb; blk++) {
        const float *qb = q + (size_t)blk * KERNA_SDKV_BLOCK;
        float *t = lut + (size_t)blk * KERNA_SDKV_CODES;
        t[0] = 0.0f;
        int cur = 1;
        for (int j = 0; j < KERNA_SDKV_BLOCK; j++) {
            const float qv = qb[j];
            for (int c = cur - 1; c >= 0; c--) {
                const float base = t[c];
                t[c + 2 * cur] = base + qv;
                t[c + cur] = base;
                t[c] = base - qv;
            }
            cur *= 3;
        }
    }
    return 0;
}

/* Scores for one query: out[key] for key = 0..N-1 (LUT dot, no dense K). */
static int kerna_sdkv_scores_one(const kerna_sdkv_cache_t *c, const float *q, float *out)
{
    if (!c || !q || !out || !c->codesK || !c->scalesK) return -1;
    float lut[KERNA_SDKV_MAX_D / KERNA_SDKV_BLOCK * KERNA_SDKV_CODES];
    if (kerna_sdkv_lut_build(q, c->d, lut) != 0) return -1;
    const int N = c->N, nb = c->nb, ng = c->ng, P = c->P;
    const int bpg = c->G / KERNA_SDKV_BLOCK;
    for (int n = 0; n < N; n++) {
        float acc = 0.0f;
        const uint8_t *ck = c->codesK + (size_t)n * (size_t)P * (size_t)nb;
        const uint16_t *sk = c->scalesK + (size_t)n * (size_t)ng * (size_t)P;
        for (int p = 0; p < P; p++) {
            const uint8_t *cp = ck + (size_t)p * (size_t)nb;
            for (int g = 0; g < ng; g++) {
                float gs = 0.0f;
                const uint8_t *cg = cp + (size_t)g * (size_t)bpg;
                for (int b = 0; b < bpg; b++) {
                    const int blk = g * bpg + b;
                    gs += lut[(size_t)blk * KERNA_SDKV_CODES + (size_t)cg[b]];
                }
                acc += gs * kerna_sdkv_f16_bits_to_f32(sk[(size_t)g * (size_t)P + (size_t)p]);
            }
        }
        out[n] = acc;
    }
    return 0;
}

/* Scores for nq queries: q [nq][d] -> scores [nq][N]. */
static int kerna_sdkv_scores(const kerna_sdkv_cache_t *c, const float *q, int nq, float *scores)
{
    if (!c || !q || !scores || nq <= 0) return -1;
    if (!c->codesK || !c->scalesK) return -1;
    for (int qi = 0; qi < nq; qi++) {
        if (kerna_sdkv_scores_one(c, q + (size_t)qi * (size_t)c->d,
                                  scores + (size_t)qi * (size_t)c->N) != 0)
            return -1;
    }
    return 0;
}

typedef struct {
    const kerna_sdkv_cache_t *c;
    const float *q;
    float *scores;
    int nq;
} kerna_sdkv_scores_job_t;

static void kerna_sdkv_scores_worker(void *argp, int tid, int nth)
{
    kerna_sdkv_scores_job_t *jb = (kerna_sdkv_scores_job_t *)argp;
    int q0, q1;
    kerna_split_range(jb->nq, tid, nth, &q0, &q1);
    for (int qi = q0; qi < q1; qi++)
        (void)kerna_sdkv_scores_one(jb->c, jb->q + (size_t)qi * (size_t)jb->c->d,
                                    jb->scores + (size_t)qi * (size_t)jb->c->N);
}

/* Query-parallel scores over ctx->pool: 4T == 1T bit-exact (each score cell
 * is produced by exactly one worker, same operation order). */
static int kerna_sdkv_scores_pool(KernaCtx *ctx, const kerna_sdkv_cache_t *c,
                                  const float *q, int nq, float *scores)
{
    if (!c || !q || !scores || nq <= 0) return -1;
    if (!c->codesK || !c->scalesK) return -1;
    kerna_sdkv_scores_job_t jb;
    jb.c = c; jb.q = q; jb.scores = scores; jb.nq = nq;
    const long long work = (long long)nq * (long long)c->N
                         * (long long)c->nb * (long long)c->P;
    const int pooled = (ctx && ctx->pool && ctx->threads > 1 && nq > 1
                        && work >= kerna_par_min_work());
    if (pooled) {
        int nth = (ctx->threads < nq) ? ctx->threads : nq;
        if (nth > 1) {
            kerna_pool_run_n(ctx->pool, kerna_sdkv_scores_worker, &jb, nth);
            return 0;
        }
    }
    kerna_sdkv_scores_worker(&jb, 0, 1);
    return 0;
}

/* Value accumulation for one query: out[j] = sum_p sum_g sum_key
 *   w[key] * s^V[key,g,p] * digit[key,j,p]  (sign-add: +/- of w*scale).
 * w [N] are the attention weights of this query; out [d]. */
static int kerna_sdkv_value_accum_one(const kerna_sdkv_cache_t *c, const float *w, float *out)
{
    if (!c || !w || !out || !c->codesV || !c->scalesV) return -1;
    const int d = c->d, nb = c->nb, ng = c->ng, P = c->P, N = c->N, G = c->G;
    const int bpg = G / KERNA_SDKV_BLOCK;
    float acc_tmp[KERNA_SDKV_MAX_G];
    for (int j = 0; j < d; j++) out[j] = 0.0f;
    for (int p = 0; p < P; p++) {
        for (int g = 0; g < ng; g++) {
            for (int jj = 0; jj < G; jj++) acc_tmp[jj] = 0.0f;
            for (int n = 0; n < N; n++) {
                const float wp = w[n] * kerna_sdkv_f16_bits_to_f32(
                    c->scalesV[((size_t)n * (size_t)ng + (size_t)g) * (size_t)P + (size_t)p]);
                const uint8_t *cv = c->codesV
                    + ((size_t)n * (size_t)P + (size_t)p) * (size_t)nb
                    + (size_t)g * (size_t)bpg;
                for (int b = 0; b < bpg; b++) {
                    const uint8_t code = cv[b];
                    if (code >= KERNA_SDKV_CODES) return -1;
                    const int8_t *dg = kerna_sdkv_digit_tab[code];
                    const int base = b * KERNA_SDKV_BLOCK;
                    for (int t = 0; t < KERNA_SDKV_BLOCK; t++) {
                        const int8_t dv = dg[t];
                        const float addv = (dv > 0) ? wp : ((dv < 0) ? -wp : 0.0f);
                        acc_tmp[base + t] += addv;
                    }
                }
            }
            float *o = out + (size_t)g * (size_t)G;
            for (int jj = 0; jj < G; jj++) o[jj] += acc_tmp[jj];
        }
    }
    return 0;
}

/* Value accumulation for nq queries: w [nq][N] -> out [nq][d]. */
static int kerna_sdkv_value_accum(const kerna_sdkv_cache_t *c, const float *w,
                                  int nq, float *out)
{
    if (!c || !w || !out || nq <= 0) return -1;
    if (!c->codesV || !c->scalesV) return -1;
    for (int qi = 0; qi < nq; qi++) {
        if (kerna_sdkv_value_accum_one(c, w + (size_t)qi * (size_t)c->N,
                                       out + (size_t)qi * (size_t)c->d) != 0)
            return -1;
    }
    return 0;
}

typedef struct {
    const kerna_sdkv_cache_t *c;
    const float *w;
    float *out;
    int nq;
} kerna_sdkv_accum_job_t;

static void kerna_sdkv_accum_worker(void *argp, int tid, int nth)
{
    kerna_sdkv_accum_job_t *jb = (kerna_sdkv_accum_job_t *)argp;
    int q0, q1;
    kerna_split_range(jb->nq, tid, nth, &q0, &q1);
    for (int qi = q0; qi < q1; qi++)
        (void)kerna_sdkv_value_accum_one(jb->c, jb->w + (size_t)qi * (size_t)jb->c->N,
                                         jb->out + (size_t)qi * (size_t)jb->c->d);
}

static int kerna_sdkv_value_accum_pool(KernaCtx *ctx, const kerna_sdkv_cache_t *c,
                                       const float *w, int nq, float *out)
{
    if (!c || !w || !out || nq <= 0) return -1;
    if (!c->codesV || !c->scalesV) return -1;
    kerna_sdkv_accum_job_t jb;
    jb.c = c; jb.w = w; jb.out = out; jb.nq = nq;
    const long long work = (long long)nq * (long long)c->N
                         * (long long)c->d * (long long)c->P;
    const int pooled = (ctx && ctx->pool && ctx->threads > 1 && nq > 1
                        && work >= kerna_par_min_work());
    if (pooled) {
        int nth = (ctx->threads < nq) ? ctx->threads : nq;
        if (nth > 1) {
            kerna_pool_run_n(ctx->pool, kerna_sdkv_accum_worker, &jb, nth);
            return 0;
        }
    }
    kerna_sdkv_accum_worker(&jb, 0, 1);
    return 0;
}

/* End-to-end LUT attention for nq queries (single thread):
 *   scores = LUT dot * logit_scale -> row softmax -> sign-add value accum.
 * scores_scratch must hold nq * N floats (reused for the softmax weights).
 * No dense FP16/FP32 K or V buffer is materialised. */
static int kerna_sdkv_attention(const kerna_sdkv_cache_t *c, const float *q, int nq,
                                float logit_scale, float *out, float *scores_scratch)
{
    if (!c || !q || !out || !scores_scratch || nq <= 0) return -1;
    if (kerna_sdkv_scores(c, q, nq, scores_scratch) != 0) return -1;
    const int N = c->N;
    for (int qi = 0; qi < nq; qi++) {
        float *row = scores_scratch + (size_t)qi * (size_t)N;
        float mx = row[0] * logit_scale;
        for (int n = 0; n < N; n++) {
            row[n] = row[n] * logit_scale;
            if (row[n] > mx) mx = row[n];
        }
        float sum = 0.0f;
        for (int n = 0; n < N; n++) {
            const float e = expf(row[n] - mx);
            row[n] = e;
            sum += e;
        }
        const float inv = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
        for (int n = 0; n < N; n++) row[n] *= inv;
    }
    return kerna_sdkv_value_accum(c, scores_scratch, nq, out);
}

/* Analytic memory accounting of the R59 Part 2 SD-KV-LUT arm (K and V). */
typedef struct {
    int N, d, G, P, nb, ng;
    size_t codes_bytes;       /* per K (or V): N * P * nb                    */
    size_t scales_bytes;      /* per K (or V): N * ng * P * 2               */
    size_t stored_k_bytes;    /* codes + scales for one of K / V            */
    size_t stored_kv_bytes;   /* K + V                                       */
    size_t lut_bytes;         /* nb * 81 * 4  (per query, plane-shared)     */
    size_t working_bytes;     /* = lut_bytes  (no dense K/V buffer)         */
    size_t peak_bytes;        /* stored_kv_bytes + working_bytes            */
    size_t fp16_kv_bytes;     /* 2 * N * d * 2                              */
    double peak_ratio_fp16;   /* peak_bytes / fp16_kv_bytes                 */
    double stored_bits_per_value; /* stored_k_bytes * 8 / (N * d)           */
    int peak_inversion;       /* 1 if peak_bytes > fp16_kv_bytes            */
} kerna_sdkv_mem_t;

static int kerna_sdkv_mem_account(int N, int d, int G, int P, kerna_sdkv_mem_t *m)
{
    if (!m || !kerna_sdkv_valid_dims(N, d, G, P)) return -1;
    memset(m, 0, sizeof(*m));
    m->N = N; m->d = d; m->G = G; m->P = P;
    m->nb = d / KERNA_SDKV_BLOCK;
    m->ng = d / G;
    m->codes_bytes = (size_t)N * (size_t)P * (size_t)m->nb;
    m->scales_bytes = (size_t)N * (size_t)m->ng * (size_t)P * 2u;
    m->stored_k_bytes = m->codes_bytes + m->scales_bytes;
    m->stored_kv_bytes = 2u * m->stored_k_bytes;
    m->lut_bytes = (size_t)m->nb * (size_t)KERNA_SDKV_CODES * sizeof(float);
    m->working_bytes = m->lut_bytes;
    m->peak_bytes = m->stored_kv_bytes + m->working_bytes;
    m->fp16_kv_bytes = 2u * (size_t)N * (size_t)d * 2u;
    m->peak_ratio_fp16 = m->fp16_kv_bytes ? (double)m->peak_bytes / (double)m->fp16_kv_bytes : 0.0;
    m->stored_bits_per_value = (double)m->stored_k_bytes * 8.0
                             / ((double)N * (double)d);
    m->peak_inversion = (m->peak_bytes > m->fp16_kv_bytes) ? 1 : 0;
    return 0;
}

/* Analytic arithmetic accounting per query (R59 Part 2 compute_accounting
 * for the SD-KV LUT arm; lookup counted separately from mul/add). */
typedef struct {
    int N, d, G, P, nb, ng;
    double fp16_mul, fp16_add;       /* N*d each (dense fp16 attention)       */
    double lut_build_adds;           /* nb * 120 (R59 conservative formula)   */
    double lut_build_adds_actual;    /* nb * 80  (4-level recursion, 2/block) */
    double score_lookups;            /* N * nb * P                            */
    double score_adds;               /* N * nb * P                            */
    double score_scale_muls;         /* N * ng * P                            */
    double score_scale_adds;         /* N * ng * P                            */
    double value_muls;               /* N * ng * P  (w * scale)               */
    double value_adds;               /* N * d * P   (sign-add)                */
    double mul_total, add_total, lookup_total, arith_total, total_ops;
    double arith_ratio_vs_fp16, mul_ratio_vs_fp16;
} kerna_sdkv_arith_t;

static int kerna_sdkv_arith_account(int N, int d, int G, int P, kerna_sdkv_arith_t *a)
{
    if (!a || !kerna_sdkv_valid_dims(N, d, G, P)) return -1;
    memset(a, 0, sizeof(*a));
    a->N = N; a->d = d; a->G = G; a->P = P;
    a->nb = d / KERNA_SDKV_BLOCK;
    a->ng = d / G;
    const double Nb = (double)N, db = (double)d, ngb = (double)a->ng, nb = (double)a->nb, Pb = (double)P;
    a->fp16_mul = 2.0 * Nb * db;   /* q.K scores + w.V output: N*d each */
    a->fp16_add = 2.0 * Nb * db;
    /* R59 formula: nb * ((3^(b+1) - 3) / 2) = nb * 120 for b = 4 */
    a->lut_build_adds = nb * (double)((3 * KERNA_SDKV_CODES - 3) / 2);
    a->lut_build_adds_actual = nb * 2.0 * (1.0 + 3.0 + 9.0 + 27.0);   /* 80 / block */
    a->score_lookups = Nb * nb * Pb;
    a->score_adds = Nb * nb * Pb;
    a->score_scale_muls = Nb * ngb * Pb;
    a->score_scale_adds = Nb * ngb * Pb;
    a->value_muls = Nb * ngb * Pb;
    a->value_adds = Nb * db * Pb;
    a->mul_total = a->score_scale_muls + a->value_muls;
    a->add_total = a->lut_build_adds + a->score_adds + a->score_scale_adds + a->value_adds;
    a->lookup_total = a->score_lookups;
    a->arith_total = a->mul_total + a->add_total;
    a->total_ops = a->arith_total + a->lookup_total;
    a->arith_ratio_vs_fp16 = a->arith_total / (a->fp16_mul + a->fp16_add);
    a->mul_ratio_vs_fp16 = a->mul_total / a->fp16_mul;
    return 0;
}

#endif /* KERNA_SDKV_H */
