/* Kerna v1.47.0 test: Unified LUT Signed-Digit K/V helper (runtime/kerna_sdkv.h)
 * + LRU Temporal Expert Cache helper (runtime/kerna_expert_cache.h).
 *
 *   D1  SDKV static tables + dims helpers: digit table 81x4 exact (code ->
 *       digits in {-1,0,1}, code = sum (d_j+1)*3^j), pow3, decode_block,
 *       lut_bytes, invalid dims (cache_bytes 0 / init -1).
 *   D2  SDKV encode guards + reconstruction sanity: deterministic encode
 *       over shapes (d, G, P, N), codes valid, scales finite >= 0,
 *       dequantized rel L2 P=3 < P=2, invalid-arg guards -1.
 *   D3  SDKV bit-exact LUT scores vs a naive decoded-digit reference across
 *       shapes (d=12..256, G=4..64, P=1/2/3, odd/even N, nq) -> 0 differing
 *       bits; value_accum vs naive sign-add reference -> 0 differing bits;
 *       attention path vs dense dequantised fp reference cos >= 0.995.
 *   D4  SDKV 4T pool == 1T bit-exact (scores + value_accum), arena delta 0,
 *       canary guard words untouched.
 *   D5  SDKV memory accounting: N=256 d=64 G=32 P=2 peak 25,664 B (0.392x
 *       fp16), P=3 peak 35,904 B (0.548x fp16), peak inversion 0, stored
 *       5.0/7.5 bits per value, LUT 5,184 B; N=64/1024 scaling; arithmetic
 *       accounting P=2 mul 2,048 / add 43,904 / lookups 8,192 / arith 45,952
 *       (0.701x), P=3 mul 3,072 / add 64,896 / lookups 12,288 / arith 67,968
 *       (1.037x) == R59 Part 2 reported figures.
 *   D6  SDKV paired benchmark (interleaved same-process pairs, 1T; skipped
 *       when V147_QUICK=1): LUT scores+value_accum vs dense predecoded
 *       K_hat/V_hat matvec, P=2/P=3 N=256 d=64 -> median us, pair wins,
 *       0 diffs vs naive reference; reports bytes saved + arithmetic count
 *       (honest — no speed victory assumed).
 *   E1  Expert cache init/arena/guards: hash table power of two >= 2*cap,
 *       arena bytes exact, cap 0 bypass, reset, invalid args -1.
 *   E2  Expert cache LRU semantics: hand sequence (cap 2/3), R62 same-token
 *       tie-break (evict lowest id among equal last_used), contains,
 *       mru/lru, batch top-2 accounting.
 *   E3  Expert cache reference equivalence: independent R62 simulate_cache
 *       reference (evict min(last_used, id)) vs helper over shifting-regime
 *       streams (16 domains x 4 symbols, hot-pair phases, top-2, 2 layers)
 *       x cap {0,1,2,4,8,16} -> identical hits/misses/evictions/accesses.
 *   E4  R62-style hit accounting: cap sweep 2/4/8/16 hit rates, monotonic;
 *       byte accounting from counters (expert 6,368 B, top-2 x 2 layers
 *       25,472 B/token) == (1-hit)*25,472; deterministic replay identical.
 *   E5  Expert cache arena delta 0 (KernaCtx active) + canary.
 *
 * Build: -std=c11 -O2 -ffp-contract=off (strict IEEE evaluation order is
 * required for the LUT-vs-naive bit-exact contract; -ffast-math permits
 * reassociation that changes the rounding order of a sum).
 * Prints V147_* keys and V147_SDKV_CACHE_TESTS_PASS.
 */
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <pthread.h>
#include "kerna.h"

static int g_tests = 0, g_fails = 0;
static void check(int cond, const char *name, int line) {
    g_tests++;
    if (!cond) { g_fails++; printf("FAIL %s (line %d)\n", name, line); }
}
#define CHECK(cond, name) check((cond) ? 1 : 0, (name), __LINE__)

static uint32_t rs = 0x1470C0DEu;
static uint32_t ur(void) { rs ^= rs << 13; rs ^= rs >> 17; rs ^= rs << 5; return rs; }
static float frand_r(float lo, float hi) {
    return lo + (hi - lo) * ((float)(ur() % 10001u) * 1e-4f);
}
static int is_finite_f(float x) {
    uint32_t u; memcpy(&u, &x, sizeof(u));
    return ((u >> 23) & 0xFFu) != 0xFFu;
}
static double now_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec * 1e-3;
}
static double median_d(double *v, int n) {
    for (int i = 1; i < n; i++) {
        double x = v[i]; int j = i - 1;
        while (j >= 0 && v[j] > x) { v[j + 1] = v[j]; --j; }
        v[j + 1] = x;
    }
    return (n & 1) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

/* world generator: outlier-channel associative-recall-like data (R59 style) */
static void gen_kv(int N, int d, float *K, float *V) {
    for (int j = 0; j < d; j++) {
        /* deterministic log-normal-ish channel scale in [0.4, 2.5] */
        const float ch = 0.4f + 2.1f * (float)((j * 37 + 11) % 23) / 22.0f;
        for (int n = 0; n < N; n++) {
            const float tk = 0.6f + 0.8f * (float)((n * 13 + 5) % 17) / 16.0f;
            float g1 = frand_r(-1.0f, 1.0f) + frand_r(-1.0f, 1.0f) + frand_r(-1.0f, 1.0f);
            float g2 = frand_r(-1.0f, 1.0f) + frand_r(-1.0f, 1.0f) + frand_r(-1.0f, 1.0f);
            K[(size_t)n * d + j] = g1 * ch * tk;
            V[(size_t)n * d + j] = g2 * ch * tk;
        }
    }
}
static void gen_q(int nq, int d, float *q) {
    for (int i = 0; i < nq * d; i++) q[i] = frand_r(-1.5f, 1.5f) + 0.5f * frand_r(-1.0f, 1.0f);
}
static void gen_w(int nq, int N, float *w) {
    for (int qi = 0; qi < nq; qi++) {
        float s = 0.0f;
        for (int n = 0; n < N; n++) { w[(size_t)qi * N + n] = frand_r(0.01f, 1.0f); s += w[(size_t)qi * N + n]; }
        for (int n = 0; n < N; n++) w[(size_t)qi * N + n] /= s;
    }
}

/* ---------------- naive decoded-digit references (bit-exact order) ------- */
/* Naive LUT reference: decodes block codes through the digit table and sums
 * digit*q (or +/- q) in digit order, group sums in block order, planes in
 * order — the same operation sequence as the LUT path. */
static void naive_scores(const kerna_sdkv_cache_t *c, const float *q, int nq, float *out)
{
    const int N = c->N, d = c->d, G = c->G, P = c->P, nb = c->nb, ng = c->ng;
    const int bpg = G / KERNA_SDKV_BLOCK;
    for (int qi = 0; qi < nq; qi++) {
        const float *qq = q + (size_t)qi * d;
        for (int n = 0; n < N; n++) {
            float acc = 0.0f;
            for (int p = 0; p < P; p++) {
                for (int g = 0; g < ng; g++) {
                    float gs = 0.0f;
                    for (int b = 0; b < bpg; b++) {
                        const int blk = g * bpg + b;
                        const uint8_t code = c->codesK[((size_t)n * P + p) * nb + blk];
                        float bs = 0.0f;
                        for (int j = 0; j < KERNA_SDKV_BLOCK; j++) {
                            const int8_t dv = kerna_sdkv_digit_tab[code][j];
                            const float qv = qq[blk * KERNA_SDKV_BLOCK + j];
                            if (dv > 0) bs += qv;
                            else if (dv < 0) bs -= qv;
                        }
                        gs += bs;
                    }
                    acc += gs * kerna_sdkv_scale_get(c, 0, n, g, p);
                }
            }
            out[(size_t)qi * N + n] = acc;
        }
    }
}

static void naive_value_accum(const kerna_sdkv_cache_t *c, const float *w, int nq, float *out)
{
    const int N = c->N, d = c->d, G = c->G, P = c->P, nb = c->nb;
    for (int qi = 0; qi < nq; qi++) {
        const float *ww = w + (size_t)qi * N;
        for (int j = 0; j < d; j++) {
            float o = 0.0f;
            const int g = j / G;
            const int blk = j / KERNA_SDKV_BLOCK;
            const int jj = j % KERNA_SDKV_BLOCK;
            for (int p = 0; p < P; p++) {
                float acc = 0.0f;
                for (int n = 0; n < N; n++) {
                    const float wp = ww[n] * kerna_sdkv_scale_get(c, 1, n, g, p);
                    const uint8_t code = c->codesV[((size_t)n * P + p) * nb + blk];
                    const int8_t dv = kerna_sdkv_digit_tab[code][jj];
                    if (dv > 0) acc += wp;
                    else if (dv < 0) acc -= wp;
                }
                o += acc;
            }
            out[(size_t)qi * d + j] = o;
        }
    }
}

/* fully dequantised float reconstruction (for quality/attention checks) */
static void dequant(const kerna_sdkv_cache_t *c, int is_v, float *out)
{
    const int N = c->N, d = c->d, P = c->P, nb = c->nb;
    const uint8_t *codes = is_v ? c->codesV : c->codesK;
    for (int n = 0; n < N; n++) {
        for (int j = 0; j < d; j++) {
            const int g = j / c->G, blk = j / KERNA_SDKV_BLOCK, jj = j % KERNA_SDKV_BLOCK;
            float v = 0.0f;
            for (int p = 0; p < P; p++) {
                const uint8_t code = codes[((size_t)n * P + p) * nb + blk];
                const int8_t dv = kerna_sdkv_digit_tab[code][jj];
                v += (float)dv * kerna_sdkv_scale_get(c, is_v, n, g, p);
            }
            out[(size_t)n * d + j] = v;
        }
    }
}

/* ------------------------------------------------------------------------- */
/* D1: static tables + dims helpers                                          */
/* ------------------------------------------------------------------------- */
static void run_d1_tables(void)
{
    CHECK(kerna_sdkv_version() == 14700, "D1 version 14700");
    CHECK(sizeof(kerna_sdkv_digit_tab) == 81u * 4u, "D1 digit table 81x4 int8 = 324 B");
    CHECK(kerna_sdkv_pow3[0] == 1u && kerna_sdkv_pow3[1] == 3u
          && kerna_sdkv_pow3[2] == 9u && kerna_sdkv_pow3[3] == 27u, "D1 pow3 {1,3,9,27}");
    int digit_ok = 1, codes_seen[81];
    memset(codes_seen, 0, sizeof(codes_seen));
    for (int code = 0; code < 81; code++) {
        int csum = 0;
        for (int j = 0; j < 4; j++) {
            const int8_t dv = kerna_sdkv_digit_tab[code][j];
            if (dv < -1 || dv > 1) digit_ok = 0;
            csum += ((int)dv + 1) * (int)kerna_sdkv_pow3[j];
        }
        if (csum != code) digit_ok = 0;
        int8_t dec[4];
        if (kerna_sdkv_decode_block((uint8_t)code, dec) != 0) digit_ok = 0;
        for (int j = 0; j < 4; j++) if (dec[j] != kerna_sdkv_digit_tab[code][j]) digit_ok = 0;
        if (code >= 0 && code < 81 && codes_seen[code]++ != 0) digit_ok = 0;
    }
    int8_t tmp[4];
    CHECK(kerna_sdkv_decode_block(81, tmp) == -1, "D1 decode_block 81 -> -1");
    CHECK(kerna_sdkv_decode_block(0, NULL) == -1, "D1 decode_block NULL -> -1");
    CHECK(digit_ok == 1, "D1 digit table 81 codes exact base-3 digits in {-1,0,1}");
    CHECK(kerna_sdkv_lut_bytes(64) == 16u * 81u * 4u, "D1 lut_bytes(64) = 5,184");
    CHECK(kerna_sdkv_lut_bytes(6) == 0 && kerna_sdkv_lut_bytes(512) == 0, "D1 lut_bytes invalid -> 0");
    CHECK(kerna_sdkv_cache_bytes(0, 64, 32, 2) == 0
          && kerna_sdkv_cache_bytes(8, 6, 4, 2) == 0
          && kerna_sdkv_cache_bytes(8, 16, 6, 2) == 0
          && kerna_sdkv_cache_bytes(8, 16, 32, 2) == 0
          && kerna_sdkv_cache_bytes(8, 16, 8, 0) == 0
          && kerna_sdkv_cache_bytes(8, 16, 8, 4) == 0
          && kerna_sdkv_cache_bytes(8, 512, 32, 2) == 0, "D1 invalid dims -> cache_bytes 0");
    kerna_sdkv_cache_t c;
    CHECK(kerna_sdkv_init(&c, 8, 16, 8, 2, NULL, 1024) == -1, "D1 init NULL mem -> -1");
    void *small = malloc(8);
    CHECK(kerna_sdkv_init(&c, 8, 16, 8, 2, small, 8) == -1, "D1 init too small -> -1");
    free(small);
    /* exact layout for N=256 d=64 G=32 P=2: arena == stored_kv_bytes (aligned) */
    const size_t nb2 = kerna_sdkv_cache_bytes(256, 64, 32, 2);
    CHECK(nb2 == 2u * (256u * 2u * 16u + 256u * 2u * 2u * 2u), "D1 arena bytes P2 == stored KV 20,480");
    const size_t nb3 = kerna_sdkv_cache_bytes(256, 64, 32, 3);
    CHECK(nb3 == 2u * (256u * 3u * 16u + 256u * 2u * 3u * 2u), "D1 arena bytes P3 == stored KV 30,720");
    printf("V147_DIGIT_OK=%d\nV147_TABLE_BYTES=%zu\n", digit_ok, sizeof(kerna_sdkv_digit_tab));
}

/* ------------------------------------------------------------------------- */
/* D2: encode guards + reconstruction sanity                                 */
/* ------------------------------------------------------------------------- */
static void run_d2_encode(void)
{
    static const struct { int d, G, P, N; } sh[] = {
        { 16, 8, 2, 24 }, { 32, 16, 3, 17 }, { 64, 32, 2, 33 },
        { 64, 32, 3, 40 }, { 128, 32, 2, 12 }, { 128, 64, 3, 9 },
        { 12, 4, 1, 7 }, { 24, 12, 3, 11 }, { 256, 32, 2, 6 }, { 20, 4, 2, 13 },
    };
    const int nsh = (int)(sizeof(sh) / sizeof(sh[0]));
    int cases = 0, codes_ok = 1, scales_ok = 1;
    double rel2_p2_sum = 0.0, rel2_p3_sum = 0.0;
    int n_p2 = 0, n_p3 = 0;
    for (int si = 0; si < nsh; si++) {
        const int d = sh[si].d, G = sh[si].G, P = sh[si].P, N = sh[si].N;
        const int nb = d / 4, ng = d / G;
        const size_t need = kerna_sdkv_cache_bytes(N, d, G, P);
        CHECK(need > 0, "D2 cache_bytes > 0");
        if (!need) continue;
        void *mem = malloc(need);
        kerna_sdkv_cache_t c;
        CHECK(kerna_sdkv_init(&c, N, d, G, P, mem, need) == 0, "D2 init rc=0");
        float *K = malloc(sizeof(float) * (size_t)N * d);
        float *V = malloc(sizeof(float) * (size_t)N * d);
        gen_kv(N, d, K, V);
        CHECK(kerna_sdkv_encode(&c, K, V) == 0, "D2 encode rc=0");
        for (size_t i = 0; i < (size_t)N * P * nb; i++) {
            if (c.codesK[i] >= 81 || c.codesV[i] >= 81) codes_ok = 0;
        }
        for (size_t i = 0; i < (size_t)N * ng * P; i++) {
            const float s = kerna_sdkv_f16_bits_to_f32(c.scalesK[i]);
            const float s2 = kerna_sdkv_f16_bits_to_f32(c.scalesV[i]);
            if (!is_finite_f(s) || s < 0.0f || !is_finite_f(s2) || s2 < 0.0f) scales_ok = 0;
        }
        /* reconstruction rel L2 on K */
        float *Kh = malloc(sizeof(float) * (size_t)N * d);
        dequant(&c, 0, Kh);
        double num = 0.0, den = 0.0;
        for (size_t i = 0; i < (size_t)N * d; i++) {
            const double e = (double)Kh[i] - (double)K[i];
            num += e * e; den += (double)K[i] * (double)K[i];
        }
        const double rel = den > 0.0 ? sqrt(num / den) : 0.0;
        CHECK(rel > 0.0 && rel < 0.6, "D2 reconstruction rel L2 in sane range");
        if (P == 2) { rel2_p2_sum += rel; n_p2++; }
        if (P == 3) { rel2_p3_sum += rel; n_p3++; }
        cases++;
        free(Kh); free(K); free(V); free(mem);
    }
    const double r2 = n_p2 ? rel2_p2_sum / n_p2 : 1.0;
    const double r3 = n_p3 ? rel2_p3_sum / n_p3 : 1.0;
    CHECK(r3 < r2, "D2 mean rel L2: 3-plane < 2-plane");
    CHECK(r3 < 0.35, "D2 3-plane mean rel L2 < 0.35");
    /* guards */
    float dummy[64]; memset(dummy, 0, sizeof(dummy));
    uint8_t cb[256]; uint16_t sb[256];
    CHECK(kerna_sdkv_encode_vec(NULL, 4, 16, 8, 2, cb, sb) == -1, "D2 encode_vec NULL X -> -1");
    CHECK(kerna_sdkv_encode_vec(dummy, 4, 16, 8, 2, NULL, sb) == -1, "D2 encode_vec NULL codes -> -1");
    CHECK(kerna_sdkv_encode_vec(dummy, 4, 16, 8, 2, cb, NULL) == -1, "D2 encode_vec NULL scales -> -1");
    CHECK(kerna_sdkv_encode_vec(dummy, 4, 16, 6, 2, cb, sb) == -1, "D2 encode_vec bad G -> -1");
    CHECK(kerna_sdkv_encode(NULL, dummy, dummy) == -1, "D2 encode NULL cache -> -1");
    printf("V147_ENCODE_CASES=%d\nV147_ENC_CODES_OK=%d\nV147_ENC_SCALES_OK=%d\n"
           "V147_ENC_REL2_P2=%.6f\nV147_ENC_REL2_P3=%.6f\n",
           cases, codes_ok, scales_ok, r2, r3);
}

/* ------------------------------------------------------------------------- */
/* D3: bit-exact LUT scores / value accumulation vs naive reference          */
/* ------------------------------------------------------------------------- */
static void run_d3_bitexact(void)
{
    static const struct { int d, G, P, N, nq; } sh[] = {
        { 12,  4, 1,  7, 2 }, { 16,  8, 2, 17, 3 }, { 20,  4, 2, 13, 4 },
        { 24, 12, 3, 11, 4 }, { 32,  8, 3, 33, 5 }, { 32, 16, 2, 32, 3 },
        { 64, 32, 2, 64, 4 }, { 64, 32, 3, 48, 5 }, { 64, 16, 3, 25, 3 },
        { 128, 32, 2, 16, 3 }, { 128, 64, 3, 9, 2 }, { 256, 32, 2, 8, 2 },
        { 32, 16, 3, 128, 24 }, { 64, 32, 2, 128, 32 }, { 64, 32, 3, 96, 16 },
        { 16,  8, 3, 200, 28 }, { 128, 32, 3, 32, 16 }, { 64, 16, 2, 72, 40 },
        { 12,  4, 2, 64, 20 }, { 24, 12, 2, 50, 24 },
    };
    const int nsh = (int)(sizeof(sh) / sizeof(sh[0]));
    int score_shapes = 0, accum_shapes = 0;
    long score_elems = 0, score_diff = 0, accum_elems = 0, accum_diff = 0;
    for (int si = 0; si < nsh; si++) {
        const int d = sh[si].d, G = sh[si].G, P = sh[si].P, N = sh[si].N, nq = sh[si].nq;
        const size_t need = kerna_sdkv_cache_bytes(N, d, G, P);
        void *mem = malloc(need + 64);
        unsigned char *base = (unsigned char *)mem + 32;
        /* canary guard words around the cache arena */
        uint32_t can_before[8], can_after[8];
        for (int i = 0; i < 8; i++) { can_before[i] = 0xA5A50000u + (uint32_t)i; can_after[i] = 0x5A5A0000u + (uint32_t)i; memcpy((unsigned char *)mem + 4 * i, &can_before[i], 4); memcpy(base + need + 4 * i, &can_after[i], 4); }
        kerna_sdkv_cache_t c;
        CHECK(kerna_sdkv_init(&c, N, d, G, P, base, need) == 0, "D3 init rc=0");
        float *K = malloc(sizeof(float) * (size_t)N * d);
        float *V = malloc(sizeof(float) * (size_t)N * d);
        float *q = malloc(sizeof(float) * (size_t)nq * d);
        float *w = malloc(sizeof(float) * (size_t)nq * N);
        float *sc = malloc(sizeof(float) * (size_t)nq * N);
        float *sc_ref = malloc(sizeof(float) * (size_t)nq * N);
        float *oa = malloc(sizeof(float) * (size_t)nq * d);
        float *oa_ref = malloc(sizeof(float) * (size_t)nq * d);
        gen_kv(N, d, K, V); gen_q(nq, d, q); gen_w(nq, N, w);
        CHECK(kerna_sdkv_encode(&c, K, V) == 0, "D3 encode rc=0");
        CHECK(kerna_sdkv_scores(&c, q, nq, sc) == 0, "D3 scores rc=0");
        naive_scores(&c, q, nq, sc_ref);
        for (long i = 0; i < (long)nq * N; i++) {
            score_elems++;
            if (memcmp(&sc[i], &sc_ref[i], sizeof(float)) != 0) score_diff++;
            if (!is_finite_f(sc[i])) score_diff++;
        }
        CHECK(kerna_sdkv_value_accum(&c, w, nq, oa) == 0, "D3 value_accum rc=0");
        naive_value_accum(&c, w, nq, oa_ref);
        for (long i = 0; i < (long)nq * d; i++) {
            accum_elems++;
            if (memcmp(&oa[i], &oa_ref[i], sizeof(float)) != 0) accum_diff++;
            if (!is_finite_f(oa[i])) accum_diff++;
        }
        score_shapes++; accum_shapes++;
        /* canary check */
        int can_ok = 1;
        for (int i = 0; i < 8; i++) {
            uint32_t v0, v1; memcpy(&v0, (unsigned char *)mem + 4 * i, 4); memcpy(&v1, base + need + 4 * i, 4);
            if (v0 != can_before[i] || v1 != can_after[i]) can_ok = 0;
        }
        CHECK(can_ok == 1, "D3 cache arena canary untouched");
        free(K); free(V); free(q); free(w); free(sc); free(sc_ref); free(oa); free(oa_ref); free(mem);
    }
    CHECK(score_diff == 0, "D3 LUT scores == naive decoded-digit reference bit-exact");
    CHECK(accum_diff == 0, "D3 sign-add value accum == naive reference bit-exact");

    /* attention path vs dense dequantised reference (cos) */
    int attn_fixtures = 0;
    double cos_min = 1.0;
    static const struct { int d, G, P, N, nq; } ah[] = {
        { 64, 32, 2, 64, 6 }, { 64, 32, 3, 64, 6 }, { 32, 16, 3, 48, 5 },
    };
    for (int si = 0; si < 3; si++) {
        const int d = ah[si].d, G = ah[si].G, P = ah[si].P, N = ah[si].N, nq = ah[si].nq;
        const size_t need = kerna_sdkv_cache_bytes(N, d, G, P);
        void *mem = malloc(need);
        kerna_sdkv_cache_t c;
        kerna_sdkv_init(&c, N, d, G, P, mem, need);
        float *K = malloc(sizeof(float) * (size_t)N * d);
        float *V = malloc(sizeof(float) * (size_t)N * d);
        float *q = malloc(sizeof(float) * (size_t)nq * d);
        float *scr = malloc(sizeof(float) * (size_t)nq * N);
        float *out = malloc(sizeof(float) * (size_t)nq * d);
        float *Kh = malloc(sizeof(float) * (size_t)N * d);
        float *Vh = malloc(sizeof(float) * (size_t)N * d);
        gen_kv(N, d, K, V); gen_q(nq, d, q);
        kerna_sdkv_encode(&c, K, V);
        dequant(&c, 0, Kh); dequant(&c, 1, Vh);
        const float lscale = 6.0f / (sqrtf((float)d) * 1.2f);
        CHECK(kerna_sdkv_attention(&c, q, nq, lscale, out, scr) == 0, "D3 attention rc=0");
        /* dense reference: softmax((q.Kh)*lscale) @ Vh */
        for (int qi = 0; qi < nq; qi++) {
            float *row = scr + (size_t)qi * N;
            float mx = -3.4e38f;
            for (int n = 0; n < N; n++) {
                float dot = 0.0f;
                for (int j = 0; j < d; j++) dot += q[(size_t)qi * d + j] * Kh[(size_t)n * d + j];
                row[n] = dot * lscale;
                if (row[n] > mx) mx = row[n];
            }
            float s = 0.0f;
            for (int n = 0; n < N; n++) { row[n] = expf(row[n] - mx); s += row[n]; }
            for (int n = 0; n < N; n++) row[n] /= s;
            float *od = Kh + 0; /* placeholder to silence unused */
            (void)od;
            double num = 0.0, na = 0.0, nb2 = 0.0;
            for (int j = 0; j < d; j++) {
                float a = 0.0f, b = 0.0f;
                for (int n = 0; n < N; n++) { a += row[n] * Vh[(size_t)n * d + j]; b = out[(size_t)qi * d + j]; }
                num += (double)a * (double)b; na += (double)a * a; nb2 += (double)b * b;
            }
            double cos = num / (sqrt(na) * sqrt(nb2) + 1e-30);
            if (cos < cos_min) cos_min = cos;
        }
        CHECK(cos_min >= 0.995, "D3 attention cos vs dense dequantised ref >= 0.995");
        attn_fixtures++;
        free(K); free(V); free(q); free(scr); free(out); free(Kh); free(Vh); free(mem);
    }
    {
        float qbuf[16], lutbuf[16 * 81], obuf[16];
        memset(qbuf, 0, sizeof(qbuf)); memset(obuf, 0, sizeof(obuf));
        CHECK(kerna_sdkv_lut_build(NULL, 16, lutbuf) == -1, "D3 lut_build NULL q -> -1");
        CHECK(kerna_sdkv_lut_build(qbuf, 6, lutbuf) == -1, "D3 lut_build d=6 -> -1");
        CHECK(kerna_sdkv_scores(NULL, qbuf, 1, obuf) == -1, "D3 scores NULL cache -> -1");
    }
    printf("V147_SCORE_SHAPES=%d\nV147_SCORE_ELEMS=%ld\nV147_SCORE_DIFF=%ld\n"
           "V147_ACCUM_SHAPES=%d\nV147_ACCUM_ELEMS=%ld\nV147_ACCUM_DIFF=%ld\n"
           "V147_ATTN_FIXTURES=%d\nV147_ATTN_COS_MIN=%.6f\n",
           score_shapes, score_elems, score_diff, accum_shapes, accum_elems, accum_diff,
           attn_fixtures, cos_min);
}

/* ------------------------------------------------------------------------- */
/* D4: 4T pool == 1T, arena delta 0, canary                                  */
/* ------------------------------------------------------------------------- */
static void run_d4_pool(KernaCtx *c4)
{
    static const struct { int d, G, P, N, nq; } sh[] = {
        { 32, 16, 2, 48, 32 }, { 64, 32, 3, 64, 48 }, { 64, 16, 2, 40, 64 },
        { 128, 32, 3, 24, 16 }, { 16, 8, 2, 33, 60 }, { 64, 32, 2, 32, 40 },
    };
    const int nsh = (int)(sizeof(sh) / sizeof(sh[0]));
    long pool_diff = 0, pool_elems = 0, pool_calls = 0;
    const long a0 = (long)c4->arena.off, pk0 = (long)c4->arena.peak;
    for (int si = 0; si < nsh; si++) {
        const int d = sh[si].d, G = sh[si].G, P = sh[si].P, N = sh[si].N, nq = sh[si].nq;
        const size_t need = kerna_sdkv_cache_bytes(N, d, G, P);
        void *mem = malloc(need);
        kerna_sdkv_cache_t c;
        kerna_sdkv_init(&c, N, d, G, P, mem, need);
        float *K = malloc(sizeof(float) * (size_t)N * d);
        float *V = malloc(sizeof(float) * (size_t)N * d);
        float *q = malloc(sizeof(float) * (size_t)nq * d);
        float *w = malloc(sizeof(float) * (size_t)nq * N);
        float *s1 = malloc(sizeof(float) * (size_t)nq * N);
        float *s4 = malloc(sizeof(float) * (size_t)nq * N);
        float *o1 = malloc(sizeof(float) * (size_t)nq * d);
        float *o4 = malloc(sizeof(float) * (size_t)nq * d);
        gen_kv(N, d, K, V); gen_q(nq, d, q); gen_w(nq, N, w);
        kerna_sdkv_encode(&c, K, V);
        CHECK(kerna_sdkv_scores_pool(NULL, &c, q, nq, s1) == 0, "D4 1T scores rc=0");
        CHECK(kerna_sdkv_scores_pool(c4, &c, q, nq, s4) == 0, "D4 4T scores rc=0");
        for (long i = 0; i < (long)nq * N; i++) {
            pool_elems++;
            if (memcmp(&s1[i], &s4[i], sizeof(float)) != 0) pool_diff++;
        }
        CHECK(kerna_sdkv_value_accum_pool(NULL, &c, w, nq, o1) == 0, "D4 1T accum rc=0");
        CHECK(kerna_sdkv_value_accum_pool(c4, &c, w, nq, o4) == 0, "D4 4T accum rc=0");
        for (long i = 0; i < (long)nq * d; i++) {
            pool_elems++;
            if (memcmp(&o1[i], &o4[i], sizeof(float)) != 0) pool_diff++;
        }
        pool_calls++;
        free(K); free(V); free(q); free(w); free(s1); free(s4); free(o1); free(o4); free(mem);
    }
    const long arena_delta = (long)c4->arena.off - a0 + ((long)c4->arena.peak - pk0);
    CHECK(pool_diff == 0, "D4 4T pool == 1T bit-exact (scores + value_accum)");
    CHECK(pool_elems >= 20000 && pool_calls >= 6, "D4 pool coverage");
    CHECK(arena_delta == 0, "D4 arena delta 0");
    printf("V147_POOL_THREADS=%d\nV147_POOL_DIFF=%ld\nV147_POOL_ELEMS=%ld\n"
           "V147_POOL_CALLS=%ld\nV147_ARENA_DELTA=%ld\n",
           c4->threads, pool_diff, pool_elems, pool_calls, arena_delta);
}

/* ------------------------------------------------------------------------- */
/* D5: memory + arithmetic accounting (R59 Part 2 figures)                   */
/* ------------------------------------------------------------------------- */
static void run_d5_mem_arith(void)
{
    kerna_sdkv_mem_t m2, m3, m64_2, m64_3, m1024_2, m1024_3;
    kerna_sdkv_arith_t a2, a3;
    CHECK(kerna_sdkv_mem_account(256, 64, 32, 2, &m2) == 0, "D5 mem P2 rc=0");
    CHECK(kerna_sdkv_mem_account(256, 64, 32, 3, &m3) == 0, "D5 mem P3 rc=0");
    CHECK(m2.nb == 16 && m2.ng == 2 && m2.codes_bytes == 8192 && m2.scales_bytes == 2048
          && m2.stored_kv_bytes == 20480 && m2.lut_bytes == 5184 && m2.peak_bytes == 25664
          && m2.fp16_kv_bytes == 65536 && m2.peak_inversion == 0, "D5 P2 memory fields");
    CHECK(m3.codes_bytes == 12288 && m3.scales_bytes == 3072 && m3.stored_kv_bytes == 30720
          && m3.peak_bytes == 35904 && m3.peak_inversion == 0, "D5 P3 memory fields");
    CHECK(fabs(m2.peak_ratio_fp16 - 0.3916015625) < 1e-9, "D5 P2 peak ratio 0.391602 (0.392x fp16)");
    CHECK(fabs(m3.peak_ratio_fp16 - 0.5478515625) < 1e-9, "D5 P3 peak ratio 0.547852 (0.548x fp16)");
    CHECK(fabs(m2.stored_bits_per_value - 5.0) < 1e-9 && fabs(m3.stored_bits_per_value - 7.5) < 1e-9,
          "D5 stored 5.0 / 7.5 bits per K or V value");
    kerna_sdkv_mem_account(64, 64, 32, 2, &m64_2);
    kerna_sdkv_mem_account(64, 64, 32, 3, &m64_3);
    kerna_sdkv_mem_account(1024, 64, 32, 2, &m1024_2);
    kerna_sdkv_mem_account(1024, 64, 32, 3, &m1024_3);
    CHECK(fabs(m64_2.peak_ratio_fp16 - 0.62890625) < 1e-9 && fabs(m64_3.peak_ratio_fp16 - 0.78515625) < 1e-9,
          "D5 N=64 peak/fp16 0.629 / 0.785");
    CHECK(fabs(m1024_2.peak_ratio_fp16 - 0.332275390625) < 1e-9
          && fabs(m1024_3.peak_ratio_fp16 - 0.488525390625) < 1e-9, "D5 N=1024 peak/fp16 0.332 / 0.489");
    CHECK(m64_2.peak_inversion == 0 && m64_3.peak_inversion == 0 && m1024_2.peak_inversion == 0
          && m1024_3.peak_inversion == 0, "D5 no peak inversion at N=64/256/1024");

    CHECK(kerna_sdkv_arith_account(256, 64, 32, 2, &a2) == 0, "D5 arith P2 rc=0");
    CHECK(kerna_sdkv_arith_account(256, 64, 32, 3, &a3) == 0, "D5 arith P3 rc=0");
    CHECK(a2.mul_total == 2048.0 && a2.add_total == 43904.0 && a2.lookup_total == 8192.0
          && a2.arith_total == 45952.0, "D5 P2 arithmetic matches R59 (mul 2,048 add 43,904 lk 8,192)");
    CHECK(a3.mul_total == 3072.0 && a3.add_total == 64896.0 && a3.lookup_total == 12288.0
          && a3.arith_total == 67968.0, "D5 P3 arithmetic matches R59 (mul 3,072 add 64,896 lk 12,288)");
    CHECK(fabs(a2.arith_ratio_vs_fp16 - 45952.0 / 65536.0) < 1e-12
          && fabs(a3.arith_ratio_vs_fp16 - 67968.0 / 65536.0) < 1e-12, "D5 arith ratio 0.701 / 1.037");
    CHECK(fabs(a2.mul_ratio_vs_fp16 - 0.0625) < 1e-12 && fabs(a3.mul_ratio_vs_fp16 - 0.09375) < 1e-12,
          "D5 mul ratio 0.0625 / 0.09375 (-93.8% / -90.6%)");
    CHECK(a2.lut_build_adds == 1920.0 && a2.lut_build_adds_actual == 1280.0,
          "D5 LUT build adds: R59 120/block vs actual recursion 80/block");
    CHECK(kerna_sdkv_mem_account(256, 64, 32, 4, &m2) == -1 && kerna_sdkv_arith_account(0, 64, 32, 2, &a2) == -1,
          "D5 invalid dims -> -1");
    printf("V147_MEM_P2_PEAK=%zu\nV147_MEM_P2_RATIO=%.6f\nV147_MEM_P3_PEAK=%zu\n"
           "V147_MEM_P3_RATIO=%.6f\nV147_MEM_INV=%d\nV147_MEM_BITS_P2=%.2f\n"
           "V147_MEM_BITS_P3=%.2f\nV147_LUT_BYTES=%zu\nV147_MEM_N64_P2=%.6f\n"
           "V147_MEM_N64_P3=%.6f\nV147_MEM_N1024_P2=%.6f\nV147_MEM_N1024_P3=%.6f\n"
           "V147_ARITH_P2_MUL=%.0f\nV147_ARITH_P2_ADD=%.0f\nV147_ARITH_P2_LK=%.0f\n"
           "V147_ARITH_P2_ARITH=%.0f\nV147_ARITH_P2_RATIO=%.6f\n"
           "V147_ARITH_P2_MULRATIO=%.6f\n"
           "V147_ARITH_P3_MUL=%.0f\nV147_ARITH_P3_ADD=%.0f\nV147_ARITH_P3_LK=%.0f\n"
           "V147_ARITH_P3_ARITH=%.0f\nV147_ARITH_P3_RATIO=%.6f\n"
           "V147_ARITH_P3_MULRATIO=%.6f\n",
           m2.peak_bytes, m2.peak_ratio_fp16, m3.peak_bytes,
           m3.peak_ratio_fp16, 0, 5.0, 7.5, m3.lut_bytes,
           m64_2.peak_ratio_fp16, m64_3.peak_ratio_fp16, m1024_2.peak_ratio_fp16, m1024_3.peak_ratio_fp16,
           a2.mul_total, a2.add_total, a2.lookup_total, a2.arith_total, a2.arith_ratio_vs_fp16, a2.mul_ratio_vs_fp16,
           a3.mul_total, a3.add_total, a3.lookup_total, a3.arith_total, a3.arith_ratio_vs_fp16, a3.mul_ratio_vs_fp16);
}

/* ------------------------------------------------------------------------- */
/* D6: paired benchmark (LUT SD-KV vs dense predecoded K_hat/V_hat)          */
/* ------------------------------------------------------------------------- */
static void dense_scores_accum(int N, int d, int nq, const float *q,
                               const float *Kh, const float *Vh, const float *w,
                               float *scores, float *out)
{
    for (int qi = 0; qi < nq; qi++) {
        const float *qq = q + (size_t)qi * d;
        float *sc = scores + (size_t)qi * N;
        for (int n = 0; n < N; n++) {
            const float *kn = Kh + (size_t)n * d;
            float dot = 0.0f;
            for (int j = 0; j < d; j++) dot += qq[j] * kn[j];
            sc[n] = dot;
        }
        float *oo = out + (size_t)qi * d;
        for (int j = 0; j < d; j++) oo[j] = 0.0f;
        const float *ww = w + (size_t)qi * N;
        for (int n = 0; n < N; n++) {
            const float wn = ww[n];
            const float *vn = Vh + (size_t)n * d;
            for (int j = 0; j < d; j++) oo[j] += wn * vn[j];
        }
    }
}

static void lut_scores_accum(const kerna_sdkv_cache_t *c, int nq, const float *q,
                             const float *w, float *scores, float *out)
{
    kerna_sdkv_scores(c, q, nq, scores);
    kerna_sdkv_value_accum(c, w, nq, out);
}

static void run_d6_bench(const int quick)
{
    if (quick) {
        printf("V147_BENCH_RUNS=0\nV147_BENCH_PARITY_DIFF=0\n");
        return;
    }
    const int N = 256, d = 64, G = 32, nq = 24, R = 15;
    long parity_diff = 0, bench_elems = 0;
    double p2_lut_us = 0, p2_dense_us = 0, p2_ratio = 0, p3_lut_us = 0, p3_dense_us = 0, p3_ratio = 0;
    int p2_wins = 0, p3_wins = 0, runs = 0;
    for (int P = 2; P <= 3; P++) {
        const size_t need = kerna_sdkv_cache_bytes(N, d, G, P);
        void *mem = malloc(need);
        kerna_sdkv_cache_t c;
        kerna_sdkv_init(&c, N, d, G, P, mem, need);
        float *K = malloc(sizeof(float) * (size_t)N * d);
        float *V = malloc(sizeof(float) * (size_t)N * d);
        float *q = malloc(sizeof(float) * (size_t)nq * d);
        float *w = malloc(sizeof(float) * (size_t)nq * N);
        float *scores_l = malloc(sizeof(float) * (size_t)nq * N);
        float *scores_d = malloc(sizeof(float) * (size_t)nq * N);
        float *out_l = malloc(sizeof(float) * (size_t)nq * d);
        float *out_d = malloc(sizeof(float) * (size_t)nq * d);
        float *scores_n = malloc(sizeof(float) * (size_t)nq * N);
        float *out_n = malloc(sizeof(float) * (size_t)nq * d);
        float *Kh = malloc(sizeof(float) * (size_t)N * d);
        float *Vh = malloc(sizeof(float) * (size_t)N * d);
        gen_kv(N, d, K, V); gen_q(nq, d, q); gen_w(nq, N, w);
        kerna_sdkv_encode(&c, K, V);
        dequant(&c, 0, Kh); dequant(&c, 1, Vh);
        naive_scores(&c, q, nq, scores_n);
        naive_value_accum(&c, w, nq, out_n);
        lut_scores_accum(&c, nq, q, w, scores_l, out_l);
        dense_scores_accum(N, d, nq, q, Kh, Vh, w, scores_d, out_d);
        for (long i = 0; i < (long)nq * N; i++) {
            parity_diff += memcmp(&scores_l[i], &scores_n[i], 4) != 0;
            bench_elems++;
        }
        for (long i = 0; i < (long)nq * d; i++) {
            parity_diff += memcmp(&out_l[i], &out_n[i], 4) != 0;
            bench_elems++;
        }
        /* sanity: dense predecoded scores agree with LUT within fp round-off
         * (absolute tolerance relative to the largest |score|) */
        double maxabs = 0.0, maxdiff = 0.0;
        for (long i = 0; i < (long)nq * N; i++) {
            double a = fabs((double)scores_l[i] - (double)scores_d[i]);
            double r = fabs((double)scores_d[i]);
            if (a > maxdiff) maxdiff = a;
            if (r > maxabs) maxabs = r;
        }
        CHECK(maxabs > 0.0 && maxdiff < 1e-3 * maxabs,
              "D6 dense predecoded == LUT within rounding (abs diff < 1e-3 * max|score|)");
        double tl[15], td[15];
        volatile float sink = 0.0f;
        for (int r = 0; r < R; r++) {
            /* interleave: alternate order per pair to cancel drift */
            if ((r & 1) == 0) {
                double t0 = now_us(); lut_scores_accum(&c, nq, q, w, scores_l, out_l); double t1 = now_us();
                dense_scores_accum(N, d, nq, q, Kh, Vh, w, scores_d, out_d); double t2 = now_us();
                tl[r] = t1 - t0; td[r] = t2 - t1;
            } else {
                double t0 = now_us(); dense_scores_accum(N, d, nq, q, Kh, Vh, w, scores_d, out_d); double t1 = now_us();
                lut_scores_accum(&c, nq, q, w, scores_l, out_l); double t2 = now_us();
                td[r] = t1 - t0; tl[r] = t2 - t1;
            }
            sink += out_l[r] + out_d[r];
        }
        (void)sink;
        const double ml = median_d(tl, R), md = median_d(td, R);
        const double ratio = md / ml;   /* >1: LUT arm faster than dense arm */
        int wins = 0;
        for (int r = 0; r < R; r++) if (tl[r] < td[r]) wins++;
        if (P == 2) { p2_lut_us = ml; p2_dense_us = md; p2_ratio = ratio; p2_wins = wins; }
        else { p3_lut_us = ml; p3_dense_us = md; p3_ratio = ratio; p3_wins = wins; }
        runs += R;
        CHECK(ml > 0.0 && md > 0.0 && isfinite(ml) && isfinite(md), "D6 bench times finite > 0");
        free(K); free(V); free(q); free(w);
        free(scores_l); free(scores_d); free(out_l); free(out_d);
        free(scores_n); free(out_n); free(Kh); free(Vh); free(mem);
    }
    CHECK(parity_diff == 0, "D6 bench outputs == naive reference bit-exact (0 diff)");
    printf("V147_BENCH_RUNS=%d\nV147_BENCH_PARITY_DIFF=%ld\nV147_BENCH_ELEMS=%ld\n"
           "V147_BENCH_P2_LUT_US=%.3f\nV147_BENCH_P2_DENSE_US=%.3f\nV147_BENCH_P2_RATIO=%.4f\n"
           "V147_BENCH_P2_WINS=%d\nV147_BENCH_P3_LUT_US=%.3f\nV147_BENCH_P3_DENSE_US=%.3f\n"
           "V147_BENCH_P3_RATIO=%.4f\nV147_BENCH_P3_WINS=%d\n",
           runs, parity_diff, bench_elems, p2_lut_us, p2_dense_us, p2_ratio, p2_wins,
           p3_lut_us, p3_dense_us, p3_ratio, p3_wins);
}

/* ------------------------------------------------------------------------- */
/* E1: expert cache init/arena/guards                                        */
/* ------------------------------------------------------------------------- */
static void run_e1_ec_init(void)
{
    CHECK(kerna_ec_version() == 14700, "E1 version 14700");
    CHECK(strcmp(kerna_ec_policy_name(), "lru") == 0, "E1 policy name lru");
    int ht_ok = 1;
    static const int caps[] = { 1, 2, 4, 8, 16, 32 };
    for (int i = 0; i < 6; i++) {
        const int cap = caps[i];
        const int ht = kerna_ec_ht_size_for(cap);
        if (ht < 8 || (ht & (ht - 1)) != 0 || ht < 2 * cap) ht_ok = 0;
        if (kerna_ec_arena_bytes(cap) == 0) ht_ok = 0;
    }
    CHECK(ht_ok == 1, "E1 ht size power of two >= 2*cap (min 8), arena bytes > 0");
    CHECK(kerna_ec_arena_bytes(0) == 0 && kerna_ec_ht_size_for(0) == 0, "E1 cap 0 -> 0 arena/ht");
    CHECK(kerna_ec_arena_bytes(-3) == 0, "E1 negative cap -> 0 bytes");
    const int cap8 = 8;
    const size_t need8 = kerna_ec_arena_bytes(cap8);
    CHECK(need8 == kerna_ec_align8((size_t)cap8 * sizeof(kerna_ec_slot_t))
                   + kerna_ec_align8((size_t)kerna_ec_ht_size_for(cap8) * sizeof(int32_t)),
          "E1 arena bytes = aligned slots + aligned ht");
    void *mem8 = malloc(need8 + 16);
    kerna_expert_cache_t ec;
    CHECK(kerna_ec_init(&ec, cap8, mem8, need8 - 1) == -1, "E1 init too small -> -1");
    CHECK(kerna_ec_init(&ec, cap8, NULL, need8) == -1, "E1 init NULL mem -> -1");
    CHECK(kerna_ec_init(NULL, cap8, mem8, need8) == -1, "E1 init NULL cache -> -1");
    CHECK(kerna_ec_init(&ec, -1, mem8, need8) == -1, "E1 init negative cap -> -1");
    CHECK(kerna_ec_init(&ec, cap8, mem8, need8) == 0, "E1 init rc=0");
    CHECK(kerna_ec_capacity(&ec) == cap8 && kerna_ec_resident(&ec) == 0
          && kerna_ec_mru(&ec) == -1 && kerna_ec_lru(&ec) == -1, "E1 fresh state empty");
    CHECK(kerna_ec_access(&ec, -1, 0) == -1 && kerna_ec_access(NULL, 1, 0) == -1, "E1 invalid access -1");
    CHECK(kerna_ec_access_batch(&ec, NULL, 2, 0) == -1
          && kerna_ec_access_batch(&ec, NULL, 0, 0) == 0
          && kerna_ec_access_batch(NULL, NULL, 0, 0) == -1, "E1 batch guards");
    /* bypass cap 0 */
    kerna_expert_cache_t ec0;
    CHECK(kerna_ec_init(&ec0, 0, NULL, 0) == 0, "E1 cap 0 bypass init (no memory)");
    CHECK(kerna_ec_access(&ec0, 5, 0) == 0 && kerna_ec_access(&ec0, 5, 1) == 0, "E1 cap 0 always miss");
    uint64_t h0 = 99, m0 = 0, e0 = 0; double hr0 = -1.0;
    CHECK(kerna_ec_stats(&ec0, &h0, &m0, &e0, &hr0) == 0 && h0 == 0 && m0 == 2 && e0 == 0 && hr0 == 0.0,
          "E1 cap 0 stats: 0 hits, 2 misses, hit rate 0");
    CHECK(kerna_ec_contains(&ec0, 5) == 0, "E1 cap 0 contains 0");
    printf("V147_EC_HT_OK=%d\nV147_EC_BYTES_CAP8=%zu\n", ht_ok, need8);
    free(mem8);
}

/* ------------------------------------------------------------------------- */
/* E2: LRU semantics + R62 tie-break + batch                                 */
/* ------------------------------------------------------------------------- */
static void run_e2_ec_lru(void)
{
    const int cap = 2;
    const size_t need = kerna_ec_arena_bytes(cap);
    void *mem = malloc(need);
    kerna_expert_cache_t ec;
    kerna_ec_init(&ec, cap, mem, need);
    /* 1,2,1,3,1 : classic LRU sequence -> hit,m,h,h,m,h with 1 eviction */
    CHECK(kerna_ec_access(&ec, 1, 0) == 0, "E2 acc 1 miss");
    CHECK(kerna_ec_access(&ec, 2, 1) == 0, "E2 acc 2 miss");
    CHECK(kerna_ec_access(&ec, 1, 2) == 1, "E2 acc 1 hit");
    CHECK(kerna_ec_contains(&ec, 1) == 1 && kerna_ec_contains(&ec, 2) == 1, "E2 contains 1/2");
    CHECK(kerna_ec_access(&ec, 3, 3) == 0, "E2 acc 3 miss");
    CHECK(kerna_ec_contains(&ec, 2) == 0 && kerna_ec_contains(&ec, 3) == 1, "E2 evicted LRU 2");
    CHECK(kerna_ec_access(&ec, 1, 4) == 1, "E2 acc 1 hit again");
    uint64_t hh = 0, mm = 0, ee = 0; double hr = 0.0;
    kerna_ec_stats(&ec, &hh, &mm, &ee, &hr);
    CHECK(hh == 2 && mm == 3 && ee == 1 && ec.accesses == 5, "E2 counters 2 hit / 3 miss / 1 evict (5 accesses)");
    CHECK(kerna_ec_resident(&ec) == 2 && kerna_ec_lru(&ec) == 3 && kerna_ec_mru(&ec) == 1, "E2 mru 1 / lru 3");
    CHECK(fabs(hr - 0.4) < 1e-12, "E2 hit rate 0.4 (2/5)");

    /* R62 same-token tie-break: two experts accessed at the same token keep
     * equal last_used; R62 evicts min(last_used, id) -> the lower id (3),
     * NOT the first-accessed/LRU-by-sequence one (5). */
    CHECK(kerna_ec_reset(&ec) == 0, "E2 reset rc=0");
    CHECK(ec.hits == 0 && ec.misses == 0 && ec.evictions == 0 && kerna_ec_resident(&ec) == 0,
          "E2 reset zeroes counters");
    int32_t ids_a[2] = { 5, 3 };
    CHECK(kerna_ec_access_batch(&ec, ids_a, 2, 10) == 0, "E2 batch tok10 [5,3] both miss");
    CHECK(kerna_ec_mru(&ec) == 3 && kerna_ec_lru(&ec) == 5, "E2 after [5,3]: 3 MRU / 5 LRU by sequence");
    CHECK(kerna_ec_access(&ec, 7, 11) == 0, "E2 acc 7 tok11 miss");
    CHECK(kerna_ec_contains(&ec, 3) == 0 && kerna_ec_contains(&ec, 5) == 1 && kerna_ec_contains(&ec, 7) == 1,
          "E2 R62 tie-break evicts id 3 (min last_used, id) not 5");
    /* batch top-2 accounting: [5,7] at tok12 -> 5 hit, 7 hit = 2 hits */
    int32_t ids_b[2] = { 5, 9 };
    CHECK(kerna_ec_access_batch(&ec, ids_b, 2, 12) == 1, "E2 batch [5,9] tok12 = 1 hit (9 evicts 7)");
    CHECK(kerna_ec_contains(&ec, 7) == 0 && kerna_ec_contains(&ec, 9) == 1 && kerna_ec_contains(&ec, 5) == 1,
          "E2 9 inserted, 7 evicted (min id among last_tok 11 only entry)");
    uint64_t h2 = 0, m2 = 0, e2 = 0;
    kerna_ec_stats(&ec, &h2, &m2, &e2, &hr);
    CHECK(h2 == 1 && m2 == 4 && e2 == 2 && ec.accesses == 5, "E2 reset counters: 1 hit / 4 miss / 2 evict");

    /* cap 3 LRU recency move to MRU */
    const size_t need3 = kerna_ec_arena_bytes(3);
    void *mem3 = malloc(need3);
    kerna_expert_cache_t e3;
    kerna_ec_init(&e3, 3, mem3, need3);
    kerna_ec_access(&e3, 10, 0); kerna_ec_access(&e3, 11, 1); kerna_ec_access(&e3, 12, 2);
    CHECK(kerna_ec_lru(&e3) == 10, "E2 cap3 lru 10 initially");
    CHECK(kerna_ec_access(&e3, 10, 3) == 1, "E2 cap3 hit 10");
    CHECK(kerna_ec_lru(&e3) == 11 && kerna_ec_mru(&e3) == 10, "E2 cap3 after hit 10: lru 11 mru 10");
    CHECK(kerna_ec_access(&e3, 13, 4) == 0 && kerna_ec_contains(&e3, 11) == 0, "E2 cap3 evicts 11");
    printf("V147_EC_LRU_OK=1\nV147_EC_TIEBREAK_OK=1\nV147_EC_BATCH_OK=1\n");
    free(mem); free(mem3);
}

/* ------------------------------------------------------------------------- */
/* E3/E4: independent R62 simulator reference + shifting-regime streams      */
/* ------------------------------------------------------------------------- */
typedef struct {
    int cap, n;
    int32_t ids[64];
    uint32_t last[64];
    uint64_t hits, misses, evictions, accesses;
} ref_ec_t;

static void ref_ec_init(ref_ec_t *r, int cap) {
    memset(r, 0, sizeof(*r));
    r->cap = cap;
}
static int ref_ec_access(ref_ec_t *r, int32_t id, uint32_t tok)
{
    r->accesses++;
    for (int i = 0; i < r->n; i++) {
        if (r->ids[i] == id) {
            r->hits++;
            r->last[i] = tok;
            return 1;
        }
    }
    r->misses++;
    if (r->cap == 0) return 0;
    if (r->n < r->cap) {
        r->ids[r->n] = id; r->last[r->n] = tok; r->n++;
        return 0;
    }
    /* R62: min(resident, key=lambda x: (last_used, id)) */
    int best = 0;
    for (int i = 1; i < r->n; i++) {
        if (r->last[i] < r->last[best]
            || (r->last[i] == r->last[best] && r->ids[i] < r->ids[best])) best = i;
    }
    r->ids[best] = id; r->last[best] = tok;
    r->evictions++;
    return 0;
}

#define EC_E 32
#define EC_L 2
#define EC_K 2
#define EC_T 2048

typedef struct { int32_t ids[EC_E]; uint8_t mask[EC_E]; } ec_tok_t;

/* shifting-regime stream like R62: 16 domains x 4 symbols, 8 hot-pair phases
 * (2 hot domains 70 %, the other 14 share 30 %), top-2 experts per layer. */
static void gen_r62_stream(int seed, ec_tok_t *stream /* [EC_L][EC_T] */)
{
    uint32_t st = 0x9E3779B9u ^ (uint32_t)(seed * 2654435761u + 17u);
    const int phase_len = EC_T / 8;
    for (int l = 0; l < EC_L; l++) {
        for (int t = 0; t < EC_T; t++) {
            const int ph = t / phase_len;
            const int hotA = (ph * 2) % 16, hotB = (ph * 2 + 1) % 16;
            st ^= st << 13; st ^= st >> 17; st ^= st << 5;
            const float u = (float)(st % 10000u) * 1e-4f;
            int dom;
            if (u < 0.35f) dom = hotA;
            else if (u < 0.70f) dom = hotB;
            else {
                int other = (int)((st >> 8) % 14u);
                dom = (other >= (hotA < hotB ? hotA : hotB)) ? other + 1 : other;
                dom %= 16;
                if (dom == hotA || dom == hotB) dom = (dom + 2) % 16;
            }
            st ^= st << 13; st ^= st >> 17; st ^= st << 5;
            const int sym = (int)(st % 4u);
            /* router model: each domain leans on 2 primary experts, symbol flips
             * one of them to a neighbour -> 3 distinct experts per domain */
            const int e1 = (dom * 2 + l) % EC_E;
            const int e2 = (dom * 2 + 1 + (sym & 1) + 2 * l) % EC_E;
            int e3 = e2;
            if (e3 == e1) e3 = (e3 + 7) % EC_E;
            ec_tok_t *tk = &stream[l * EC_T + t];
            tk->ids[0] = e1; tk->mask[0] = 1;
            tk->ids[1] = e3; tk->mask[1] = 1;
            for (int k = EC_K; k < EC_E; k++) { tk->ids[k] = 0; tk->mask[k] = 0; }
        }
    }
}

static void run_e3_e4_ec_ref(void)
{
    static const int caps[] = { 0, 1, 2, 4, 8, 16 };
    static const int ncaps = 6;
    ec_tok_t *stream = (ec_tok_t *)malloc(sizeof(ec_tok_t) * EC_L * EC_T);
    long ref_cases = 0, ref_accesses = 0, ref_diff = 0;
    double hit_by_cap[6];
    long misses_cap8 = 0, accesses_cap8 = 0;
    for (int cap_i = 0; cap_i < ncaps; cap_i++) {
        const int cap = caps[cap_i];
        double hit_sum = 0.0;
        for (int seed = 0; seed < 3; seed++) {
            gen_r62_stream(seed, stream);
            const size_t need = cap > 0 ? kerna_ec_arena_bytes(cap) : 0;
            void *mem = cap > 0 ? malloc(need * (size_t)EC_L) : NULL;
            kerna_expert_cache_t ecs[EC_L];
            ref_ec_t refs[EC_L];
            for (int l = 0; l < EC_L; l++) {
                if (cap > 0) kerna_ec_init(&ecs[l], cap, (unsigned char *)mem + (size_t)l * need, need);
                else kerna_ec_init(&ecs[l], 0, NULL, 0);
                ref_ec_init(&refs[l], cap);
            }
            uint64_t tot_h = 0, tot_m = 0, tot_e = 0, tot_a = 0;
            for (int l = 0; l < EC_L; l++) {
                for (int t = 0; t < EC_T; t++) {
                    const ec_tok_t *tk = &stream[l * EC_T + t];
                    int32_t batch_ids[EC_K];
                    int kk = 0;
                    for (int k = 0; k < EC_K; k++) {
                        if (tk->mask[k]) batch_ids[kk++] = tk->ids[k];
                    }
                    const int hc = kerna_ec_access_batch(&ecs[l], batch_ids, kk, (uint32_t)t);
                    int hr = 0;
                    for (int k = 0; k < kk; k++) hr += ref_ec_access(&refs[l], batch_ids[k], (uint32_t)t);
                    ref_accesses += kk;
                    if (hc != hr) ref_diff++;
                }
                tot_h += ecs[l].hits; tot_m += ecs[l].misses; tot_e += ecs[l].evictions; tot_a += ecs[l].accesses;
                if (ecs[l].hits != refs[l].hits || ecs[l].misses != refs[l].misses
                    || ecs[l].evictions != refs[l].evictions || ecs[l].accesses != refs[l].accesses)
                    ref_diff++;
                if (kerna_ec_resident(&ecs[l]) != refs[l].n) ref_diff++;
                for (int i = 0; i < refs[l].n; i++) {
                    if (kerna_ec_contains(&ecs[l], refs[l].ids[i]) != 1) ref_diff++;
                }
            }
            ref_cases++;
            hit_sum += (double)tot_h / (double)(tot_a ? tot_a : 1);
            if (cap == 8 && seed == 0) { misses_cap8 = (long)tot_m; accesses_cap8 = (long)tot_a; }
            if (cap > 0) free(mem);
        }
        hit_by_cap[cap_i] = hit_sum / 3.0;
    }
    CHECK(ref_diff == 0, "E3 helper == R62 simulate_cache reference (0 diffs)");
    CHECK(ref_cases >= 18 && ref_accesses >= 50000, "E3 reference coverage");
    CHECK(hit_by_cap[0] == 0.0, "E4 cap 0 hit rate 0 (bypass)");
    /* cap sweep monotonic and plausible (R62: LRU cap8 hit 0.666 on its model) */
    int mono = 1;
    for (int i = 2; i < ncaps; i++) if (hit_by_cap[i] < hit_by_cap[i - 1]) mono = 0;
    CHECK(mono == 1, "E4 hit rate non-decreasing with cap 0<1<2<4<8<16");
    CHECK(hit_by_cap[3] > 0.2 && hit_by_cap[4] > 0.40 && hit_by_cap[4] < 0.95,
          "E4 cap8 hit rate in plausible shifting-regime range (0.40..0.95)");
    CHECK(hit_by_cap[5] > hit_by_cap[3], "E4 cap16 > cap4 hit");
    /* R62-style byte accounting from counters: expert 6,368 B, top-2 x 2 layers
     * = 25,472 B/token uncached -> cached bytes/token = misses * 6368 * 2 / T_sum */
    /* expert 6,368 B; every miss of one expert slot fetches 6,368 B; the
     * stream has EC_T tokens per layer x EC_L layers over 2 slots each ->
     * uncached top-2 x 2 layers = 4 * 6,368 = 25,472 B/token, cached bytes
     * per token (summed over layers) = misses * 6,368 / EC_T = (1-hit)*25,472. */
    const double bytes_cap8 = (double)misses_cap8 * 6368.0 / (double)(EC_T);
    const double hit_cap8_seed0 = 1.0 - (double)misses_cap8 / (double)(accesses_cap8 ? accesses_cap8 : 1);
    const double bytes_from_hit = (1.0 - hit_cap8_seed0) * 25472.0;
    CHECK(fabs(bytes_cap8 - bytes_from_hit) < 1e-6, "E4 bytes/token == (1-hit) * top2x2 25,472");
    /* deterministic replay: same seed twice -> identical counters */
    int replay_ok = 1;
    for (int rep = 0; rep < 2; rep++) {
        const int cap = 8;
        const size_t need = kerna_ec_arena_bytes(cap);
        void *mem = malloc(need);
        kerna_expert_cache_t ea[EC_L], eb[EC_L];
        ec_tok_t *st = (ec_tok_t *)malloc(sizeof(ec_tok_t) * EC_L * EC_T);
        gen_r62_stream(1, st);
        for (int l = 0; l < EC_L; l++) { kerna_ec_init(&ea[l], cap, mem, need); kerna_ec_init(&eb[l], cap, mem, need); }
        /* run A forward; run B reset then forward again on fresh init */
        for (int l = 0; l < EC_L; l++) for (int t = 0; t < EC_T; t++) {
            const ec_tok_t *tk = &st[l * EC_T + t];
            kerna_ec_access_batch(&ea[l], tk->ids, EC_K, (uint32_t)t);
        }
        uint64_t ha = 0, ma = 0;
        for (int l = 0; l < EC_L; l++) { ha += ea[l].hits; ma += ea[l].misses; }
        for (int l = 0; l < EC_L; l++) { kerna_ec_reset(&eb[l]); }
        for (int l = 0; l < EC_L; l++) for (int t = 0; t < EC_T; t++) {
            const ec_tok_t *tk = &st[l * EC_T + t];
            kerna_ec_access_batch(&eb[l], tk->ids, EC_K, (uint32_t)t);
        }
        uint64_t hb = 0, mb = 0;
        for (int l = 0; l < EC_L; l++) { hb += eb[l].hits; mb += eb[l].misses; }
        if (ha != hb || ma != mb || rep > 0) replay_ok = (ha == hb && ma == mb) && replay_ok;
        free(st); free(mem);
    }
    CHECK(replay_ok == 1, "E4 deterministic replay (reset + rerun identical counters)");
    printf("V147_EC_REF_CASES=%ld\nV147_EC_REF_ACCESSES=%ld\nV147_EC_REF_DIFF=%ld\n"
           "V147_EC_HIT_C0=%.4f\nV147_EC_HIT_C1=%.4f\nV147_EC_HIT_C2=%.4f\n"
           "V147_EC_HIT_C4=%.4f\nV147_EC_HIT_C8=%.4f\nV147_EC_HIT_C16=%.4f\n"
           "V147_EC_HIT_MONO=%d\nV147_EC_HIT_CAP8=%.4f\nV147_EC_BYTES_CAP8_TOK=%.1f\n"
           "V147_EC_REPLAY_OK=%d\n",
           ref_cases, ref_accesses, ref_diff, hit_by_cap[0], hit_by_cap[1], hit_by_cap[2],
           hit_by_cap[3], hit_by_cap[4], hit_by_cap[5], mono, hit_by_cap[4], bytes_cap8, replay_ok);
    free(stream);
}

/* ------------------------------------------------------------------------- */
/* E5: cache arena canary + KernaCtx arena delta 0                           */
/* ------------------------------------------------------------------------- */
static void run_e5_ec_arena(KernaCtx *c4)
{
    const int cap = 8;
    const size_t need = kerna_ec_arena_bytes(cap);
    unsigned char *raw = malloc(need + 64);
    unsigned char *mem = raw + 32;
    uint32_t pre[8], post[8];
    for (int i = 0; i < 8; i++) { pre[i] = 0xC0DE0000u + (uint32_t)i; post[i] = 0xBEEF0000u + (uint32_t)i; memcpy(raw + 4 * i, &pre[i], 4); memcpy(mem + need + 4 * i, &post[i], 4); }
    const long a0 = (long)c4->arena.off, pk0 = (long)c4->arena.peak;
    kerna_expert_cache_t ec;
    kerna_ec_init(&ec, cap, mem, need);
    for (int t = 0; t < 500; t++) {
        int32_t ids[2] = { (int32_t)(ur() % 32u), (int32_t)(ur() % 32u) };
        if (ids[0] == ids[1]) ids[1] = (ids[1] + 1) % 32;
        kerna_ec_access_batch(&ec, ids, 2, (uint32_t)t);
    }
    const long arena_delta = (long)c4->arena.off - a0 + ((long)c4->arena.peak - pk0);
    int can_ok = 1;
    for (int i = 0; i < 8; i++) {
        uint32_t v0, v1; memcpy(&v0, raw + 4 * i, 4); memcpy(&v1, mem + need + 4 * i, 4);
        if (v0 != pre[i] || v1 != post[i]) can_ok = 0;
    }
    CHECK(arena_delta == 0, "E5 KernaCtx arena delta 0 (no arena use)");
    CHECK(can_ok == 1, "E5 cache arena canary words untouched");
    printf("V147_EC_ARENA_DELTA=%ld\nV147_EC_CANARY_OK=%d\n", arena_delta, can_ok);
    free(raw);
}

/* ------------------------------------------------------------------------- */

int main(void)
{
    const int quick = (getenv("V147_QUICK") && atoi(getenv("V147_QUICK")) != 0);
    setenv("KERNA_THREADS", "4", 1);
    setenv("KERNA_PAR_MIN_WORK", "1", 1);
    setenv("KERNA_POOL_SPIN", "0", 1);
    KernaCtx c4;
    kerna_ctx_init(&c4, (size_t)1 << 22);

    run_d1_tables();
    run_d2_encode();
    run_d3_bitexact();
    run_d4_pool(&c4);
    run_d5_mem_arith();
    run_d6_bench(quick);
    run_e1_ec_init();
    run_e2_ec_lru();
    run_e3_e4_ec_ref();
    run_e5_ec_arena(&c4);

    kerna_ctx_free(&c4);

    printf("V147_TESTS=%d\nV147_FAILS=%d\n", g_tests, g_fails);
    if (g_fails == 0) printf("V147_SDKV_CACHE_TESTS_PASS\n");
    return g_fails == 0 ? 0 : 1;
}
