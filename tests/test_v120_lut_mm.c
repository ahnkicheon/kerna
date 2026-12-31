/* v1.20.0 regression test: ternary-weight 1.600 b/w LUT matmul (lut_mm v0.3).
 *
 * Pure C11 (no Kerna program needed): compiles runtime/kerna.h directly (which
 * pulls in the merged static header runtime/kerna_lut_mm.h).
 *
 *   T1  pack/decode bijection over all 243 trit 5-tuples + out-of-range reject
 *   T2  scalar LUT algorithm (mirror table) == int64 brute-force oracle
 *   T3  kernel sweep: AVX-512 VBMI radix-32 (r64/r128/r256, auto), v0.2 radix-16
 *       VBMI, VPERMI2W word-table, workspace kernels and the roofline auto path
 *       all bit-exact (int32) vs the oracle on 15 shapes with odd M/K tails and
 *       edge activations (-127/+127/spikes/zeros)
 *   T4  tiled mirror `wt` is an exact permutation of `w`; unpack round-trip
 *   T5  quantizer: AVX-512F path bit-identical to the scalar reference
 *       (random rows, zero rows, spikes, ties, K not a multiple of 16, padding
 *       q[K..Kpad)==0, range [-127,127]); == kerna_q8_round convention
 *   T6  e2e f32 pipeline (quantize + matmul + dequant) bit-exact vs scalar
 *       reference: LUT path, dense VPDPBUSD path, auto path; wscale = NULL and
 *       per-column scale; T=1 / T=3
 *   T7  roofline shape rule: 1x4096 and 64x4096 -> DENSE, 512x512 and up ->
 *       VBMI (or BW when the compiler lacks VBMI)
 *   T8  Kerna slot path (kerna_lut_matmul):
 *         - 512x512, T=6 exact trits: == LUT scalar reference bit-exact
 *           (LUT active) or == int8 scalar reference (fallback lamps)
 *         - odd K (513, 512) and N tail (257, K=2048 -> Mpad 512)
 *         - scaled ternary (BitNet-1.58 per-column wscale != 1)
 *         - non-ternary weight -> int8 fallback (bit-exact vs int8 reference)
 *         - small shape N=64 K=4096 -> dense rule -> int8 path
 *         - all-zero column and all-zero activation row -> exact 0
 *         - pool path (T=4 x 1024 x 1024, work 4.2M >= 2M) == single-thread ref
 *         - stale-slot guard: arena restored, a different weight lands on the
 *           same address -> container is rebuilt (no stale reuse)
 *         - token gate: T=64 above the default gate -> int8 path; with
 *           KERNA_LUT_MAX_T=0 the same call takes the LUT path (bit-exact LUT ref).
 *           v1.21.0: the gate is thread-aware (default T <= max(7, 4*nth)); the
 *           helper passes the ctx thread count, so every expectation below
 *           holds for 1T / 4T runs alike (T=6 and T=4 stay LUT, T=64 int8).
 *   T9  env lamps: KERNA_LUT_MM=0 / KERNA_SIMD=scalar -> int8 path (checked via
 *       the expected-path selection in T8) and lamp state consistency
 *
 * Prints V120_LUT_TESTS=<n> V120_LUT_FAILS=<n> and V120_LUT_TESTS_PASS.
 * Runs in any env mode (default / KERNA_LUT_MM=0 / KERNA_SIMD=scalar /
 * KERNA_THREADS=1 / KERNA_NO_PTHREAD): every check states its expected path
 * from kerna_lut_enabled() and lut_mm_auto_pick().
 */
#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L   /* setenv/unsetenv for the KERNA_LUT_MAX_T gate test */
#endif
#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include <stdlib.h>
#include <math.h>
#include "kerna.h"

static int g_tests = 0;
static int g_fails = 0;

static void check(int cond, const char *name, int line) {
    g_tests++;
    if (!cond) {
        g_fails++;
        printf("FAIL %s (line %d)\n", name, line);
    }
}
#define CHECK(cond, name) check((cond) ? 1 : 0, (name), __LINE__)

static uint32_t u32rand_state = 0x12345678u;
static uint32_t u32rand(void) {
    uint32_t s = u32rand_state;
    s ^= s << 13; s ^= s >> 17; s ^= s << 5;
    u32rand_state = s;
    return s;
}

/* ------------------------------------------------------------------ */
/* scalar references                                                   */
/* ------------------------------------------------------------------ */

/* LUT convention: column j scale s_j = max_k |w[k][j]| (1 for all-zero col),
 * trit = round half away from zero of w/s_j; out = ((float)acc * sx) * wscale */
static void ref_lut_e2e(const float *X, int T, int K, const float *w, int N, float *Y) {
    int8_t *trit = (int8_t *)malloc((size_t)N * (size_t)K);
    float *ws = (float *)malloc(sizeof(float) * (size_t)N);
    for (int j = 0; j < N; ++j) {
        float amax = 0.0f;
        for (int k = 0; k < K; ++k) {
            float a = w[(size_t)k * N + j];
            uint32_t b; memcpy(&b, &a, 4); b &= 0x7FFFFFFFu; memcpy(&a, &b, 4);
            if (a > amax) amax = a;
        }
        float sc = (amax > 0.0f) ? amax : 1.0f;
        float inv = (amax > 0.0f) ? (1.0f / sc) : 0.0f;
        ws[j] = sc;
        for (int k = 0; k < K; ++k) {
            float v = w[(size_t)k * N + j] * inv;
            trit[(size_t)j * K + k] = (v >= 0.5f) ? 1 : (v <= -0.5f ? -1 : 0);
        }
    }
    for (int t = 0; t < T; ++t) {
        const float *xr = X + (size_t)t * K;
        float amax = 0.0f;
        for (int k = 0; k < K; ++k) {
            float a = xr[k];
            uint32_t b; memcpy(&b, &a, 4); b &= 0x7FFFFFFFu; memcpy(&a, &b, 4);
            if (a > amax) amax = a;
        }
        float sx = amax / 127.0f;
        float inv = (sx > 0.0f) ? (1.0f / sx) : 0.0f;
        for (int j = 0; j < N; ++j) {
            int32_t acc = 0;
            const int8_t *tj = trit + (size_t)j * K;
            for (int k = 0; k < K; ++k) {
                int8_t q = kerna_q8_round(xr[k] * inv);
                acc += (int32_t)tj[k] * (int32_t)q;
            }
            Y[(size_t)t * N + j] = ((float)acc * sx) * ws[j];
        }
    }
    free(trit); free(ws);
}

/* existing W8A8 int8 convention: per-column scale amax/127, qt = q8_round(w*inv),
 * out = (float)acc * sx * scale */
static void ref_i8_e2e(const float *X, int T, int K, const float *w, int N, float *Y) {
    int8_t *qt = (int8_t *)malloc((size_t)N * (size_t)K);
    float *scale = (float *)malloc(sizeof(float) * (size_t)N);
    for (int j = 0; j < N; ++j) {
        float amax = 0.0f;
        for (int k = 0; k < K; ++k) {
            float a = w[(size_t)k * N + j];
            uint32_t b; memcpy(&b, &a, 4); b &= 0x7FFFFFFFu; memcpy(&a, &b, 4);
            if (a > amax) amax = a;
        }
        float sc = amax / 127.0f;
        scale[j] = sc;
        float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
        for (int k = 0; k < K; ++k) qt[(size_t)j * K + k] = kerna_q8_round(w[(size_t)k * N + j] * inv);
    }
    for (int t = 0; t < T; ++t) {
        const float *xr = X + (size_t)t * K;
        float amax = 0.0f;
        for (int k = 0; k < K; ++k) {
            float a = xr[k];
            uint32_t b; memcpy(&b, &a, 4); b &= 0x7FFFFFFFu; memcpy(&a, &b, 4);
            if (a > amax) amax = a;
        }
        float sx = amax / 127.0f;
        float inv = (sx > 0.0f) ? (1.0f / sx) : 0.0f;
        for (int j = 0; j < N; ++j) {
            int32_t acc = 0;
            const int8_t *qj = qt + (size_t)j * K;
            for (int k = 0; k < K; ++k) acc += (int32_t)qj[k] * (int32_t)kerna_q8_round(xr[k] * inv);
            Y[(size_t)t * N + j] = (float)acc * sx * scale[j];
        }
    }
    free(qt); free(scale);
}

static int buf_equal_exact(const float *a, const float *b, int n) {
    for (int i = 0; i < n; ++i) if (!(a[i] == b[i])) return 0;  /* +0 == -0 ok */
    return 1;
}

/* which path does kerna_lut_matmul take for T tokens and weight [K, N]?
 * (exactly the runtime decision: lamp + shape rule + thread-aware token gate;
 * v1.21.0: g_threads = the ctx thread count, set in main) */
static int g_threads = 1;
static int slot_path_lut(int N, int K, int T) { return kerna_lut_use(T, N, K, g_threads); }

/* ------------------------------------------------------------------ */
/* T1: pack / decode bijection                                         */
/* ------------------------------------------------------------------ */
static void test_pack_decode(void) {
    int ok = 1;
    for (int a = -1; a <= 1; ++a)
        for (int b = -1; b <= 1; ++b)
            for (int c = -1; c <= 1; ++c)
                for (int d = -1; d <= 1; ++d)
                    for (int e = -1; e <= 1; ++e) {
                        int8_t w5[5] = {(int8_t)a, (int8_t)b, (int8_t)c, (int8_t)d, (int8_t)e};
                        int8_t byte = lut_encode_trits(w5);
                        if (byte < LUT_BYTE_MIN || byte > LUT_BYTE_MAX) ok = 0;
                        int8_t dec[5];
                        if (lut_decode_byte(byte, dec) != 0) ok = 0;
                        for (int t = 0; t < 5; ++t) if (dec[t] != w5[t]) ok = 0;
                    }
    CHECK(ok, "T1 pack/decode bijection over 243 trit 5-tuples");
    int8_t out5[5];
    CHECK(lut_decode_byte(122, out5) == -1 && lut_decode_byte(-122, out5) == -1
          && lut_decode_byte(-121, out5) == 0 && lut_decode_byte(121, out5) == 0,
          "T1 out-of-range packed byte rejected");
    int8_t neg[5] = {-1, -1, -1, -1, -1}, pos[5] = {1, 1, 1, 1, 1};
    CHECK(lut_encode_trits(neg) == -121 && lut_encode_trits(pos) == 121,
          "T1 extreme packed bytes -121/+121");
}

/* ------------------------------------------------------------------ */
/* T2 + T3 + T4: kernel sweep vs int64 oracle                         */
/* ------------------------------------------------------------------ */
typedef struct { int M, K; } Shape;
static const Shape k_shapes[] = {
    {1, 1}, {1, 37}, {3, 5}, {7, 5}, {63, 64}, {64, 13}, {65, 65},
    {127, 127}, {128, 129}, {129, 130}, {255, 257}, {256, 256},
    {257, 259}, {511, 513}, {1024, 1024},
};
#define N_SHAPES ((int)(sizeof(k_shapes) / sizeof(k_shapes[0])))

static void test_kernels(void) {
    int ok_lutsc = 1, ok_vbmi = 1, ok_vbmi16 = 1, ok_bw = 1, ok_ws = 1, ok_auto = 1, ok_tiled = 1;
    for (int si = 0; si < N_SHAPES; ++si) {
        int M = k_shapes[si].M, K = k_shapes[si].K;
        int Kpad = (K + 4) / 5 * 5;
        int8_t *trits = (int8_t *)malloc((size_t)M * K);
        for (int i = 0; i < M * K; ++i) {
            uint32_t r = u32rand() % 3;
            trits[i] = (int8_t)(r == 0 ? 0 : (r == 1 ? 1 : -1));
        }
        int8_t *x = (int8_t *)malloc((size_t)K);
        for (int k = 0; k < K; ++k) x[k] = (int8_t)((int)(u32rand() % 255) - 127);
        if (K > 0) x[0] = -127;
        if (K > 1) x[1] = 127;
        if (K > 2) x[2] = 0;
        if (K > 7) x[7] = -128;

        lut_mat_t L, Lnt;
        lut_mat_build_tiled(&L, trits, M, K);
        lut_mat_build(&Lnt, trits, M, K);
        if (L.nblocks != Kpad / 5 || L.Mpad != (M + 255) / 256 * 256
            || L.trows != 64 * lut_mm_auto_row_block(M)) ok_tiled = 0;
        {   /* v1.22.0 single tiled layout: `w` itself is the old `wt` permutation,
             * verified byte-by-byte against the layout formula; build == build_tiled */
            const int G = 32, TL = L.trows;
            if (memcmp(L.w, Lnt.w, (size_t)L.nblocks * (size_t)L.Mpad) != 0) ok_tiled = 0;
            for (int b0 = 0; b0 < L.nblocks && ok_tiled; b0 += G) {
                const int gc = (L.nblocks - b0 < G) ? (L.nblocks - b0) : G;
                size_t off = (size_t)b0 * (size_t)L.Mpad;
                for (int r0 = 0; r0 < L.Mpad && ok_tiled; r0 += TL) {
                    for (int g = 0; g < gc && ok_tiled; g++) {
                        for (int rr = 0; rr < TL; rr++, off++) {
                            const int r = r0 + rr;
                            int8_t expect = 0;
                            if (r < M) {
                                int8_t w5[5] = {0, 0, 0, 0, 0};
                                const int8_t *row = trits + (size_t)r * K;
                                for (int t = 0; t < 5; t++) {
                                    int k = (b0 + g) * 5 + t;
                                    if (k < K) w5[t] = row[k];
                                }
                                expect = lut_encode_trits(w5);
                            }
                            if (L.w[off] != expect) { ok_tiled = 0; break; }
                        }
                    }
                }
            }
        }
        {   /* unpack round-trip */
            int8_t *un = (int8_t *)malloc((size_t)M * K);
            lut_mat_unpack(&L, un);
            if (memcmp(un, trits, (size_t)M * K) != 0) ok_tiled = 0;
            free(un);
        }

        int32_t *yref = (int32_t *)malloc(sizeof(int32_t) * (size_t)M);
        int32_t *y = (int32_t *)malloc(sizeof(int32_t) * (size_t)M);
        lut_mm_ref(&L, x, yref);

        lut_mm_lut_scalar(&L, x, y);
        if (memcmp(y, yref, sizeof(int32_t) * (size_t)M) != 0) ok_lutsc = 0;

        lut_mm_vbmi(&L, x, y);
        if (memcmp(y, yref, sizeof(int32_t) * (size_t)M) != 0) ok_vbmi = 0;
        lut_mm_vbmi_r64(&L, x, y);
        if (memcmp(y, yref, sizeof(int32_t) * (size_t)M) != 0) ok_vbmi = 0;
        lut_mm_vbmi_r128(&L, x, y);
        if (memcmp(y, yref, sizeof(int32_t) * (size_t)M) != 0) ok_vbmi = 0;
        lut_mm_vbmi_r256(&L, x, y);
        if (memcmp(y, yref, sizeof(int32_t) * (size_t)M) != 0) ok_vbmi = 0;
        lut_mm_vbmi16(&L, x, y);
        if (memcmp(y, yref, sizeof(int32_t) * (size_t)M) != 0) ok_vbmi16 = 0;
        lut_mm_avx512(&L, x, y);
        if (memcmp(y, yref, sizeof(int32_t) * (size_t)M) != 0) ok_bw = 0;
        lut_mm_avx512_r64(&L, x, y);
        if (memcmp(y, yref, sizeof(int32_t) * (size_t)M) != 0) ok_bw = 0;
        lut_mm_avx512_r128(&L, x, y);
        if (memcmp(y, yref, sizeof(int32_t) * (size_t)M) != 0) ok_bw = 0;
        lut_mm_avx512_r256(&L, x, y);
        if (memcmp(y, yref, sizeof(int32_t) * (size_t)M) != 0) ok_bw = 0;

        lut_mm_ws_t ws;
        lut_mm_ws_init(&ws);
        lut_mm_ws_reserve(&ws, M, K, 1);
        lut_mm_vbmi_ws(&L, x, y, &ws);
        if (memcmp(y, yref, sizeof(int32_t) * (size_t)M) != 0) ok_ws = 0;
        lut_mm_avx512_ws(&L, x, y, &ws);
        if (memcmp(y, yref, sizeof(int32_t) * (size_t)M) != 0) ok_ws = 0;
        int32_t *yauto = (int32_t *)malloc(sizeof(int32_t) * (size_t)M);
        lut_mm_auto(&L, NULL, x, yauto);
        if (memcmp(yauto, yref, sizeof(int32_t) * (size_t)M) != 0) ok_auto = 0;
        lut_mm_auto_ws(&L, NULL, x, yauto, &ws);
        if (memcmp(yauto, yref, sizeof(int32_t) * (size_t)M) != 0) ok_auto = 0;
        free(yauto);
        lut_mm_ws_free(&ws);
        lut_mat_free(&L);
        lut_mat_free(&Lnt);
        free(trits); free(x); free(y); free(yref);
    }
    CHECK(ok_lutsc, "T2 scalar mirror-LUT == int64 oracle (15 shapes)");
    CHECK(ok_tiled, "T4 v1.22 tiled-only layout (w in tile order) + unpack round-trip");
    CHECK(ok_vbmi, "T3 AVX-512 VBMI radix-32 kernels (r64/r128/r256/auto) == oracle");
    CHECK(ok_vbmi16, "T3 v0.2 radix-16 VBMI kernel == oracle");
    CHECK(ok_bw, "T3 VPERMI2W word-table kernels (r64/r128/r256/auto) == oracle");
    CHECK(ok_ws, "T3 workspace kernels (vbmi_ws / avx512_ws) == oracle");
    CHECK(ok_auto, "T3 roofline auto path (lut_mm_auto / _ws) == oracle");
}

/* ------------------------------------------------------------------ */
/* T5: quantizer SIMD == scalar (bit-exact)                            */
/* ------------------------------------------------------------------ */
static void test_quantizer(void) {
    const int ks[] = {1, 7, 15, 16, 17, 63, 64, 65, 129, 1000};
    int ok = 1, okpad = 1, okrange = 1, ties_ok = 1;
    for (int ki = 0; ki < (int)(sizeof(ks) / sizeof(ks[0])); ++ki) {
        int K = ks[ki], Kpad = (K + 63) / 64 * 64;
        float *x = (float *)malloc(sizeof(float) * Kpad);
        int8_t *q1 = (int8_t *)malloc(Kpad), *q2 = (int8_t *)malloc(Kpad);
        for (int pat = 0; pat < 6; ++pat) {
            for (int k = 0; k < K; ++k) {
                float u = (float)(u32rand() >> 8) * (1.0f / 16777216.0f);
                x[k] = (u * 2.0f - 1.0f) * (float)(1 + pat);
            }
            if (pat == 1) for (int k = 0; k < K; ++k) x[k] = 0.0f;
            if (pat == 2) { for (int k = 0; k < K; ++k) x[k] = 0.0f; x[K / 2] = 3.5f; }
            if (pat == 3) for (int k = 0; k < K; ++k) x[k] = 127.0f;
            if (pat == 4) for (int k = 0; k < K; ++k) x[k] = 0.25f * (float)(k % 3);
            if (pat == 5) { for (int k = 0; k < K; ++k) x[k] = -127.0f; x[0] = 127.0f; }
            float s1 = 0.0f, s2 = 0.0f;
            lut_mm_quant_f32_to_i8(x, K, q1, Kpad, &s1);
            lut_mm_quant_row_scalar(x, K, q2, Kpad, &s2);
            uint32_t b1, b2;
            memcpy(&b1, &s1, 4); memcpy(&b2, &s2, 4);
            if (b1 != b2) ok = 0;
            if (memcmp(q1, q2, (size_t)Kpad) != 0) ok = 0;
            for (int k = K; k < Kpad; ++k) if (q1[k] != 0) okpad = 0;
            for (int k = 0; k < K; ++k) if (q1[k] < -127 || q1[k] > 127) okrange = 0;
            /* kerna_q8_round convention: same single-value rounding as runtime int8 */
            for (int k = 0; k < K; ++k) if (q1[k] != kerna_q8_round(x[k] * ((s1 > 0.0f) ? (1.0f / s1) : 0.0f))) ok = 0;
        }
        for (int k = 0; k < K; ++k) x[k] = 0.0f;
        x[0] = 127.0f;
        for (int k = 1; k < K; ++k)
            x[k] = (k % 2 == 0) ? (float)(k % 120) + 0.5f : -((float)(k % 120) + 0.5f);
        float s1 = 0.0f;
        lut_mm_quant_f32_to_i8(x, K, q1, Kpad, &s1);
        for (int k = 1; k < K; ++k) {
            float v = x[k];
            int expect = (v >= 0.0f) ? (int)(v + 0.5f) : (int)(v - 0.5f);
            if (expect > 127) expect = 127;
            if (expect < -127) expect = -127;
            if ((int)q1[k] != expect) ties_ok = 0;
        }
        free(x); free(q1); free(q2);
    }
    CHECK(ok, "T5 quantizer AVX-512F == scalar bit-exact + kerna_q8_round convention");
    CHECK(okpad, "T5 quantizer padding q[K..Kpad) == 0");
    CHECK(okrange, "T5 quantizer range [-127, 127]");
    CHECK(ties_ok, "T5 quantizer round half away from zero (ties)");
}

/* ------------------------------------------------------------------ */
/* T6: e2e f32 pipeline bit-exact vs scalar reference                  */
/* ------------------------------------------------------------------ */
static void test_e2e(void) {
    int ok_lut = 1, ok_dense = 1, ok_auto = 1, ok_wscale = 1;
    const int Ms[] = {256, 257, 512};
    const int Ks[] = {64, 128};
    for (int mi = 0; mi < 3; ++mi) {
        int M = Ms[mi], K = Ks[mi % 2], T = 3;
        int8_t *trits = (int8_t *)malloc((size_t)M * K);
        for (int i = 0; i < M * K; ++i) { uint32_t r = u32rand() % 3; trits[i] = (int8_t)(r == 0 ? 0 : (r == 1 ? 1 : -1)); }
        float *X = (float *)malloc(sizeof(float) * (size_t)T * K);
        for (int i = 0; i < T * K; ++i)
            X[i] = ((float)(u32rand() >> 8) * (1.0f / 16777216.0f) * 2.0f - 1.0f) * 2.0f;
        float *wscale = (float *)malloc(sizeof(float) * (size_t)M);
        for (int j = 0; j < M; ++j) wscale[j] = 0.5f + 0.01f * (float)(j % 7);

        lut_mat_t L; dense_mat_t D;
        lut_mat_build_tiled(&L, trits, M, K);
        dense_mat_build(&D, trits, M, K);

        int8_t *tr_rm = (int8_t *)malloc((size_t)M * K);
        lut_mat_unpack(&L, tr_rm);
        int Kpad = (K + 63) / 64 * 64;
        int8_t *qq = (int8_t *)malloc((size_t)Kpad);
        float *Ys = (float *)malloc(sizeof(float) * (size_t)T * M);
        float *Yw = (float *)malloc(sizeof(float) * (size_t)T * M);
        for (int t = 0; t < T; ++t) {
            float sc = 0.0f;
            lut_mm_quant_row_scalar(X + (size_t)t * K, K, qq, Kpad, &sc);
            for (int j = 0; j < M; ++j) {
                int32_t acc = 0;
                for (int k = 0; k < K; ++k) acc += (int32_t)tr_rm[(size_t)j * K + k] * (int32_t)qq[k];
                Ys[(size_t)t * M + j] = (float)acc * sc;
                Yw[(size_t)t * M + j] = ((float)acc * sc) * wscale[j];
            }
        }

        float *Y = (float *)malloc(sizeof(float) * (size_t)T * M);
        float *Yd = (float *)malloc(sizeof(float) * (size_t)T * M);
        float *Ya = (float *)malloc(sizeof(float) * (size_t)T * M);
        float *Ywc = (float *)malloc(sizeof(float) * (size_t)T * M);
        lut_mm_ws_t ws; lut_mm_ws_init(&ws);
        lut_mm_e2e_lut_f32(&L, T, K, X, NULL, Y, &ws);
        if (!buf_equal_exact(Y, Ys, T * M)) ok_lut = 0;
        lut_mm_e2e_dense_f32(&D, T, K, X, NULL, Yd, &ws);
        if (!buf_equal_exact(Yd, Ys, T * M)) ok_dense = 0;
        lut_mm_e2e_f32(&L, &D, T, K, X, NULL, Ya, &ws);
        if (!buf_equal_exact(Ya, Ys, T * M)) ok_auto = 0;
        lut_mm_e2e_lut_f32(&L, T, K, X, wscale, Ywc, &ws);
        if (!buf_equal_exact(Ywc, Yw, T * M)) ok_wscale = 0;

        /* invalid argument rejection */
        if (lut_mm_e2e_lut_f32(&L, 0, K, X, NULL, Y, &ws) != -1) ok_lut = 0;
        if (lut_mm_e2e_lut_f32(&L, T, K + 1, X, NULL, Y, &ws) != -1) ok_lut = 0;

        free(X); free(wscale); free(Y); free(Yd); free(Ya); free(Ywc); free(Ys); free(Yw);
        free(tr_rm); free(qq);
        lut_mm_ws_free(&ws); lut_mat_free(&L); dense_mat_free(&D); free(trits);
    }
    CHECK(ok_lut, "T6 e2e LUT path bit-exact vs scalar reference (+ invalid-arg reject)");
    CHECK(ok_dense, "T6 e2e dense VPDPBUSD path bit-exact vs scalar reference");
    CHECK(ok_auto, "T6 e2e auto path bit-exact vs scalar reference");
    CHECK(ok_wscale, "T6 e2e per-column wscale path bit-exact vs scalar reference");
}

/* ------------------------------------------------------------------ */
/* T7: roofline shape rule                                             */
/* ------------------------------------------------------------------ */
static void test_autopick(void) {
    int have_bw = lut_mm_have_avx512bw();
    int have_vbmi = lut_mm_have_avx512vbmi();
#if !defined(__AVX512F__) || !defined(__AVX512BW__)
    have_bw = 0; have_vbmi = 0;
#endif
    if (!have_bw) {
        lut_mm_path_t p = lut_mm_auto_pick(1024, 1024);
        CHECK(p == LUT_MM_PATH_SCALAR || p == LUT_MM_PATH_DENSE,
              "T7 no AVX-512 F+BW compiled in -> no LUT path");
        return;
    }
    CHECK(lut_mm_auto_pick(1, 4096) == LUT_MM_PATH_DENSE, "T7 auto_pick(1x4096) == DENSE");
    CHECK(lut_mm_auto_pick(64, 4096) == LUT_MM_PATH_DENSE, "T7 auto_pick(64x4096) == DENSE");
    lut_mm_path_t big = have_vbmi ? LUT_MM_PATH_LUT_VBMI : LUT_MM_PATH_LUT_BW;
    CHECK(lut_mm_auto_pick(512, 512) == big, "T7 auto_pick(512x512) == LUT");
    CHECK(lut_mm_auto_pick(1024, 1024) == big, "T7 auto_pick(1024x1024) == LUT");
    CHECK(lut_mm_auto_pick(4096, 1024) == big, "T7 auto_pick(4096x1024) == LUT");
    CHECK(lut_mm_auto_pick(4096, 4096) == big, "T7 auto_pick(4096x4096) == LUT");
    CHECK(lut_mm_auto_pick(8192, 2048) == big, "T7 auto_pick(8192x2048) == LUT");
    double ln = 0.0, dn = 0.0;
    CHECK(lut_mm_auto_predict(1024, 1024, &ln, &dn) == 1 && ln > 0.0 && dn > 0.0,
          "T7 auto_predict returns positive ns estimates");
}

/* ------------------------------------------------------------------ */
/* T8 + T9: Kerna slot path (kerna_lut_matmul) & env lamps             */
/* ------------------------------------------------------------------ */
static KernaLutSlot *find_slot(const KernaTensor *w) {
    for (int i = 0; i < g_kerna_lut_count; ++i)
        if (g_kerna_lut[i].src == w->d) return &g_kerna_lut[i];
    return NULL;
}

static void fill_trits(KernaTensor *w, uint32_t seed) {
    u32rand_state = seed | 1u;
    for (int i = 0; i < w->size; ++i) {
        uint32_t r = u32rand() % 3;
        w->d[i] = (float)(r == 0 ? 0 : (r == 1 ? 1 : -1));
    }
}

static void fill_scaled_trits(KernaTensor *w, uint32_t seed) {
    u32rand_state = seed | 1u;
    int K = w->rows, N = w->cols;
    for (int j = 0; j < N; ++j) {
        float s = 0.0625f * (1.0f + 0.5f * (float)(j % 3));
        for (int k = 0; k < K; ++k) {
            uint32_t r = u32rand() % 3;
            w->d[(size_t)k * N + j] = s * (float)(r == 0 ? 0 : (r == 1 ? 1 : -1));
        }
    }
}

static void test_slot(KernaCtx *ctx) {
    /* (a) 512x512 T=6 exact trits */
    {
        const int T = 6, K = 512, N = 512;
        KernaTensor x = kerna_tensor_alloc(ctx, T, K);
        KernaTensor w = kerna_tensor_alloc(ctx, K, N);
        KernaTensor y = kerna_tensor_alloc(ctx, T, N);
        kerna_tensor_rand(&x, 101, 1.5f);
        fill_trits(&w, 0xA11CE);
        kerna_lut_matmul(ctx, &y, &x, &w);
        int lut_on = slot_path_lut(N, K, T);
        float *ref = (float *)malloc(sizeof(float) * (size_t)T * N);
        if (lut_on) ref_lut_e2e(x.d, T, K, w.d, N, ref); else ref_i8_e2e(x.d, T, K, w.d, N, ref);
        CHECK(buf_equal_exact(y.d, ref, T * N), "T8a 512x512 T=6 slot path bit-exact vs scalar reference");
        KernaLutSlot *sl = find_slot(&w);
        CHECK(kerna_lut_enabled() ? (sl != NULL && sl->ready == lut_on && sl->K == K && sl->N == N) : 1,
              "T8a slot built (K,N) + ready flag matches expected path");
        if (lut_on) {
            /* v1.22.0 packed bytes: nb * Mpad only (single tiled container, no wt) */
            size_t nb = (size_t)((K + 4) / 5), mpad = (size_t)((N + 255) / 256 * 256);
            CHECK(sl != NULL && sl->packed_bytes == nb * mpad,
                  "T8a packed_bytes == nb*Mpad (single tiled container, 1.600 b/w)");
            /* quantizer convention: LUT result == int8 result within 1 ulp (127 scale factor) */
            KernaTensor z = kerna_tensor_alloc(ctx, T, N);
            kerna_int8_matmul(ctx, &z, &x, &w);
            float maxrel = 0.0f;
            for (int i = 0; i < T * N; ++i) {
                float d = fabsf(y.d[i] - z.d[i]) / fmaxf(1e-30f, fabsf(z.d[i]));
                if (d > maxrel) maxrel = d;
            }
            CHECK(maxrel <= 1.0e-6f, "T8a LUT vs int8 W8A8 within 1e-6 rel (same quantizer, 1.600 b/w weights)");
        }
        free(ref);
    }
    /* (b) odd K (513) LUT shape, and N tail 257 with K=2048 (Mpad 512) */
    {
        const int T = 5, K = 513, N = 512;
        KernaTensor x = kerna_tensor_alloc(ctx, T, K);
        KernaTensor w = kerna_tensor_alloc(ctx, K, N);
        KernaTensor y = kerna_tensor_alloc(ctx, T, N);
        kerna_tensor_rand(&x, 102, 1.5f);
        fill_trits(&w, 0xB0B);
        kerna_lut_matmul(ctx, &y, &x, &w);
        float *ref = (float *)malloc(sizeof(float) * (size_t)T * N);
        if (slot_path_lut(N, K, T)) ref_lut_e2e(x.d, T, K, w.d, N, ref); else ref_i8_e2e(x.d, T, K, w.d, N, ref);
        CHECK(buf_equal_exact(y.d, ref, T * N), "T8b odd K=513 N=512 bit-exact");
        free(ref);
    }
    {
        const int T = 3, K = 2048, N = 257;
        KernaTensor x = kerna_tensor_alloc(ctx, T, K);
        KernaTensor w = kerna_tensor_alloc(ctx, K, N);
        KernaTensor y = kerna_tensor_alloc(ctx, T, N);
        kerna_tensor_rand(&x, 103, 1.5f);
        fill_trits(&w, 0xC0C);
        CHECK(!kerna_lut_enabled() || slot_path_lut(N, K, T) == 1, "T8c N=257 K=2048 (T=3) selects the LUT path");
        kerna_lut_matmul(ctx, &y, &x, &w);
        float *ref = (float *)malloc(sizeof(float) * (size_t)T * N);
        if (slot_path_lut(N, K, T)) ref_lut_e2e(x.d, T, K, w.d, N, ref); else ref_i8_e2e(x.d, T, K, w.d, N, ref);
        CHECK(buf_equal_exact(y.d, ref, T * N), "T8c N tail 257 (Mpad 512) bit-exact");
        free(ref);
    }
    /* (d) scaled ternary (per-column wscale != 1) */
    {
        const int T = 4, K = 512, N = 512;
        KernaTensor x = kerna_tensor_alloc(ctx, T, K);
        KernaTensor w = kerna_tensor_alloc(ctx, K, N);
        KernaTensor y = kerna_tensor_alloc(ctx, T, N);
        kerna_tensor_rand(&x, 104, 1.5f);
        fill_scaled_trits(&w, 0xD0D);
        kerna_lut_matmul(ctx, &y, &x, &w);
        float *ref = (float *)malloc(sizeof(float) * (size_t)T * N);
        if (slot_path_lut(N, K, T)) ref_lut_e2e(x.d, T, K, w.d, N, ref); else ref_i8_e2e(x.d, T, K, w.d, N, ref);
        CHECK(buf_equal_exact(y.d, ref, T * N), "T8d scaled ternary per-column wscale bit-exact");
        free(ref);
    }
    /* (e) non-ternary weight -> int8 fallback (bit-exact vs int8 reference) */
    {
        const int T = 4, K = 512, N = 512;
        KernaTensor x = kerna_tensor_alloc(ctx, T, K);
        KernaTensor w = kerna_tensor_alloc(ctx, K, N);
        KernaTensor y = kerna_tensor_alloc(ctx, T, N);
        kerna_tensor_rand(&x, 105, 1.5f);
        kerna_tensor_rand(&w, 106, 1.0f);
        kerna_lut_matmul(ctx, &y, &x, &w);
        float *ref = (float *)malloc(sizeof(float) * (size_t)T * N);
        ref_i8_e2e(x.d, T, K, w.d, N, ref);
        CHECK(buf_equal_exact(y.d, ref, T * N), "T8e non-ternary weight -> int8 fallback bit-exact");
        if (kerna_lut_enabled()) {
            KernaLutSlot *sl = find_slot(&w);
            CHECK(sl != NULL && sl->ready == 0, "T8e fallback slot ready == 0");
        }
        free(ref);
    }
    /* (f) small shape N=64 K=4096 -> dense rule -> int8 path */
    {
        const int T = 4, K = 4096, N = 64;
        KernaTensor x = kerna_tensor_alloc(ctx, T, K);
        KernaTensor w = kerna_tensor_alloc(ctx, K, N);
        KernaTensor y = kerna_tensor_alloc(ctx, T, N);
        kerna_tensor_rand(&x, 107, 1.5f);
        fill_trits(&w, 0xF0F);
        CHECK(slot_path_lut(N, K, T) == 0, "T8f N=64 K=4096 dense rule (no LUT)");
        kerna_lut_matmul(ctx, &y, &x, &w);
        float *ref = (float *)malloc(sizeof(float) * (size_t)T * N);
        ref_i8_e2e(x.d, T, K, w.d, N, ref);
        CHECK(buf_equal_exact(y.d, ref, T * N), "T8f small-shape cutoff -> int8 path bit-exact");
        free(ref);
    }
    /* (g) all-zero column and all-zero activation row */
    {
        const int T = 6, K = 512, N = 512;
        KernaTensor x = kerna_tensor_alloc(ctx, T, K);
        KernaTensor w = kerna_tensor_alloc(ctx, K, N);
        KernaTensor y = kerna_tensor_alloc(ctx, T, N);
        kerna_tensor_rand(&x, 108, 1.5f);
        fill_trits(&w, 0x606);
        for (int k = 0; k < K; ++k) w.d[(size_t)k * N + 3] = 0.0f;   /* zero column 3 */
        for (int k = 0; k < K; ++k) x.d[(size_t)1 * K + k] = 0.0f;   /* zero token row 1 */
        kerna_lut_matmul(ctx, &y, &x, &w);
        int zc = 1, zr = 1;
        for (int t = 0; t < T; ++t) if (y.d[(size_t)t * N + 3] != 0.0f) zc = 0;
        for (int j = 0; j < N; ++j) if (y.d[(size_t)1 * N + j] != 0.0f) zr = 0;
        CHECK(zc, "T8g all-zero weight column -> exact 0");
        CHECK(zr, "T8g all-zero activation row -> exact 0");
        float *ref = (float *)malloc(sizeof(float) * (size_t)T * N);
        if (slot_path_lut(N, K, T)) ref_lut_e2e(x.d, T, K, w.d, N, ref); else ref_i8_e2e(x.d, T, K, w.d, N, ref);
        CHECK(buf_equal_exact(y.d, ref, T * N), "T8g zero row/col case bit-exact vs reference");
        free(ref);
    }
    /* (h) pool path: T=4 x 1024 x 1024 (work 4.2M >= KERNA_PAR_MIN_WORK 2M) */
    {
        const int T = 4, K = 1024, N = 1024;
        KernaTensor x = kerna_tensor_alloc(ctx, T, K);
        KernaTensor w = kerna_tensor_alloc(ctx, K, N);
        KernaTensor y = kerna_tensor_alloc(ctx, T, N);
        kerna_tensor_rand(&x, 109, 1.5f);
        fill_trits(&w, 0x909);
        CHECK(kerna_lut_enabled() ? slot_path_lut(N, K, T) == 1 : 1,
              "T8h T=4 K=1024 N=1024 selects the LUT path");
        kerna_lut_matmul(ctx, &y, &x, &w);
        float *ref = (float *)malloc(sizeof(float) * (size_t)T * N);
        if (slot_path_lut(N, K, T)) ref_lut_e2e(x.d, T, K, w.d, N, ref); else ref_i8_e2e(x.d, T, K, w.d, N, ref);
        CHECK(buf_equal_exact(y.d, ref, T * N), "T8h pool token-split path == single-thread reference bit-exact");
        free(ref);
    }
    /* (i) stale-slot guard: arena restored, a different weight at the same address */
    {
        const int T = 4, K = 512, N = 512;
        KernaTensor x = kerna_tensor_alloc(ctx, T, K);
        kerna_tensor_rand(&x, 110, 1.5f);
        size_t mk = kerna_arena_save(&ctx->arena);
        KernaTensor w1 = kerna_tensor_alloc(ctx, K, N);
        KernaTensor y1 = kerna_tensor_alloc(ctx, T, N);
        fill_trits(&w1, 0x1111);
        kerna_lut_matmul(ctx, &y1, &x, &w1);
        float *ref1 = (float *)malloc(sizeof(float) * (size_t)T * N);
        if (slot_path_lut(N, K, T)) ref_lut_e2e(x.d, T, K, w1.d, N, ref1); else ref_i8_e2e(x.d, T, K, w1.d, N, ref1);
        int ok1 = buf_equal_exact(y1.d, ref1, T * N);
        const float *addr1 = w1.d;
        kerna_arena_restore(&ctx->arena, mk);
        KernaTensor w2 = kerna_tensor_alloc(ctx, K, N);
        KernaTensor y2 = kerna_tensor_alloc(ctx, T, N);
        fill_trits(&w2, 0x2222);
        kerna_lut_matmul(ctx, &y2, &x, &w2);
        float *ref2 = (float *)malloc(sizeof(float) * (size_t)T * N);
        if (slot_path_lut(N, K, T)) ref_lut_e2e(x.d, T, K, w2.d, N, ref2); else ref_i8_e2e(x.d, T, K, w2.d, N, ref2);
        int ok2 = buf_equal_exact(y2.d, ref2, T * N);
        int addr_same = (w1.d == w2.d);
        /* both registries carry the sampled fingerprint now; the LUT slot is
         * only exercised when the LUT path is active */
        if (slot_path_lut(N, K, T))
            CHECK(ok1 && (!addr_same || ok2), "T8i stale-slot guard (arena reuse) rebuilds the container");
        free(ref1); free(ref2);
    }
    /* (j) token gate: T=64 > KERNA_LUT_MAX_T (6) -> int8 path; KERNA_LUT_MAX_T=0 -> LUT */
    {
        const int T = 64, K = 512, N = 512;
        KernaTensor x = kerna_tensor_alloc(ctx, T, K);
        KernaTensor w = kerna_tensor_alloc(ctx, K, N);
        KernaTensor y = kerna_tensor_alloc(ctx, T, N);
        kerna_tensor_rand(&x, 111, 1.5f);
        fill_trits(&w, 0xA0A);
        float *refl = (float *)malloc(sizeof(float) * (size_t)T * N);
        float *refi = (float *)malloc(sizeof(float) * (size_t)T * N);
        ref_lut_e2e(x.d, T, K, w.d, N, refl);
        ref_i8_e2e(x.d, T, K, w.d, N, refi);

        kerna_lut_matmul(ctx, &y, &x, &w);
        if (kerna_lut_enabled()) {
            CHECK(slot_path_lut(N, K, T) == 0, "T8j token gate: T=64 > default token gate -> not LUT");
            CHECK(buf_equal_exact(y.d, refi, T * N) && !buf_equal_exact(y.d, refl, T * N),
                  "T8j token gate result == int8 reference (and differs from the LUT reference)");
        }
        setenv("KERNA_LUT_MAX_T", "0", 1);
        kerna_lut_matmul(ctx, &y, &x, &w);
        if (kerna_lut_enabled()) {
            CHECK(slot_path_lut(N, K, T) == 1, "T8j KERNA_LUT_MAX_T=0 lifts the token gate");
            CHECK(buf_equal_exact(y.d, refl, T * N), "T8j KERNA_LUT_MAX_T=0 result == LUT reference bit-exact");
        } else {
            CHECK(buf_equal_exact(y.d, refi, T * N), "T8j lamp off: T=64 stays int8 with KERNA_LUT_MAX_T=0");
        }
        unsetenv("KERNA_LUT_MAX_T");
        free(refl); free(refi);
    }
}

static void test_lamps(void) {
    const char *e = getenv("KERNA_LUT_MM");
    int env_off = (e && (*e == '0' || strcmp(e, "off") == 0));
    int on = kerna_lut_enabled();
    CHECK(!(on && !kerna_simd_enabled()), "T9 KERNA_SIMD=scalar implies LUT disabled");
    if (env_off) CHECK(on == 0, "T9 KERNA_LUT_MM=0/off disables the LUT path");
    if (!kerna_simd_enabled()) CHECK(on == 0, "T9 scalar SIMD mode disables the LUT path");
    if (on) {
        CHECK(lut_mm_have_avx512bw() != 0, "T9 LUT enabled implies AVX-512 F+BW present");
    }
}

int main(void) {
    KernaCtx ctx;
    kerna_ctx_init(&ctx, 64u << 20);
    g_threads = ctx.threads;
    test_pack_decode();
    test_kernels();
    test_quantizer();
    test_e2e();
    test_autopick();
    test_slot(&ctx);
    test_lamps();
    printf("V120_LUT_TESTS=%d\n", g_tests);
    printf("V120_LUT_FAILS=%d\n", g_fails);
    if (g_fails == 0) printf("V120_LUT_TESTS_PASS\n");
    kerna_ctx_free(&ctx);
    return g_fails == 0 ? 0 : 1;
}
