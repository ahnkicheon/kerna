/* v1.22.0 regression test: tiled-only single layout of the ternary LUT
 * container (runtime/kerna_lut_mm.h / runtime/kerna.h).
 *
 * v1.22.0 removes the second packed copy `wt`: the container `w` itself is
 * stored in the row-tile order the VBMI kernels traverse (group b0 of 32
 * blocks -> row tile r0 (trows rows) -> block g < gc -> trows rows), so one
 * nb*Mpad-byte buffer (1.600 b/w) gives both the memory win and the linear
 * tile stream.  KERNA_LUT_COMPACT is obsolete (no mirror left) and ignored.
 *
 * Pure C11 (compiles runtime/kerna.h directly, which pulls in
 * runtime/kerna_lut_mm.h).
 *
 *   K1  layout identity: for 6 shapes (incl. nb not a multiple of 32, M tails)
 *       every byte of `w` at lut_mat_off(b, r) == lut_encode_trits(trits),
 *       padding rows/cols are 0, and lut_mat_off is a bijection on
 *       [0, nblocks*Mpad); trows == 64*auto_row_block(M); unpack round-trip.
 *   K2  kernel sweep vs int64 oracle on 11 shapes with explicit kernels whose
 *       R differs from the layout tile height (mismatched-R addressing) plus
 *       every VBMI/VBMI16/VPERMI2W/prefetch/unroll variant, ws and auto.
 *   K3  single-buffer accounting: 4096x4096 -> nblocks*Mpad == 3,358,720 B
 *       (1.6016 b/w; +16,384 scales = 3,375,104 B = 3.375 MB, 4.98x smaller
 *       than dense int8 16,793,600 B); no second buffer exists.
 *   K4  runtime slot path on a large row count (N=600 -> trows 256, K=70 ->
 *       nb=14 partial block group): slot->packed_bytes == nb*Mpad,
 *       L.trows == 256, output == scalar LUT reference bit-exact.
 *
 * Prints V122_TESTS=<n> V122_FAILS=<n> and V122_TESTS_PASS.
 */
#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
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

static uint32_t u32rand_state = 0x5EED1220u;
static uint32_t u32rand(void) {
    uint32_t s = u32rand_state;
    s ^= s << 13; s ^= s >> 17; s ^= s << 5;
    u32rand_state = s;
    return s;
}

typedef struct { int M, K; } Shape;

/* ------------------------------------------------------------------ */
/* K1: layout identity + bijection + trows                            */
/* ------------------------------------------------------------------ */
static void test_layout(void) {
    static const Shape sh[] = {
        {1, 1}, {1, 37}, {63, 64}, {129, 130}, {257, 259}, {300, 200},
    };
    const int nsh = (int)(sizeof(sh) / sizeof(sh[0]));
    int ok_off = 1, ok_pad = 1, ok_trows = 1, ok_bij = 1, ok_unpack = 1;
    for (int si = 0; si < nsh; ++si) {
        const int M = sh[si].M, K = sh[si].K;
        int8_t *trits = (int8_t *)malloc((size_t)M * (size_t)K);
        for (int i = 0; i < M * K; ++i) {
            uint32_t r = u32rand() % 3;
            trits[i] = (int8_t)(r == 0 ? 0 : (r == 1 ? 1 : -1));
        }
        lut_mat_t L;
        memset(&L, 0, sizeof(L));
        if (lut_mat_build_tiled(&L, trits, M, K) != 0) { ok_off = 0; continue; }
        if (L.trows != 64 * lut_mm_auto_row_block(M)) ok_trows = 0;
        const size_t total = (size_t)L.nblocks * (size_t)L.Mpad;
        /* every real (b, r) decodes back to the trits through lut_mat_off */
        for (int b = 0; b < L.nblocks && ok_off; ++b) {
            for (int r = 0; r < M; ++r) {
                int8_t w5[5], expect[5] = {0, 0, 0, 0, 0};
                for (int t = 0; t < 5; t++) {
                    int k = b * 5 + t;
                    if (k < K) expect[t] = trits[(size_t)r * K + k];
                }
                if (lut_decode_byte(L.w[lut_mat_off(&L, b, r)], w5) != 0
                    || memcmp(w5, expect, 5) != 0) { ok_off = 0; break; }
            }
        }
        /* padding rows (r >= M) and padding cols of the last block are zero */
        for (int b = 0; b < L.nblocks && ok_pad; ++b) {
            for (int r = M; r < L.Mpad; ++r)
                if (L.w[lut_mat_off(&L, b, r)] != 0) { ok_pad = 0; break; }
        }
        /* lut_mat_off is a bijection on [0, nblocks*Mpad) */
        unsigned char *seen = (unsigned char *)calloc(total, 1);
        size_t sum = 0;
        for (int b = 0; b < L.nblocks; ++b)
            for (int r = 0; r < L.Mpad; ++r) {
                size_t o = lut_mat_off(&L, b, r);
                if (o >= total || seen[o]) { ok_bij = 0; }
                else { seen[o] = 1; sum++; }
            }
        free(seen);
        if (sum != total) ok_bij = 0;
        /* unpack round-trip */
        int8_t *un = (int8_t *)malloc((size_t)M * (size_t)K);
        lut_mat_unpack(&L, un);
        if (memcmp(un, trits, (size_t)M * (size_t)K) != 0) ok_unpack = 0;
        free(un);
        lut_mat_free(&L);
        free(trits);
    }
    CHECK(ok_trows, "K1 trows == 64*auto_row_block(M) on 6 shapes");
    CHECK(ok_off, "K1 every (b,r) byte at lut_mat_off decodes to the trits");
    CHECK(ok_pad, "K1 padding rows are zero in the tiled container");
    CHECK(ok_bij, "K1 lut_mat_off is a bijection on [0, nblocks*Mpad)");
    CHECK(ok_unpack, "K1 lut_mat_unpack round-trip through the tiled layout");
}

/* ------------------------------------------------------------------ */
/* K2: kernel sweep vs int64 oracle (incl. mismatched kernel R)       */
/* ------------------------------------------------------------------ */
static void test_kernels(void) {
    static const Shape sh[] = {
        {1, 37}, {63, 64}, {64, 13}, {127, 127}, {128, 129}, {129, 130},
        {255, 257}, {256, 256}, {257, 259}, {511, 513}, {1024, 1024},
    };
    const int nsh = (int)(sizeof(sh) / sizeof(sh[0]));
    int ok_auto = 1, ok_r = 1, ok_pf = 1, ok_16 = 1, ok_bw = 1, ok_sc = 1, ok_ws = 1;
    for (int si = 0; si < nsh; ++si) {
        const int M = sh[si].M, K = sh[si].K;
        int8_t *trits = (int8_t *)malloc((size_t)M * (size_t)K);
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
        int32_t *ref = (int32_t *)malloc(sizeof(int32_t) * (size_t)M);
        int32_t *y = (int32_t *)malloc(sizeof(int32_t) * (size_t)M);
        for (int r = 0; r < M; ++r) {
            int64_t a = 0;
            for (int k = 0; k < K; ++k) a += (int64_t)trits[(size_t)r * K + k] * (int64_t)x[k];
            ref[r] = (int32_t)a;
        }
        lut_mat_t L;
        memset(&L, 0, sizeof(L));
        lut_mat_build_tiled(&L, trits, M, K);
        memset(y, 0, sizeof(int32_t) * (size_t)M);
        lut_mm_ref(&L, x, y);
        if (memcmp(y, ref, sizeof(int32_t) * (size_t)M) != 0) ok_sc = 0;
        memset(y, 0, sizeof(int32_t) * (size_t)M);
        lut_mm_lut_scalar(&L, x, y);
        if (memcmp(y, ref, sizeof(int32_t) * (size_t)M) != 0) ok_sc = 0;
#define K2(fn, okvar) do { \
            memset(y, 0, sizeof(int32_t) * (size_t)M); \
            fn(&L, x, y); \
            if (memcmp(y, ref, sizeof(int32_t) * (size_t)M) != 0) okvar = 0; \
        } while (0)
        K2(lut_mm_vbmi, ok_auto);
        K2(lut_mm_vbmi16, ok_16);
        K2(lut_mm_vbmi_r64, ok_r);
        K2(lut_mm_vbmi_r128, ok_r);
        K2(lut_mm_vbmi_r256, ok_r);
        K2(lut_mm_vbmi_u2_r256, ok_r);
        K2(lut_mm_vbmi_u4_r256, ok_r);
        K2(lut_mm_vbmi_u6_r256, ok_r);
        K2(lut_mm_vbmi_pf_r256, ok_pf);
        K2(lut_mm_vbmi_u4pf_r256, ok_pf);
        K2(lut_mm_vbmi_pfblk_r256, ok_pf);
        K2(lut_mm_vbmi_pf_r128, ok_pf);
        K2(lut_mm_vbmi_pf_r64, ok_pf);
        K2(lut_mm_vbmi16_r64, ok_16);
        K2(lut_mm_vbmi16_r128, ok_16);
        K2(lut_mm_vbmi16_r256, ok_16);
        K2(lut_mm_avx512, ok_bw);
        K2(lut_mm_avx512_r64, ok_bw);
        K2(lut_mm_avx512_r128, ok_bw);
        K2(lut_mm_avx512_r256, ok_bw);
        {
            lut_mm_ws_t ws;
            lut_mm_ws_init(&ws);
            lut_mm_ws_reserve(&ws, M, K, 1);
            K2(lut_mm_vbmi, ok_ws);
            lut_mm_vbmi_ws(&L, x, y, &ws);
            if (memcmp(y, ref, sizeof(int32_t) * (size_t)M) != 0) ok_ws = 0;
            memset(y, 0, sizeof(int32_t) * (size_t)M);
            lut_mm_avx512_ws(&L, x, y, &ws);
            if (memcmp(y, ref, sizeof(int32_t) * (size_t)M) != 0) ok_bw = 0;
            memset(y, 0, sizeof(int32_t) * (size_t)M);
            lut_mm_auto(&L, NULL, x, y);
            if (memcmp(y, ref, sizeof(int32_t) * (size_t)M) != 0) ok_ws = 0;
            memset(y, 0, sizeof(int32_t) * (size_t)M);
            lut_mm_auto_ws(&L, NULL, x, y, &ws);
            if (memcmp(y, ref, sizeof(int32_t) * (size_t)M) != 0) ok_ws = 0;
            lut_mm_ws_free(&ws);
        }
#undef K2
        lut_mat_free(&L);
        free(trits); free(x); free(ref); free(y);
    }
    CHECK(ok_sc, "K2 lut_mm_ref / lut_mm_lut_scalar == int64 oracle (11 shapes)");
    CHECK(ok_auto, "K2 lut_mm_vbmi auto (tiled-only linear stream) == oracle");
    CHECK(ok_r, "K2 vbmi r64/r128/r256/u2/u4/u6 == oracle incl. mismatched layout R");
    CHECK(ok_pf, "K2 vbmi prefetch variants (pf/u4pf/pfblk/r128/r64) == oracle");
    CHECK(ok_16, "K2 vbmi16 (radix-16) auto/r64/r128/r256 == oracle");
    CHECK(ok_bw, "K2 VPERMI2W avx512 auto/r64/r128/r256/ws == oracle");
    CHECK(ok_ws, "K2 lut_mm_vbmi_ws / auto / auto_ws == oracle");
}

/* ------------------------------------------------------------------ */
/* K3: 4096x4096 single-buffer accounting (1.6016 b/w, 3.375 MB)      */
/* ------------------------------------------------------------------ */
static void test_4096(void) {
    const int M = 4096, K = 4096;
    int8_t *trits = (int8_t *)malloc((size_t)M * (size_t)K);
    for (size_t i = 0; i < (size_t)M * K; ++i)
        trits[i] = (int8_t)(((i * 2654435761u) >> 7) % 3 - 1);
    lut_mat_t L;
    memset(&L, 0, sizeof(L));
    int rc = lut_mat_build_tiled(&L, trits, M, K);
    const size_t nb = (size_t)((K + 4) / 5);              /* 820 */
    const size_t mpad = (size_t)((M + 255) / 256 * 256);  /* 4096 */
    const size_t packed = (size_t)L.nblocks * (size_t)L.Mpad;
    const size_t scales = (size_t)M * 4u;
    const size_t int8_bytes = (size_t)K * (size_t)M + 4u * (size_t)M;
    CHECK(rc == 0 && L.trows == 256, "K3 4096x4096 built with layout tile 256");
    CHECK(packed == nb * mpad && packed == 3358720u,
          "K3 packed container == nblocks*Mpad == 3,358,720 B (single buffer)");
    CHECK(packed + scales == 3375104u,
          "K3 container + f32 scales == 3,375,104 B == 3.375 MB");
    CHECK(int8_bytes == 16793600u
          && (int8_bytes * 1000u) / (packed + scales) == 4975u,
          "K3 4.98x smaller than dense int8 (16,793,600 B)");
    {
        const double bpw = 8.0 * (double)packed / ((double)M * (double)K);
        CHECK(bpw > 1.600 && bpw < 1.602, "K3 1.6016 bits/weight");
    }
    lut_mat_free(&L);
    free(trits);
}

/* ------------------------------------------------------------------ */
/* K4: runtime slot path, large N (trows 256) + partial block group   */
/* ------------------------------------------------------------------ */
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

static KernaLutSlot *find_slot(const KernaTensor *w) {
    for (int i = 0; i < g_kerna_lut_count; ++i)
        if (g_kerna_lut[i].src == w->d) return &g_kerna_lut[i];
    return NULL;
}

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
            for (int k = 0; k < K; ++k) acc += (int32_t)tj[k] * (int32_t)kerna_q8_round(xr[k] * inv);
            Y[(size_t)t * N + j] = ((float)acc * sx) * ws[j];
        }
    }
    free(trit); free(ws);
}

static void test_slot_large_n(KernaCtx *ctx) {
    const int T = 4, K = 70, N = 600;   /* N=600 -> R=4, trows 256; nb=14 (partial group) */
    int lut_on = kerna_lut_enabled();
    KernaTensor x = kerna_tensor_alloc(ctx, T, K);
    kerna_tensor_rand(&x, 141, 1.5f);
    KernaTensor w = kerna_tensor_alloc(ctx, K, N);
    KernaTensor y = kerna_tensor_alloc(ctx, T, N);
    fill_scaled_trits(&w, 0x1220);
    kerna_lut_matmul(ctx, &y, &x, &w);
    KernaLutSlot *sl = find_slot(&w);
    if (lut_on) {
        const size_t nb = (size_t)((K + 4) / 5), mpad = (size_t)((N + 255) / 256 * 256);
        CHECK(sl != NULL && sl->ready == 1 && sl->L.trows == 256,
              "K4 slot N=600,K=70: ready, trows == 256");
        CHECK(sl != NULL && sl->packed_bytes == nb * mpad,
              "K4 slot packed_bytes == nb*Mpad (partial block group nb=14)");
        if (sl != NULL && sl->ready) {
            float *ref = (float *)malloc(sizeof(float) * (size_t)T * N);
            ref_lut_e2e(x.d, T, K, w.d, N, ref);
            int same = 1;
            for (int i = 0; i < T * N; ++i) if (!(y.d[i] == ref[i])) { same = 0; break; }
            CHECK(same, "K4 slot result == scalar LUT reference bit-exact");
            free(ref);
        }
    } else {
        CHECK(sl == NULL || sl->ready == 0, "K4 lamp off: no LUT slot built");
    }
}

int main(void) {
    KernaCtx ctx;
    kerna_ctx_init(&ctx, 8u << 20);
    test_layout();
    test_kernels();
    test_4096();
    test_slot_large_n(&ctx);
    printf("V122_TESTS=%d\n", g_tests);
    printf("V122_FAILS=%d\n", g_fails);
    if (g_fails == 0) printf("V122_TESTS_PASS\n");
    kerna_ctx_free(&ctx);
    return g_fails == 0 ? 0 : 1;
}
