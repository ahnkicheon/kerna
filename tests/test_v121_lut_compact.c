/* v1.21.0 regression test: KERNA_LUT_COMPACT=1 (no tiled mirror `wt`) +
 * thread-aware token gate (default T <= max(7, 4*nth)).
 *
 * Pure C11 (compiles runtime/kerna.h directly, which pulls in
 * runtime/kerna_lut_mm.h).
 *
 *   C1  compact container: KERNA_LUT_COMPACT=1 -> lut_mat_build_tiled leaves
 *       wt == NULL / wt_trows == 0 (packed bytes = nblocks*Mpad, 1.600 b/w);
 *       lut_mm_vbmi / lut_mm_vbmi_ws on the block-major compact container ==
 *       int64 oracle (lut_mm_ref) on 5 shapes (odd M/K tails, multi-tile);
 *       tiled and compact containers give identical int32 results
 *   C2  compact large-stream path: 1024 x 8192 (packed stream 1.68 MB > 1 MiB
 *       L2 gate -> pf_r256 block-major prefetch kernel with wt == NULL) ==
 *       oracle; tiled and compact identical
 *   C3  Kerna slot path with KERNA_LUT_COMPACT=1: 512x512 T=6 -> slot->L.wt
 *       == NULL, packed_bytes == nb*Mpad (half of the tiled nb*Mpad*2),
 *       output == scalar LUT reference bit-exact == tiled-mode output
 *   C4  token gate kerna_lut_use(T, 1024, 1024, nth): default boundaries
 *       1T: T<=7, 2T: T<=8, 4T: T<=16 (measured); ragged int8 edge clause
 *       (M%8 >= 5 with fewer 8-row blocks than threads -> LUT: 4T T=21..23
 *       LUT, 4T T=18/24 int8, 2T T=22 int8); KERNA_LUT_MAX_T=N forces a
 *       fixed limit for every nth (N=6 -> T=7 int8; 0 -> T=64 LUT)
 *   C5  boundary through the real call (kerna_lut_matmul): with the ctx thread
 *       count from KERNA_THREADS (1 -> T=7 LUT / T=8 int8; 4 -> T=16 LUT /
 *       T=17 int8 / T=22 LUT ragged clause): LUT side == scalar LUT reference
 *       bit-exact, int8 side == scalar int8 reference bit-exact
 *
 * Prints V121_TESTS=<n> V121_FAILS=<n> and V121_TESTS_PASS.
 * Runs in the same env modes as test_v120_lut_mm.c (default / KERNA_LUT_MM=0 /
 * KERNA_SIMD=scalar / KERNA_THREADS=1 / KERNA_LUT_MM=off / KERNA_NO_PTHREAD).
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

static uint32_t u32rand_state = 0x12345678u;
static uint32_t u32rand(void) {
    uint32_t s = u32rand_state;
    s ^= s << 13; s ^= s >> 17; s ^= s << 5;
    u32rand_state = s;
    return s;
}

static int buf_equal_exact(const float *a, const float *b, int n) {
    for (int i = 0; i < n; ++i) if (!(a[i] == b[i])) return 0;
    return 1;
}

/* scalar LUT reference (same convention as tests/test_v120_lut_mm.c) */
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

/* ------------------------------------------------------------------ */
/* C1: compact container + kernel sweep vs int64 oracle               */
/* ------------------------------------------------------------------ */
typedef struct { int M, K; } Shape;
static const Shape k_cshapes[] = {
    {1, 37}, {63, 64}, {129, 130}, {257, 259}, {511, 513}, {1024, 1024},
};
#define N_CSHAPES ((int)(sizeof(k_cshapes) / sizeof(k_cshapes[0])))

static void test_compact_kernels(void) {
    int ok_null = 1, ok_exact = 1, ok_same = 1, ok_tiled = 1;
    for (int si = 0; si < N_CSHAPES; ++si) {
        const int M = k_cshapes[si].M, K = k_cshapes[si].K;
        int8_t *trits = (int8_t *)malloc((size_t)M * (size_t)K);
        for (int i = 0; i < M * K; ++i) {
            uint32_t r = u32rand() % 3;
            trits[i] = (int8_t)(r == 0 ? 0 : (r == 1 ? 1 : -1));
        }
        int8_t *x = (int8_t *)malloc((size_t)K);
        for (int k = 0; k < K; ++k) x[k] = (int8_t)((int)(u32rand() % 255) - 127);
        if (K > 2) { x[0] = -127; x[1] = 127; x[2] = 0; }
        int32_t *ref = (int32_t *)malloc(sizeof(int32_t) * (size_t)M);
        int32_t *y = (int32_t *)malloc(sizeof(int32_t) * (size_t)M);
        int32_t *yt = (int32_t *)malloc(sizeof(int32_t) * (size_t)M);
        lut_mat_t Lc, Lt;
        memset(&Lc, 0, sizeof(Lc)); memset(&Lt, 0, sizeof(Lt));
        /* oracle: plain int64 loop over the trits */
        for (int r = 0; r < M; ++r) {
            int64_t acc = 0;
            for (int k = 0; k < K; ++k) acc += (int64_t)trits[(size_t)r * K + k] * (int64_t)x[k];
            ref[r] = (int32_t)acc;
        }
        /* compact build (env set) */
        setenv("KERNA_LUT_COMPACT", "1", 1);
        if (lut_mat_build_tiled(&Lc, trits, M, K) != 0) ok_null = 0;
        if (Lc.wt != NULL || Lc.wt_trows != 0) ok_null = 0;
        /* tiled build (env unset) */
        unsetenv("KERNA_LUT_COMPACT");
        if (lut_mat_build_tiled(&Lt, trits, M, K) != 0) ok_tiled = 0;
        if (Lt.wt == NULL || Lt.wt_trows == 0) ok_tiled = 0;

        /* kernels on the compact container (wt == NULL -> block-major w) */
        lut_mm_vbmi(&Lc, x, y);
        if (memcmp(y, ref, sizeof(int32_t) * (size_t)M) != 0) ok_exact = 0;
        lut_mm_ws_t ws; lut_mm_ws_init(&ws);
        memset(y, 0, sizeof(int32_t) * (size_t)M);
        lut_mm_vbmi_ws(&Lc, x, y, &ws);
        if (memcmp(y, ref, sizeof(int32_t) * (size_t)M) != 0) ok_exact = 0;
        lut_mm_ws_free(&ws);
        /* tiled container -> identical result */
        lut_mm_vbmi(&Lt, x, yt);
        if (memcmp(y, yt, sizeof(int32_t) * (size_t)M) != 0) ok_same = 0;

        lut_mat_free(&Lc); lut_mat_free(&Lt);
        free(trits); free(x); free(ref); free(y); free(yt);
    }
    CHECK(ok_null, "C1 KERNA_LUT_COMPACT=1: lut_mat_build_tiled leaves wt == NULL / wt_trows == 0");
    CHECK(ok_tiled, "C1 default build still allocates the tiled mirror wt");
    CHECK(ok_exact, "C1 compact (block-major) vbmi / vbmi_ws == int64 oracle on 6 shapes");
    CHECK(ok_same, "C1 compact and tiled containers give identical int32 results");
}

/* ------------------------------------------------------------------ */
/* C2: compact large-stream path (stream > 1 MiB -> pf_r256, wt NULL)  */
/* ------------------------------------------------------------------ */
static void test_compact_large_stream(void) {
    const int M = 1024, K = 8192;      /* nb=1639, nchunks=16 -> stream 1.68 MB */
    int8_t *trits = (int8_t *)malloc((size_t)M * (size_t)K);
    for (size_t i = 0; i < (size_t)M * K; ++i) {
        uint32_t r = u32rand() % 3;
        trits[i] = (int8_t)(r == 0 ? 0 : (r == 1 ? 1 : -1));
    }
    int8_t *x = (int8_t *)malloc((size_t)K);
    for (int k = 0; k < K; ++k) x[k] = (int8_t)((int)(u32rand() % 255) - 127);
    int32_t *y = (int32_t *)malloc(sizeof(int32_t) * (size_t)M);
    int32_t *yt = (int32_t *)malloc(sizeof(int32_t) * (size_t)M);
    const size_t stream = (size_t)((K + 4) / 5) * (size_t)(M / 64) * 64u;
    CHECK(stream > (size_t)LUT_L2_BYTES, "C2 1024x8192 packed stream exceeds the 1 MiB L2 gate");
    lut_mat_t Lc, Lt;
    memset(&Lc, 0, sizeof(Lc)); memset(&Lt, 0, sizeof(Lt));
    setenv("KERNA_LUT_COMPACT", "1", 1);
    int rc_c = lut_mat_build_tiled(&Lc, trits, M, K);
    unsetenv("KERNA_LUT_COMPACT");
    int rc_t = lut_mat_build_tiled(&Lt, trits, M, K);
    CHECK(rc_c == 0 && rc_t == 0 && Lc.wt == NULL && Lt.wt != NULL,
          "C2 compact 1024x8192 built without wt (tiled build has wt)");
    if (rc_c == 0 && rc_t == 0) {
        /* compact: auto -> pf_r256 (wt == NULL, stream > L2) */
        lut_mm_vbmi(&Lc, x, y);
        lut_mm_vbmi(&Lt, x, yt);
        /* oracle: spot-check 64 rows with int64 loop */
        int ok = 1;
        for (int r = 0; r < M; r += 16) {
            int64_t acc = 0;
            for (int k = 0; k < K; ++k) acc += (int64_t)trits[(size_t)r * K + k] * (int64_t)x[k];
            if (y[r] != (int32_t)acc) ok = 0;
        }
        CHECK(ok, "C2 compact large-stream (pf_r256, wt NULL) == int64 oracle");
        CHECK(memcmp(y, yt, sizeof(int32_t) * (size_t)M) == 0,
              "C2 compact large-stream == tiled large-stream result");
    }
    lut_mat_free(&Lc); lut_mat_free(&Lt);
    free(trits); free(x); free(y); free(yt);
}

/* ------------------------------------------------------------------ */
/* C3: Kerna slot path in compact mode                                 */
/* ------------------------------------------------------------------ */
static KernaLutSlot *find_slot(const KernaTensor *w) {
    for (int i = 0; i < g_kerna_lut_count; ++i)
        if (g_kerna_lut[i].src == w->d) return &g_kerna_lut[i];
    return NULL;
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

static void test_slot_compact(KernaCtx *ctx) {
    const int T = 6, K = 512, N = 512;
    const size_t nb = (size_t)((K + 4) / 5), mpad = (size_t)((N + 255) / 256 * 256);
    int lut_on = kerna_lut_enabled();
    KernaTensor x = kerna_tensor_alloc(ctx, T, K);
    kerna_tensor_rand(&x, 121, 1.5f);
    float *ref = (float *)malloc(sizeof(float) * (size_t)T * N);

    /* 1) compact: KERNA_LUT_COMPACT=1 during the first call (build time) */
    size_t mk = kerna_arena_save(&ctx->arena);
    KernaTensor w1 = kerna_tensor_alloc(ctx, K, N);
    KernaTensor yc = kerna_tensor_alloc(ctx, T, N);
    fill_scaled_trits(&w1, 0xC1C1);
    setenv("KERNA_LUT_COMPACT", "1", 1);
    kerna_lut_matmul(ctx, &yc, &x, &w1);
    unsetenv("KERNA_LUT_COMPACT");
    KernaLutSlot *s1 = find_slot(&w1);
    if (lut_on) ref_lut_e2e(x.d, T, K, w1.d, N, ref); else ref_i8_e2e(x.d, T, K, w1.d, N, ref);
    if (lut_on) {
        CHECK(s1 != NULL && s1->ready == 1 && s1->L.wt == NULL && s1->L.wt_trows == 0,
              "C3 compact slot built: ready, wt == NULL");
        CHECK(s1 != NULL && s1->packed_bytes == nb * mpad,
              "C3 compact slot packed_bytes == nb*Mpad (1.600 b/w, no mirror)");
    }
    CHECK(buf_equal_exact(yc.d, ref, T * N),
          lut_on ? "C3 compact slot result == scalar LUT reference bit-exact"
                 : "C3 lamp off: compact run == scalar int8 reference bit-exact");
    kerna_arena_restore(&ctx->arena, mk);

    /* 2) default (tiled): same arena address, distinct weight -> fp rebuild */
    KernaTensor w2 = kerna_tensor_alloc(ctx, K, N);
    KernaTensor yt = kerna_tensor_alloc(ctx, T, N);
    fill_scaled_trits(&w2, 0xC2C2);
    kerna_lut_matmul(ctx, &yt, &x, &w2);
    KernaLutSlot *s2 = find_slot(&w2);
    if (lut_on) ref_lut_e2e(x.d, T, K, w2.d, N, ref); else ref_i8_e2e(x.d, T, K, w2.d, N, ref);
    if (lut_on) {
        CHECK(s2 != NULL && s2->ready == 1 && s2->L.wt != NULL,
              "C3 default slot built with the tiled mirror wt");
        CHECK(s2 != NULL && s2->packed_bytes == nb * mpad * 2,
              "C3 default slot packed_bytes == nb*Mpad*2 (w + wt)");
    }
    CHECK(buf_equal_exact(yt.d, ref, T * N),
          lut_on ? "C3 tiled slot result == scalar LUT reference bit-exact"
                 : "C3 lamp off: tiled run == scalar int8 reference bit-exact");
    kerna_arena_restore(&ctx->arena, mk);

    /* 3) identical weights, one compact slot + one tiled slot (distinct
     *    arena addresses -> two registry slots) -> bit-identical output */
    KernaTensor wA = kerna_tensor_alloc(ctx, K, N);
    KernaTensor wB = kerna_tensor_alloc(ctx, K, N);
    KernaTensor yA = kerna_tensor_alloc(ctx, T, N);
    KernaTensor yB = kerna_tensor_alloc(ctx, T, N);
    fill_scaled_trits(&wA, 0xC3C3);
    fill_scaled_trits(&wB, 0xC3C3);
    setenv("KERNA_LUT_COMPACT", "1", 1);
    kerna_lut_matmul(ctx, &yA, &x, &wA);
    unsetenv("KERNA_LUT_COMPACT");
    kerna_lut_matmul(ctx, &yB, &x, &wB);
    CHECK(buf_equal_exact(yA.d, yB.d, T * N),
          "C3 same weight: compact slot output == tiled slot output bit-exact");
    kerna_arena_restore(&ctx->arena, mk);
    free(ref);
}

/* ------------------------------------------------------------------ */
/* C4: token gate boundaries (kerna_lut_use explicit nth)              */
/* ------------------------------------------------------------------ */
static void test_gate(void) {
    const int N = 1024, K = 1024;
    int on = kerna_lut_enabled() && kerna_simd_enabled()
             && lut_mm_auto_pick(N, K) != LUT_MM_PATH_DENSE
             && lut_mm_auto_pick(N, K) != LUT_MM_PATH_SCALAR;
    if (!on) {
        CHECK(kerna_lut_use(1, N, K, 4) == 0, "C4 lamp off: kerna_lut_use() == 0");
        return;
    }
#if KERNA_HAS_AVX512_VNNI
    if (kerna_lut_use(1, N, K, 4)) {   /* LUT active and the VNNI gate applies */
        int ok1 = 1, ok2 = 1, ok4 = 1;
        for (int T = 1; T <= 7; ++T) if (!kerna_lut_use(T, N, K, 1)) ok1 = 0;
        if (kerna_lut_use(8, N, K, 1)) ok1 = 0;
        for (int T = 1; T <= 8; ++T) if (!kerna_lut_use(T, N, K, 2)) ok2 = 0;
        if (kerna_lut_use(9, N, K, 2)) ok2 = 0;
        for (int T = 1; T <= 16; ++T) if (!kerna_lut_use(T, N, K, 4)) ok4 = 0;
        if (kerna_lut_use(17, N, K, 4)) ok4 = 0;
        CHECK(ok1, "C4 default gate 1T: LUT for T<=7, int8 for T=8");
        CHECK(ok2, "C4 default gate 2T: LUT for T<=8, int8 for T=9");
        CHECK(ok4, "C4 default gate 4T: LUT for T<=16, int8 for T=17");
        CHECK(kerna_lut_use(21, N, K, 4) == 1 && kerna_lut_use(22, N, K, 4) == 1
              && kerna_lut_use(23, N, K, 4) == 1,
              "C4 ragged int8 edge clause 4T: T=21..23 (T%8>=5, 3 blocks < 4 threads) -> LUT");
        CHECK(kerna_lut_use(18, N, K, 4) == 0 && kerna_lut_use(20, N, K, 4) == 0
              && kerna_lut_use(24, N, K, 4) == 0 && kerna_lut_use(29, N, K, 4) == 0,
              "C4 ragged clause off: 4T T=18/20/24/29 stay int8 (4 blocks not < 4 threads)");
        CHECK(kerna_lut_use(22, N, K, 2) == 0 && kerna_lut_use(22, N, K, 1) == 0,
              "C4 ragged clause off at 1T/2T (3 blocks not < nth)");
        setenv("KERNA_LUT_MAX_T", "6", 1);
        CHECK(kerna_lut_use(6, N, K, 4) == 1 && kerna_lut_use(7, N, K, 4) == 0
              && kerna_lut_use(22, N, K, 4) == 0,
              "C4 KERNA_LUT_MAX_T=6 forces a fixed limit for every nth (no ragged clause)");
        setenv("KERNA_LUT_MAX_T", "0", 1);
        CHECK(kerna_lut_use(64, N, K, 4) == 1, "C4 KERNA_LUT_MAX_T=0 lifts the gate (T=64 LUT)");
        unsetenv("KERNA_LUT_MAX_T");
    }
#else
    CHECK(kerna_lut_use(64, N, K, 4) == 1 || !kerna_lut_enabled(),
          "C4 no VNNI compiled: no token gate applied");
#endif
}

/* ------------------------------------------------------------------ */
/* C5: boundary through the real call (ctx thread count)               */
/* ------------------------------------------------------------------ */
static void test_gate_call(KernaCtx *ctx, int threads) {
    int N = 1024, K = 1024;
    int on = kerna_lut_enabled() && kerna_simd_enabled()
             && lut_mm_auto_pick(N, K) != LUT_MM_PATH_DENSE
             && lut_mm_auto_pick(N, K) != LUT_MM_PATH_SCALAR;
#if KERNA_HAS_AVX512_VNNI
    int gate_on = on && kerna_lut_use(1, N, K, threads);
#else
    int gate_on = 0;
#endif
    if (!gate_on) return;
    int t_lut = 0, t_i8 = 0;
    if (threads == 1) { t_lut = 7; t_i8 = 8; }
    else if (threads == 4) { t_lut = 16; t_i8 = 17; }
    else return;
    int Tmax = (threads == 4) ? 22 : t_i8;
    KernaTensor x = kerna_tensor_alloc(ctx, Tmax, K);
    KernaTensor w = kerna_tensor_alloc(ctx, K, N);
    kerna_tensor_rand(&x, 131, 1.5f);
    {   /* ternary weight */
        u32rand_state = 0x5171u;
        for (int j = 0; j < N; ++j) {
            float s = 0.5f;
            for (int k = 0; k < K; ++k) {
                uint32_t r = u32rand() % 3;
                w.d[(size_t)k * N + j] = s * (float)(r == 0 ? 0 : (r == 1 ? 1 : -1));
            }
        }
    }
    KernaTensor yl = kerna_tensor_alloc(ctx, t_lut, N);
    KernaTensor xt = {x.d, t_lut, K, t_lut * K};
    kerna_lut_matmul(ctx, &yl, &xt, &w);   /* gate_on and work >> 2M -> pooled */
    float *refl = (float *)malloc(sizeof(float) * (size_t)t_lut * N);
    ref_lut_e2e(x.d, t_lut, K, w.d, N, refl);
    CHECK(buf_equal_exact(yl.d, refl, t_lut * N),
          threads == 1 ? "C5 1T T=7 takes the LUT path (== scalar LUT ref bit-exact)"
                       : "C5 4T T=16 takes the LUT path (== scalar LUT ref bit-exact)");

    KernaTensor yi = kerna_tensor_alloc(ctx, t_i8, N);
    KernaTensor xti = {x.d, t_i8, K, t_i8 * K};
    kerna_lut_matmul(ctx, &yi, &xti, &w);
    float *refi = (float *)malloc(sizeof(float) * (size_t)t_i8 * N);
    ref_i8_e2e(x.d, t_i8, K, w.d, N, refi);
    CHECK(buf_equal_exact(yi.d, refi, t_i8 * N),
          threads == 1 ? "C5 1T T=8 takes the int8 path (== scalar int8 ref bit-exact)"
                       : "C5 4T T=17 takes the int8 path (== scalar int8 ref bit-exact)");
    if (threads == 4) {
        /* ragged clause through the real call: 4T T=22 -> LUT */
        const int t_rag = 22;
        KernaTensor xr = {x.d, t_rag, K, t_rag * K};
        KernaTensor yr = kerna_tensor_alloc(ctx, t_rag, N);
        kerna_lut_matmul(ctx, &yr, &xr, &w);
        float *refr = (float *)malloc(sizeof(float) * (size_t)t_rag * N);
        ref_lut_e2e(x.d, t_rag, K, w.d, N, refr);
        CHECK(buf_equal_exact(yr.d, refr, t_rag * N),
              "C5 4T T=22 ragged clause takes the LUT path (== scalar LUT ref bit-exact)");
        free(refr);
    }
    free(refl); free(refi);
}

int main(void) {
    KernaCtx ctx;
    kerna_ctx_init(&ctx, 64u << 20);
    test_compact_kernels();
    test_compact_large_stream();
    test_slot_compact(&ctx);
    test_gate();
    test_gate_call(&ctx, ctx.threads);
    printf("V121_TESTS=%d\n", g_tests);
    printf("V121_FAILS=%d\n", g_fails);
    if (g_fails == 0) printf("V121_TESTS_PASS\n");
    kerna_ctx_free(&ctx);
    return g_fails == 0 ? 0 : 1;
}
