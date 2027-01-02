/* Kerna v1.48.0 test: Muon NS5 Newton-Schulz helper (runtime/kerna_muon.h)
 * + 2DSD Shared-KV Looped-Pass Slot helper (runtime/kerna_2dsd_kv.h).
 *
 *   D1  Muon tables / guards: NS5 coefficients a=3.4445 b=-4.7750 c=2.0315,
 *       version 14800, scratch-floats formula 3*p*q + 2*p*p, invalid-arg
 *       guards -> -1.
 *   D2  NS5 correctness: 10 fixtures (64x64, 32x64, 64x32, 128x128, 256x64,
 *       16x16, 48x32, 8x64, 1x64, 64x8) vs an independent float64 reference
 *       of the same R65 sequence (rel L2 < 1e-4), fp64 orthogonality check
 *       ||U U^T - I||_RMS / MAX of the output (vs the raw normalised G), zero
 *       matrix -> finite zeros.
 *   D3  SIMD == scalar bit-exactness: default (AVX-512 on this host) ==
 *       KERNA_SIMD=scalar == KERNA_SIMD=avx2, 0 differing bits over fixtures
 *       incl. odd tails (48x32, 100x36, 8x64, 64x8); checksum printed.
 *   D4  4T pool == 1T bit-exact (kerna_muon_ns5_pool over ctx->pool), arena
 *       delta 0, canary guard words untouched.
 *   D5  R65 wd_scale helpers: shrink_ratio == wd*||W||/||U||, wd_for_shrink
 *       reaches the target ratio, wd_refine reproduces the R65 calibration
 *       step (wd 0.0191597, r 0.0254351 -> 0.0254263), linearity, NS5 FLOPs
 *       accounting 64x64 5 steps = 7,864,320 (12 matrices / 2048 tokens =
 *       46,080 vs R65 46,201 incl. momentum+other params).
 *   D6  Paired benchmark (interleaved same-process pairs, 1T, 64x64, skipped
 *       when V148_QUICK=1): kerna_muon_ns5_f32 vs a naive scalar NS5 with
 *       the same operation order -> median us, pair wins, 0 parity diffs.
 *
 *   Q1  2DSD byte accounting == R64 Part 3: L=32/128/512/2048 (+16 generated,
 *       d=32, fp16): shared 6,144/18,432/67,584/264,192 B, separate K=4
 *       24,576/73,728/270,336/1,056,768 B, saved ratio 0.75, stage overhead
 *       +gamma tokens (+512 B at 2064 tokens).
 *   Q2  2DSD cache mechanics + deterministic commit/rollback indices: init /
 *       prefill / stage / plan / commit guards; plan cases (partial mismatch,
 *       all accepted, mismatch at 0, mismatch at gamma-1) exact indices;
 *       counters; staged KV lives in the same single cache buffer.
 *   Q3  100% greedy parity self-test across L=32..2048 (4 contexts x 3 seeds,
 *       16 generated tokens each = 192 tokens) with a deterministic read-once
 *       KV looped toy model (d=32, K=4, gamma=4): baseline deep-pass greedy
 *       vs 2DSD draft/verify with the helper -> 0 mismatches, both accepts
 *       and rollbacks exercised, deterministic replay identical.
 *   Q4  2DSD arena delta 0 (KernaCtx active) + canary guard words.
 *
 * Build: -std=c11 -O2 -march=native -ffp-contract=off -pthread -lm (strict
 * IEEE evaluation order is required for scalar == SIMD bit-exactness and the
 * parity/benchmark byte comparison).  Prints V148_* keys and
 * V148_MUON_2DSD_TESTS_PASS.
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

#if defined(__clang__)
#define V148_NOVEC _Pragma("clang loop vectorize(disable) interleave(disable) unroll(disable)")
#else
#define V148_NOVEC
#endif

static uint32_t rs = 0x1480C0DEu;
static uint32_t ur(void) { rs ^= rs << 13; rs ^= rs >> 17; rs ^= rs << 5; return rs; }
static float frand_r(float lo, float hi) {
    return lo + (hi - lo) * ((float)(ur() % 20001u) * 1e-4f);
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
static void force_env(const char *v) {
    if (v) setenv("KERNA_SIMD", v, 1); else unsetenv("KERNA_SIMD");
    g_kerna_simd_mode = -1;
    kerna_dispatch_reset();
}
static uint64_t fnv1a_floats(const float *x, size_t n) {
    uint64_t h = 1469598103934665603ULL;
    const unsigned char *b = (const unsigned char *)x;
    for (size_t i = 0; i < n * 4u; i++) { h ^= (uint64_t)b[i]; h *= 1099511628211ULL; }
    return h;
}
static int finite_f(float x) {
    uint32_t u; memcpy(&u, &x, sizeof(u));
    return ((u >> 23) & 0xFFu) != 0xFFu;
}

/* RNG for the Muon fixtures: gaussian-ish sum of uniforms. */
static float mu_rand(void) {
    return frand_r(-1.0f, 1.0f) + frand_r(-1.0f, 1.0f) + 0.5f * frand_r(-1.0f, 1.0f);
}

/* ========================================================================= */
/* MUON NS5                                                                   */
/* ========================================================================= */

/* Independent float64 reference of the R65 NS5 sequence (same op order). */
static void ref_ns5_f64(const float *G, int m, int n, double *out)
{
    const int p = (m < n) ? m : n, q = (m < n) ? n : m;
    double *X = (double *)malloc(sizeof(double) * (size_t)p * (size_t)q);
    double *A = (double *)malloc(sizeof(double) * (size_t)p * (size_t)p);
    double *B = (double *)malloc(sizeof(double) * (size_t)p * (size_t)p);
    double *Y = (double *)malloc(sizeof(double) * (size_t)p * (size_t)q);
    double ss = 0.0;
    for (int r = 0; r < p; r++) for (int c = 0; c < q; c++) {
        const double g = (m <= n) ? (double)G[(size_t)r * n + c]
                                  : (double)G[(size_t)c * n + r];
        X[(size_t)r * q + c] = g;
        ss += g * g;
    }
    const double den = sqrt(ss) + 1e-7;
    for (size_t i = 0; i < (size_t)p * q; i++) X[i] /= den;
    for (int st = 0; st < 5; st++) {
        for (int i = 0; i < p; i++) for (int j = 0; j < p; j++) {
            double s = 0.0;
            for (int k = 0; k < q; k++) s += X[(size_t)i * q + k] * X[(size_t)j * q + k];
            A[(size_t)i * p + j] = s;
        }
        for (int i = 0; i < p; i++) for (int j = 0; j < p; j++) {
            double s = 0.0;
            for (int k = 0; k < p; k++) s += A[(size_t)i * p + k] * A[(size_t)k * p + j];
            B[(size_t)i * p + j] = -4.7750 * A[(size_t)i * p + j] + 2.0315 * s;
        }
        for (int i = 0; i < p; i++) for (int j = 0; j < q; j++) {
            double s = 0.0;
            for (int k = 0; k < p; k++) s += B[(size_t)i * p + k] * X[(size_t)k * q + j];
            Y[(size_t)i * q + j] = s;
        }
        for (size_t i = 0; i < (size_t)p * q; i++) X[i] = 3.4445 * X[i] + Y[i];
    }
    if (m <= n) {
        for (size_t i = 0; i < (size_t)m * n; i++) out[i] = X[i];
    } else {
        for (int r = 0; r < p; r++) for (int c = 0; c < q; c++)
            out[(size_t)c * n + r] = X[(size_t)r * q + c];
    }
    free(X); free(A); free(B); free(Y);
}

/* Orthogonality of an m x n matrix M (rows p <= cols q orientation):
 * residual E = W W^T - I_p where W = M (m<=n) or M^T (m>n);
 * returns rms = sqrt(mean(E^2)) and mx = max|E| computed in double. */
static void orth_stats_f32(const float *M, int m, int n, double *rms, double *mx,
                           double *fro_out)
{
    const int p = (m < n) ? m : n, q = (m < n) ? n : m;
    double ss = 0.0;
    for (int i = 0; i < m * n; i++) { double v = (double)M[i]; ss += v * v; }
    fro_out[0] = sqrt(ss);
    double e2 = 0.0, emax = 0.0;
    for (int i = 0; i < p; i++) for (int j = 0; j < p; j++) {
        double s = 0.0;
        for (int k = 0; k < q; k++) {
            const double a = (m <= n) ? (double)M[(size_t)i * n + k] : (double)M[(size_t)k * n + i];
            const double b = (m <= n) ? (double)M[(size_t)j * n + k] : (double)M[(size_t)k * n + j];
            s += a * b;
        }
        const double e = s - (i == j ? 1.0 : 0.0);
        e2 += e * e;
        if (fabs(e) > emax) emax = fabs(e);
    }
    *rms = sqrt(e2 / (double)((size_t)p * (size_t)p));
    *mx = emax;
}

/* Same orthogonality statistic for the float64 reference output. */
static void orth_stats_f64(const double *M, int m, int n, double *rms, double *mx)
{
    const int p = (m < n) ? m : n, q = (m < n) ? n : m;
    double e2 = 0.0, emax = 0.0;
    for (int i = 0; i < p; i++) for (int j = 0; j < p; j++) {
        double s = 0.0;
        for (int k = 0; k < q; k++) {
            const double a = (m <= n) ? M[(size_t)i * n + k] : M[(size_t)k * n + i];
            const double b = (m <= n) ? M[(size_t)j * n + k] : M[(size_t)k * n + j];
            s += a * b;
        }
        const double e = s - (i == j ? 1.0 : 0.0);
        e2 += e * e;
        if (fabs(e) > emax) emax = fabs(e);
    }
    *rms = sqrt(e2 / (double)((size_t)p * (size_t)p));
    *mx = emax;
}

/* ---------------- D1: tables + guards ------------------------------------ */
static void run_d1_tables(void)
{
    const int ver = kerna_muon_version();
    const int coef_ok = (kerna_muon_ns5_coef[0] == 3.4445f
                         && kerna_muon_ns5_coef[1] == -4.7750f
                         && kerna_muon_ns5_coef[2] == 2.0315f);
    const size_t sq = kerna_muon_ns5_scratch_floats(64, 64);      /* 3*4096 + 2*4096 */
    const size_t rect = kerna_muon_ns5_scratch_floats(32, 64);    /* 3*2048 + 2*1024 */
    const size_t rect2 = kerna_muon_ns5_scratch_floats(64, 32);   /* same as 32x64 */
    const size_t big = kerna_muon_ns5_scratch_floats(128, 128);
    const int inv_ok = (kerna_muon_ns5_scratch_floats(0, 64) == 0
                        && kerna_muon_ns5_scratch_floats(64, -1) == 0
                        && kerna_muon_ns5_scratch_floats(-3, -3) == 0);
    float dummy[16] = {0};
    float scratch[256];
    const int guard_ok = (kerna_muon_ns5_f32(NULL, 4, 4, scratch) == -1
                          && kerna_muon_ns5_f32(dummy, 4, 4, NULL) == -1
                          && kerna_muon_ns5_f32(dummy, 0, 4, scratch) == -1
                          && kerna_muon_ns5_f32(dummy, 4, 0, scratch) == -1
                          && kerna_muon_ns5_f32(dummy, -4, 4, scratch) == -1
                          && kerna_muon_ns5_pool(NULL, NULL, 4, 4, scratch) == -1
                          && kerna_muon_ns5_pool(NULL, dummy, 4, 4, NULL) == -1);
    CHECK(ver == 14800, "D1 muon version 14800");
    CHECK(coef_ok == 1, "D1 NS5 coefficients a=3.4445 b=-4.7750 c=2.0315");
    CHECK(sq == 20480 && rect == 8192 && rect2 == 8192 && big == 81920,
          "D1 scratch floats 3*p*q + 2*p*p (64x64 20480, 32x64 8192, 128x128 81920)");
    CHECK(inv_ok == 1, "D1 scratch_floats invalid dims -> 0");
    CHECK(guard_ok == 1, "D1 NS5 invalid-arg guards -> -1");
    printf("V148_MUON_VERSION=%d\nV148_MUON_COEF_OK=%d\nV148_MUON_SCRATCH_SQ=%zu\n"
           "V148_MUON_SCRATCH_RECT=%zu\nV148_MUON_GUARDS=%d\n",
           ver, coef_ok, sq, rect, (inv_ok && guard_ok) ? 1 : 0);
}

/* ---------------- D2: fp64 reference + orthogonality ---------------------- */
static void run_d2_correctness(void)
{
    static const int shapes[10][2] = {
        {64, 64}, {32, 64}, {64, 32}, {128, 128}, {256, 64},
        {16, 16}, {48, 32}, {8, 64}, {1, 64}, {64, 8}
    };
    rs = 0x1480C0DEu;
    double rel_max = 0.0, orth_rms_max = 0.0, orth_mx_max = 0.0;
    double orth_f64_diff = 0.0;
    int finite_ok = 1, orth_n = 0;
    for (int si = 0; si < 10; si++) {
        const int m = shapes[si][0], n = shapes[si][1];
        const size_t cnt = (size_t)m * (size_t)n;
        float *G = (float *)malloc(cnt * sizeof(float));
        float *X = (float *)malloc(cnt * sizeof(float));
        double *R = (double *)malloc(cnt * sizeof(double));
        for (size_t i = 0; i < cnt; i++) G[i] = mu_rand();
        memcpy(X, G, cnt * sizeof(float));
        float *scr = (float *)malloc(kerna_muon_ns5_scratch_floats(m, n) * sizeof(float));
        const int rc = kerna_muon_ns5_f32(X, m, n, scr);
        ref_ns5_f64(G, m, n, R);
        double num = 0.0, den = 0.0;
        for (size_t i = 0; i < cnt; i++) {
            if (!finite_f(X[i])) finite_ok = 0;
            const double d = (double)X[i] - R[i];
            num += d * d; den += R[i] * R[i];
        }
        const double rel = sqrt(num / (den > 0.0 ? den : 1.0));
        if (rc != 0 || rel > rel_max) rel_max = (rc == 0) ? (rel > rel_max ? rel : rel_max) : 1e9;
        if (m >= 8 && n >= 8) {
            double rms, mx, fro;
            orth_stats_f32(X, m, n, &rms, &mx, &fro);
            double rms64, mx64;
            orth_stats_f64(R, m, n, &rms64, &mx64);
            if (rms > orth_rms_max) orth_rms_max = rms;
            if (mx > orth_mx_max) orth_mx_max = mx;
            /* fp64 orthogonality consistency: f32 output residual == fp64 ref residual */
            const double dr = fabs(rms - rms64) / (rms64 > 1e-12 ? rms64 : 1e-12);
            const double dmx = fabs(mx - mx64) / (mx64 > 1e-12 ? mx64 : 1e-12);
            if (dr > orth_f64_diff) orth_f64_diff = dr;
            if (dmx > orth_f64_diff) orth_f64_diff = dmx;
            orth_n++;
        }
        free(G); free(X); free(R); free(scr);
    }
    /* zero input -> finite zeros (no NaN from the 1e-7 norm guard) */
    float Z[16] = {0};
    float zsc[64];
    const int zrc = kerna_muon_ns5_f32(Z, 4, 4, zsc);
    int zero_ok = (zrc == 0);
    for (int i = 0; i < 16; i++) if (!finite_f(Z[i]) || Z[i] != 0.0f) zero_ok = 0;
    CHECK(finite_ok == 1, "D2 NS5 outputs finite over 10 fixtures");
    CHECK(rel_max < 1e-4, "D2 NS5 vs fp64 reference rel L2 < 1e-4");
    CHECK(orth_n == 9 && orth_rms_max < 0.16, "D2 fp64 orthogonality rms < 0.16 (9 shapes p>=8)");
    CHECK(orth_mx_max < 0.55, "D2 fp64 orthogonality max < 0.55");
    CHECK(orth_f64_diff < 1e-3, "D2 f32 orthogonality residual == fp64 reference residual");
    CHECK(zero_ok == 1, "D2 zero matrix stays finite zeros");
    printf("V148_MUON_FIXTURES=10\nV148_MUON_F64_REL_MAX=%.6e\nV148_MUON_ORTH_RMS_MAX=%.6f\n"
           "V148_MUON_ORTH_MAX_MAX=%.6f\nV148_MUON_ORTH_F64_DIFF=%.6e\nV148_MUON_ZERO_OK=%d\n",
           rel_max, orth_rms_max, orth_mx_max, orth_f64_diff, zero_ok);
}

/* ---------------- D3: SIMD == scalar bit-exact ----------------------------- */
static void run_d3_bit_exact(void)
{
    static const int shapes[8][2] = {
        {64, 64}, {32, 64}, {64, 32}, {128, 128}, {48, 32}, {100, 36}, {8, 64}, {64, 8}
    };
    static const char *envs[3] = { NULL, "scalar", "avx2" };
    int paths[3] = { -1, -1, -1 };
    int avail[3] = { 1, 1, 1 };
    force_env(NULL);
    paths[0] = kerna_muon_simd_path();
    force_env("scalar");
    paths[1] = kerna_muon_simd_path();
    force_env("avx2");
    paths[2] = kerna_muon_simd_path();
    if (paths[2] == 0) avail[2] = 0;   /* AVX2-only check skipped on scalar builds */
    rs = 0x1480B17Eu;
    size_t elems = 0;
    long diff_scalar = 0, diff_avx2 = 0;
    uint64_t chk = 1469598103934665603ULL;
    for (int si = 0; si < 8; si++) {
        const int m = shapes[si][0], n = shapes[si][1];
        const size_t cnt = (size_t)m * n;
        float *G = (float *)malloc(cnt * sizeof(float));
        for (size_t i = 0; i < cnt; i++) G[i] = mu_rand();
        size_t scf = kerna_muon_ns5_scratch_floats(m, n);
        float *scr = (float *)malloc(scf * sizeof(float));
        float *X = (float *)malloc(cnt * sizeof(float));
        float *ref = (float *)malloc(cnt * sizeof(float));
        for (int e = 0; e < 3; e++) {
            if (!avail[e]) continue;
            force_env(envs[e]);
            memcpy(X, G, cnt * sizeof(float));
            CHECK(kerna_muon_ns5_f32(X, m, n, scr) == 0, "D3 NS5 run ok");
            if (e == 0) {
                memcpy(ref, X, cnt * sizeof(float));
                for (size_t i = 0; i < cnt; i++) {
                    uint32_t u; memcpy(&u, &X[i], 4);
                    chk ^= (uint64_t)u; chk *= 1099511628211ULL;
                }
            } else {
                for (size_t i = 0; i < cnt; i++)
                    if (memcmp(&X[i], &ref[i], sizeof(float)) != 0) {
                        if (e == 1) diff_scalar++; else diff_avx2++;
                    }
            }
        }
        elems += cnt;
        free(G); free(scr); free(X); free(ref);
    }
    force_env(NULL);   /* restore default tier */
    CHECK(paths[1] == 0, "D3 KERNA_SIMD=scalar -> path 0");
    if (avail[0] && paths[0] > 0 && avail[2])
        CHECK(paths[2] == 2, "D3 KERNA_SIMD=avx2 -> path 2");
    CHECK(diff_scalar == 0, "D3 scalar == default bit-exact (0 diff)");
    CHECK(avail[2] == 0 || diff_avx2 == 0, "D3 avx2 == default bit-exact (0 diff)");
    printf("V148_MUON_PATH_DEFAULT=%d\nV148_MUON_PATH_SCALAR=%d\nV148_MUON_PATH_AVX2=%d\n"
           "V148_MUON_SIMD_ELEMS=%zu\nV148_MUON_BITDIFF_SCALAR=%ld\nV148_MUON_BITDIFF_AVX2=%ld\n"
           "V148_MUON_SIMD_AVX2_AVAIL=%d\nV148_MUON_CHECKSUM=%016llx\n",
           paths[0], paths[1], paths[2], elems, diff_scalar, diff_avx2, avail[2],
           (unsigned long long)chk);
}

/* ---------------- D4: 4T pool == 1T ---------------------------------------- */
static void run_d4_pool(KernaCtx *c4)
{
    static const int shapes[7][2] = {
        {64, 64}, {32, 64}, {64, 32}, {128, 128}, {48, 32}, {100, 36}, {1, 64}
    };
    rs = 0x1480F001u;
    long pool_diff = 0, elems = 0;
    int calls = 0, canary_ok = 1;
    const long a0 = (long)c4->arena.off, pk0 = (long)c4->arena.peak;
    for (int si = 0; si < 7; si++) {
        const int m = shapes[si][0], n = shapes[si][1];
        const size_t cnt = (size_t)m * n;
        float *G = (float *)malloc(cnt * sizeof(float));
        for (size_t i = 0; i < cnt; i++) G[i] = mu_rand();
        const size_t scf = kerna_muon_ns5_scratch_floats(m, n);
        /* scratch with 16-float canary guards on both sides */
        float *raw = (float *)malloc((scf + 32) * sizeof(float));
        for (int i = 0; i < 16; i++) { raw[i] = 1234.5f + (float)i; raw[16 + scf + i] = -9876.25f - (float)i; }
        float *scr = raw + 16;
        float *A = (float *)malloc(cnt * sizeof(float));
        float *B = (float *)malloc(cnt * sizeof(float));
        memcpy(A, G, cnt * sizeof(float));
        memcpy(B, G, cnt * sizeof(float));
        CHECK(kerna_muon_ns5_f32(A, m, n, scr) == 0, "D4 1T NS5 ok");
        CHECK(kerna_muon_ns5_pool(c4, B, m, n, scr) == 0, "D4 pool NS5 ok");
        for (size_t i = 0; i < cnt; i++)
            if (memcmp(&A[i], &B[i], sizeof(float)) != 0) pool_diff++;
        for (int i = 0; i < 16; i++) {
            if (raw[i] != 1234.5f + (float)i) canary_ok = 0;
            if (raw[16 + scf + i] != -9876.25f - (float)i) canary_ok = 0;
        }
        elems += (long)cnt;
        calls++;
        free(G); free(raw); free(A); free(B);
    }
    const long arena_delta = ((long)c4->arena.off - a0) + ((long)c4->arena.peak - pk0);
    CHECK(pool_diff == 0, "D4 4T pool == 1T bit-exact (0 diff)");
    CHECK(arena_delta == 0, "D4 KernaCtx arena delta 0");
    CHECK(canary_ok == 1, "D4 scratch canary guards untouched");
    CHECK(c4->threads == 4, "D4 ctx has 4 worker threads");
    printf("V148_MUON_POOL_THREADS=%d\nV148_MUON_POOL_CALLS=%d\nV148_MUON_POOL_ELEMS=%ld\n"
           "V148_MUON_POOL_DIFF=%ld\nV148_MUON_ARENA_DELTA=%ld\nV148_MUON_CANARY_OK=%d\n",
           c4->threads, calls, elems, pool_diff, arena_delta, canary_ok);
}

/* ---------------- D5: R65 wd_scale helpers --------------------------------- */
static void run_d5_wd_scale(void)
{
    const int m = 64, n = 64;
    const size_t cnt = (size_t)m * n;
    rs = 0x1480DD01u;
    float *W = (float *)malloc(cnt * sizeof(float));
    float *U = (float *)malloc(cnt * sizeof(float));
    for (size_t i = 0; i < cnt; i++) W[i] = mu_rand() * 0.17f;   /* ||W||_F ~ 10.6 */
    memcpy(U, W, cnt * sizeof(float));
    float *scr = (float *)malloc(kerna_muon_ns5_scratch_floats(m, n) * sizeof(float));
    kerna_muon_ns5_f32(U, m, n, scr);

    const double nw = kerna_muon_fro_norm(W, cnt);
    const double nu = kerna_muon_fro_norm(U, cnt);
    const float wd0 = 0.05f;
    const float r = kerna_muon_shrink_ratio(wd0, W, U, (int)cnt);
    const double r_exp = (double)wd0 * nw / (nu + 1e-30);
    const double r_rel = fabs((double)r - r_exp) / (r_exp > 0 ? r_exp : 1.0);

    /* R65 calibration target: AdamW 150-step measured shrinkage 0.0254263 */
    const double r_adam = 0.02542629885462617;
    const float wd_match = kerna_muon_wd_for_shrink((float)r_adam, W, U, (int)cnt);
    const float r_back = kerna_muon_shrink_ratio(wd_match, W, U, (int)cnt);
    const double match_rel = fabs((double)r_back - r_adam) / r_adam;

    /* linearity: shrink_ratio scales exactly with wd */
    const float r2 = kerna_muon_shrink_ratio(2.0f * wd0, W, U, (int)cnt);
    const double lin_rel = fabs((double)r2 - 2.0 * (double)r) / (2.0 * (double)r);

    /* R65 refinement step with the recorded calibration numbers */
    const float wd_cal = 0.019159686413624675f;
    const float r_meas = 0.02543506287756801f;
    const float r_tgt = 0.02542629885462617f;
    const float wd_new = kerna_muon_wd_refine(wd_cal, r_meas, r_tgt);
    const double wd_new_exp = (double)wd_cal * ((double)r_tgt / (double)r_meas);
    const double refine_rel = fabs((double)wd_new - wd_new_exp) / wd_new_exp;

    /* self-consistent calibration: guess from AdamW ratio, one refinement hit */
    const double wd_guess = 0.1 * 0.025911284378209155 / 0.07747644045526422;
    const float r_g = kerna_muon_shrink_ratio((float)wd_guess, W, U, (int)cnt);
    const float wd_ref1 = kerna_muon_wd_refine((float)wd_guess, r_g, (float)r_adam);
    const float r_ref1 = kerna_muon_shrink_ratio(wd_ref1, W, U, (int)cnt);
    const double self_rel = fabs((double)r_ref1 - r_adam) / r_adam;

    /* guards */
    const int zero_ok = (kerna_muon_shrink_ratio(0.0f, W, U, (int)cnt) == 0.0f
                         && kerna_muon_shrink_ratio(wd0, NULL, U, (int)cnt) == 0.0f
                         && kerna_muon_shrink_ratio(wd0, W, U, 0) == 0.0f
                         && kerna_muon_wd_for_shrink(0.0f, W, U, (int)cnt) == 0.0f
                         && kerna_muon_wd_refine(wd0, 0.0f, 0.1f) == wd0);

    /* R65 analytic NS5 FLOPs accounting */
    const double fl64 = kerna_muon_ns5_flops(64, 64, 5);
    const double fl32_64 = kerna_muon_ns5_flops(32, 64, 5);
    const double per_tok = 12.0 * fl64 / 2048.0;   /* 12 matrices, R65 tokens/step */
    const int fl_ok = (fl64 == 7864320.0 && fl32_64 == 1638400.0
                       && fabs(per_tok - 46080.0) < 1e-6
                       && kerna_muon_ns5_flops(0, 64, 5) == 0.0);

    const int wd_ok = (r_rel < 1e-5 && match_rel < 1e-5 && lin_rel < 1e-5
                       && refine_rel < 1e-6 && self_rel < 1e-5 && zero_ok && fl_ok);
    CHECK(r_rel < 1e-5, "D5 shrink_ratio == wd*||W||/||U||");
    CHECK(match_rel < 1e-5, "D5 wd_for_shrink reaches target ratio");
    CHECK(lin_rel < 1e-5, "D5 shrink_ratio linear in wd");
    CHECK(refine_rel < 1e-6, "D5 wd_refine matches R65 calibration step");
    CHECK(self_rel < 1e-5, "D5 guess -> refine hits AdamW target ratio");
    CHECK(zero_ok == 1, "D5 wd helpers invalid-arg guards");
    CHECK(fl_ok == 1, "D5 NS5 FLOPs accounting 64x64 5 steps = 7,864,320");
    printf("V148_MUON_WD_OK=%d\nV148_MUON_WD_MATCH_REL=%.3e\nV148_MUON_WD_REFINE_REL=%.3e\n"
           "V148_MUON_WD_SELF_REL=%.3e\nV148_MUON_WD_SCALED=%.6f\nV148_MUON_SHRINK_RATIO=%.6f\n"
           "V148_MUON_NS5_FLOPS_64=%.0f\nV148_MUON_NS5_FLOPS_32x64=%.0f\n"
           "V148_MUON_FLOPS_PER_TOKEN_12x64=%.1f\n",
           wd_ok, match_rel, refine_rel, self_rel, (double)wd_match, (double)r_back,
           fl64, fl32_64, per_tok);
    free(W); free(U); free(scr);
}

/* ---------------- D6: paired benchmark vs naive scalar NS5 ----------------- */
static int naive_ns5_scalar(float *X, int m, int n, float *scratch)
{
    if (!X || !scratch || m <= 0 || n <= 0) return -1;
    const int p = (m < n) ? m : n, q = (m < n) ? n : m;
    const size_t pq = (size_t)p * (size_t)q, pp = (size_t)p * (size_t)p;
    float *Xw = scratch, *Yw = Xw + pq, *XT = Yw + pq, *A = XT + pq, *Bm = A + pp;
    if (m <= n) memcpy(Xw, X, pq * sizeof(float));
    else for (int r = 0; r < p; r++) for (int c = 0; c < q; c++)
        Xw[(size_t)r * q + c] = X[(size_t)c * n + r];
    float ss = 0.0f;
    V148_NOVEC
    for (size_t i = 0; i < pq; i++) ss = ss + Xw[i] * Xw[i];
    const float den = sqrtf(ss) + 1e-7f;
    for (size_t i = 0; i < pq; i++) Xw[i] = Xw[i] / den;
    for (int st = 0; st < 5; st++) {
        for (int r = 0; r < p; r++) for (int c = 0; c < q; c++)
            XT[(size_t)c * p + r] = Xw[(size_t)r * q + c];
        for (int i = 0; i < p; i++) {
            const float *xi = Xw + (size_t)i * q;
            float *ai = A + (size_t)i * p;
            for (int j = 0; j < p; j++) {
                float s = 0.0f;
                V148_NOVEC
                for (int k = 0; k < q; k++) s = s + xi[k] * XT[(size_t)k * p + j];
                ai[j] = s;
            }
        }
        for (int i = 0; i < p; i++) {
            const float *ar = A + (size_t)i * p;
            float *br = Bm + (size_t)i * p;
            for (int j = 0; j < p; j++) {
                float s = 0.0f;
                V148_NOVEC
                for (int k = 0; k < p; k++) s = s + ar[k] * A[(size_t)k * p + j];
                br[j] = -4.7750f * ar[j] + 2.0315f * s;
            }
        }
        for (int i = 0; i < p; i++) {
            const float *br = Bm + (size_t)i * p;
            float *yr = Yw + (size_t)i * q;
            for (int j = 0; j < q; j++) {
                float s = 0.0f;
                V148_NOVEC
                for (int k = 0; k < p; k++) s = s + br[k] * Xw[(size_t)k * q + j];
                yr[j] = s;
            }
        }
        for (size_t i = 0; i < pq; i++) Xw[i] = 3.4445f * Xw[i] + Yw[i];
    }
    if (m <= n) memcpy(X, Xw, pq * sizeof(float));
    else for (int r = 0; r < p; r++) for (int c = 0; c < q; c++)
        X[(size_t)c * n + r] = Xw[(size_t)r * q + c];
    return 0;
}

static void run_d6_bench(int quick)
{
    if (quick) {
        printf("V148_MUON_BENCH_RUNS=0\nV148_MUON_BENCH_PARITY_DIFF=0\n"
               "V148_MUON_BENCH_FAST_US=0\nV148_MUON_BENCH_NAIVE_US=0\n"
               "V148_MUON_BENCH_SPEEDUP=0\nV148_MUON_BENCH_WINS=0\n");
        return;
    }
    const int m = 64, n = 64;
    const size_t cnt = (size_t)m * n;
    rs = 0x1480BE0Cu;
    float *G = (float *)malloc(cnt * sizeof(float));
    float *X = (float *)malloc(cnt * sizeof(float));
    float *Y = (float *)malloc(cnt * sizeof(float));
    for (size_t i = 0; i < cnt; i++) G[i] = mu_rand();
    const size_t scf = kerna_muon_ns5_scratch_floats(m, n);
    float *s1 = (float *)malloc(scf * sizeof(float));
    float *s2 = (float *)malloc(scf * sizeof(float));

    force_env(NULL);   /* default tier (AVX-512 on this host) */
    memcpy(X, G, cnt * sizeof(float));
    kerna_muon_ns5_f32(X, m, n, s1);
    memcpy(Y, G, cnt * sizeof(float));
    naive_ns5_scalar(Y, m, n, s2);
    long parity_diff = 0;
    for (size_t i = 0; i < cnt; i++)
        if (memcmp(&X[i], &Y[i], sizeof(float)) != 0) parity_diff++;

    double tf[15], tn[15];
    int wins = 0;
    for (int r = 0; r < 15; r++) {
        memcpy(X, G, cnt * sizeof(float));
        double t0 = now_us();
        kerna_muon_ns5_f32(X, m, n, s1);
        double t1 = now_us();
        memcpy(Y, G, cnt * sizeof(float));
        double t2 = now_us();
        naive_ns5_scalar(Y, m, n, s2);
        double t3 = now_us();
        tf[r] = t1 - t0;
        tn[r] = t3 - t2;
        if (tf[r] < tn[r]) wins++;
    }
    for (size_t i = 0; i < cnt; i++)
        if (memcmp(&X[i], &Y[i], sizeof(float)) != 0) parity_diff++;
    const double mf = median_d(tf, 15), mn = median_d(tn, 15);
    const double speedup = (mf > 0.0) ? mn / mf : 0.0;
    CHECK(parity_diff == 0, "D6 fast vs naive scalar parity 0 diffs");
    CHECK(mf > 0.0 && mn > 0.0 && isfinite(speedup), "D6 bench finite timings");
    printf("V148_MUON_BENCH_RUNS=30\nV148_MUON_BENCH_PARITY_DIFF=%ld\n"
           "V148_MUON_BENCH_FAST_US=%.2f\nV148_MUON_BENCH_NAIVE_US=%.2f\n"
           "V148_MUON_BENCH_SPEEDUP=%.3f\nV148_MUON_BENCH_WINS=%d\n",
           parity_diff, mf, mn, speedup, wins);
    free(G); free(X); free(Y); free(s1); free(s2);
}

/* ========================================================================= */
/* 2DSD SHARED-KV                                                             */
/* ========================================================================= */

/* ---------------- Q1: byte accounting == R64 Part 3 ----------------------- */
static void run_q1_bytes(void)
{
    static const int Ls[4] = { 32, 128, 512, 2048 };
    /* R64 Part 3 measured fp16 cache bytes (gen=16, d=32, K=4) */
    static const size_t sh_exp[4] = { 6144, 18432, 67584, 264192 };
    static const size_t sep_exp[4] = { 24576, 73728, 270336, 1056768 };
    size_t sh[4], sep[4], sav[4];
    int ok = 1;
    for (int i = 0; i < 4; i++) {
        const int cap = Ls[i] + 16;
        sh[i] = kerna_2dsd_cache_bytes(cap, 32);
        sep[i] = kerna_2dsd_separate_bytes(cap, 32, 4);
        sav[i] = kerna_2dsd_saved_bytes(cap, 32, 4);
        if (sh[i] != sh_exp[i] || sep[i] != sep_exp[i] || sav[i] != sep_exp[i] - sh_exp[i]) ok = 0;
    }
    const double ratio = kerna_2dsd_saved_ratio(4);
    const int ratio_ok = (fabs(ratio - 0.75) < 1e-12 && kerna_2dsd_saved_ratio(1) == 0.0);
    /* live run stages gamma=4 extra tail slots in the same buffer: +512 B */
    const size_t stage_over = kerna_2dsd_cache_bytes(2068, 32) - kerna_2dsd_cache_bytes(2064, 32);
    const double live_ratio = 1.0 - (double)kerna_2dsd_cache_bytes(2068, 32) / (double)sep[3];
    const int guard_ok = (kerna_2dsd_cache_bytes(0, 32) == 0 && kerna_2dsd_cache_bytes(16, 0) == 0
                          && kerna_2dsd_separate_bytes(16, 32, 0) == 0
                          && kerna_2dsd_saved_bytes(16, 32, 1) == 0);
    CHECK(ok == 1, "Q1 R64 cache bytes L=32/128/512/2048 shared/separate/saved exact");
    CHECK(ratio_ok == 1, "Q1 saved ratio (K-1)/K = 0.75 at K=4, 0 at K=1");
    CHECK(stage_over == 512, "Q1 stage tail overhead = gamma tokens = 512 B at d=32");
    CHECK(guard_ok == 1, "Q1 invalid dims -> 0");
    printf("V148_2DSD_SH32=%zu\nV148_2DSD_SH128=%zu\nV148_2DSD_SH512=%zu\nV148_2DSD_SH2048=%zu\n"
           "V148_2DSD_SEP32=%zu\nV148_2DSD_SEP128=%zu\nV148_2DSD_SEP512=%zu\nV148_2DSD_SEP2048=%zu\n"
           "V148_2DSD_SAVED_L2048=%zu\nV148_2DSD_RATIO=%.4f\nV148_2DSD_STAGE_OVERHEAD=%zu\n"
           "V148_2DSD_LIVE_RATIO=%.6f\n",
           sh[0], sh[1], sh[2], sh[3], sep[0], sep[1], sep[2], sep[3], sav[3], ratio,
           stage_over, live_ratio);
}

/* ---------------- Q2: cache mechanics + deterministic plan indices --------- */
#define Q_D 4
static void q_put_tok(kerna_2dsd_cache_t *c, int pos, int tok)
{
    uint16_t k[Q_D], v[Q_D];
    for (int j = 0; j < Q_D; j++) {
        k[j] = (uint16_t)(tok * 100 + j);
        v[j] = (uint16_t)(tok * 100 + j + 50);
    }
    kerna_2dsd_put_kv(c, pos, 1, k, v);
}
static int q_slot_is(const kerna_2dsd_cache_t *c, int pos, int tok)
{
    for (int j = 0; j < Q_D; j++) {
        if (c->k[(size_t)pos * Q_D + j] != (uint16_t)(tok * 100 + j)) return 0;
        if (c->v[(size_t)pos * Q_D + j] != (uint16_t)(tok * 100 + j + 50)) return 0;
    }
    return 1;
}
static int q_setup_committed(kerna_2dsd_cache_t *c, void *mem, size_t bytes, int n_commit)
{
    if (kerna_2dsd_init(c, 16, Q_D, 4, mem, bytes) != 0) return -1;
    if (kerna_2dsd_reset(c) != 0) return -1;
    uint16_t k[16 * Q_D], v[16 * Q_D];
    for (int t = 0; t < n_commit; t++) for (int j = 0; j < Q_D; j++) {
        k[t * Q_D + j] = (uint16_t)((t + 1) * 100 + j);
        v[t * Q_D + j] = (uint16_t)((t + 1) * 100 + j + 50);
    }
    return kerna_2dsd_prefill(c, k, v, n_commit);
}

static void run_q2_mechanism(void)
{
    const size_t need = kerna_2dsd_cache_bytes(16, Q_D);
    void *mem = malloc(need);
    kerna_2dsd_cache_t c;
    int mech_ok = 1, guards_ok = 1, counters_ok = 1, plan_cases = 0;
    int same_buf_ok = 1;

    /* version / policy */
    const int ver_ok = (kerna_2dsd_version() == 14800
                        && strcmp(kerna_2dsd_policy_name(), "shared-final-pass-kv") == 0);

    /* -- case A: partial mismatch (accepted 2, mismatch at 2, correction 9) -- */
    if (q_setup_committed(&c, mem, need, 4) != 0) mech_ok = 0;
    const int draftsA[4] = { 5, 6, 7, 8 };
    const int verifyA[4] = { 6, 9, 10, 11 };
    /* stage the draft KV rows into the SAME buffer tail [T, T+4) */
    for (int i = 0; i < 4; i++) q_put_tok(&c, 4 + i, draftsA[i]);
    if (kerna_2dsd_stage_drafts(&c, c.k + 4 * Q_D, c.v + 4 * Q_D, 4) != 0) mech_ok = 0;
    if (c.staged != 4 || c.committed != 4) mech_ok = 0;
    if (!(q_slot_is(&c, 4, 5) && q_slot_is(&c, 5, 6) && q_slot_is(&c, 6, 7) && q_slot_is(&c, 7, 8)))
        same_buf_ok = 0;
    if (c.k + c.committed * Q_D < c.k || c.k + c.committed * Q_D >= c.k + (size_t)c.cap * Q_D)
        same_buf_ok = 0;
    kerna_2dsd_plan_t plA;
    if (kerna_2dsd_plan_greedy(4, 4, 5, draftsA, verifyA, &plA) != 0) mech_ok = 0;
    plan_cases++;
    if (!(plA.gamma == 4 && plA.accepted == 2 && plA.mismatch_at == 2 && plA.correction == 9
          && plA.n_commit == 3 && plA.commit_from == 4 && plA.commit_to == 7
          && plA.rollback_from == 7 && plA.rollback_to == 8 && plA.n_rollback == 1
          && plA.needs_deep_step == 1 && plA.correction_pos == 6 && plA.next_argmax == -1))
        mech_ok = 0;
    uint16_t kc[Q_D], vc[Q_D];
    for (int j = 0; j < Q_D; j++) { kc[j] = (uint16_t)(9 * 100 + j); vc[j] = (uint16_t)(9 * 100 + j + 50); }
    if (kerna_2dsd_commit_plan(&c, &plA, kc, vc) != 0) mech_ok = 0;
    if (!(c.committed == 7 && c.staged == 0 && q_slot_is(&c, 4, 5) && q_slot_is(&c, 5, 6)
          && q_slot_is(&c, 6, 9)))
        mech_ok = 0;
    kerna_2dsd_stats_t st;
    kerna_2dsd_get_stats(&c, &st);
    if (!(st.rounds == 1 && st.draft_tokens == 4 && st.accepted == 2 && st.corrections == 1
          && st.rollback_tokens == 1 && st.commits == 2 && st.committed == 7
          && fabs(st.accept_rate - 0.5) < 1e-12))
        counters_ok = 0;

    /* -- case B: all accepted (verifies 4 committed, next_argmax 3) -- */
    if (q_setup_committed(&c, mem, need, 4) != 0) mech_ok = 0;
    const int draftsB[4] = { 5, 6, 7, 8 };
    const int verifyB[4] = { 6, 7, 8, 3 };
    for (int i = 0; i < 4; i++) q_put_tok(&c, 4 + i, draftsB[i]);
    if (kerna_2dsd_stage_drafts(&c, c.k + 4 * Q_D, c.v + 4 * Q_D, 4) != 0) mech_ok = 0;
    kerna_2dsd_plan_t plB;
    if (kerna_2dsd_plan_greedy(4, 4, 5, draftsB, verifyB, &plB) != 0) mech_ok = 0;
    plan_cases++;
    if (!(plB.accepted == 4 && plB.mismatch_at == -1 && plB.correction == -1
          && plB.n_commit == 4 && plB.commit_to == 8 && plB.rollback_from == 8
          && plB.n_rollback == 0 && plB.needs_deep_step == 0 && plB.correction_pos == -1
          && plB.next_argmax == 3))
        mech_ok = 0;
    if (kerna_2dsd_commit_plan(&c, &plB, NULL, NULL) != 0) mech_ok = 0;
    if (!(c.committed == 8 && c.staged == 0)) mech_ok = 0;
    kerna_2dsd_get_stats(&c, &st);
    if (!(st.accepted == 4 && st.corrections == 0 && st.rollback_tokens == 0
          && fabs(st.accept_rate - 1.0) < 1e-12))
        counters_ok = 0;

    /* -- case C: mismatch at 0 (accepted 0, correction = prev_argmax 5) -- */
    if (q_setup_committed(&c, mem, need, 4) != 0) mech_ok = 0;
    const int draftsC[4] = { 9, 1, 2, 3 };
    const int verifyC[4] = { 4, 5, 6, 7 };
    for (int i = 0; i < 4; i++) q_put_tok(&c, 4 + i, draftsC[i]);
    if (kerna_2dsd_stage_drafts(&c, c.k + 4 * Q_D, c.v + 4 * Q_D, 4) != 0) mech_ok = 0;
    kerna_2dsd_plan_t plC;
    if (kerna_2dsd_plan_greedy(4, 4, 5, draftsC, verifyC, &plC) != 0) mech_ok = 0;
    plan_cases++;
    if (!(plC.accepted == 0 && plC.mismatch_at == 0 && plC.correction == 5
          && plC.n_commit == 1 && plC.commit_from == 4 && plC.commit_to == 5
          && plC.rollback_from == 5 && plC.rollback_to == 8 && plC.n_rollback == 3
          && plC.needs_deep_step == 1 && plC.correction_pos == 4 && plC.next_argmax == -1))
        mech_ok = 0;
    for (int j = 0; j < Q_D; j++) { kc[j] = (uint16_t)(5 * 100 + j); vc[j] = (uint16_t)(5 * 100 + j + 50); }
    if (kerna_2dsd_commit_plan(&c, &plC, kc, vc) != 0) mech_ok = 0;
    if (!(c.committed == 5 && c.staged == 0 && q_slot_is(&c, 4, 5))) mech_ok = 0;
    kerna_2dsd_get_stats(&c, &st);
    if (!(st.accepted == 0 && st.corrections == 1 && st.rollback_tokens == 3
          && fabs(st.accept_rate - 0.0) < 1e-12))
        counters_ok = 0;

    /* -- case D: mismatch at gamma-1 (accepted 3, rollback 0) -- */
    if (q_setup_committed(&c, mem, need, 4) != 0) mech_ok = 0;
    const int draftsD[4] = { 5, 6, 7, 9 };
    const int verifyD[4] = { 6, 7, 8, 1 };
    for (int i = 0; i < 4; i++) q_put_tok(&c, 4 + i, draftsD[i]);
    if (kerna_2dsd_stage_drafts(&c, c.k + 4 * Q_D, c.v + 4 * Q_D, 4) != 0) mech_ok = 0;
    kerna_2dsd_plan_t plD;
    if (kerna_2dsd_plan_greedy(4, 4, 5, draftsD, verifyD, &plD) != 0) mech_ok = 0;
    plan_cases++;
    if (!(plD.accepted == 3 && plD.mismatch_at == 3 && plD.correction == 8
          && plD.n_commit == 4 && plD.commit_to == 8 && plD.rollback_from == 8
          && plD.rollback_to == 8 && plD.n_rollback == 0 && plD.needs_deep_step == 1
          && plD.correction_pos == 7 && plD.next_argmax == -1))
        mech_ok = 0;
    for (int j = 0; j < Q_D; j++) { kc[j] = (uint16_t)(8 * 100 + j); vc[j] = (uint16_t)(8 * 100 + j + 50); }
    if (kerna_2dsd_commit_plan(&c, &plD, kc, vc) != 0) mech_ok = 0;
    if (!(c.committed == 8 && c.staged == 0 && q_slot_is(&c, 7, 8))) mech_ok = 0;

    /* -- guards -- */
    {
        kerna_2dsd_cache_t g;
        void *gm = malloc(need);
        if (kerna_2dsd_init(NULL, 16, Q_D, 4, gm, need) != -1) guards_ok = 0;
        if (kerna_2dsd_init(&g, 0, Q_D, 4, gm, need) != -1) guards_ok = 0;
        if (kerna_2dsd_init(&g, 16, Q_D, 1, gm, need) != -1) guards_ok = 0;     /* K<=1: no loop */
        if (kerna_2dsd_init(&g, 16, Q_D, 4, gm, need - 1) != -1) guards_ok = 0; /* too small */
        if (kerna_2dsd_init(&g, 16, Q_D, 4, NULL, need) != -1) guards_ok = 0;
        if (q_setup_committed(&g, gm, need, 4) != 0) guards_ok = 0;
        /* prefill while staged fails; stage twice fails; gamma > remaining fails */
        if (kerna_2dsd_stage_drafts(&g, g.k + 4 * Q_D, g.v + 4 * Q_D, 4) != 0) guards_ok = 0;
        if (kerna_2dsd_prefill(&g, g.k, g.v, 1) != -1) guards_ok = 0;
        if (kerna_2dsd_stage_drafts(&g, g.k + 4 * Q_D, g.v + 4 * Q_D, 4) != -1) guards_ok = 0;
        kerna_2dsd_plan_t p;
        if (kerna_2dsd_plan_greedy(4, 4, 5, draftsB, verifyB, &p) != 0) guards_ok = 0;
        /* commit with the wrong staged length / wrong committed base fails */
        if (kerna_2dsd_commit_plan(&g, &p, NULL, NULL) != 0) guards_ok = 0;
        if (kerna_2dsd_commit_plan(&g, &p, NULL, NULL) != -1) guards_ok = 0;
        if (kerna_2dsd_plan_greedy(-1, 4, 5, draftsB, verifyB, &p) != -1) guards_ok = 0;
        if (kerna_2dsd_plan_greedy(4, 0, 5, draftsB, verifyB, &p) != -1) guards_ok = 0;
        if (kerna_2dsd_plan_greedy(4, KERNA_2DSD_MAX_GAMMA + 1, 5, draftsB, verifyB, &p) != -1) guards_ok = 0;
        if (kerna_2dsd_plan_greedy(4, 4, 5, NULL, verifyB, &p) != -1) guards_ok = 0;
        if (kerna_2dsd_plan_greedy(4, 4, 5, draftsB, verifyB, NULL) != -1) guards_ok = 0;
        if (kerna_2dsd_put_kv(&g, 15, 2, g.k, g.v) != -1) guards_ok = 0;
        if (kerna_2dsd_put_kv(&g, -1, 1, g.k, g.v) != -1) guards_ok = 0;
        if (kerna_2dsd_get_stats(&g, NULL) != -1) guards_ok = 0;
        if (kerna_2dsd_reset(&g) != 0 || g.committed != 0 || g.staged != 0) guards_ok = 0;
        free(gm);
    }

    CHECK(ver_ok == 1, "Q2 2DSD version 14800 / policy shared-final-pass-kv");
    CHECK(mech_ok == 1, "Q2 plan cases A-D exact commit/rollback indices + apply");
    CHECK(counters_ok == 1, "Q2 deterministic counters / accept_rate");
    CHECK(guards_ok == 1, "Q2 invalid-arg guards");
    CHECK(same_buf_ok == 1, "Q2 staged draft tail lives inside the single shared cache buffer");
    printf("V148_2DSD_VERSION_OK=%d\nV148_2DSD_PLAN_CASES=%d\nV148_2DSD_MECH_OK=%d\n"
           "V148_2DSD_COUNTERS_OK=%d\nV148_2DSD_GUARDS_OK=%d\nV148_2DSD_SAME_BUFFER_OK=%d\n",
           ver_ok, plan_cases, mech_ok, counters_ok, guards_ok, same_buf_ok);
    free(mem);
}

/* ---------------- Q3: 100% greedy parity L=32..2048 ------------------------ */
#define TOY_V 16
#define TOY_D 32
#define TOY_K 4
#define TOY_GAMMA 4
#define TOY_GEN 16
#define TOY_MAXT 2112

static float g_tscores[TOY_MAXT], g_tw[TOY_MAXT];

typedef struct {
    float emb[TOY_V][TOY_D];
    uint16_t k16[TOY_V][TOY_D];
    uint16_t v16[TOY_V][TOY_D];
} toy_model_t;

static uint32_t trs = 1u;
static uint32_t tur(void) { trs ^= trs << 13; trs ^= trs >> 17; trs ^= trs << 5; return trs; }
static float tfrand(void) { return -1.0f + 2.0f * ((float)(tur() % 20001u) * 1e-4f); }

static void toy_init(toy_model_t *M, uint32_t seed)
{
    trs = 0x9E3779B9u ^ (seed * 2654435761u);
    if (!trs) trs = 1u;
    for (int v = 0; v < TOY_V; v++) for (int j = 0; j < TOY_D; j++) {
        M->emb[v][j] = tfrand();
        M->k16[v][j] = kerna_2dsd_f32_to_f16(tfrand());
        M->v16[v][j] = kerna_2dsd_f32_to_f16(tfrand());
    }
}

/* One loop block: query h -> rotated/gained q -> attention over the shared
 * cache [0, Tview) (read-once fp16 KV) -> context mixed with the residual.
 * Pass-dependent gains make the early pass (l=0) disagree with the deep pass
 * (l=K-1), so both accepts and corrections occur. */
static void toy_block(const toy_model_t *M, const float *h, int l,
                      const kerna_2dsd_cache_t *c, int Tview, float *hout)
{
    (void)M;
    float q[TOY_D];
    const float gain = 1.0f + 0.45f * (float)l;
    const int po = Tview & (TOY_D - 1);
    for (int j = 0; j < TOY_D; j++) q[j] = h[(j + 7 * l + po) % TOY_D] * gain;
    const float inv = 1.0f / sqrtf((float)TOY_D);
    float smax = -1e30f;
    for (int t = 0; t < Tview; t++) {
        float s = 0.0f;
        const uint16_t *kk = c->k + (size_t)t * TOY_D;
        for (int j = 0; j < TOY_D; j++) s += q[j] * kerna_2dsd_f16_to_f32(kk[j]);
        s *= inv;
        g_tscores[t] = s;
        if (s > smax) smax = s;
    }
    float sum = 0.0f;
    for (int t = 0; t < Tview; t++) { float e = expf(g_tscores[t] - smax); g_tw[t] = e; sum += e; }
    float ctx[TOY_D];
    for (int j = 0; j < TOY_D; j++) ctx[j] = 0.0f;
    for (int t = 0; t < Tview; t++) {
        const float a = g_tw[t] / sum;
        const uint16_t *vv = c->v + (size_t)t * TOY_D;
        for (int j = 0; j < TOY_D; j++) ctx[j] += a * kerna_2dsd_f16_to_f32(vv[j]);
    }
    const float pg = 1.0f + 0.35f * (float)l;
    for (int j = 0; j < TOY_D; j++) hout[j] = 0.6f * h[j] + pg * ctx[j];
}

static int toy_argmax(const toy_model_t *M, const float *h)
{
    float best = -1e30f; int bi = 0;
    for (int v = 0; v < TOY_V; v++) {
        float lg = 0.0f;
        for (int j = 0; j < TOY_D; j++) lg += h[j] * M->emb[v][j];
        if (lg > best) { best = lg; bi = v; }
    }
    return bi;
}

/* passes=1 -> early-pass (loop 1) draft logits; passes=TOY_K -> deep pass */
static int toy_argmax_passes(const toy_model_t *M, const kerna_2dsd_cache_t *c,
                             int tok, int Tview, int passes)
{
    float h[TOY_D], h2[TOY_D];
    for (int j = 0; j < TOY_D; j++) h[j] = M->emb[tok][j];
    for (int l = 0; l < passes; l++) {
        toy_block(M, h, l, c, Tview, h2);
        memcpy(h, h2, sizeof(h));
    }
    return toy_argmax(M, h);
}

static void toy_kv(const toy_model_t *M, int tok, uint16_t *k, uint16_t *v)
{
    memcpy(k, M->k16[tok], TOY_D * sizeof(uint16_t));
    memcpy(v, M->v16[tok], TOY_D * sizeof(uint16_t));
}
static void toy_prompt(int *p, int L, int seed)
{
    for (int i = 0; i < L; i++)
        p[i] = (int)(((size_t)i * 7u + (size_t)seed * 5u + ((size_t)i / 3u) * 3u
                      + ((size_t)i * (size_t)i) / 11u) % (size_t)TOY_V);
}

typedef struct {
    int out[TOY_GEN];
    int rounds, corrections, rollback_tokens, accepted, draft_tokens;
    double accept_rate;
} toy_run_t;

/* Baseline: pure deep-pass greedy decode with the shared cache. */
static int toy_baseline(const toy_model_t *M, int L, int seed, int *out)
{
    const int cap = L + TOY_GEN + TOY_GAMMA;
    const size_t bytes = kerna_2dsd_cache_bytes(cap, TOY_D);
    void *mem = malloc(bytes);
    kerna_2dsd_cache_t c;
    if (!mem || kerna_2dsd_init(&c, cap, TOY_D, TOY_K, mem, bytes) != 0) { free(mem); return -1; }
    int *prompt = (int *)malloc(sizeof(int) * (size_t)L);
    toy_prompt(prompt, L, seed);
    uint16_t kbuf[TOY_D], vbuf[TOY_D];
    for (int i = 0; i < L; i++) {
        toy_kv(M, prompt[i], kbuf, vbuf);
        if (kerna_2dsd_prefill(&c, kbuf, vbuf, 1) != 0) { free(prompt); free(mem); return -1; }
    }
    int last = prompt[L - 1];
    for (int g = 0; g < TOY_GEN; g++) {
        int a = toy_argmax_passes(M, &c, last, c.committed, TOY_K);
        out[g] = a;
        toy_kv(M, a, kbuf, vbuf);
        if (kerna_2dsd_prefill(&c, kbuf, vbuf, 1) != 0) { free(prompt); free(mem); return -1; }
        last = a;
    }
    free(prompt); free(mem);
    return 0;
}

/* 2DSD: early-pass drafts gamma=4 -> one batched deep verify -> plan ->
 * commit/rollback in the single shared cache; on mismatch one deep
 * single-token pass at the correction token. */
static int toy_2dsd(const toy_model_t *M, int L, int seed, toy_run_t *run)
{
    const int cap = L + TOY_GEN + TOY_GAMMA;
    const size_t bytes = kerna_2dsd_cache_bytes(cap, TOY_D);
    void *mem = malloc(bytes);
    if (!mem) return -1;
    kerna_2dsd_cache_t c;
    if (kerna_2dsd_init(&c, cap, TOY_D, TOY_K, mem, bytes) != 0) { free(mem); return -1; }
    int *prompt = (int *)malloc(sizeof(int) * (size_t)L);
    toy_prompt(prompt, L, seed);
    {
        uint16_t *kb = (uint16_t *)malloc(sizeof(uint16_t) * (size_t)L * TOY_D);
        uint16_t *vb = (uint16_t *)malloc(sizeof(uint16_t) * (size_t)L * TOY_D);
        for (int i = 0; i < L; i++) toy_kv(M, prompt[i], kb + (size_t)i * TOY_D, vb + (size_t)i * TOY_D);
        if (kerna_2dsd_prefill(&c, kb, vb, L) != 0) { free(kb); free(vb); free(prompt); free(mem); return -1; }
        free(kb); free(vb);
    }
    int produced = 0;
    int last = prompt[L - 1];
    int prev_arg = toy_argmax_passes(M, &c, prompt[L - 1], c.committed, TOY_K);
    while (produced < TOY_GEN) {
        int drafts[TOY_GAMMA];
        uint16_t kd[TOY_GAMMA * TOY_D], vd[TOY_GAMMA * TOY_D];
        /* early-pass draft with pass 0; each draft's read-once KV is written
         * into the staged tail [T, T+gamma) of the same shared cache */
        for (int i = 0; i < TOY_GAMMA; i++) {
            const int qtok = (i == 0) ? last : drafts[i - 1];
            const int d = toy_argmax_passes(M, &c, qtok, c.committed + i, 1);
            drafts[i] = d;
            toy_kv(M, d, kd + i * TOY_D, vd + i * TOY_D);
            if (kerna_2dsd_put_kv(&c, c.committed + i, 1, kd + i * TOY_D, vd + i * TOY_D) != 0) {
                free(prompt); free(mem); return -1;
            }
        }
        if (kerna_2dsd_stage_drafts(&c, kd, vd, TOY_GAMMA) != 0) { free(prompt); free(mem); return -1; }
        int verify[TOY_GAMMA];
        for (int i = 0; i < TOY_GAMMA; i++)
            verify[i] = toy_argmax_passes(M, &c, drafts[i], c.committed + i + 1, TOY_K);
        kerna_2dsd_plan_t pl;
        if (kerna_2dsd_plan_greedy(c.committed, TOY_GAMMA, prev_arg, drafts, verify, &pl) != 0) {
            free(prompt); free(mem); return -1;
        }
        uint16_t kc[TOY_D], vc[TOY_D];
        if (pl.mismatch_at >= 0) toy_kv(M, pl.correction, kc, vc);
        if (kerna_2dsd_commit_plan(&c, &pl, kc, vc) != 0) { free(prompt); free(mem); return -1; }
        for (int i = 0; i < pl.accepted; i++)
            if (produced < TOY_GEN) run->out[produced++] = drafts[i];
        if (pl.mismatch_at >= 0 && produced < TOY_GEN) run->out[produced++] = pl.correction;
        if (pl.needs_deep_step)
            prev_arg = toy_argmax_passes(M, &c, pl.correction, c.committed, TOY_K);
        else
            prev_arg = pl.next_argmax;
        last = run->out[produced - 1];
    }
    kerna_2dsd_stats_t st;
    kerna_2dsd_get_stats(&c, &st);
    run->rounds = (int)st.rounds;
    run->corrections = (int)st.corrections;
    run->rollback_tokens = (int)st.rollback_tokens;
    run->accepted = (int)st.accepted;
    run->draft_tokens = (int)st.draft_tokens;
    run->accept_rate = st.accept_rate;
    free(prompt); free(mem);
    return 0;
}

static void run_q3_parity(void)
{
    static const int Ls[4] = { 32, 128, 512, 2048 };
    toy_model_t *M = (toy_model_t *)malloc(sizeof(toy_model_t));
    long tokens = 0, mismatch = 0, contexts = 0, runs = 0;
    long accepted = 0, drafts = 0, corrections = 0, rollbacks = 0;
    int all_ok = 1, distinct_runs = 0, replay_ok = 0;
    toy_run_t last_run;
    memset(&last_run, 0, sizeof(last_run));
    for (int si = 0; si < 4; si++) {
        const int L = Ls[si];
        for (int seed = 0; seed < 3; seed++) {
            toy_init(M, (uint32_t)(seed * 131 + L * 7 + 1));
            int base[TOY_GEN];
            toy_run_t run;
            memset(&run, 0, sizeof(run));
            if (toy_baseline(M, L, seed, base) != 0 || toy_2dsd(M, L, seed, &run) != 0) {
                all_ok = 0;
                continue;
            }
            int distinct = 0;
            for (int g = 0; g < TOY_GEN; g++) {
                tokens++;
                if (run.out[g] != base[g]) mismatch++;
                int seen = 0;
                for (int q = 0; q < g; q++) if (run.out[q] == run.out[g]) seen = 1;
                if (!seen) distinct++;
            }
            if (distinct >= 2) distinct_runs++;
            accepted += run.accepted;
            drafts += run.draft_tokens;
            corrections += run.corrections;
            rollbacks += run.rollback_tokens;
            runs++;
            last_run = run;
            if (L == 2048 && seed == 1) {
                /* deterministic replay of the same run */
                toy_run_t rep;
                memset(&rep, 0, sizeof(rep));
                toy_model_t *M2 = (toy_model_t *)malloc(sizeof(toy_model_t));
                toy_init(M2, (uint32_t)(seed * 131 + L * 7 + 1));
                int base2[TOY_GEN];
                int rep_bad = 0;
                if (toy_baseline(M2, L, seed, base2) != 0 || toy_2dsd(M2, L, seed, &rep) != 0) rep_bad = 1;
                if (rep_bad == 0) {
                    for (int g = 0; g < TOY_GEN; g++)
                        if (rep.out[g] != run.out[g] || rep.out[g] != base[g]) rep_bad = 1;
                    if (rep.rounds != run.rounds || rep.corrections != run.corrections
                        || rep.accepted != run.accepted || rep.rollback_tokens != run.rollback_tokens)
                        rep_bad = 1;
                }
                replay_ok = (rep_bad == 0);
                free(M2);
            }
        }
        contexts++;
    }
    const double parity_rate = (tokens > 0) ? 1.0 - (double)mismatch / (double)tokens : 0.0;
    const double accept_rate = (drafts > 0) ? (double)accepted / (double)drafts : 0.0;
    CHECK(all_ok == 1, "Q3 all baseline + 2DSD runs completed");
    CHECK(contexts == 4 && runs == 12, "Q3 4 contexts x 3 seeds = 12 runs");
    CHECK(tokens == 192 && mismatch == 0, "Q3 100% greedy parity: 192/192 tokens 0 mismatches");
    CHECK(parity_rate == 1.0, "Q3 parity rate 1.000000");
    CHECK(accepted > 0 && corrections > 0 && rollbacks > 0,
          "Q3 both accepts and rollbacks exercised");
    CHECK(distinct_runs >= 1, "Q3 outputs are non-degenerate (>=1 run with distinct tokens)");
    CHECK(replay_ok == 1, "Q3 deterministic replay identical (tokens + counters)");
    printf("V148_2DSD_PARITY_CONTEXTS=%ld\nV148_2DSD_PARITY_RUNS=%ld\nV148_2DSD_PARITY_TOKENS=%ld\n"
           "V148_2DSD_PARITY_MISMATCH=%ld\nV148_2DSD_PARITY_RATE=%.6f\nV148_2DSD_ACCEPT_RATE=%.4f\n"
           "V148_2DSD_ACCEPTED=%ld\nV148_2DSD_DRAFTS=%ld\nV148_2DSD_CORRECTIONS=%ld\n"
           "V148_2DSD_ROLLBACKS=%ld\nV148_2DSD_REPLAY_OK=%d\nV148_2DSD_DISTINCT_RUNS=%d\n",
           contexts, runs, tokens, mismatch, parity_rate, accept_rate,
           accepted, drafts, corrections, rollbacks, replay_ok, distinct_runs);
    (void)last_run;
    free(M);
}

/* ---------------- Q4: arena delta 0 + canary ------------------------------- */
static void run_q4_arena(KernaCtx *c4)
{
    const int cap = 32, d = TOY_D;
    const size_t need = kerna_2dsd_cache_bytes(cap, d);
    unsigned char *raw = (unsigned char *)malloc(need + 64);
    unsigned char *mem = raw + 32;
    uint32_t pre[8], post[8];
    for (int i = 0; i < 8; i++) {
        pre[i] = 0xC0DE0000u + (uint32_t)i;
        post[i] = 0xBEEF0000u + (uint32_t)i;
        memcpy(raw + 4 * i, &pre[i], 4);
        memcpy(mem + need + 4 * i, &post[i], 4);
    }
    const long a0 = (long)c4->arena.off, pk0 = (long)c4->arena.peak;
    kerna_2dsd_cache_t c;
    int ok = (kerna_2dsd_init(&c, cap, d, TOY_K, mem, need) == 0);
    uint16_t k[TOY_D], v[TOY_D];
    for (int j = 0; j < TOY_D; j++) { k[j] = (uint16_t)(7 * 100 + j); v[j] = (uint16_t)(7 * 100 + j + 50); }
    if (ok && kerna_2dsd_prefill(&c, k, v, 4) != 0) ok = 0;
    for (int r = 0; r < 6 && ok; r++) {
        uint16_t kd[TOY_GAMMA * TOY_D], vd[TOY_GAMMA * TOY_D];
        for (int i = 0; i < TOY_GAMMA; i++)
            for (int j = 0; j < TOY_D; j++) { kd[i * TOY_D + j] = (uint16_t)(r + i + j); vd[i * TOY_D + j] = (uint16_t)(r + i + j + 9); }
        if (kerna_2dsd_stage_drafts(&c, kd, vd, TOY_GAMMA) != 0) { ok = 0; break; }
        int drafts[TOY_GAMMA], verify[TOY_GAMMA];
        for (int i = 0; i < TOY_GAMMA; i++) { drafts[i] = i + r; verify[i] = i + r + 1; }
        kerna_2dsd_plan_t pl;
        if (kerna_2dsd_plan_greedy(c.committed, TOY_GAMMA, r, drafts, verify, &pl) != 0) { ok = 0; break; }
        uint16_t kc[TOY_D], vc[TOY_D];
        for (int j = 0; j < TOY_D; j++) { kc[j] = (uint16_t)j; vc[j] = (uint16_t)j; }
        if (kerna_2dsd_commit_plan(&c, &pl, kc, vc) != 0) { ok = 0; break; }
        if (c.committed > cap - TOY_GAMMA) { kerna_2dsd_reset(&c); (void)kerna_2dsd_prefill(&c, k, v, 4); }
    }
    const long arena_delta = ((long)c4->arena.off - a0) + ((long)c4->arena.peak - pk0);
    int can_ok = 1;
    for (int i = 0; i < 8; i++) {
        uint32_t v0, v1;
        memcpy(&v0, raw + 4 * i, 4);
        memcpy(&v1, mem + need + 4 * i, 4);
        if (v0 != pre[i] || v1 != post[i]) can_ok = 0;
    }
    CHECK(ok == 1, "Q4 2DSD cycle runs ok");
    CHECK(arena_delta == 0, "Q4 KernaCtx arena delta 0 (caller memory only)");
    CHECK(can_ok == 1, "Q4 cache canary words untouched");
    printf("V148_2DSD_ARENA_DELTA=%ld\nV148_2DSD_CANARY_OK=%d\n", arena_delta, can_ok);
    free(raw);
}

/* ========================================================================= */

int main(void)
{
    const int quick = (getenv("V148_QUICK") && atoi(getenv("V148_QUICK")) != 0);
    setenv("KERNA_THREADS", "4", 1);
    setenv("KERNA_PAR_MIN_WORK", "1", 1);
    setenv("KERNA_POOL_SPIN", "0", 1);
    KernaCtx c4;
    kerna_ctx_init(&c4, (size_t)1 << 22);

    run_d1_tables();
    run_d2_correctness();
    run_d3_bit_exact();
    run_d4_pool(&c4);
    run_d5_wd_scale();
    run_d6_bench(quick);
    run_q1_bytes();
    run_q2_mechanism();
    run_q3_parity();
    run_q4_arena(&c4);

    kerna_ctx_free(&c4);

    printf("V148_TESTS=%d\nV148_FAILS=%d\n", g_tests, g_fails);
    if (g_fails == 0) printf("V148_MUON_2DSD_TESTS_PASS\n");
    return g_fails == 0 ? 0 : 1;
}
