/* Kerna v1.46.0 test: DeltaProduct AVX2 fused fast paths (runtime/kerna_deltaprod.h)
 * + RegLUT KERNA_SIMD=avx2 consistency (runtime/kerna_reglut.h + kerna_dispatch.h)
 * + Kerna-Core v2.1 selective-precision metadata helper (runtime/kerna_corev21.h).
 *
 *   D1  AVX2 fast-path diagnostics + tier consistency: in-process
 *       KERNA_SIMD=avx2 forces kerna_dp_simd_path()==2 and
 *       kerna_reglut_simd_path()==2 (the v1.45.0 limitation fixed: RegLUT now
 *       follows the effective arch), kerna_dp_fast_kind_avx2() = 16/32/64,
 *       kerna_dp_fast_kind() (AVX-512 diag) = 0, dispatch summary vbmi=0;
 *       KERNA_SIMD=scalar -> 0 / 0 / 0.  Restores the default tier.
 *   D2  AVX2 fast parity: under forced avx2 the current scan/step API runs
 *       the fused AVX2 kernels; compare against (a) the embedded v1.44.0
 *       scalar reference and (b) the unchanged v1.44.0 AVX2 generic kernel
 *       kerna_dp_step_avx2 driven in a scan loop, over d=16/32/64 x nh=1..4
 *       x T odd x H=1/3 x alpha on/off -> 0 differing bits (state + Y).
 *   D3  SIMD == scalar == forced AVX2 checksum: same 9-fixture config list
 *       and RNG seed as test_v145 -> checksum pin 2b9a0d3dc354a225 on the
 *       default / scalar / forced-avx2 runs (pin eb61e33058a60365; the fused
 *       AVX2 path is bit-identical to v1.44.0/v1.45.0).
 *   D4  Independent float64 reference under forced avx2: 12 fixtures
 *       (d=16/32/64, nh 1/2/3/4, alpha on/off) state + output rel L2 <= 1e-6.
 *   D5  4T head-split pool == 1T under forced avx2 (fused AVX2 path), arena
 *       delta 0, canary/guard words untouched, alias/nh/df guards.
 *   D6  Paired same-process benchmark under forced avx2 (15 interleaved pairs,
 *       1T, H=4, nh=2): v1.44.0 AVX2 generic kernel (kerna_dp_step_avx2 scan)
 *       vs v1.46.0 current scan (fused AVX2) for d=16 T=256, d=32 T=64,
 *       d=64 T=64 -> median speedup, pair wins, outputs 0 diffs.
 *       (skipped when V146_QUICK=1 or no AVX2)
 *   D7  RegLUT honours KERNA_SIMD=avx2 on a native build: kerna_reglut_simd_path()
 *       == 2, kerna_lut_mm_dispatch_auto picks reglut_row_split for N>=workers
 *       (vbmi=0), outputs 0 diff vs int64 trit reference and 4T==1T; direct
 *       kerna_reglut_matmul5 / matmul2 under avx2 0 diff; scalar env -> path 0;
 *       default env -> 512 (native VBMI build) or 2 (AVX2-only build), 0 diff.
 *   D8  Core v2.1 selective-precision metadata helper: leaf slots wq/wk/wu,
 *       default masks (SEQ 0x7, ROLM 0x0), plan_check verified/unverified
 *       masks, fp32_required, check_quant_list enforcement (violation -> -1),
 *       audit_targets classification, plan struct 16 bytes (zero weight data).
 *
 * Prints V146_* keys and V146_AVX2_COREV21_TESTS_PASS.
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

static uint32_t rs = 0x1450D15Bu;   /* same seed as test_v145 -> checksum pin */
static uint32_t ur(void) { rs ^= rs << 13; rs ^= rs >> 17; rs ^= rs << 5; return rs; }
static float frand(void) { return (float)((int)(ur() % 2001u) - 1000) * 0.001f; }
static float frand_r(float lo, float hi) { return lo + (hi - lo) * ((float)(ur() % 10001u) * 1e-4f); }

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
static uint64_t fnv_f32(uint64_t h, const float *a, size_t n) {
    const unsigned char *p = (const unsigned char *)a;
    for (size_t i = 0; i < n * sizeof(float); i++) {
        h ^= (uint64_t)p[i];
        h *= 0x100000001B3ULL;
    }
    return h;
}
static void normalize_k(float *k, int d) {
    double s = 0.0;
    for (int j = 0; j < d; j++) s += (double)k[j] * (double)k[j];
    const double inv = (s > 0.0) ? 1.0 / sqrt(s) : 0.0;
    for (int j = 0; j < d; j++) k[j] = (float)((double)k[j] * inv);
}
static int is_finite_f(float x) {
    uint32_t u; memcpy(&u, &x, sizeof(u));
    return ((u >> 23) & 0xFFu) != 0xFFu;
}

/* ------------------------------------------------------------------------- */
/* Embedded v1.44.0 scalar reference kernels                                   */
/* ------------------------------------------------------------------------- */
static void v144_dot_scalar(const float *S, int d, const float *vec, float *out)
{
    for (int r = 0; r < d; r++) {
        float acc = 0.0f;
        for (int c = 0; c < d; c++)
            acc = fmaf(vec[c], S[(size_t)c * (size_t)d + (size_t)r], acc);
        out[r] = acc;
    }
}
static void v144_colaxpy_scalar(float *S, int d, const float *dot, const float *m)
{
    for (int r = 0; r < d; r++) {
        const float dr = dot[r];
        for (int c = 0; c < d; c++)
            S[(size_t)c * (size_t)d + (size_t)r] =
                fmaf(m[c], dr, S[(size_t)c * (size_t)d + (size_t)r]);
    }
}
static void v144_colscale_scalar(float *S, int d, const float *alpha)
{
    for (int c = 0; c < d; c++) {
        const float a = alpha[c];
        float *col = S + (size_t)c * (size_t)d;
        for (int r = 0; r < d; r++) col[r] = col[r] * a;
    }
}
static void v144_colouter_scalar(float *S, int d, const float *vv, const float *m)
{
    for (int c = 0; c < d; c++) {
        const float mc = m[c];
        float *col = S + (size_t)c * (size_t)d;
        for (int r = 0; r < d; r++) col[r] = fmaf(mc, vv[r], col[r]);
    }
}
static void v144_ref_step_scalar(float *S, int d, const float *q, const float *v,
                                 const float *alpha, int nh, const float *const *k,
                                 const float *beta, float beta_w, float *y)
{
    float m[256];
    if (alpha) v144_colscale_scalar(S, d, alpha);
    for (int i = 0; i < nh; i++) {
        const float *ki = k[i];
        float dot[256];
        v144_dot_scalar(S, d, ki, dot);
        for (int c = 0; c < d; c++) m[c] = -(beta[i] * ki[c]);
        v144_colaxpy_scalar(S, d, dot, m);
    }
    {
        const float *k1 = k[0];
        for (int c = 0; c < d; c++) m[c] = beta_w * k1[c];
        v144_colouter_scalar(S, d, v, m);
    }
    v144_dot_scalar(S, d, q, y);
}
static void v144_ref_scan_scalar(int H, int d, int T, float *S, const float *Q,
                                 const float *V, const float *A, int nh,
                                 const float *K, const float *Be, float bw, float *Y)
{
    for (int h = 0; h < H; h++) {
        float *Sh = S + (size_t)h * (size_t)d * (size_t)d;
        for (int t = 0; t < T; t++) {
            const size_t th = (size_t)t * (size_t)H + (size_t)h;
            const float *k[4];
            for (int i = 0; i < nh; i++) k[i] = K + (th * (size_t)nh + (size_t)i) * (size_t)d;
            v144_ref_step_scalar(Sh, d, Q + th * (size_t)d, V + th * (size_t)d,
                                 A ? A + th * (size_t)d : NULL, nh, k,
                                 Be + th * (size_t)nh, bw, Y + th * (size_t)d);
        }
    }
}

/* v1.44.0 AVX2 generic kernel (kerna_dp_step_avx2 is unchanged from v1.44.0)
 * driven in a serial scan loop: the honest v1.44.0 AVX2 baseline. */
#if KERNA_HAS_AVX2
static void v144_ref_scan_avx2(int H, int d, int T, float *S, const float *Q,
                               const float *V, const float *A, int nh,
                               const float *K, const float *Be, float bw, float *Y)
{
    for (int h = 0; h < H; h++) {
        float *Sh = S + (size_t)h * (size_t)d * (size_t)d;
        for (int t = 0; t < T; t++) {
            const size_t th = (size_t)t * (size_t)H + (size_t)h;
            const float *k[4];
            for (int i = 0; i < nh; i++) k[i] = K + (th * (size_t)nh + (size_t)i) * (size_t)d;
            kerna_dp_step_avx2(Sh, d, Q + th * (size_t)d, V + th * (size_t)d,
                               A ? A + th * (size_t)d : NULL, nh, k,
                               Be + th * (size_t)nh, bw, Y + th * (size_t)d);
        }
    }
}
#endif

/* float64 dense reference (state S[c*d + r], explicit O(d^2) step) */
static void ref64_step(double *S, int d, const double *q, const double *v,
                       const double *alpha, int nh, const double *const *k,
                       const double *beta, double beta_w, double *y)
{
    if (alpha)
        for (int c = 0; c < d; c++)
            for (int r = 0; r < d; r++) S[(size_t)c * d + r] *= alpha[c];
    for (int i = 0; i < nh; i++) {
        double dot[256], m[256];
        for (int r = 0; r < d; r++) {
            double acc = 0.0;
            for (int c = 0; c < d; c++) acc += k[i][c] * S[(size_t)c * d + r];
            dot[r] = acc;
        }
        for (int c = 0; c < d; c++) m[c] = -beta[i] * k[i][c];
        for (int c = 0; c < d; c++)
            for (int r = 0; r < d; r++) S[(size_t)c * d + r] += m[c] * dot[r];
    }
    for (int c = 0; c < d; c++) {
        const double mc = beta_w * k[0][c];
        for (int r = 0; r < d; r++) S[(size_t)c * d + r] += mc * v[r];
    }
    for (int r = 0; r < d; r++) {
        double acc = 0.0;
        for (int c = 0; c < d; c++) acc += q[c] * S[(size_t)c * d + r];
        y[r] = acc;
    }
}

static void reset_env_and_caches(void)
{
    unsetenv("KERNA_SIMD");
    g_kerna_simd_mode = -1;
    kerna_dispatch_reset();
}
static void force_env(const char *v)
{
    setenv("KERNA_SIMD", v, 1);
    g_kerna_simd_mode = -1;
    kerna_dispatch_reset();
}

/* ------------------------------------------------------------------------- */
/* D1: AVX2 fast-kind diagnostics + RegLUT KERNA_SIMD=avx2 consistency        */
/* ------------------------------------------------------------------------- */
static void run_d1_tier_tests(void)
{
    reset_env_and_caches();
    const kerna_arch_t arch0 = kerna_dispatch_arch();
    const int dp0 = kerna_dp_simd_path();
    const int rg0 = kerna_reglut_simd_path();
    printf("V146_ARCH_DEFAULT=%d\nV146_DEFAULT_DP_PATH=%d\nV146_DEFAULT_REGLUT_PATH=%d\n",
           (int)arch0, dp0, rg0);
    CHECK(dp0 == kerna_dispatch_arch_simd_level(arch0) ||
          (KERNA_HAS_AVX512 == 0 && dp0 == 2), "D1 default dp path follows arch");

#if KERNA_HAS_AVX2
    force_env("avx2");
    const int arch_a2 = (int)kerna_dispatch_arch();
    CHECK(arch_a2 == (int)KERNA_ARCH_AVX2, "D1 KERNA_SIMD=avx2 -> effective arch AVX2");
    CHECK(kerna_dp_simd_path() == 2, "D1 forced avx2 -> dp path 2");
    CHECK(kerna_dp_fast_kind_avx2(16) == 16 && kerna_dp_fast_kind_avx2(32) == 32
          && kerna_dp_fast_kind_avx2(64) == 64, "D1 avx2 fast kinds 16/32/64 active");
    CHECK(kerna_dp_fast_kind_avx2(17) == 0 && kerna_dp_fast_kind_avx2(33) == 0,
          "D1 avx2 fast kind 0 for other d");
#if KERNA_HAS_AVX512
    CHECK(kerna_dp_fast_kind(16) == 0 && kerna_dp_fast_kind(32) == 0
          && kerna_dp_fast_kind(64) == 0, "D1 AVX-512 diag kind 0 under forced avx2");
#endif
    const int rg_a2 = kerna_reglut_simd_path();
    CHECK(rg_a2 == 2, "D1 forced avx2 -> RegLUT path 2 (v1.45 limitation fixed)");
    kerna_dispatch_summary_t s;
    kerna_dispatch_summary(512, 512, 8, 4, KERNA_SPIN_AUTO, &s);
    const int path_n8 = (int)s.path, vbmi_a2 = s.vbmi;
    CHECK(s.vbmi == 0 && s.arch == KERNA_ARCH_AVX2 && s.simd_level == 2,
          "D1 summary under forced avx2: vbmi 0 / level 2");
    CHECK(s.path == KERNA_LUT_PATH_REGLUT_ROW_SPLIT,
          "D1 summary N>=workers under avx2 -> reglut_row_split");
    kerna_dispatch_summary(1024, 1024, 2, 4, KERNA_SPIN_AUTO, &s);
    CHECK(s.path == KERNA_LUT_PATH_REGLUT_ROW_SPLIT && s.workers_eff == 4,
          "D1 summary N<workers under avx2 -> reglut_row_split w=4");
    printf("V146_AVX2_ARCH=%d\nV146_AVX2_DP_PATH=%d\nV146_AVX2_REGLUT_PATH=%d\n"
           "V146_AVX2_FASTKIND_16=%d\nV146_AVX2_FASTKIND_32=%d\nV146_AVX2_FASTKIND_64=%d\n"
           "V146_AVX2_FASTKIND_AVX512_16=%d\nV146_AVX2_FASTKIND_BAD=%d\n"
           "V146_AVX2_VBMI=%d\nV146_AVX2_SUMMARY_PATH_N8=%d\n",
           arch_a2, kerna_dp_simd_path(), rg_a2,
           kerna_dp_fast_kind_avx2(16), kerna_dp_fast_kind_avx2(32), kerna_dp_fast_kind_avx2(64),
           kerna_dp_fast_kind(16), kerna_dp_fast_kind_avx2(17), vbmi_a2, path_n8);

    force_env("scalar");
    CHECK(kerna_dispatch_arch() == KERNA_ARCH_SCALAR, "D1 forced scalar arch 0");
    CHECK(kerna_dp_simd_path() == 0 && kerna_reglut_simd_path() == 0,
          "D1 forced scalar -> dp 0 / reglut 0");
    CHECK(kerna_dp_fast_kind_avx2(16) == 0 && kerna_dp_fast_kind_avx2(64) == 0,
          "D1 forced scalar -> avx2 fast kind 0");
    printf("V146_SCALAR_DP_FASTKIND_16=%d\nV146_SCALAR_REGLUT_PATH=%d\n",
           kerna_dp_fast_kind_avx2(16), kerna_reglut_simd_path());
    reset_env_and_caches();
#else
    printf("V146_AVX2_ARCH=0\nV146_AVX2_DP_PATH=0\nV146_AVX2_REGLUT_PATH=0\n"
           "V146_AVX2_FASTKIND_16=0\nV146_AVX2_FASTKIND_32=0\nV146_AVX2_FASTKIND_64=0\n"
           "V146_AVX2_FASTKIND_AVX512_16=0\nV146_AVX2_FASTKIND_BAD=0\nV146_AVX2_VBMI=0\n"
           "V146_AVX2_SUMMARY_PATH_N8=0\nV146_SCALAR_DP_FASTKIND_16=0\nV146_SCALAR_REGLUT_PATH=0\n");
#endif
}

/* ------------------------------------------------------------------------- */
/* D2-D5: AVX2 fast parity / checksum / f64 / pool / arena / canary           */
/* ------------------------------------------------------------------------- */
static void gen_dp_inputs(int H, int d, int T, int nh, int use_alpha,
                          float **Qo, float **Vo, float **Ao, float **Ko,
                          float **Beo, float *bw)
{
    const size_t thd = (size_t)T * (size_t)H * (size_t)d;
    const size_t nhd = thd * (size_t)nh;
    float *Q = (float *)malloc(thd * sizeof(float));
    float *V = (float *)malloc(thd * sizeof(float));
    float *A = use_alpha ? (float *)malloc(thd * sizeof(float)) : NULL;
    float *K = (float *)malloc(nhd * sizeof(float));
    float *Be = (float *)malloc((size_t)T * H * (size_t)nh * sizeof(float));
    for (size_t i = 0; i < thd; i++) {
        Q[i] = frand(); V[i] = frand();
        if (A) A[i] = frand_r(0.75f, 1.0f);
    }
    for (int t = 0; t < T; t++)
        for (int h = 0; h < H; h++) {
            const size_t base = ((size_t)t * H + h) * (size_t)nh;
            for (int i = 0; i < nh; i++) {
                float *ki = K + (base + i) * (size_t)d;
                for (int j = 0; j < d; j++) ki[j] = frand();
                normalize_k(ki, d);
                Be[base + i] = frand_r(0.05f, 1.95f);
            }
        }
    *bw = 0.5f;
    *Qo = Q; *Vo = V; *Ao = A; *Ko = K; *Beo = Be;
}

static void run_d2_d5_dp_tests(KernaCtx *c4, const int quick)
{
    reset_env_and_caches();
#if !KERNA_HAS_AVX2
    printf("V146_DP_PARITY_SHAPES=0\nV146_DP_PARITY_ELEMS=0\nV146_DP_PARITY_DIFF=0\n"
           "V146_DP_V144AVX2_DIFF=0\nV146_DP_FAST_ACTIVE=0\n"
           "V146_DP_CHECKSUM=0\nV146_DP_CHECKSUM_SCALAR=0\nV146_DP_CHECKSUM_AVX2=0\n"
           "V146_SIMD_DIFF=0\nV146_SIMD_ELEMS=0\nV146_DP_F64_FIXTURES=0\n"
           "V146_DP_F64_STATE_MAX_REL=nan\nV146_DP_F64_OUT_MAX_REL=nan\n"
           "V146_DP_POOL_THREADS=0\nV146_DP_POOL_DIFF=0\nV146_DP_POOL_ELEMS=0\n"
           "V146_DP_POOL_CALLS=0\nV146_DP_ARENA_DELTA=-1\nV146_DP_CANARY_OK=0\n");
    (void)c4; (void)quick;
    return;
#else
    /* Force the AVX2 tier: the fused AVX2 kernels now execute. */
    force_env("avx2");
    const int dp_path = kerna_dp_simd_path();
    CHECK(dp_path == 2, "D2 forced avx2 dp path == 2");
    printf("V146_DP_FAST_ACTIVE=%d\n", kerna_dp_fast_kind_avx2(16) == 16 ? 1 : 0);

    /* ---- D2: parity vs embedded v1.44.0 scalar AND v1.44.0 AVX2 generic -- */
    long par_shapes = 0, par_elems = 0, par_diff = 0, avx2_diff = 0;
    {
        static const int ds[] = { 16, 32, 64 };
        static const int ts[][4] = { {1, 5, 13, 37}, {1, 5, 7, 19}, {1, 3, 5, 9} };
        static const int hs[] = { 1, 3 };
        for (int di = 0; di < 3; di++) {
            const int d = ds[di];
            for (int ti = 0; ti < 4; ti++) {
                const int T = ts[di][ti];
                for (int nh = 1; nh <= 4; nh++) {
                    for (int hi = 0; hi < 2; hi++) {
                        const int H = hs[hi];
                        const int use_alpha = ((ti + nh + hi) & 1);
                        float *Q, *V, *A, *K, *Be, bw;
                        gen_dp_inputs(H, d, T, nh, use_alpha, &Q, &V, &A, &K, &Be, &bw);
                        const size_t thd = (size_t)T * (size_t)H * (size_t)d;
                        const size_t dd = (size_t)H * (size_t)d * (size_t)d;
                        float *S0 = (float *)calloc(dd, sizeof(float));
                        float *S0b = (float *)calloc(dd, sizeof(float));
                        float *S1 = (float *)calloc(dd, sizeof(float));
                        float *Y0 = (float *)malloc(thd * sizeof(float));
                        float *Y0b = (float *)malloc(thd * sizeof(float));
                        float *Y1 = (float *)malloc(thd * sizeof(float));
                        v144_ref_scan_scalar(H, d, T, S0, Q, V, A, nh, K, Be, bw, Y0);
                        v144_ref_scan_avx2(H, d, T, S0b, Q, V, A, nh, K, Be, bw, Y0b);
                        CHECK(kerna_dp_scan_pool(NULL, S1, H, d, T, Q, V, A, nh, K, Be, bw, Y1) == 0,
                              "D2 scan rc=0");
                        for (size_t i = 0; i < thd; i++) {
                            par_elems++;
                            if (memcmp(&Y0[i], &Y1[i], sizeof(float)) != 0) par_diff++;
                            if (memcmp(&Y0b[i], &Y1[i], sizeof(float)) != 0) avx2_diff++;
                        }
                        for (size_t i = 0; i < dd; i++) {
                            par_elems++;
                            if (memcmp(&S0[i], &S1[i], sizeof(float)) != 0) par_diff++;
                            if (memcmp(&S0b[i], &S1[i], sizeof(float)) != 0) avx2_diff++;
                        }
                        par_shapes++;
                        free(S0); free(S0b); free(S1); free(Y0); free(Y0b); free(Y1);
                        free(Q); free(V); free(A); free(K); free(Be);
                    }
                }
            }
        }
        /* single-step API + readout parity under avx2 */
        for (int di = 0; di < 3; di++) {
            const int d = ds[di];
            float *Q, *V, *A, *K, *Be, bw;
            gen_dp_inputs(1, d, 3, 2, 1, &Q, &V, &A, &K, &Be, &bw);
            float *S0 = (float *)calloc((size_t)d * d, sizeof(float));
            float *S1 = (float *)calloc((size_t)d * d, sizeof(float));
            float y0[64], y1[64];
            kerna_dp_state_t st1;
            for (int t = 0; t < 3; t++) {
                const float *kt[2] = { K + ((size_t)t * 2) * d, K + ((size_t)t * 2 + 1) * d };
                const float *bt = Be + (size_t)t * 2;
                v144_ref_step_scalar(S0, d, Q + (size_t)t * d, V + (size_t)t * d,
                                     A + (size_t)t * d, 2, kt, bt, bw, y0);
                kerna_dp_state_init_buf(&st1, S1, d);
                CHECK(kerna_dp_step(&st1, Q + (size_t)t * d, V + (size_t)t * d,
                                    A + (size_t)t * d, 2, kt, bt, bw, y1) == 0,
                      "D2 single step rc=0");
                kerna_dp_state_free(&st1);
                for (int r = 0; r < d; r++) {
                    par_elems++;
                    if (memcmp(&y0[r], &y1[r], sizeof(float)) != 0) par_diff++;
                }
            }
            for (int i = 0; i < d * d; i++) {
                par_elems++;
                if (memcmp(&S0[i], &S1[i], sizeof(float)) != 0) par_diff++;
            }
            kerna_dp_state_t st0b;
            kerna_dp_state_init_buf(&st0b, S0, d);
            v144_dot_scalar(S0, d, Q, y0);
            CHECK(kerna_dp_readout(&st0b, Q, y1) == 0, "D2 readout rc=0");
            kerna_dp_state_free(&st0b);
            for (int r = 0; r < d; r++) {
                par_elems++;
                if (memcmp(&y0[r], &y1[r], sizeof(float)) != 0) par_diff++;
            }
            par_shapes++;
            free(S0); free(S1); free(Q); free(V); free(A); free(K); free(Be);
        }
        CHECK(par_shapes >= 48, "D2 parity shapes >= 48");
        CHECK(par_diff == 0, "D2 AVX2 fast == v1.44.0 scalar reference (0 differing bits)");
        CHECK(avx2_diff == 0, "D2 AVX2 fast == unchanged v1.44.0 AVX2 generic kernel (0 diffs)");
        printf("V146_DP_PARITY_SHAPES=%ld\nV146_DP_PARITY_ELEMS=%ld\nV146_DP_PARITY_DIFF=%ld\n"
               "V146_DP_V144AVX2_DIFF=%ld\n", par_shapes, par_elems, par_diff, avx2_diff);
    }

    /* ---- D3: SIMD == scalar == forced AVX2 checksum (same grid as v145) -- */
    {
        static const struct { int H, d, T, nh; } cg[] = {
            { 3, 16, 17, 2 }, { 2, 16, 5, 1 }, { 2, 16, 9, 4 },
            { 2, 32, 7, 2 }, { 3, 32, 5, 3 }, { 2, 64, 5, 2 },
            { 1, 64, 3, 4 }, { 2, 17, 5, 2 }, { 1, 33, 3, 2 }
        };
        const int nc = (int)(sizeof(cg) / sizeof(cg[0]));
        uint64_t ck_def = 0xCBF29CE484222325ULL, ck_sc = 0xCBF29CE484222325ULL,
                 ck_a2 = 0xCBF29CE484222325ULL;
        long simd_diff = 0, simd_elems = 0;
        reset_env_and_caches();
        const int base_path = kerna_dp_simd_path();
        for (int ci = 0; ci < nc; ci++) {
            const int H = cg[ci].H, d = cg[ci].d, T = cg[ci].T, nh = cg[ci].nh;
            const int use_alpha = (ci & 1);
            float *Q, *V, *A, *K, *Be, bw;
            gen_dp_inputs(H, d, T, nh, use_alpha, &Q, &V, &A, &K, &Be, &bw);
            const size_t thd = (size_t)T * (size_t)H * (size_t)d;
            const size_t dd = (size_t)H * (size_t)d * (size_t)d;
            float *S1 = (float *)calloc(dd, sizeof(float));
            float *S2 = (float *)calloc(dd, sizeof(float));
            float *Y1 = (float *)malloc(thd * sizeof(float));
            float *Y2 = (float *)malloc(thd * sizeof(float));
            force_env("avx2");
            CHECK(kerna_dp_scan_pool(NULL, S1, H, d, T, Q, V, A, nh, K, Be, bw, Y1) == 0,
                  "D3 avx2 scan rc=0");
            force_env("scalar");
            memset(S2, 0, dd * sizeof(float));
            CHECK(kerna_dp_scan_pool(NULL, S2, H, d, T, Q, V, A, nh, K, Be, bw, Y2) == 0,
                  "D3 scalar scan rc=0");
            for (size_t i = 0; i < thd; i++) {
                simd_elems++;
                if (memcmp(&Y1[i], &Y2[i], sizeof(float)) != 0) simd_diff++;
            }
            for (size_t i = 0; i < dd; i++) {
                simd_elems++;
                if (memcmp(&S1[i], &S2[i], sizeof(float)) != 0) simd_diff++;
            }
            ck_a2 = fnv_f32(ck_a2, Y1, thd);
            ck_a2 = fnv_f32(ck_a2, S1, dd);
            ck_sc = fnv_f32(ck_sc, Y2, thd);
            ck_sc = fnv_f32(ck_sc, S2, dd);
            /* default tier arm (native AVX-512 on the release host, AVX2 on an
             * AVX2-only build) must give the same checksum */
            reset_env_and_caches();
            memset(S2, 0, dd * sizeof(float));
            CHECK(kerna_dp_scan_pool(NULL, S2, H, d, T, Q, V, A, nh, K, Be, bw, Y2) == 0,
                  "D3 default scan rc=0");
            for (size_t i = 0; i < thd; i++)
                if (memcmp(&Y1[i], &Y2[i], sizeof(float)) != 0) simd_diff++;
            for (size_t i = 0; i < dd; i++)
                if (memcmp(&S1[i], &S2[i], sizeof(float)) != 0) simd_diff++;
            ck_def = fnv_f32(ck_def, Y1, thd);
            ck_def = fnv_f32(ck_def, S1, dd);
            free(S1); free(S2); free(Y1); free(Y2);
            free(Q); free(V); free(A); free(K); free(Be);
        }
        reset_env_and_caches();
        CHECK(simd_diff == 0, "D3 AVX2 == scalar == default bit-identical (0 diffs)");
        CHECK(ck_def == ck_sc && ck_def == ck_a2,
              "D3 checksum default == scalar == avx2");
        CHECK(ck_def == 0xeb61e33058a60365ULL,
              "D3 checksum pin eb61e33058a60365 (default == scalar == avx2)");
        printf("V146_DP_CHECKSUM=%016llx\nV146_DP_CHECKSUM_SCALAR=%016llx\n"
               "V146_DP_CHECKSUM_AVX2=%016llx\nV146_SIMD_DIFF=%ld\nV146_SIMD_ELEMS=%ld\n"
               "V146_DEFAULT_TIER_PATH=%d\n",
               (unsigned long long)ck_def, (unsigned long long)ck_sc,
               (unsigned long long)ck_a2, simd_diff, simd_elems, base_path);
    }

    /* ---- D4: float64 reference under forced avx2 <= 1e-6 ------------------ */
    {
        static const struct { int d, T, nh; } fg[] = {
            { 16, 17, 2 }, { 16, 17, 1 }, { 16, 17, 4 },
            { 32, 7, 2 }, { 32, 9, 2 }, { 32, 7, 1 }, { 32, 9, 4 },
            { 64, 5, 2 }, { 64, 3, 2 }, { 64, 5, 1 }, { 64, 3, 4 }, { 64, 5, 3 }
        };
        const int nf = (int)(sizeof(fg) / sizeof(fg[0]));
        double worst_s = 0.0, worst_o = 0.0;
        force_env("avx2");
        for (int fi = 0; fi < nf; fi++) {
            const int d = fg[fi].d, T = fg[fi].T, nh = fg[fi].nh;
            const int use_alpha = (fi % 2) == 0;
            const size_t td = (size_t)T * (size_t)d;
            float *Q, *V, *A, *K, *Be, bw;
            gen_dp_inputs(1, d, T, nh, use_alpha, &Q, &V, &A, &K, &Be, &bw);
            float *S = (float *)calloc((size_t)d * d, sizeof(float));
            float *Y = (float *)malloc(td * sizeof(float));
            CHECK(kerna_dp_scan_pool(NULL, S, 1, d, T, Q, V, A, nh, K, Be, bw, Y) == 0,
                  "D4 scan rc=0");
            double *Sd = (double *)calloc((size_t)d * d, sizeof(double));
            double *Yd = (double *)malloc(td * sizeof(double));
            double *Qd = (double *)malloc(td * sizeof(double));
            double *Vd = (double *)malloc(td * sizeof(double));
            double *Ad = use_alpha ? (double *)malloc(td * sizeof(double)) : NULL;
            double *Kd = (double *)malloc(td * (size_t)nh * sizeof(double));
            double *Bed = (double *)malloc(td * (size_t)nh * sizeof(double));
            for (size_t i = 0; i < td; i++) {
                Qd[i] = Q[i]; Vd[i] = V[i];
                if (Ad) Ad[i] = A[i];
                for (int j = 0; j < nh; j++) {
                    Kd[i * nh + j] = K[i * nh + j];
                    Bed[i * nh + j] = Be[i * nh + j];
                }
            }
            for (int t = 0; t < T; t++) {
                const double *kd[4];
                for (int i = 0; i < nh; i++) kd[i] = Kd + ((size_t)t * nh + i) * d;
                ref64_step(Sd, d, Qd + (size_t)t * d, Vd + (size_t)t * d,
                           Ad ? Ad + (size_t)t * d : NULL, nh, kd,
                           Bed + (size_t)t * nh, (double)bw, Yd + (size_t)t * d);
            }
            double sn = 0.0, sd = 0.0, on = 0.0, od = 0.0;
            for (size_t i = 0; i < (size_t)d * d; i++) {
                const double e = (double)S[i] - Sd[i];
                sn += e * e; sd += Sd[i] * Sd[i];
            }
            for (size_t i = 0; i < td; i++) {
                const double e = (double)Y[i] - Yd[i];
                on += e * e; od += Yd[i] * Yd[i];
            }
            const double rs_ = sqrt(sn / (sd > 0 ? sd : 1.0));
            const double ro_ = sqrt(on / (od > 0 ? od : 1.0));
            if (rs_ > worst_s) worst_s = rs_;
            if (ro_ > worst_o) worst_o = ro_;
            free(Sd); free(Yd); free(Qd); free(Vd); free(Ad); free(Kd); free(Bed);
            free(S); free(Y); free(Q); free(V); free(A); free(K); free(Be);
        }
        CHECK(worst_s <= 1.0e-6 && worst_o <= 1.0e-6,
              "D4 f64 dense reference rel L2 <= 1e-6 under fused AVX2");
        printf("V146_DP_F64_FIXTURES=%d\nV146_DP_F64_STATE_MAX_REL=%.6e\n"
               "V146_DP_F64_OUT_MAX_REL=%.6e\n", nf, worst_s, worst_o);
    }

    /* ---- D5: 4T head-split == 1T under forced avx2, arena, canary -------- */
    {
        force_env("avx2");
        setenv("KERNA_THREADS", "4", 1);
        setenv("KERNA_PAR_MIN_WORK", "1", 1);
        setenv("KERNA_POOL_SPIN", "0", 1);
        KernaCtx cp;
        kerna_ctx_init(&cp, (size_t)1 << 22);
        long pool_diff = 0, pool_elems = 0, pool_calls = 0;
        const long a0 = (long)cp.arena.off, pk0 = (long)cp.arena.peak;
        static const struct { int H, d, T, nh; } pg[] = {
            { 7, 16, 5, 2 }, { 5, 16, 3, 1 }, { 4, 32, 7, 2 }, { 5, 32, 5, 4 },
            { 4, 64, 3, 2 }, { 8, 64, 3, 1 }, { 6, 16, 1, 3 }, { 3, 32, 9, 2 }
        };
        const int npg = (int)(sizeof(pg) / sizeof(pg[0]));
        for (int gi = 0; gi < npg; gi++) {
            const int H = pg[gi].H, d = pg[gi].d, T = pg[gi].T, nh = pg[gi].nh;
            const int use_alpha = (gi & 1);
            float *Q, *V, *A, *K, *Be, bw;
            gen_dp_inputs(H, d, T, nh, use_alpha, &Q, &V, &A, &K, &Be, &bw);
            const size_t thd = (size_t)T * (size_t)H * (size_t)d;
            const size_t dd = (size_t)H * (size_t)d * (size_t)d;
            float *S1 = (float *)calloc(dd, sizeof(float));
            float *S4 = (float *)calloc(dd, sizeof(float));
            float *Y1 = (float *)malloc(thd * sizeof(float));
            float *Y4 = (float *)malloc(thd * sizeof(float));
            CHECK(kerna_dp_scan_pool(NULL, S1, H, d, T, Q, V, A, nh, K, Be, bw, Y1) == 0,
                  "D5 1T rc=0");
            CHECK(kerna_dp_scan_pool(&cp, S4, H, d, T, Q, V, A, nh, K, Be, bw, Y4) == 0,
                  "D5 4T rc=0");
            for (size_t i = 0; i < thd; i++) {
                pool_elems++;
                if (memcmp(&Y1[i], &Y4[i], sizeof(float)) != 0) pool_diff++;
            }
            for (size_t i = 0; i < dd; i++) {
                pool_elems++;
                if (memcmp(&S1[i], &S4[i], sizeof(float)) != 0) pool_diff++;
            }
            pool_calls++;
            free(S1); free(S4); free(Y1); free(Y4);
            free(Q); free(V); free(A); free(K); free(Be);
        }
        const long arena_delta = (long)cp.arena.off - a0 + ((long)cp.arena.peak - pk0);
        CHECK(pool_diff == 0, "D5 4T pool == 1T bit-exact under fused AVX2");
        CHECK(pool_elems >= 20000 && pool_calls >= 8, "D5 pool coverage");
        CHECK(arena_delta == 0, "D5 arena delta 0");
        printf("V146_DP_POOL_THREADS=%d\nV146_DP_POOL_DIFF=%ld\nV146_DP_POOL_ELEMS=%ld\n"
               "V146_DP_POOL_CALLS=%ld\nV146_DP_ARENA_DELTA=%ld\n",
               cp.threads, pool_diff, pool_elems, pool_calls, arena_delta);
        kerna_ctx_free(&cp);

        /* canary guard words around state + Y under the avx2 fast path */
        int canary_ok = 1;
        for (int di = 0; di < 3; di++) {
            const int d = (di == 0) ? 16 : (di == 1 ? 32 : 64);
            const int T = 5, nh = 2, H = 1;
            float *Q, *V, *A, *K, *Be, bw;
            gen_dp_inputs(H, d, T, nh, 1, &Q, &V, &A, &K, &Be, &bw);
            const size_t dd = (size_t)d * d;
            float *raw = (float *)malloc((dd + 8) * sizeof(float));
            const float pre[4] = { 12345.5f, 12346.5f, 12347.5f, 12348.5f };
            const float post[4] = { -54321.25f, -54322.25f, -54323.25f, -54324.25f };
            for (int i = 0; i < 4; i++) { raw[i] = pre[i]; raw[4 + dd + i] = post[i]; }
            kerna_dp_state_t st;
            CHECK(kerna_dp_state_init_buf(&st, raw + 4, d) == 0, "D5 canary state init");
            float y[64];
            for (int t = 0; t < T; t++) {
                const float *kt[2] = { K + ((size_t)t * 2) * d, K + ((size_t)t * 2 + 1) * d };
                CHECK(kerna_dp_step(&st, Q + (size_t)t * d, V + (size_t)t * d,
                                    A + (size_t)t * d, 2, kt, Be + (size_t)t * 2, bw, y) == 0,
                      "D5 canary step rc=0");
            }
            kerna_dp_state_free(&st);
            for (int i = 0; i < 4; i++) {
                if (memcmp(&raw[i], &pre[i], sizeof(float)) != 0) canary_ok = 0;
                if (memcmp(&raw[4 + dd + i], &post[i], sizeof(float)) != 0) canary_ok = 0;
            }
            free(raw); free(Q); free(V); free(A); free(K); free(Be);
        }
        /* guards */
        float q[16], v[16], k[16];
        for (int j = 0; j < 16; j++) { q[j] = frand(); v[j] = frand(); k[j] = frand(); }
        normalize_k(k, 16);
        float b[1] = { 0.8f };
        const float *kp[1] = { k };
        kerna_dp_state_t st;
        CHECK(kerna_dp_state_init(&st, 16) == 0, "D5 state_init rc=0");
        CHECK(kerna_dp_step(&st, q, v, NULL, 1, kp, b, 0.5f, st.S) == -1, "D5 y alias S -> -1");
        CHECK(kerna_dp_step(&st, q, v, NULL, 5, kp, b, 0.5f, q) == -1, "D5 nh=5 -> -1");
        kerna_dp_state_free(&st);
        CHECK(kerna_dp_step(&st, q, v, NULL, 1, kp, b, 0.5f, q) == -1, "D5 freed state -> -1");
        CHECK(canary_ok == 1, "D5 canary guard words untouched");
        printf("V146_DP_CANARY_OK=%d\n", canary_ok);
    }
    reset_env_and_caches();
    (void)quick;
#endif
}

/* ------------------------------------------------------------------------- */
/* D6: paired benchmark under forced AVX2 (15 interleaved pairs)              */
/* ------------------------------------------------------------------------- */
static void run_d6_bench(const int quick)
{
#if KERNA_HAS_AVX2
    reset_env_and_caches();
    if (quick || kerna_dispatch_arch() < KERNA_ARCH_AVX2) {
        printf("V146_DP_BENCH_RUNS=0\nV146_DP_BENCH_PARITY_DIFF=0\n");
        return;
    }
    force_env("avx2");
    if (kerna_dp_simd_path() != 2) {
        printf("V146_DP_BENCH_RUNS=0\nV146_DP_BENCH_PARITY_DIFF=0\n");
        reset_env_and_caches();
        return;
    }
    const int reps = 15;
    const int H = 4, nh = 2;
    static const int ds[3] = { 16, 32, 64 };
    static const int ts[3] = { 256, 64, 64 };
    long bench_runs = 0, bench_diff = 0;
    for (int di = 0; di < 3; di++) {
        const int d = ds[di], T = ts[di];
        float *Q, *V, *A, *K, *Be, bw;
        gen_dp_inputs(H, d, T, nh, 1, &Q, &V, &A, &K, &Be, &bw);
        const size_t thd = (size_t)T * (size_t)H * (size_t)d;
        const size_t dd = (size_t)H * (size_t)d * (size_t)d;
        float *S0 = (float *)calloc(dd, sizeof(float));
        float *S1 = (float *)calloc(dd, sizeof(float));
        float *Y0 = (float *)malloc(thd * sizeof(float));
        float *Y1 = (float *)malloc(thd * sizeof(float));
        for (int w = 0; w < 2; w++) {
            v144_ref_scan_avx2(H, d, T, S0, Q, V, A, nh, K, Be, bw, Y0);
            kerna_dp_scan_pool(NULL, S1, H, d, T, Q, V, A, nh, K, Be, bw, Y1);
        }
        for (size_t i = 0; i < thd; i++)
            if (memcmp(&Y0[i], &Y1[i], sizeof(float)) != 0) bench_diff++;
        for (size_t i = 0; i < dd; i++)
            if (memcmp(&S0[i], &S1[i], sizeof(float)) != 0) bench_diff++;
        double t0v[15], t1v[15], rat[15];
        for (int r = 0; r < reps; r++) {
            double a, b, c;
            if (r & 1) {
                a = now_us();
                v144_ref_scan_avx2(H, d, T, S0, Q, V, A, nh, K, Be, bw, Y0);
                b = now_us();
                kerna_dp_scan_pool(NULL, S1, H, d, T, Q, V, A, nh, K, Be, bw, Y1);
                c = now_us();
                t0v[r] = b - a; t1v[r] = c - b;
            } else {
                a = now_us();
                kerna_dp_scan_pool(NULL, S1, H, d, T, Q, V, A, nh, K, Be, bw, Y1);
                b = now_us();
                v144_ref_scan_avx2(H, d, T, S0, Q, V, A, nh, K, Be, bw, Y0);
                c = now_us();
                t1v[r] = b - a; t0v[r] = c - b;
            }
            rat[r] = t0v[r] / t1v[r];
        }
        int wins = 0;
        for (int r = 0; r < reps; r++) if (t0v[r] > t1v[r]) wins++;
        const double steps = (double)T * (double)H;
        const double m0 = median_d(t0v, reps), m1 = median_d(t1v, reps);
        const double speedup = m0 / m1;
        int finite_ok = 1;
        for (size_t i = 0; i < thd; i++)
            if (!is_finite_f(Y1[i])) finite_ok = 0;
        CHECK(finite_ok == 1, "D6 bench outputs finite");
        printf("V146_DP_BENCH d=%d H=%d T=%d nh=%d v144avx2_us=%.3f v146avx2_us=%.3f "
               "v144_us_per_step=%.4f v146_us_per_step=%.4f speedup=%.3f wins=%d/%d median_ratio=%.3f\n",
               d, H, T, nh, m0, m1, m0 / steps, m1 / steps, speedup, wins, reps,
               median_d(rat, reps));
        printf("V146_DP_BENCH_SPEEDUP_%d=%.4f\nV146_DP_BENCH_WINS_%d=%d\n"
               "V146_DP_BENCH_V144_US_%d=%.3f\nV146_DP_BENCH_FAST_US_%d=%.3f\n"
               "V146_DP_BENCH_V144_US_PER_STEP_%d=%.5f\nV146_DP_BENCH_FAST_US_PER_STEP_%d=%.5f\n",
               d, speedup, d, wins, d, m0, d, m1, d, m0 / steps, d, m1 / steps);
        bench_runs++;
        free(S0); free(S1); free(Y0); free(Y1);
        free(Q); free(V); free(A); free(K); free(Be);
    }
    printf("V146_DP_BENCH_RUNS=%ld\nV146_DP_BENCH_PARITY_DIFF=%ld\n", bench_runs, bench_diff);
    reset_env_and_caches();
#else
    (void)quick;
    printf("V146_DP_BENCH_RUNS=0\nV146_DP_BENCH_PARITY_DIFF=0\n");
#endif
}

/* ------------------------------------------------------------------------- */
/* D7: RegLUT honours KERNA_SIMD=avx2 consistently                           */
/* ------------------------------------------------------------------------- */
static void ref_trits(const int8_t *trits, int M, int K, const int8_t *x, int32_t *y)
{
    for (int r = 0; r < M; r++) {
        int64_t acc = 0;
        const int8_t *row = trits + (size_t)r * (size_t)K;
        for (int k = 0; k < K; k++) acc += (int64_t)row[k] * (int64_t)x[k];
        y[r] = (int32_t)acc;
    }
}
static void make_weight(int M, int K, int8_t **trits_out, lut_mat_t *W)
{
    int8_t *trits = (int8_t *)malloc((size_t)M * (size_t)K);
    for (long i = 0; i < (long)M * K; i++) {
        const uint32_t r3 = ur() % 16u;
        trits[i] = (r3 < 5u) ? (int8_t)-1 : (r3 < 11u ? (int8_t)0 : (int8_t)1);
    }
    lut_mat_build_tiled(W, trits, M, K);
    *trits_out = trits;
}

static void run_d7_reglut_env_tests(KernaCtx *c4)
{
    reset_env_and_caches();
    unsetenv("KERNA_DISPATCH_SPIN");
    const int have4 = (c4 && c4->pool != NULL && c4->threads == 4);
    CHECK(have4, "D7 4-thread pool available");
    printf("V146_D7_POOL_THREADS=%d\n", have4 ? 4 : 0);

    static const struct { int M, K, N; } sh[] = {
        { 512, 1024, 8 },     /* work 4.19M >= 2M: N>=w -> row split when vbmi=0 */
        { 512, 1024, 2 },     /* N<w -> row split */
        { 256, 512, 4 },      /* work 524k < 2M -> single_thread_fast */
        { 64, 64, 1 }         /* tiny single */
    };
    const int nsh = (int)(sizeof(sh) / sizeof(sh[0]));

    /* ---- forced avx2 arm: native VBMI build must switch RegLUT to AVX2 ---- */
    force_env("avx2");
    const int rg_path = kerna_reglut_simd_path();
    printf("V146_AVX2_REGLUT_PATH_D7=%d\n", rg_path);
#if KERNA_HAS_AVX2
    CHECK(rg_path == 2, "D7 KERNA_SIMD=avx2 -> RegLUT path 2 on native build");

    long auto_cases = 0, auto_diff = 0, auto_elems = 0;
    int parts_mask = 0;
    int p512_ok = 1, diag_vbmi0 = 1, diag_arch_ok = 1;
    for (int si = 0; si < nsh; si++) {
        const int M = sh[si].M, K = sh[si].K, N = sh[si].N;
        int8_t *trits; lut_mat_t W;
        make_weight(M, K, &trits, &W);
        int8_t *X = (int8_t *)malloc((size_t)N * (size_t)K);
        for (long i = 0; i < (long)N * K; i++) X[i] = (int8_t)((int)(ur() % 255u) - 127);
        int32_t *Yauto = (int32_t *)malloc((size_t)N * (size_t)M * sizeof(int32_t));
        int32_t *Yref = (int32_t *)malloc((size_t)N * (size_t)M * sizeof(int32_t));
        int32_t *YR = (int32_t *)malloc((size_t)M * sizeof(int32_t));
        kerna_reglut_ws_t wsA, wsR;
        CHECK(kerna_reglut_ws_init(&wsA, M, K) == 0, "D7 wsA init");
        CHECK(kerna_reglut_ws_init(&wsR, M, K) == 0, "D7 wsR init");
        kerna_dispatch_summary_t diag;
        const int rc = kerna_lut_mm_dispatch_auto(c4, &W, X, N, Yauto, &wsA, &diag);
        CHECK(rc == 0 && diag.valid == 1, "D7 avx2 auto rc=0 valid");
        if (diag.vbmi != 0) diag_vbmi0 = 0;
        if (diag.arch != KERNA_ARCH_AVX2) diag_arch_ok = 0;
        if (diag.path == KERNA_LUT_PATH_LUTMM_TOKEN_SPLIT) p512_ok = 0;
        parts_mask |= (1 << (int)diag.path);
        CHECK(kerna_lut_mm_dispatch_pool(NULL, &W, X, N, Yref, &wsR) == 0,
              "D7 1T reference rc=0");
        /* direct matmul5 under avx2 must match the int64 trit reference too */
        int32_t *Ydir = (int32_t *)malloc((size_t)N * (size_t)M * sizeof(int32_t));
        kerna_reglut_ws_t wsD;
        kerna_reglut_ws_init(&wsD, M, K);
        CHECK(kerna_reglut_matmul5(&W, X, N, Ydir, &wsD) == 0, "D7 reglut_matmul5 rc=0");
        long dir_diff = 0;
        for (int t = 0; t < N; t++) {
            ref_trits(trits, M, K, X + (size_t)t * K, YR);
            for (int r = 0; r < M; r++) {
                auto_elems++;
                if (Yauto[(size_t)t * M + r] != YR[r]) auto_diff++;
                if (Yref[(size_t)t * M + r] != YR[r]) auto_diff++;
                if (Ydir[(size_t)t * M + r] != YR[r]) dir_diff++;
            }
        }
        CHECK(dir_diff == 0, "D7 direct reglut_matmul5 (avx2 worker) == int64 ref");
        auto_cases++;
        kerna_reglut_ws_free(&wsD);
        kerna_reglut_ws_free(&wsA); kerna_reglut_ws_free(&wsR);
        free(Ydir); free(trits); free(X); free(Yauto); free(Yref); free(YR);
        lut_mat_free(&W);
    }
    CHECK(auto_diff == 0, "D7 avx2 auto outputs == int64 trit reference (0 diffs)");
    CHECK(diag_vbmi0 == 1 && diag_arch_ok == 1, "D7 avx2 diag reports vbmi 0 / arch avx2");
    CHECK(p512_ok == 1, "D7 avx2 env never selects the VBMI token world");
    CHECK((parts_mask & (1 << KERNA_LUT_PATH_REGLUT_ROW_SPLIT)) != 0,
          "D7 avx2 env exercises reglut_row_split");
    printf("V146_AUTO_AVX2_CASES=%ld\nV146_AUTO_AVX2_ELEMS=%ld\nV146_AUTO_AVX2_DIFF=%ld\n"
           "V146_AUTO_AVX2_PARTS_MASK=%d\n", auto_cases, auto_elems, auto_diff, parts_mask);

    /* i2 matmul2 under avx2: AVX2 worker vs scalar reference */
    {
        const int M = 64, K = 64, N = 4;
        int8_t *t2 = (int8_t *)malloc((size_t)M * (size_t)K);
        for (long i = 0; i < (long)M * K; i++) t2[i] = (int8_t)((int)(ur() % 3u) - 1);
        i2_mat_t W2;
        CHECK(i2_mat_build(&W2, t2, M, K) == 0, "D7 i2_mat_build rc=0");
        int8_t *X = (int8_t *)malloc((size_t)N * (size_t)K);
        for (long i = 0; i < (long)N * K; i++) X[i] = (int8_t)((int)(ur() % 255u) - 127);
        int32_t *Y = (int32_t *)malloc((size_t)N * (size_t)M * sizeof(int32_t));
        int32_t *Yr = (int32_t *)malloc((size_t)N * (size_t)M * sizeof(int32_t));
        CHECK(kerna_reglut_matmul2(&W2, X, N, Y, NULL) == 0, "D7 matmul2 avx2 rc=0");
        force_env("scalar");
        CHECK(kerna_reglut_matmul2(&W2, X, N, Yr, NULL) == 0, "D7 matmul2 scalar rc=0");
        force_env("avx2");
        long d2 = 0;
        for (long i = 0; i < (long)N * M; i++) if (Y[i] != Yr[i]) d2++;
        CHECK(d2 == 0, "D7 matmul2 AVX2 == scalar bit-identical");
        printf("V146_REGLUT2_AVX2_DIFF=%ld\n", d2);
        i2_mat_free(&W2);
        free(t2); free(X); free(Y); free(Yr);
    }
#else
    printf("V146_AUTO_AVX2_CASES=0\nV146_AUTO_AVX2_ELEMS=0\nV146_AUTO_AVX2_DIFF=0\n"
           "V146_AUTO_AVX2_PARTS_MASK=0\nV146_REGLUT2_AVX2_DIFF=0\n");
#endif

    /* ---- scalar arm ---- */
    force_env("scalar");
    {
        const int M = 128, K = 64, N = 4;
        int8_t *trits; lut_mat_t W;
        make_weight(M, K, &trits, &W);
        int8_t *X = (int8_t *)malloc((size_t)N * (size_t)K);
        for (long i = 0; i < (long)N * K; i++) X[i] = (int8_t)((int)(ur() % 255u) - 127);
        int32_t *Yauto = (int32_t *)malloc((size_t)N * (size_t)M * sizeof(int32_t));
        kerna_reglut_ws_t wsA;
        kerna_reglut_ws_init(&wsA, M, K);
        kerna_dispatch_summary_t diag;
        CHECK(kerna_lut_mm_dispatch_auto(c4, &W, X, N, Yauto, &wsA, &diag) == 0,
              "D7 scalar auto rc=0");
        CHECK(diag.path == KERNA_LUT_PATH_SINGLE_THREAD_FAST, "D7 scalar env -> single_thread_fast");
        CHECK(kerna_reglut_simd_path() == 0, "D7 scalar env -> RegLUT path 0");
        int32_t *YR = (int32_t *)malloc((size_t)M * sizeof(int32_t));
        long diff = 0;
        for (int t = 0; t < N; t++) {
            ref_trits(trits, M, K, X + (size_t)t * K, YR);
            for (int r = 0; r < M; r++) if (Yauto[(size_t)t * M + r] != YR[r]) diff++;
        }
        CHECK(diff == 0, "D7 scalar env auto output == int64 ref");
        printf("V146_AUTO_SCALAR_PATH=%d\nV146_AUTO_SCALAR_DIFF=%ld\nV146_SCALAR_REGLUT_PATH_D7=%d\n",
               (int)diag.path, diff, kerna_reglut_simd_path());
        kerna_reglut_ws_free(&wsA);
        free(trits); free(X); free(Yauto); free(YR);
        lut_mat_free(&W);
    }

    /* ---- default arm (native VBMI build: path 512; AVX2-only build: path 2) - */
    reset_env_and_caches();
    {
        const int M = 512, K = 1024, N = 8;
        const int exp_rg = (kerna_dispatch_arch() >= KERNA_ARCH_AVX512_VBMI) ? 512 : 2;
        CHECK(kerna_reglut_simd_path() == exp_rg, "D7 default RegLUT path follows effective arch");
        int8_t *trits; lut_mat_t W;
        make_weight(M, K, &trits, &W);
        int8_t *X = (int8_t *)malloc((size_t)N * (size_t)K);
        for (long i = 0; i < (long)N * K; i++) X[i] = (int8_t)((int)(ur() % 255u) - 127);
        int32_t *Yauto = (int32_t *)malloc((size_t)N * (size_t)M * sizeof(int32_t));
        kerna_reglut_ws_t wsA;
        kerna_reglut_ws_init(&wsA, M, K);
        kerna_dispatch_summary_t diag;
        CHECK(kerna_lut_mm_dispatch_auto(c4, &W, X, N, Yauto, &wsA, &diag) == 0,
              "D7 default auto rc=0");
        int32_t *YR = (int32_t *)malloc((size_t)M * sizeof(int32_t));
        long diff = 0;
        for (int t = 0; t < N; t++) {
            ref_trits(trits, M, K, X + (size_t)t * K, YR);
            for (int r = 0; r < M; r++) if (Yauto[(size_t)t * M + r] != YR[r]) diff++;
        }
        CHECK(diff == 0, "D7 default auto output == int64 ref");
        printf("V146_DEFAULT_REGLUT_PATH_D7=%d\nV146_AUTO_DEFAULT_PATH=%d\nV146_AUTO_DEFAULT_DIFF=%ld\n",
               kerna_reglut_simd_path(), (int)diag.path, diff);
        kerna_reglut_ws_free(&wsA);
        free(trits); free(X); free(Yauto); free(YR);
        lut_mat_free(&W);
    }
    reset_env_and_caches();
}

/* ------------------------------------------------------------------------- */
/* D8: Core v2.1 selective-precision metadata helper                          */
/* ------------------------------------------------------------------------- */
static void run_d8_corev21_tests(void)
{
    int leaf_ok = 1;
    if (kerna_corev21_leaf_slot("wq") != 0) leaf_ok = 0;
    if (kerna_corev21_leaf_slot("wk") != 1) leaf_ok = 0;
    if (kerna_corev21_leaf_slot("wu") != 2) leaf_ok = 0;
    if (kerna_corev21_leaf_slot("blocks.0.wq") != 0) leaf_ok = 0;
    if (kerna_corev21_leaf_slot("layer2.attn.wk") != 1) leaf_ok = 0;
    if (kerna_corev21_leaf_slot("u_proj.wu") != 2) leaf_ok = 0;
    if (kerna_corev21_leaf_slot("wv") != -1) leaf_ok = 0;
    if (kerna_corev21_leaf_slot("wo") != -1) leaf_ok = 0;
    if (kerna_corev21_leaf_slot("fc1") != -1) leaf_ok = 0;
    if (kerna_corev21_leaf_slot("head") != -1) leaf_ok = 0;
    if (kerna_corev21_leaf_slot("wq_extra") != -1) leaf_ok = 0;
    if (kerna_corev21_leaf_slot("") != -1) leaf_ok = 0;
    if (kerna_corev21_leaf_slot(NULL) != -1) leaf_ok = 0;
    CHECK(leaf_ok == 1, "D8 leaf slot wq/wk/wu + prefixed + others/NULL");

    kerna_corev21_plan_t ps, pr;
    CHECK(kerna_corev21_plan_default(KERNA_COREV21_MODULE_SEQ, &ps) == 0,
          "D8 seq plan default rc=0");
    CHECK(kerna_corev21_plan_default(KERNA_COREV21_MODULE_ROLM, &pr) == 0,
          "D8 rolm plan default rc=0");
    CHECK(kerna_corev21_plan_default(7, &ps) == -1, "D8 invalid module -> -1");
    CHECK(kerna_corev21_plan_default(KERNA_COREV21_MODULE_SEQ, NULL) == -1,
          "D8 NULL plan -> -1");
    CHECK(kerna_corev21_plan_default(KERNA_COREV21_MODULE_SEQ, &ps) == 0 &&
          ps.fp32_mask == 0x7u && ps.trit_bits == 5 &&
          ps.rule_version == KERNA_COREV21_VERSION && ps.module == KERNA_COREV21_MODULE_SEQ,
          "D8 seq plan fields (mask 0x7, 5-trit, version)");
    CHECK(pr.fp32_mask == 0x0u && pr.module == KERNA_COREV21_MODULE_ROLM,
          "D8 rolm plan fields (mask 0x0, ROLM protection REJECT)");
    CHECK(kerna_corev21_default_mask(KERNA_COREV21_MODULE_SEQ) == 0x7u
          && kerna_corev21_default_mask(KERNA_COREV21_MODULE_ROLM) == 0x0u,
          "D8 default masks");

    /* only the two R61-verified plans pass */
    CHECK(kerna_corev21_plan_check(KERNA_COREV21_MODULE_SEQ, 0x7u) == 0,
          "D8 plan_check seq 0x7 verified");
    CHECK(kerna_corev21_plan_check(KERNA_COREV21_MODULE_ROLM, 0x0u) == 0,
          "D8 plan_check rolm 0x0 verified");
    CHECK(kerna_corev21_plan_check(KERNA_COREV21_MODULE_SEQ, 0x0u) == -1,
          "D8 plan_check seq 0x0 (v2.0 full trit5) unverified");
    CHECK(kerna_corev21_plan_check(KERNA_COREV21_MODULE_SEQ, 0x1u) == -1
          && kerna_corev21_plan_check(KERNA_COREV21_MODULE_SEQ, 0x3u) == -1
          && kerna_corev21_plan_check(KERNA_COREV21_MODULE_SEQ, 0x5u) == -1
          && kerna_corev21_plan_check(KERNA_COREV21_MODULE_SEQ, 0xFu) == -1,
          "D8 plan_check seq partial masks unverified");
    CHECK(kerna_corev21_plan_check(KERNA_COREV21_MODULE_ROLM, 0x7u) == -1
          && kerna_corev21_plan_check(KERNA_COREV21_MODULE_ROLM, 0x1u) == -1,
          "D8 plan_check rolm protected masks unverified (REJECT)");
    CHECK(kerna_corev21_plan_check(99, 0x7u) == -1, "D8 plan_check invalid module -1");
    CHECK(strcmp(kerna_corev21_mask_name(KERNA_COREV21_MODULE_SEQ, 0x7u),
                 "v2.1_selective_fp32_wq_wk_wu") == 0
          && strcmp(kerna_corev21_mask_name(KERNA_COREV21_MODULE_ROLM, 0x0u),
                    "v2.1_rolm_all_trit5") == 0
          && strcmp(kerna_corev21_mask_name(KERNA_COREV21_MODULE_SEQ, 0x1u),
                    "unverified_mask") == 0, "D8 mask names");
    CHECK(sizeof(kerna_corev21_plan_t) == 16, "D8 plan struct 16 bytes (zero weight data)");

    /* fp32_required: the +23.6pt A4 rule */
    CHECK(kerna_corev21_fp32_required(KERNA_COREV21_MODULE_SEQ, 0x7u, "wq") == 1
          && kerna_corev21_fp32_required(KERNA_COREV21_MODULE_SEQ, 0x7u, "wk") == 1
          && kerna_corev21_fp32_required(KERNA_COREV21_MODULE_SEQ, 0x7u, "wu") == 1,
          "D8 seq mask 0x7 protects wq/wk/wu");
    CHECK(kerna_corev21_fp32_required(KERNA_COREV21_MODULE_SEQ, 0x7u, "blocks.1.wq") == 1
          && kerna_corev21_fp32_required(KERNA_COREV21_MODULE_SEQ, 0x7u, "blocks.0.attn.wu") == 1,
          "D8 leaf-based protection on prefixed names");
    CHECK(kerna_corev21_fp32_required(KERNA_COREV21_MODULE_SEQ, 0x7u, "wv") == 0
          && kerna_corev21_fp32_required(KERNA_COREV21_MODULE_SEQ, 0x7u, "wb") == 0
          && kerna_corev21_fp32_required(KERNA_COREV21_MODULE_SEQ, 0x7u, "wb2") == 0
          && kerna_corev21_fp32_required(KERNA_COREV21_MODULE_SEQ, 0x7u, "wa") == 0
          && kerna_corev21_fp32_required(KERNA_COREV21_MODULE_SEQ, 0x7u, "wo") == 0
          && kerna_corev21_fp32_required(KERNA_COREV21_MODULE_SEQ, 0x7u, "fc1") == 0
          && kerna_corev21_fp32_required(KERNA_COREV21_MODULE_SEQ, 0x7u, "fc2") == 0
          && kerna_corev21_fp32_required(KERNA_COREV21_MODULE_SEQ, 0x7u, "head") == 0,
          "D8 seq mask 0x7 quantizes all other targets to 5-trit");
    CHECK(kerna_corev21_fp32_required(KERNA_COREV21_MODULE_SEQ, 0x0u, "wq") == 0,
          "D8 seq mask 0x0 quantizes wq too (v2.0)");
    CHECK(kerna_corev21_fp32_required(KERNA_COREV21_MODULE_ROLM, 0x0u, "block.wq") == 0
          && kerna_corev21_fp32_required(KERNA_COREV21_MODULE_ROLM, 0x0u, "block.wk") == 0
          && kerna_corev21_fp32_required(KERNA_COREV21_MODULE_ROLM, 0x0u, "block.wv") == 0,
          "D8 ROLM all-targets (block.wq/wk/wv protection REJECT)");

    /* enforce: quant list must contain no protected tensor */
    const char *full[] = { "blocks.0.wq", "blocks.0.wk", "blocks.0.wu", "blocks.0.wv",
                           "blocks.0.wb", "blocks.0.wb2", "blocks.0.wa", "blocks.0.wo",
                           "blocks.0.fc1", "blocks.0.fc2", "head" };
    const char *q_ok[] = { "blocks.0.wv", "blocks.0.wb", "blocks.0.wb2", "blocks.0.wa",
                           "blocks.0.wo", "blocks.0.fc1", "blocks.0.fc2", "head" };
    const char *q_bad[] = { "blocks.0.wv", "blocks.0.wq", "blocks.0.fc1" };
    int nv = -99, nk = -99;
    CHECK(kerna_corev21_check_quant_list(KERNA_COREV21_MODULE_SEQ, 0x7u, q_ok,
                                         (int)(sizeof(q_ok) / sizeof(q_ok[0])), &nv, &nk) == 0
          && nv == 0 && nk == 8, "D8 quant list without protected -> rc 0 (8 ok)");
    CHECK(kerna_corev21_check_quant_list(KERNA_COREV21_MODULE_SEQ, 0x7u, q_bad,
                                         (int)(sizeof(q_bad) / sizeof(q_bad[0])), &nv, &nk) == -1
          && nv == 1 && nk == 2, "D8 quant list with wq -> violation rc -1");
    CHECK(kerna_corev21_check_quant_list(KERNA_COREV21_MODULE_SEQ, 0x7u, NULL, 0, &nv, &nk) == 0
          && nv == 0 && nk == 0, "D8 empty quant list rc 0");
    CHECK(kerna_corev21_check_quant_list(KERNA_COREV21_MODULE_SEQ, 0x7u, NULL, 3, &nv, &nk) == -1,
          "D8 NULL quant list -> -1");
    CHECK(kerna_corev21_check_quant_list(KERNA_COREV21_MODULE_SEQ, 0x7u, q_ok, -1, &nv, &nk) == -1,
          "D8 negative n -> -1");
    /* ROLM: all-targets, block.wq is quantizable, no violation */
    CHECK(kerna_corev21_check_quant_list(KERNA_COREV21_MODULE_ROLM, 0x0u, full,
                                         (int)(sizeof(full) / sizeof(full[0])), &nv, &nk) == 0
          && nv == 0 && nk == 11, "D8 ROLM all-targets list has 0 violations");

    int nfp = -1, nt5 = -1;
    CHECK(kerna_corev21_audit_targets(KERNA_COREV21_MODULE_SEQ, 0x7u, full,
                                      (int)(sizeof(full) / sizeof(full[0])), &nfp, &nt5) == 0
          && nfp == 3 && nt5 == 8, "D8 audit seq full list: 3 fp32 / 8 trit5");
    const int audit_fp = nfp, audit_t5 = nt5;
    CHECK(kerna_corev21_audit_targets(KERNA_COREV21_MODULE_SEQ, 0x7u, full, -1, &nfp, &nt5) == -1,
          "D8 audit negative n -> -1");
    const char *bad_name[] = { "wv", "" };
    CHECK(kerna_corev21_audit_targets(KERNA_COREV21_MODULE_SEQ, 0x7u, bad_name, 2, &nfp, &nt5) == -1,
          "D8 audit empty name -> -1");

    (void)nv; (void)nk;
    printf("V146_COREV21_LEAF_OK=%d\nV146_COREV21_PLAN_BYTES=%zu\n"
           "V146_COREV21_PROTECTED=%d\nV146_COREV21_AUDIT_FP32=%d\nV146_COREV21_AUDIT_TRIT5=%d\n"
           "V146_COREV21_VIOL=1\nV146_COREV21_PLAN_CHECK_OK=%d\n",
           leaf_ok, sizeof(kerna_corev21_plan_t), audit_fp, audit_fp, audit_t5,
           kerna_corev21_plan_check(KERNA_COREV21_MODULE_SEQ, 0x7u) == 0 ? 1 : 0);
}

/* ------------------------------------------------------------------------- */

int main(void)
{
    const int quick = (getenv("V146_QUICK") && atoi(getenv("V146_QUICK")) != 0);
    printf("V146_START_DP_PATH=%d\nV146_START_REGLUT_PATH=%d\n",
           kerna_dp_simd_path(), kerna_reglut_simd_path());

    run_d1_tier_tests();

    setenv("KERNA_THREADS", "4", 1);
    setenv("KERNA_PAR_MIN_WORK", "1", 1);
    setenv("KERNA_POOL_SPIN", "0", 1);
    KernaCtx c4;
    kerna_ctx_init(&c4, (size_t)1 << 22);

    run_d2_d5_dp_tests(&c4, quick);
    run_d6_bench(quick);
    run_d7_reglut_env_tests(&c4);
    run_d8_corev21_tests();

    kerna_ctx_free(&c4);

    printf("V146_TESTS=%d\nV146_FAILS=%d\n", g_tests, g_fails);
    if (g_fails == 0) printf("V146_AVX2_COREV21_TESTS_PASS\n");
    return g_fails == 0 ? 0 : 1;
}
