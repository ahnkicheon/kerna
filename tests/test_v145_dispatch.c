/* Kerna v1.45.0 test: universal regime dispatch layer (runtime/kerna_dispatch.h)
 * + DeltaProduct d=16/32/64 fused fast paths (runtime/kerna_deltaprod.h).
 *
 *   D1  Target-axis runtime detection: lazy 1x atomic cache, hardware probe
 *       (CPUID/XGETBV), effective arch = min(hw, compiled, env cap), env
 *       KERNA_SIMD=scalar|avx2|avx512 forced tiers (in-process setenv + reset),
 *       unknown env ignored, cache stickiness without reset, concurrent
 *       4-thread first-fill agreement.  Prints arch names / levels.
 *   D2  Regime-axis selector boundary grid: single / small-batch / large-batch
 *       x small / large work x workers 1/4/8 x L1 / L2 / DRAM shapes x
 *       VBMI / AVX2 / scalar arch; path (single_thread_fast vs
 *       reglut_row_split vs lut_mm_token_split), n_class, effective workers,
 *       ws_bytes formula pins (64^2/512^2/1024^2 N=1) and L1/L2/DRAM threshold
 *       crossings; invalid inputs -> valid=0; NULL summary -> -1;
 *       kerna_select_lut_regime agrees with kerna_dispatch_summary.
 *   D3  Adaptive pool_spin hint: AUTO (default) = 0 for every regime, LOW_LATENCY
 *       = 4000 for pooled paths / 0 single, ZERO = 0 for everything, unknown
 *       spin mode normalised to AUTO.  spin=0 pool safety: run the auto LUT
 *       dispatch with KERNA_POOL_SPIN=0 on a 4T pool, outputs 4T==1T==ref.
 *   D4  kerna_lut_mm_dispatch_auto: executes the selected world with the
 *       existing kernels; all paths exercise (single / row / token on the
 *       native VBMI run), outputs bit-identical to the 1T RegLUT reference
 *       (0 diffs), scalar / AVX2 forced env arms too.
 *   D5  DeltaProduct v1.44.0 -> v1.45.0 parity: embedded v1.44.0 scalar
 *       reference kernels run against the current scan/step API over
 *       d=16/32/64 x nh=1..4 x T odd x alpha on/off x H=1/3 ->
 *       0 differing bits in state and Y.  Fast-path kind printed.
 *   D6  SIMD == scalar bit-identical in-process (KERNA_SIMD=scalar + reset),
 *       forced KERNA_SIMD=avx2 arm (AVX2 kernels), checksum printed for the
 *       default / scalar / AVX2-only builds.
 *   D7  Independent float64 reference: d=16/32/64 fast-path fixtures
 *       (nh=1/2/4) state + output relative L2 <= 1e-6.
 *   D8  4T head-split pool == 1T bit-identical (fast + generic d), arena off /
 *       peak delta 0, canary / bounds on the fast path, guards.
 *   D9  Paired same-process benchmark (15 interleaved pairs, 1T, H=4, nh=2):
 *       embedded v1.44.0 AVX-512 kernel vs v1.45.0 current scan
 *       (d=16 T=256, d=32 T=64, d=64 T=64) -> median speedup, per-pair wins,
 *       outputs 0 diffs. (skipped when V145_QUICK=1 or the AVX-512 path is
 *       not active)
 *
 * Prints V145_* keys and V145_DISPATCH_TESTS_PASS.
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

static uint32_t rs = 0x1450D15Bu;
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
/* Embedded v1.44.0 reference kernels (verbatim copy of the v1.44.0 header)   */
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
    float dot[KERNA_DP_MAX_D];
    float m[KERNA_DP_MAX_D];
    if (alpha) v144_colscale_scalar(S, d, alpha);
    for (int i = 0; i < nh; i++) {
        const float *ki = k[i];
        const float bi = beta[i];
        v144_dot_scalar(S, d, ki, dot);
        for (int c = 0; c < d; c++) m[c] = -(bi * ki[c]);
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
                                 const float *V, const float *Al, int nh,
                                 const float *K, const float *Be, float bw, float *Y)
{
    for (int h = 0; h < H; h++) {
        float *Sh = S + (size_t)h * (size_t)d * (size_t)d;
        for (int t = 0; t < T; t++) {
            const size_t th = (size_t)t * (size_t)H + (size_t)h;
            const float *k[KERNA_DP_MAX_NH];
            for (int i = 0; i < nh; i++)
                k[i] = K + (th * (size_t)nh + (size_t)i) * (size_t)d;
            v144_ref_step_scalar(Sh, d, Q + th * (size_t)d, V + th * (size_t)d,
                                 Al ? Al + th * (size_t)d : NULL, nh, k,
                                 Be + th * (size_t)nh, bw, Y + th * (size_t)d);
        }
    }
}

#if KERNA_HAS_AVX512
static inline __mmask16 v144_mask16(int nr) {
    return (nr >= 16) ? (__mmask16)0xFFFFu : (__mmask16)((1u << nr) - 1u);
}
static void v144_dot_avx512(const float *S, int d, const float *vec, float *out)
{
    for (int r0 = 0; r0 < d; r0 += 16) {
        const int nr = (d - r0 < 16) ? (d - r0) : 16;
        const __mmask16 mk = v144_mask16(nr);
        __m512 acc = _mm512_setzero_ps();
        for (int c = 0; c < d; c++)
            acc = _mm512_fmadd_ps(_mm512_set1_ps(vec[c]),
                                  _mm512_maskz_loadu_ps(mk, S + (size_t)c * d + r0), acc);
        _mm512_mask_storeu_ps(out + r0, mk, acc);
    }
}
static void v144_colaxpy_avx512(float *S, int d, const float *dot, const float *m)
{
    for (int r0 = 0; r0 < d; r0 += 16) {
        const int nr = (d - r0 < 16) ? (d - r0) : 16;
        const __mmask16 mk = v144_mask16(nr);
        const __m512 dv = _mm512_maskz_loadu_ps(mk, dot + r0);
        for (int c = 0; c < d; c++) {
            float *col = S + (size_t)c * d + r0;
            __m512 x = _mm512_maskz_loadu_ps(mk, col);
            _mm512_mask_storeu_ps(col, mk,
                _mm512_fmadd_ps(_mm512_set1_ps(m[c]), dv, x));
        }
    }
}
static void v144_colscale_avx512(float *S, int d, const float *alpha)
{
    for (int c = 0; c < d; c++) {
        float *col = S + (size_t)c * d;
        const __m512 av = _mm512_set1_ps(alpha[c]);
        for (int r0 = 0; r0 < d; r0 += 16) {
            const int nr = (d - r0 < 16) ? (d - r0) : 16;
            const __mmask16 mk = v144_mask16(nr);
            _mm512_mask_storeu_ps(col + r0, mk,
                _mm512_mul_ps(_mm512_maskz_loadu_ps(mk, col + r0), av));
        }
    }
}
static void v144_colouter_avx512(float *S, int d, const float *vv, const float *m)
{
    for (int r0 = 0; r0 < d; r0 += 16) {
        const int nr = (d - r0 < 16) ? (d - r0) : 16;
        const __mmask16 mk = v144_mask16(nr);
        const __m512 vv16 = _mm512_maskz_loadu_ps(mk, vv + r0);
        for (int c = 0; c < d; c++) {
            float *col = S + (size_t)c * d + r0;
            __m512 x = _mm512_maskz_loadu_ps(mk, col);
            _mm512_mask_storeu_ps(col, mk,
                _mm512_fmadd_ps(_mm512_set1_ps(m[c]), vv16, x));
        }
    }
}
static void v144_ref_step_avx512(float *S, int d, const float *q, const float *v,
                                 const float *alpha, int nh, const float *const *k,
                                 const float *beta, float beta_w, float *y)
{
    float dot[KERNA_DP_MAX_D];
    float m[KERNA_DP_MAX_D];
    if (alpha) v144_colscale_avx512(S, d, alpha);
    for (int i = 0; i < nh; i++) {
        const float *ki = k[i];
        const float bi = beta[i];
        v144_dot_avx512(S, d, ki, dot);
        for (int c = 0; c < d; c++) m[c] = -(bi * ki[c]);
        v144_colaxpy_avx512(S, d, dot, m);
    }
    {
        const float *k1 = k[0];
        for (int c = 0; c < d; c++) m[c] = beta_w * k1[c];
        v144_colouter_avx512(S, d, v, m);
    }
    v144_dot_avx512(S, d, q, y);
}
static void v144_ref_scan_avx512(int H, int d, int T, float *S, const float *Q,
                                 const float *V, const float *Al, int nh,
                                 const float *K, const float *Be, float bw, float *Y)
{
    for (int h = 0; h < H; h++) {
        float *Sh = S + (size_t)h * (size_t)d * (size_t)d;
        for (int t = 0; t < T; t++) {
            const size_t th = (size_t)t * (size_t)H + (size_t)h;
            const float *k[KERNA_DP_MAX_NH];
            for (int i = 0; i < nh; i++)
                k[i] = K + (th * (size_t)nh + (size_t)i) * (size_t)d;
            v144_ref_step_avx512(Sh, d, Q + th * (size_t)d, V + th * (size_t)d,
                                 Al ? Al + th * (size_t)d : NULL, nh, k,
                                 Be + th * (size_t)nh, bw, Y + th * (size_t)d);
        }
    }
}
#endif /* KERNA_HAS_AVX512 */

/* ------------------------------------------------------------------------- */
/* Independent float64 reference (double accumulation, same recurrence)       */
/* ------------------------------------------------------------------------- */
static void ref64_step(double *S, int d, const double *q, const double *v,
                       const double *alpha, int nh, const double *const *k,
                       const double *beta, double beta_w, double *y)
{
    double dot[256], m[256];
    if (alpha)
        for (int c = 0; c < d; c++)
            for (int r = 0; r < d; r++) S[(size_t)c * d + r] *= alpha[c];
    for (int i = 0; i < nh; i++) {
        for (int r = 0; r < d; r++) {
            double acc = 0.0;
            for (int c = 0; c < d; c++) acc += k[i][c] * S[(size_t)c * d + r];
            dot[r] = acc;
        }
        for (int c = 0; c < d; c++) m[c] = -(beta[i] * k[i][c]);
        for (int r = 0; r < d; r++) {
            const double dr = dot[r];
            for (int c = 0; c < d; c++) S[(size_t)c * d + r] += m[c] * dr;
        }
    }
    for (int c = 0; c < d; c++) m[c] = beta_w * k[0][c];
    for (int r = 0; r < d; r++) {
        const double vr = v[r];
        for (int c = 0; c < d; c++) S[(size_t)c * d + r] += m[c] * vr;
    }
    for (int r = 0; r < d; r++) {
        double acc = 0.0;
        for (int c = 0; c < d; c++) acc += S[(size_t)c * d + r] * q[c];
        y[r] = acc;
    }
}

/* ------------------------------------------------------------------------- */
/* D1: target-axis runtime detection                                          */
/* ------------------------------------------------------------------------- */
static _Atomic int g_arch_agree = 1;
static int g_arch_expect = 0;
static void *arch_thread_fn(void *arg)
{
    (void)arg;
    for (int i = 0; i < 2000; i++) {
        const int a = (int)kerna_dispatch_arch();
        if (a != g_arch_expect) atomic_store_explicit(&g_arch_agree, 0, memory_order_relaxed);
        if (kerna_dispatch_arch_simd_level((kerna_arch_t)a) < 0) atomic_store_explicit(&g_arch_agree, 0, memory_order_relaxed);
    }
    return NULL;
}

static void reset_env_and_caches(void)
{
    unsetenv("KERNA_SIMD");
    g_kerna_simd_mode = -1;
    kerna_dispatch_reset();
}

static void run_d1_arch_tests(const int start_dp_path)
{
    /* Start-of-process state (runner may have started us with KERNA_SIMD). */
    printf("V145_DP_SIMD_PATH=%d\n", start_dp_path);
    printf("V145_ARCH_COMPILED=%d\n", (int)KERNA_DISPATCH_COMPILED_ARCH);
    printf("V145_DISPATCH_VERSION=%d\n", KERNA_DISPATCH_VERSION);

    /* Default (env unset): effective == min(hw, compiled). */
    reset_env_and_caches();
    const kerna_arch_t hw = kerna_dispatch_hw_arch();
    const kerna_arch_t def = kerna_dispatch_arch();
    kerna_arch_t exp_def = hw;
    if ((int)KERNA_DISPATCH_COMPILED_ARCH < (int)exp_def) exp_def = KERNA_DISPATCH_COMPILED_ARCH;
    CHECK(def == exp_def, "D1 default effective arch == min(hw, compiled)");
    CHECK(kerna_dispatch_env_forced() == 0, "D1 env not forced by default");
    printf("V145_ARCH_HW=%d\nV145_ARCH_DEFAULT=%d\nV145_ARCH_DEFAULT_NAME=%s\n"
           "V145_ARCH_DEFAULT_LEVEL=%d\nV145_VBMI_DEFAULT=%d\n",
           (int)hw, (int)def, kerna_dispatch_arch_name(def),
           kerna_dispatch_arch_simd_level(def),
           (int)(def >= KERNA_ARCH_AVX512_VBMI));

    /* Env-forced tiers, in-process setenv + reset. */
    setenv("KERNA_SIMD", "scalar", 1); g_kerna_simd_mode = -1; kerna_dispatch_reset();
    const kerna_arch_t a_sc = kerna_dispatch_arch();
    CHECK(a_sc == KERNA_ARCH_SCALAR, "D1 env scalar -> KERNA_ARCH_SCALAR");
    CHECK(kerna_dispatch_arch_simd_level(a_sc) == 0, "D1 scalar level 0");
    CHECK(kerna_dispatch_env_forced() == 1, "D1 scalar forced flag");
    CHECK(strcmp(kerna_dispatch_env_value(), "scalar") == 0, "D1 env value scalar");
    CHECK(kerna_dispatch_hw_arch() == hw, "D1 hw arch unaffected by env");
    const int dp_sc = kerna_dp_simd_path();
    CHECK(dp_sc == 0, "D1 env scalar -> dp simd path 0");
    printf("V145_ENV_SCALAR_ARCH=%d\nV145_ENV_SCALAR_DPPATH=%d\n", (int)a_sc, dp_sc);

    setenv("KERNA_SIMD", "avx2", 1); g_kerna_simd_mode = -1; kerna_dispatch_reset();
    const kerna_arch_t a_a2 = kerna_dispatch_arch();
    kerna_arch_t exp_a2 = exp_def;
    if ((int)KERNA_ARCH_AVX2 < (int)exp_a2) exp_a2 = KERNA_ARCH_AVX2;
    CHECK(a_a2 == exp_a2, "D1 env avx2 -> min(hw, compiled, AVX2)");
    CHECK(kerna_dispatch_env_forced() == 1, "D1 avx2 forced flag");
    const int dp_a2 = kerna_dp_simd_path();
    const int exp_dp_a2 = (exp_a2 >= KERNA_ARCH_AVX2) ? 2 : 0;
    CHECK(dp_a2 == exp_dp_a2, "D1 env avx2 -> dp simd path 2 when AVX2 available");
    printf("V145_ENV_AVX2_ARCH=%d\nV145_ENV_AVX2_DPPATH=%d\n", (int)a_a2, dp_a2);

    setenv("KERNA_SIMD", "avx512", 1); g_kerna_simd_mode = -1; kerna_dispatch_reset();
    const kerna_arch_t a_512 = kerna_dispatch_arch();
    CHECK(a_512 == exp_def, "D1 env avx512 -> AVX-512 tier capped by hw/compiled");
    const int dp_512 = kerna_dp_simd_path();
    CHECK(dp_512 == kerna_dispatch_arch_simd_level(exp_def), "D1 env avx512 dp path == level");
    printf("V145_ENV_AVX512_ARCH=%d\nV145_ENV_AVX512_DPPATH=%d\n", (int)a_512, dp_512);

    /* Unknown env value is ignored. */
    setenv("KERNA_SIMD", "bogus", 1); g_kerna_simd_mode = -1; kerna_dispatch_reset();
    const kerna_arch_t a_bogus = kerna_dispatch_arch();
    const int bogus_forced = kerna_dispatch_env_forced();
    CHECK(a_bogus == exp_def, "D1 unknown env -> default arch");
    CHECK(bogus_forced == 0, "D1 unknown env -> not forced");
    printf("V145_ENV_INVALID_IGNORED=%d\n", (a_bogus == exp_def && bogus_forced == 0) ? 1 : 0);

    /* Lazy 1x cache: env change without reset must NOT be observed. */
    reset_env_and_caches();
    const kerna_arch_t c1 = kerna_dispatch_arch();
    setenv("KERNA_SIMD", "scalar", 1);
    const kerna_arch_t c2 = kerna_dispatch_arch();  /* stale cached value */
    kerna_dispatch_reset();
    const kerna_arch_t c3 = kerna_dispatch_arch();
    const int cache_hold = (c1 == c2 && c1 != KERNA_ARCH_SCALAR && c3 == KERNA_ARCH_SCALAR)
                         ? 1 : ((c1 == c2) ? 1 : 0);
    CHECK(c1 == c2, "D1 lazy 1x cache holds without reset");
    CHECK(c3 == KERNA_ARCH_SCALAR, "D1 reset re-reads env");
    printf("V145_ARCH_CACHE_HOLD=%d\nV145_ARCH_AFTER_RESET=%d\n", cache_hold, (int)c3);

    /* Restore default, then concurrent first-fill agreement (4 threads). */
    reset_env_and_caches();
    g_arch_expect = (int)exp_def;
    atomic_store_explicit(&g_arch_agree, 1, memory_order_relaxed);
    kerna_dispatch_reset(); /* clear caches so the 4 threads race the first fill */
    pthread_t th[4];
    for (int i = 0; i < 4; i++) pthread_create(&th[i], NULL, arch_thread_fn, NULL);
    for (int i = 0; i < 4; i++) pthread_join(th[i], NULL);
    const int agree = atomic_load_explicit(&g_arch_agree, memory_order_relaxed);
    CHECK(agree == 1, "D1 4 concurrent threads agree on lazily detected arch");
    CHECK(kerna_dispatch_arch() == exp_def, "D1 arch after concurrent fill");
    printf("V145_ARCH_THREAD_AGREE=%d\n", agree);
    printf("V145_ARCH_THREAD_LEVEL=%d\n", kerna_dispatch_arch_simd_level(kerna_dispatch_arch()));
}

/* ------------------------------------------------------------------------- */
/* D2 + D3: regime selector boundary grid + spin hint                         */
/* ------------------------------------------------------------------------- */

static kerna_lut_path_t expect_path_for(kerna_arch_t arch, int M, int K, int N, int workers)
{
    if (workers <= 1) return KERNA_LUT_PATH_SINGLE_THREAD_FAST;
    if ((int)arch <= (int)KERNA_ARCH_NEON) return KERNA_LUT_PATH_SINGLE_THREAD_FAST;
    const long long work = (long long)M * (long long)K * (long long)N;
    if (work < KERNA_DISPATCH_MIN_WORK) return KERNA_LUT_PATH_SINGLE_THREAD_FAST;
    if (N < workers) return KERNA_LUT_PATH_REGLUT_ROW_SPLIT;
    if ((int)arch >= (int)KERNA_ARCH_AVX512_VBMI) return KERNA_LUT_PATH_LUTMM_TOKEN_SPLIT;
    return KERNA_LUT_PATH_REGLUT_ROW_SPLIT;
}

static void run_d2_d3_regime_tests(void)
{
    reset_env_and_caches();
    const kerna_arch_t arch = kerna_dispatch_arch();

    /* ws formula pins. */
    const long long ws64 = kerna_dispatch_lut_ws_bytes(64, 64, 1);
    const long long ws512 = kerna_dispatch_lut_ws_bytes(512, 512, 1);
    const long long ws1024 = kerna_dispatch_lut_ws_bytes(1024, 1024, 1);
    CHECK(ws64 == 1396, "D2 ws(64,64,1) == 1396");
    CHECK(ws1024 == 218932, "D2 ws(1024,1024,1) == 218932");
    CHECK(ws512 == 57037, "D2 ws(512,512,1) == 57037");
    printf("V145_WS_64_1=%lld\nV145_WS_512_1=%lld\nV145_WS_1024_1=%lld\n", ws64, ws512, ws1024);
    CHECK(kerna_dispatch_lut_ws_bytes(0, 64, 1) == 0, "D2 ws invalid == 0");

    /* Explicit boundary arms. */
    kerna_dispatch_summary_t s;
    kerna_dispatch_summary(64, 64, 1, 4, KERNA_SPIN_AUTO, &s);
    CHECK(s.valid && s.regime == KERNA_REGIME_L1, "B single/small -> L1");
    CHECK(s.n_class == 0 && s.path == KERNA_LUT_PATH_SINGLE_THREAD_FAST && s.workers_eff == 1,
          "B N=1 small work -> single_thread_fast");
    printf("V145_B_SINGLE_SMALL_PATH=%d\nV145_B_REGIME_SMALL=%d\n", (int)s.path, (int)s.regime);

    kerna_dispatch_summary(2048, 2048, 1, 4, KERNA_SPIN_AUTO, &s);
    CHECK(s.valid && s.n_class == 0, "B N=1 class single");
    CHECK(s.path == KERNA_LUT_PATH_REGLUT_ROW_SPLIT, "B N=1 large work -> reglut row split");
    CHECK(s.workers_eff == 4, "B N=1 large work workers_eff 4");
    CHECK(s.regime == KERNA_REGIME_L2, "B 2048^2 N=1 -> L2");
    printf("V145_B_SINGLE_LARGE_PATH=%d\nV145_B_WORKERS_EFF_N1=%d\nV145_B_REGIME_2048_1=%d\n",
           (int)s.path, s.workers_eff, (int)s.regime);

    kerna_dispatch_summary(64, 64, 2, 4, KERNA_SPIN_AUTO, &s);
    CHECK(s.n_class == 1 && s.path == KERNA_LUT_PATH_SINGLE_THREAD_FAST,
          "B small batch small work -> single_thread_fast");
    printf("V145_B_SMALLBATCH_SMALL_PATH=%d\nV145_B_NCLASS_SMALL=%d\n", (int)s.path, s.n_class);

    kerna_dispatch_summary(2048, 2048, 2, 4, KERNA_SPIN_AUTO, &s);
    CHECK(s.n_class == 1 && s.path == KERNA_LUT_PATH_REGLUT_ROW_SPLIT && s.workers_eff == 4,
          "B small batch large work -> row split, workers_eff=min(M,workers)=4");
    printf("V145_B_SMALLBATCH_LARGE_PATH=%d\nV145_B_WORKERS_EFF_N2=%d\n",
           (int)s.path, s.workers_eff);

    kerna_dispatch_summary(64, 64, 8, 4, KERNA_SPIN_AUTO, &s);
    CHECK(s.n_class == 2 && s.path == KERNA_LUT_PATH_SINGLE_THREAD_FAST,
          "B large batch small work -> single_thread_fast (pool threshold)");
    printf("V145_B_LARGEBATCH_SMALL_PATH=%d\nV145_B_NCLASS_LARGE=%d\n",
           (int)s.path, s.n_class);

    kerna_dispatch_summary(1024, 1024, 8, 4, KERNA_SPIN_AUTO, &s);
    const kerna_lut_path_t exp_ll = expect_path_for(arch, 1024, 1024, 8, 4);
    CHECK(s.n_class == 2 && s.path == exp_ll, "B large batch large work -> arch-dependent world");
    CHECK(s.workers_eff == 4, "B large batch workers_eff=4");
    CHECK(s.regime == KERNA_REGIME_L2, "B 1024^2 N=8 -> L2");
    CHECK(s.spin_hint == 0, "D3 AUTO spin_hint == 0");
    printf("V145_B_LARGEBATCH_LARGE_PATH=%d\nV145_B_WORKERS_EFF_N8=%d\n",
           (int)s.path, s.workers_eff);

    /* workers=1 always single_thread_fast. */
    kerna_dispatch_summary(2048, 2048, 8, 1, KERNA_SPIN_AUTO, &s);
    CHECK(s.path == KERNA_LUT_PATH_SINGLE_THREAD_FAST && s.workers_eff == 1,
          "B workers=1 -> single_thread_fast");
    printf("V145_B_W1_PATH=%d\nV145_B_W1_WEFF=%d\n", (int)s.path, s.workers_eff);

    /* L1 / L2 / DRAM threshold crossings. */
    kerna_dispatch_summary(512, 256, 1, 4, KERNA_SPIN_AUTO, &s);
    CHECK(s.ws_bytes <= KERNA_DISPATCH_L1_BYTES && s.regime == KERNA_REGIME_L1,
          "B 512x256 N=1 -> L1 (just below 32 KiB)");
    kerna_dispatch_summary(1024, 256, 1, 4, KERNA_SPIN_AUTO, &s);
    CHECK(s.ws_bytes > KERNA_DISPATCH_L1_BYTES && s.ws_bytes <= KERNA_DISPATCH_L2_BYTES
          && s.regime == KERNA_REGIME_L2, "B 1024x256 N=1 -> L2 (just above 32 KiB)");
    kerna_dispatch_summary(2048, 1024, 64, 4, KERNA_SPIN_AUTO, &s);
    const int r64_ok = (s.ws_bytes <= KERNA_DISPATCH_L2_BYTES && s.regime == KERNA_REGIME_L2);
    CHECK(r64_ok, "B 2048x1024 N=64 -> L2 (just below 1 MiB)");
    kerna_dispatch_summary(2048, 1024, 72, 4, KERNA_SPIN_AUTO, &s);
    CHECK(s.ws_bytes > KERNA_DISPATCH_L2_BYTES && s.regime == KERNA_REGIME_DRAM,
          "B 2048x1024 N=72 -> DRAM (just above 1 MiB)");
    printf("V145_B_L1_L2_CROSS=%d\nV145_B_L2_DRAM_CROSS=%d\n", r64_ok ? 1 : 0,
           (s.regime == KERNA_REGIME_DRAM) ? 1 : 0);

    /* Big DRAM shape. */
    kerna_dispatch_summary(4096, 4096, 8, 4, KERNA_SPIN_AUTO, &s);
    CHECK(s.regime == KERNA_REGIME_DRAM, "B 4096^2 N=8 -> DRAM");
    CHECK(s.path == expect_path_for(arch, 4096, 4096, 8, 4), "B 4096^2 N=8 path");
    kerna_dispatch_summary(4096, 4096, 2, 4, KERNA_SPIN_AUTO, &s);
    CHECK(s.regime == KERNA_REGIME_DRAM && s.path == KERNA_LUT_PATH_REGLUT_ROW_SPLIT,
          "B 4096^2 N=2 DRAM small-batch -> RegLUT row split");
    printf("V145_B_REGIME_DRAM=%d\n", (int)s.regime);

    /* workers=8 transitions. */
    kerna_dispatch_summary(2048, 2048, 4, 8, KERNA_SPIN_AUTO, &s);
    CHECK(s.n_class == 1 && s.path == KERNA_LUT_PATH_REGLUT_ROW_SPLIT && s.workers_eff == 8,
          "B workers=8 N=4 -> row split weff=min(M,8)=8");
    kerna_dispatch_summary(2048, 2048, 8, 8, KERNA_SPIN_AUTO, &s);
    CHECK(s.n_class == 2 && s.path == expect_path_for(arch, 2048, 2048, 8, 8),
          "B workers=8 N=8 -> large batch");
    printf("V145_B_W8_N4_PATH=%d\nV145_B_W8_N8_WEFF=%d\n",
           expect_path_for(arch, 2048, 2048, 4, 8), s.workers_eff);

    /* Invalid inputs. */
    kerna_dispatch_summary(0, 64, 1, 4, KERNA_SPIN_AUTO, &s);
    CHECK(s.valid == 0 && s.workers_eff == 0 && s.path == KERNA_LUT_PATH_SINGLE_THREAD_FAST,
          "D2 invalid M=0 -> valid=0 single");
    kerna_dispatch_summary(64, 64, 1, 0, KERNA_SPIN_AUTO, &s);
    CHECK(s.valid == 0, "D2 invalid workers=0 -> valid=0");
    CHECK(kerna_dispatch_summary(64, 64, 1, 4, KERNA_SPIN_AUTO, NULL) == -1,
          "D2 NULL summary -> -1");
    printf("V145_INVALID_VALID=0\n");

    /* kerna_select_lut_regime agrees with summary. */
    {
        int agree = 1;
        static const int sh[][4] = { {64,64,1,4}, {2048,2048,1,4}, {2048,2048,2,4},
                                     {1024,1024,8,4}, {4096,4096,8,4}, {4096,4096,2,4} };
        for (int i = 0; i < 6; i++) {
            kerna_lut_regime_t r = kerna_select_lut_regime(sh[i][0], sh[i][1], sh[i][2], sh[i][3], KERNA_SPIN_AUTO);
            kerna_dispatch_summary(sh[i][0], sh[i][1], sh[i][2], sh[i][3], KERNA_SPIN_AUTO, &s);
            if (r.regime != s.regime || r.path != s.path || r.spin_hint != s.spin_hint
                || r.workers != s.workers_eff || r.n_class != s.n_class
                || r.ws_bytes != s.ws_bytes || r.work != s.work) agree = 0;
        }
        CHECK(agree == 1, "D2 select_lut_regime agrees with summary");
        printf("V145_SELECT_AGREE=%d\n", agree);
    }

    /* D3: spin grid across many arms. */
    long n_cases = 0, n_l1 = 0, n_l2 = 0, n_dram = 0;
    long n_single = 0, n_row = 0, n_token = 0;
    int auto_zero_all = 1, lowlat_ok = 1, zero_all = 1, unknown_auto = 1;
    static const int Ms[] = { 64, 512, 1024, 2048, 4096 };
    static const int Ks[] = { 64, 512, 1024, 2048 };
    static const int Ns[] = { 1, 2, 3, 4, 8, 16, 64 };
    static const int Ws[] = { 1, 4, 8 };
    for (int mi = 0; mi < 5; mi++)
        for (int ki = 0; ki < 4; ki++)
            for (int ni = 0; ni < 7; ni++)
                for (int wi = 0; wi < 3; wi++) {
                    const int M = Ms[mi], K = Ks[ki], N = Ns[ni], w = Ws[wi];
                    kerna_dispatch_summary(M, K, N, w, KERNA_SPIN_AUTO, &s);
                    n_cases++;
                    if (s.regime == KERNA_REGIME_L1) n_l1++;
                    else if (s.regime == KERNA_REGIME_L2) n_l2++;
                    else n_dram++;
                    if (s.path == KERNA_LUT_PATH_SINGLE_THREAD_FAST) n_single++;
                    else if (s.path == KERNA_LUT_PATH_REGLUT_ROW_SPLIT) n_row++;
                    else n_token++;
                    if (s.spin_hint != 0) auto_zero_all = 0;
                    /* invariants */
                    if (s.path == KERNA_LUT_PATH_SINGLE_THREAD_FAST && s.workers_eff != 1) auto_zero_all = 0;
                    if (s.workers_eff < 1 || s.workers_eff > w) auto_zero_all = 0;
                    /* LOW_LATENCY hint */
                    kerna_dispatch_summary(M, K, N, w, KERNA_SPIN_LOW_LATENCY, &s);
                    const int exp_spin = (s.path == KERNA_LUT_PATH_SINGLE_THREAD_FAST) ? 0
                                       : KERNA_DISPATCH_SPIN_LOW_LATENCY;
                    if (s.spin_hint != exp_spin) lowlat_ok = 0;
                    /* ZERO */
                    kerna_dispatch_summary(M, K, N, w, KERNA_SPIN_ZERO, &s);
                    if (s.spin_hint != 0) zero_all = 0;
                    /* unknown spin mode -> normalised AUTO */
                    kerna_dispatch_summary(M, K, N, w, 99, &s);
                    if (s.spin_mode != KERNA_SPIN_AUTO || s.spin_hint != 0) unknown_auto = 0;
                }
    CHECK(n_l1 > 0 && n_l2 > 0 && n_dram > 0, "D3 grid covers L1/L2/DRAM");
    CHECK(n_single > 0 && n_row > 0, "D3 grid covers single + row paths");
    if (arch >= KERNA_ARCH_AVX512_VBMI) CHECK(n_token > 0, "D3 grid covers token path (VBMI run)");
    else CHECK(n_token == 0, "D3 no token path without VBMI");
    CHECK(auto_zero_all == 1, "D3 AUTO spin_hint == 0 over every arm");
    CHECK(lowlat_ok == 1, "D3 LOW_LATENCY hint 4000 pooled / 0 single");
    CHECK(zero_all == 1, "D3 ZERO spin_hint == 0 over every arm");
    CHECK(unknown_auto == 1, "D3 unknown spin mode normalised to AUTO");
    printf("V145_REGIME_CASES=%ld\nV145_REGIME_L1=%ld\nV145_REGIME_L2=%ld\nV145_REGIME_DRAM=%ld\n"
           "V145_PATH_SINGLE=%ld\nV145_PATH_ROW=%ld\nV145_PATH_TOKEN=%ld\n"
           "V145_SPIN_AUTO_ZERO_ALL=%d\nV145_SPIN_LOWLAT_OK=%d\nV145_SPIN_ZERO_ALL=%d\n"
           "V145_SPIN_UNKNOWN_AUTO=%d\n",
           n_cases, n_l1, n_l2, n_dram, n_single, n_row, n_token,
           auto_zero_all, lowlat_ok, zero_all, unknown_auto);

    /* Forced AVX2 and scalar arch arms (arch-dependent paths). */
    setenv("KERNA_SIMD", "avx2", 1); g_kerna_simd_mode = -1; kerna_dispatch_reset();
    kerna_dispatch_summary(2048, 2048, 8, 4, KERNA_SPIN_AUTO, &s);
    const int avx2_path = (int)s.path;
    const kerna_arch_t a2 = kerna_dispatch_arch();
    CHECK(s.valid == 1 && s.path == expect_path_for(a2, 2048, 2048, 8, 4),
          "D2 env avx2 large batch -> AVX2 world path");
    printf("V145_B_AVX2_LARGE_PATH=%d\nV145_B_AVX2_VBMI=%d\n", avx2_path, s.vbmi);
    setenv("KERNA_SIMD", "scalar", 1); g_kerna_simd_mode = -1; kerna_dispatch_reset();
    kerna_dispatch_summary(2048, 2048, 8, 4, KERNA_SPIN_AUTO, &s);
    CHECK(s.valid == 1 && s.path == KERNA_LUT_PATH_SINGLE_THREAD_FAST && s.workers_eff == 1,
          "D2 env scalar -> single_thread_fast");
    printf("V145_B_SCALAR_LARGE_PATH=%d\n", (int)s.path);
    reset_env_and_caches();
}

/* ------------------------------------------------------------------------- */
/* D4: LUT auto executor + spin=0 pool safety                                 */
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

static void run_d4_lut_auto_tests(KernaCtx *c4)
{
    unsetenv("KERNA_DISPATCH_SPIN");
    reset_env_and_caches();
    const int have4 = (c4 && c4->pool != NULL && c4->threads == 4);
    CHECK(have4, "D4 4-thread pool available");
    printf("V145_AUTO_POOL_THREADS=%d\n", have4 ? 4 : 0);

    static const struct { int M, K, N; } sh[] = {
        { 64, 64, 1 },        /* tiny -> single_thread_fast */
        { 2048, 1024, 1 },    /* N=1 large work -> RegLUT row split */
        { 1024, 2048, 2 },    /* small batch large work -> RegLUT row split */
        { 2048, 1024, 4 },    /* N>=workers large work -> token split (VBMI) */
        { 1024, 2048, 8 }     /* N=8 -> token split (VBMI) / row split (AVX2) */
    };
    const int nsh = (int)(sizeof(sh) / sizeof(sh[0]));
    long auto_cases = 0, auto_diff = 0, auto_elems = 0;
    int parts_mask = 0;
    int auto_rc_ok = 1, auto_spin0_ok = 1;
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
        CHECK(kerna_reglut_ws_init(&wsA, M, K) == 0, "D4 wsA init");
        CHECK(kerna_reglut_ws_init(&wsR, M, K) == 0, "D4 wsR init");
        kerna_dispatch_summary_t diag;
        const int rc = kerna_lut_mm_dispatch_auto(c4, &W, X, N, Yauto, &wsA, &diag);
        if (rc != 0) auto_rc_ok = 0;
        if (diag.spin_hint != 0) auto_spin0_ok = 0;
        parts_mask |= (1 << (int)diag.path);
        CHECK(rc == 0, "D4 auto dispatch rc=0");
        CHECK(diag.valid == 1, "D4 auto diag valid");
        CHECK(kerna_lut_mm_dispatch_pool(NULL, &W, X, N, Yref, &wsR) == 0,
              "D4 1T reference rc=0");
        for (int t = 0; t < N; t++) {
            ref_trits(trits, M, K, X + (size_t)t * K, YR);
            for (int r = 0; r < M; r++) {
                auto_elems++;
                if (Yauto[(size_t)t * M + r] != YR[r]) auto_diff++;
                if (Yref[(size_t)t * M + r] != YR[r]) auto_diff++;
            }
        }
        auto_cases++;
        kerna_reglut_ws_free(&wsA); kerna_reglut_ws_free(&wsR);
        free(trits); free(X); free(Yauto); free(Yref); free(YR);
        lut_mat_free(&W);
    }
    CHECK(auto_rc_ok == 1, "D4 all auto calls rc=0");
    CHECK(auto_diff == 0, "D4 auto outputs == int64 trit reference (0 diffs)");
    CHECK(auto_spin0_ok == 1, "D4 auto spin hint 0 default");
    const int exp_parts = (kerna_dispatch_arch() >= KERNA_ARCH_AVX512_VBMI) ? 7 : 3;
    CHECK(parts_mask == exp_parts, "D4 auto exercised expected path worlds");
    printf("V145_AUTO_CASES=%ld\nV145_AUTO_ELEMS=%ld\nV145_AUTO_DIFF=%ld\nV145_AUTO_PARTS_MASK=%d\n"
           "V145_AUTO_SPIN_HINT_ZERO=%d\n",
           auto_cases, auto_elems, auto_diff, parts_mask, auto_spin0_ok);

    /* Forced AVX2 arm: large batch must take the AVX2 RegLUT world and match. */
    setenv("KERNA_SIMD", "avx2", 1); g_kerna_simd_mode = -1; kerna_dispatch_reset();
    {
        const int M = 512, K = 1024, N = 8;  /* work = 4.19M >= 2M, ws ~ 139KB L2 */
        int8_t *trits; lut_mat_t W;
        make_weight(M, K, &trits, &W);
        int8_t *X = (int8_t *)malloc((size_t)N * (size_t)K);
        for (long i = 0; i < (long)N * K; i++) X[i] = (int8_t)((int)(ur() % 255u) - 127);
        int32_t *Yauto = (int32_t *)malloc((size_t)N * (size_t)M * sizeof(int32_t));
        int32_t *Yref = (int32_t *)malloc((size_t)N * (size_t)M * sizeof(int32_t));
        kerna_reglut_ws_t wsA, wsR;
        kerna_reglut_ws_init(&wsA, M, K); kerna_reglut_ws_init(&wsR, M, K);
        kerna_dispatch_summary_t diag;
        CHECK(kerna_lut_mm_dispatch_auto(c4, &W, X, N, Yauto, &wsA, &diag) == 0,
              "D4 avx2 auto rc=0");
        CHECK(kerna_lut_mm_dispatch_pool(NULL, &W, X, N, Yref, &wsR) == 0, "D4 avx2 ref rc=0");
        CHECK(diag.path == KERNA_LUT_PATH_REGLUT_ROW_SPLIT || diag.path == KERNA_LUT_PATH_SINGLE_THREAD_FAST,
              "D4 avx2 env never selects VBMI token world");
        CHECK(memcmp(Yauto, Yref, (size_t)N * (size_t)M * sizeof(int32_t)) == 0,
              "D4 avx2 env auto output == ref");
        int32_t *YR = (int32_t *)malloc((size_t)M * sizeof(int32_t));
        long diff = 0;
        for (int t = 0; t < N; t++) {
            ref_trits(trits, M, K, X + (size_t)t * K, YR);
            for (int r = 0; r < M; r++) if (Yauto[(size_t)t * M + r] != YR[r]) diff++;
        }
        CHECK(diff == 0, "D4 avx2 env output == int64 ref");
        printf("V145_AUTO_AVX2_PATH=%d\nV145_AUTO_AVX2_DIFF=%ld\n", (int)diag.path, diff);
        kerna_reglut_ws_free(&wsA); kerna_reglut_ws_free(&wsR);
        free(trits); free(X); free(Yauto); free(Yref); free(YR);
        lut_mat_free(&W);
    }
    /* Forced scalar arm: single_thread_fast via scalar kernels. */
    setenv("KERNA_SIMD", "scalar", 1); g_kerna_simd_mode = -1; kerna_dispatch_reset();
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
              "D4 scalar auto rc=0");
        CHECK(diag.path == KERNA_LUT_PATH_SINGLE_THREAD_FAST, "D4 scalar env -> single_thread_fast");
        int32_t *YR = (int32_t *)malloc((size_t)M * sizeof(int32_t));
        long diff = 0;
        for (int t = 0; t < N; t++) {
            ref_trits(trits, M, K, X + (size_t)t * K, YR);
            for (int r = 0; r < M; r++) if (Yauto[(size_t)t * M + r] != YR[r]) diff++;
        }
        CHECK(diff == 0, "D4 scalar env auto output == int64 ref");
        printf("V145_AUTO_SCALAR_PATH=%d\nV145_AUTO_SCALAR_DIFF=%ld\n", (int)diag.path, diff);
        kerna_reglut_ws_free(&wsA);
        free(trits); free(X); free(Yauto); free(YR);
        lut_mat_free(&W);
    }
    reset_env_and_caches();
}

/* ------------------------------------------------------------------------- */
/* D5-D8: DeltaProduct parity / SIMD / f64 / pool / arena / canary / guards    */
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

static void run_d5_d8_dp_tests(KernaCtx *c4)
{
    reset_env_and_caches();
    const int dp_path = kerna_dp_simd_path();
    printf("V145_DP_PATH_DEFAULT=%d\n", dp_path);
    const int fk16 = kerna_dp_fast_kind(16), fk32 = kerna_dp_fast_kind(32), fk64 = kerna_dp_fast_kind(64);
    printf("V145_DP_FAST_KIND_16=%d\nV145_DP_FAST_KIND_32=%d\nV145_DP_FAST_KIND_64=%d\n",
           fk16, fk32, fk64);
    printf("V145_DP_FAST_KIND_17=%d\nV145_DP_FAST_KIND_33=%d\n",
           kerna_dp_fast_kind(17), kerna_dp_fast_kind(33));
    if (dp_path == 512) {
        CHECK(fk16 == 16 && fk32 == 32 && fk64 == 64, "D5 fast kinds active at d=16/32/64 on AVX-512");
        CHECK(kerna_dp_fast_kind(17) == 0 && kerna_dp_fast_kind(33) == 0,
              "D5 fast kind 0 for non-specialised d");
    } else {
        CHECK(fk16 == 0 && fk32 == 0 && fk64 == 0, "D5 no fast kind outside AVX-512 path");
    }

    /* ---- D5: parity vs embedded v1.44.0 scalar reference ---------------- */
    long par_shapes = 0, par_elems = 0, par_diff = 0;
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
                        float *S1 = (float *)calloc(dd, sizeof(float));
                        float *Y0 = (float *)malloc(thd * sizeof(float));
                        float *Y1 = (float *)malloc(thd * sizeof(float));
                        v144_ref_scan_scalar(H, d, T, S0, Q, V, A, nh, K, Be, bw, Y0);
                        CHECK(kerna_dp_scan_pool(NULL, S1, H, d, T, Q, V, A, nh, K, Be, bw, Y1) == 0,
                              "D5 scan rc=0");
                        for (size_t i = 0; i < thd; i++) {
                            par_elems++;
                            if (memcmp(&Y0[i], &Y1[i], sizeof(float)) != 0) par_diff++;
                        }
                        for (size_t i = 0; i < dd; i++) {
                            par_elems++;
                            if (memcmp(&S0[i], &S1[i], sizeof(float)) != 0) par_diff++;
                        }
                        par_shapes++;
                        free(S0); free(S1); free(Y0); free(Y1);
                        free(Q); free(V); free(A); free(K); free(Be);
                    }
                }
            }
        }
        /* single-step API parity */
        for (int di = 0; di < 3; di++) {
            const int d = ds[di];
            float *Q, *V, *A, *K, *Be, bw;
            gen_dp_inputs(1, d, 3, 2, 1, &Q, &V, &A, &K, &Be, &bw);
            float *S0 = (float *)calloc((size_t)d * d, sizeof(float));
            float *S1 = (float *)calloc((size_t)d * d, sizeof(float));
            float y0[64], y1[64];
            memset(S0, 0, (size_t)d * d * sizeof(float));
            memset(S1, 0, (size_t)d * d * sizeof(float));
            kerna_dp_state_t st1;
            for (int t = 0; t < 3; t++) {
                const float *kt[2] = { K + ((size_t)t * 2) * d, K + ((size_t)t * 2 + 1) * d };
                const float *bt = Be + (size_t)t * 2;
                v144_ref_step_scalar(S0, d, Q + (size_t)t * d, V + (size_t)t * d,
                                     A + (size_t)t * d, 2, kt, bt, bw, y0);
                kerna_dp_state_init_buf(&st1, S1, d);
                CHECK(kerna_dp_step(&st1, Q + (size_t)t * d, V + (size_t)t * d,
                                    A + (size_t)t * d, 2, kt, bt, bw, y1) == 0,
                      "D5 single step rc=0");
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
            /* readout parity */
            kerna_dp_state_t st0b;
            kerna_dp_state_init_buf(&st0b, S0, d);
            v144_dot_scalar(S0, d, Q, y0);
            CHECK(kerna_dp_readout(&st0b, Q, y1) == 0, "D5 readout rc=0");
            kerna_dp_state_free(&st0b);
            for (int r = 0; r < d; r++) {
                par_elems++;
                if (memcmp(&y0[r], &y1[r], sizeof(float)) != 0) par_diff++;
            }
            par_shapes++;
            free(S0); free(S1); free(Q); free(V); free(A); free(K); free(Be);
        }
        CHECK(par_shapes >= 48, "D5 parity shapes >= 48");
        CHECK(par_diff == 0, "D5 v1.44.0 -> v1.45.0 parity 0 differing bits");
        printf("V145_DP_PARITY_SHAPES=%ld\nV145_DP_PARITY_ELEMS=%ld\nV145_DP_PARITY_DIFF=%ld\n",
               par_shapes, par_elems, par_diff);
    }

    /* ---- D6: SIMD == scalar bit-identical + cross-build checksum -------- */
    {
        static const struct { int H, d, T, nh; } cg[] = {
            { 3, 16, 17, 2 }, { 2, 16, 5, 1 }, { 2, 16, 9, 4 },
            { 2, 32, 7, 2 }, { 3, 32, 5, 3 }, { 2, 64, 5, 2 },
            { 1, 64, 3, 4 }, { 2, 17, 5, 2 }, { 1, 33, 3, 2 }
        };
        const int nc = (int)(sizeof(cg) / sizeof(cg[0]));
        uint64_t cksum_def = 0xCBF29CE484222325ULL, cksum_sc = 0, cksum_a2 = 0;
        long simd_diff = 0, simd_elems = 0;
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
            /* default */
            CHECK(kerna_dp_scan_pool(NULL, S1, H, d, T, Q, V, A, nh, K, Be, bw, Y1) == 0,
                  "D6 default scan rc=0");
            /* scalar in-process */
            setenv("KERNA_SIMD", "scalar", 1); g_kerna_simd_mode = -1; kerna_dispatch_reset();
            CHECK(kerna_dp_scan_pool(NULL, S2, H, d, T, Q, V, A, nh, K, Be, bw, Y2) == 0,
                  "D6 scalar scan rc=0");
            reset_env_and_caches();
            for (size_t i = 0; i < thd; i++) {
                simd_elems++;
                if (memcmp(&Y1[i], &Y2[i], sizeof(float)) != 0) simd_diff++;
            }
            for (size_t i = 0; i < dd; i++) {
                simd_elems++;
                if (memcmp(&S1[i], &S2[i], sizeof(float)) != 0) simd_diff++;
            }
            cksum_def = fnv_f32(cksum_def, Y1, thd);
            cksum_def = fnv_f32(cksum_def, S1, dd);
            /* checksum of the scalar run itself (for the scalar build) */
            if (ci == 0) cksum_sc = 0xCBF29CE484222325ULL;
            cksum_sc = fnv_f32(cksum_sc, Y2, thd);
            cksum_sc = fnv_f32(cksum_sc, S2, dd);
            /* forced AVX2 arm (in native AVX-512 build this really runs the AVX2 kernel) */
            if (KERNA_HAS_AVX2 && kerna_dispatch_arch() >= KERNA_ARCH_AVX2) {
                setenv("KERNA_SIMD", "avx2", 1); g_kerna_simd_mode = -1; kerna_dispatch_reset();
                memset(S2, 0, dd * sizeof(float));
                CHECK(kerna_dp_scan_pool(NULL, S2, H, d, T, Q, V, A, nh, K, Be, bw, Y2) == 0,
                      "D6 avx2 scan rc=0");
                reset_env_and_caches();
                for (size_t i = 0; i < thd; i++)
                    if (memcmp(&Y1[i], &Y2[i], sizeof(float)) != 0) simd_diff++;
                for (size_t i = 0; i < dd; i++)
                    if (memcmp(&S1[i], &S2[i], sizeof(float)) != 0) simd_diff++;
            }
            if (ci == 0) cksum_a2 = 0xCBF29CE484222325ULL;
            cksum_a2 = fnv_f32(cksum_a2, Y2, thd);
            cksum_a2 = fnv_f32(cksum_a2, S2, dd);
            free(S1); free(S2); free(Y1); free(Y2);
            free(Q); free(V); free(A); free(K); free(Be);
        }
        CHECK(simd_diff == 0, "D6 SIMD == scalar == forced AVX2 bit-identical (0 diffs)");
        CHECK(cksum_def == cksum_sc && cksum_def == cksum_a2,
              "D6 checksum default == scalar == avx2");
        printf("V145_DP_CHECKSUM=%016llx\nV145_DP_CHECKSUM_SCALAR=%016llx\n"
               "V145_DP_CHECKSUM_AVX2=%016llx\nV145_DP_SIMD_DIFF=%ld\nV145_DP_SIMD_ELEMS=%ld\n",
               (unsigned long long)cksum_def, (unsigned long long)cksum_sc,
               (unsigned long long)cksum_a2, simd_diff, simd_elems);
    }

    /* ---- D7: float64 reference <= 1e-6 ---------------------------------- */
    {
        static const struct { int d, T, nh; } fg[] = {
            { 16, 17, 2 }, { 16, 17, 1 }, { 16, 17, 4 },
            { 32, 7, 2 }, { 32, 9, 2 }, { 32, 7, 1 }, { 32, 9, 4 },
            { 64, 5, 2 }, { 64, 3, 2 }, { 64, 5, 1 }, { 64, 3, 4 }, { 64, 5, 3 }
        };
        const int nf = (int)(sizeof(fg) / sizeof(fg[0]));
        double worst_s = 0.0, worst_o = 0.0;
        for (int fi = 0; fi < nf; fi++) {
            const int d = fg[fi].d, T = fg[fi].T, nh = fg[fi].nh;
            const int use_alpha = (fi % 2) == 0;
            const size_t td = (size_t)T * (size_t)d;
            float *Q, *V, *A, *K, *Be, bw;
            gen_dp_inputs(1, d, T, nh, use_alpha, &Q, &V, &A, &K, &Be, &bw);
            float *S = (float *)calloc((size_t)d * d, sizeof(float));
            float *Y = (float *)malloc(td * sizeof(float));
            CHECK(kerna_dp_scan_pool(NULL, S, 1, d, T, Q, V, A, nh, K, Be, bw, Y) == 0,
                  "D7 scan rc=0");
            double *Sd = (double *)calloc((size_t)d * d, sizeof(double));
            double *Yd = (double *)malloc(td * sizeof(double));
            double *Qd = (double *)malloc(td * sizeof(double));
            double *Vd = (double *)malloc(td * sizeof(double));
            double *Ad = use_alpha ? (double *)malloc(td * sizeof(double)) : NULL;
            double *Kd = (double *)malloc(td * (size_t)nh * sizeof(double));
            double *Bed = (double *)malloc((size_t)T * (size_t)nh * sizeof(double));
            for (size_t i = 0; i < td; i++) {
                Qd[i] = Q[i]; Vd[i] = V[i];
                if (Ad) Ad[i] = A[i];
            }
            for (size_t i = 0; i < td * (size_t)nh; i++) Kd[i] = K[i];
            for (size_t i = 0; i < (size_t)T * (size_t)nh; i++) Bed[i] = Be[i];
            for (int t = 0; t < T; t++) {
                const double *kp[KERNA_DP_MAX_NH];
                for (int i = 0; i < nh; i++) kp[i] = Kd + ((size_t)t * (size_t)nh + (size_t)i) * (size_t)d;
                ref64_step(Sd, d, Qd + (size_t)t * d, Vd + (size_t)t * d,
                           Ad ? Ad + (size_t)t * d : NULL, nh, kp, Bed + (size_t)t * (size_t)nh,
                           (double)bw, Yd + (size_t)t * d);
            }
            double ns = 0.0, ds2 = 0.0, ny = 0.0, dy2 = 0.0;
            for (size_t i = 0; i < (size_t)d * d; i++) {
                double a = S[i], b = Sd[i];
                ns += b * b; ds2 += (a - b) * (a - b);
            }
            for (size_t i = 0; i < td; i++) {
                double a = Y[i], b = Yd[i];
                ny += b * b; dy2 += (a - b) * (a - b);
            }
            const double rs_ = (ns > 0.0) ? sqrt(ds2 / ns) : 0.0;
            const double ro_ = (ny > 0.0) ? sqrt(dy2 / ny) : 0.0;
            if (rs_ > worst_s) worst_s = rs_;
            if (ro_ > worst_o) worst_o = ro_;
            free(S); free(Y); free(Sd); free(Yd); free(Qd); free(Vd); free(Ad); free(Kd); free(Bed);
            free(Q); free(V); free(A); free(K); free(Be);
        }
        CHECK(worst_s <= 1.0e-6, "D7 f64 state rel L2 <= 1e-6");
        CHECK(worst_o <= 1.0e-6, "D7 f64 output rel L2 <= 1e-6");
        printf("V145_DP_F64_FIXTURES=%d\nV145_DP_F64_STATE_MAX_REL=%.6e\n"
               "V145_DP_F64_OUT_MAX_REL=%.6e\n", nf, worst_s, worst_o);
    }

    /* ---- D8: 4T pool == 1T, arena delta 0, canary, guards -------------- */
    {
        static const struct { int H, d, T, nh; } pg[] = {
            { 8, 16, 13, 2 }, { 4, 16, 9, 1 }, { 8, 32, 7, 2 }, { 4, 32, 5, 4 },
            { 4, 64, 5, 2 }, { 8, 64, 3, 3 }, { 5, 17, 7, 2 }, { 4, 33, 5, 2 },
            { 6, 7, 9, 1 }, { 4, 65, 1, 2 }
        };
        const int np = (int)(sizeof(pg) / sizeof(pg[0]));
        setenv("KERNA_THREADS", "4", 1);
        setenv("KERNA_PAR_MIN_WORK", "1", 1);
        setenv("KERNA_POOL_SPIN", "0", 1);
        KernaCtx cp;
        kerna_ctx_init(&cp, (size_t)1 << 22);
        const int have4 = (cp.pool != NULL && cp.threads == 4);
        CHECK(have4, "D8 4-thread pool available");
        long pool_diff = 0, pool_elems = 0, pool_calls = 0;
        for (int pi = 0; pi < np; pi++) {
            const int H = pg[pi].H, d = pg[pi].d, T = pg[pi].T, nh = pg[pi].nh;
            const int use_alpha = (pi & 1);
            float *Q, *V, *A, *K, *Be, bw;
            gen_dp_inputs(H, d, T, nh, use_alpha, &Q, &V, &A, &K, &Be, &bw);
            const size_t thd = (size_t)T * (size_t)H * (size_t)d;
            const size_t dd = (size_t)H * (size_t)d * (size_t)d;
            float *S1 = (float *)calloc(dd, sizeof(float));
            float *S4 = (float *)calloc(dd, sizeof(float));
            float *Y1 = (float *)malloc(thd * sizeof(float));
            float *Y4 = (float *)malloc(thd * sizeof(float));
            CHECK(kerna_dp_scan_pool(NULL, S1, H, d, T, Q, V, A, nh, K, Be, bw, Y1) == 0,
                  "D8 1T scan rc=0");
            CHECK(kerna_dp_scan_pool(&cp, S4, H, d, T, Q, V, A, nh, K, Be, bw, Y4) == 0,
                  "D8 4T scan rc=0");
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
        CHECK(pool_diff == 0, "D8 4T == 1T bit-identical (0 diffs)");
        CHECK(pool_elems >= 20000, "D8 pool comparison elements >= 20000");
        printf("V145_DP_POOL_THREADS=%d\nV145_DP_POOL_DIFF=%ld\nV145_DP_POOL_ELEMS=%ld\n"
               "V145_DP_POOL_CALLS=%ld\n",
               have4 ? cp.threads : 0, pool_diff, pool_elems, pool_calls);
        unsetenv("KERNA_POOL_SPIN");
        setenv("KERNA_THREADS", "1", 1);
        unsetenv("KERNA_PAR_MIN_WORK");
        kerna_ctx_free(&cp);
    }

    /* arena delta 0 */
    {
        KernaCtx c1;
        kerna_ctx_init(&c1, (size_t)1 << 22);
        if (c1.pool) { kerna_pool_destroy(c1.pool); c1.pool = NULL; }
        c1.threads = 1;
        const size_t off0 = c1.arena.off, peak0 = c1.arena.peak;
        const int d = 32, T = 5, H = 2, nh = 2;
        float *Q, *V, *A, *K, *Be, bw;
        gen_dp_inputs(H, d, T, nh, 1, &Q, &V, &A, &K, &Be, &bw);
        float *S = (float *)calloc((size_t)H * d * d, sizeof(float));
        float *Y = (float *)malloc((size_t)T * H * d * sizeof(float));
        kerna_dp_state_t st;
        kerna_dp_state_init(&st, d);
        const float *kp[2] = { K, K + d };
        float yq[32];
        kerna_dp_step(&st, Q, V, A, 2, kp, Be, bw, yq);
        kerna_dp_readout(&st, Q, yq);
        kerna_dp_state_free(&st);
        kerna_dp_scan_pool(&c1, S, H, d, T, Q, V, A, nh, K, Be, bw, Y);
        kerna_dp_scan_pool(&c1, S, H, d, T, Q, V, A, nh, K, Be, bw, Y);
        float *Sb = (float *)calloc((size_t)d * d, sizeof(float));
        kerna_dp_state_init_buf(&st, Sb, d);
        kerna_dp_step(&st, Q, V, A, 2, kp, Be, bw, yq);
        kerna_dp_state_free(&st);
        const size_t off1 = c1.arena.off, peak1 = c1.arena.peak;
        CHECK(off1 == off0 && peak1 == peak0, "D8 arena off/peak delta 0");
        printf("V145_DP_ARENA_DELTA=%ld\n", (long)(peak1 - peak0));
        free(Q); free(V); free(A); free(K); free(Be); free(S); free(Y); free(Sb);
        kerna_ctx_free(&c1);
    }

    /* canary + guards on the fast path (d=16/32/64) */
    {
        int canary_ok = 1;
        static const int cd[3] = { 16, 32, 64 };
        static const int ct[3] = { 5, 5, 3 };
        for (int ci = 0; ci < 3; ci++) {
            const int d = cd[ci], T = ct[ci], nh = 2, H = 2;
            const size_t dd = (size_t)d * d;
            float *raw = (float *)malloc((dd + 8) * sizeof(float));
            for (size_t i = 0; i < dd + 8; i++) raw[i] = 1234.5f;
            const float gpre[4] = { 98765.25f, 98766.25f, 98767.25f, 98768.25f };
            const float gpost[4] = { -54321.5f, -54322.5f, -54323.5f, -54324.5f };
            for (int i = 0; i < 4; i++) { raw[i] = gpre[i]; raw[4 + dd + i] = gpost[i]; }
            float *S = raw + 4;
            kerna_dp_state_t st;
            kerna_dp_state_init_buf(&st, S, d);
            float *Q, *V, *A, *K, *Be, bw;
            gen_dp_inputs(1, d, 1, nh, 1, &Q, &V, &A, &K, &Be, &bw);
            const float *kp[2] = { K, K + d };
            float y[64];
            CHECK(kerna_dp_step(&st, Q, V, A, nh, kp, Be, bw, y) == 0, "D8 fast step rc=0");
            for (int i = 0; i < 4; i++) {
                if (memcmp(&raw[i], &gpre[i], sizeof(float)) != 0) canary_ok = 0;
                if (memcmp(&raw[4 + dd + i], &gpost[i], sizeof(float)) != 0) canary_ok = 0;
            }
            kerna_dp_state_free(&st);
            free(raw); free(Q); free(V); free(A); free(K); free(Be);

            /* Y guard words across a scan at d/H/T */
            float *Q2, *V2, *A2, *K2, *Be2, bw2;
            gen_dp_inputs(H, d, T, nh, 0, &Q2, &V2, &A2, &K2, &Be2, &bw2);
            const size_t thd = (size_t)T * H * d;
            float *Yraw = (float *)malloc((thd + 8) * sizeof(float));
            const float ypre[4] = { 87654.25f, 87655.25f, 87656.25f, 87657.25f };
            const float ypost[4] = { -43210.5f, -43211.5f, -43212.5f, -43213.5f };
            for (int i = 0; i < 4; i++) { Yraw[i] = ypre[i]; Yraw[4 + thd + i] = ypost[i]; }
            float *Qcopy = (float *)malloc(thd * sizeof(float));
            memcpy(Qcopy, Q2, thd * sizeof(float));
            float *S2 = (float *)calloc((size_t)H * dd, sizeof(float));
            CHECK(kerna_dp_scan_pool(NULL, S2, H, d, T, Q2, V2, NULL, nh, K2, Be2, bw2,
                                     Yraw + 4) == 0, "D8 fast scan rc=0");
            for (int i = 0; i < 4; i++) {
                if (memcmp(&Yraw[i], &ypre[i], sizeof(float)) != 0) canary_ok = 0;
                if (memcmp(&Yraw[4 + thd + i], &ypost[i], sizeof(float)) != 0) canary_ok = 0;
            }
            if (memcmp(Qcopy, Q2, thd * sizeof(float)) != 0) canary_ok = 0;
            free(Qcopy); free(Q2); free(V2); free(A2); free(K2); free(Be2); free(Yraw); free(S2);
        }
        /* guards */
        float q[16], v[16], k[16];
        for (int j = 0; j < 16; j++) { q[j] = frand(); v[j] = frand(); k[j] = frand(); }
        normalize_k(k, 16);
        float b[1] = { 0.8f };
        const float *kp[1] = { k };
        kerna_dp_state_t st;
        CHECK(kerna_dp_state_init(&st, 16) == 0, "D8 state_init rc=0");
        CHECK(kerna_dp_step(&st, q, v, NULL, 1, kp, b, 0.5f, st.S) == -1, "D8 y alias S -> -1");
        CHECK(kerna_dp_step(&st, q, v, NULL, 5, kp, b, 0.5f, q) == -1, "D8 nh=5 -> -1");
        kerna_dp_state_free(&st);
        CHECK(kerna_dp_step(&st, q, v, NULL, 1, kp, b, 0.5f, q) == -1, "D8 freed state -> -1");
        CHECK(kerna_dp_state_init(&st, 257) == 0, "D8 state_init(257) rc=0");
        CHECK(kerna_dp_step(&st, q, v, NULL, 1, kp, b, 0.5f, q) == -1, "D8 d=257 > cap -> -1");
        kerna_dp_state_free(&st);
        CHECK(canary_ok == 1, "D8 canary/guard words untouched, inputs unmodified");
        printf("V145_DP_CANARY_OK=%d\n", canary_ok);
    }
}

/* ------------------------------------------------------------------------- */
/* D9: paired benchmark v1.44.0 AVX-512 vs v1.45.0 scan (15 interleaved)      */
/* ------------------------------------------------------------------------- */
static void run_d9_bench(const int quick)
{
    const int start_path = kerna_dp_simd_path();
    long bench_runs = 0, bench_diff = 0;
    if (quick || start_path != 512) {
        printf("V145_DP_BENCH_RUNS=0\nV145_DP_BENCH_PARITY_DIFF=0\n");
        return;
    }
#if KERNA_HAS_AVX512
    const int reps = 15;
    const int H = 4, nh = 2;
    static const int ds[3] = { 16, 32, 64 };
    static const int ts[3] = { 256, 64, 64 };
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
        /* warmup */
        for (int w = 0; w < 2; w++) {
            v144_ref_scan_avx512(H, d, T, S0, Q, V, A, nh, K, Be, bw, Y0);
            kerna_dp_scan_pool(NULL, S1, H, d, T, Q, V, A, nh, K, Be, bw, Y1);
        }
        /* parity of the benchmark outputs */
        for (size_t i = 0; i < thd; i++)
            if (memcmp(&Y0[i], &Y1[i], sizeof(float)) != 0) bench_diff++;
        for (size_t i = 0; i < dd; i++)
            if (memcmp(&S0[i], &S1[i], sizeof(float)) != 0) bench_diff++;
        double t0v[15], t1v[15], rat[15];
        for (int r = 0; r < reps; r++) {
            double a, b, c;
            if (r & 1) {
                a = now_us();
                v144_ref_scan_avx512(H, d, T, S0, Q, V, A, nh, K, Be, bw, Y0);
                b = now_us();
                kerna_dp_scan_pool(NULL, S1, H, d, T, Q, V, A, nh, K, Be, bw, Y1);
                c = now_us();
                t0v[r] = b - a; t1v[r] = c - b;
            } else {
                a = now_us();
                kerna_dp_scan_pool(NULL, S1, H, d, T, Q, V, A, nh, K, Be, bw, Y1);
                b = now_us();
                v144_ref_scan_avx512(H, d, T, S0, Q, V, A, nh, K, Be, bw, Y0);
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
        CHECK(finite_ok == 1, "D9 bench outputs finite");
        printf("V145_DP_BENCH d=%d H=%d T=%d nh=%d v144_us=%.3f v145_us=%.3f "
               "v144_us_per_step=%.4f v145_us_per_step=%.4f speedup=%.3f wins=%d/%d median_ratio=%.3f\n",
               d, H, T, nh, m0, m1, m0 / steps, m1 / steps, speedup, wins, reps,
               median_d(rat, reps));
        printf("V145_DP_BENCH_SPEEDUP_%d=%.4f\nV145_DP_BENCH_WINS_%d=%d\n"
               "V145_DP_BENCH_V144_US_%d=%.3f\nV145_DP_BENCH_FAST_US_%d=%.3f\n"
               "V145_DP_BENCH_V144_US_PER_STEP_%d=%.5f\nV145_DP_BENCH_FAST_US_PER_STEP_%d=%.5f\n",
               d, speedup, d, wins, d, m0, d, m1, d, m0 / steps, d, m1 / steps);
        bench_runs++;
        free(S0); free(S1); free(Y0); free(Y1);
        free(Q); free(V); free(A); free(K); free(Be);
    }
#endif
    printf("V145_DP_BENCH_RUNS=%ld\nV145_DP_BENCH_PARITY_DIFF=%ld\n", bench_runs, bench_diff);
}

/* ------------------------------------------------------------------------- */

int main(void)
{
    const int quick = (getenv("V145_QUICK") && atoi(getenv("V145_QUICK")) != 0);
    const int start_dp_path = kerna_dp_simd_path();

    run_d1_arch_tests(start_dp_path);
    run_d2_d3_regime_tests();

    /* 4-thread pool for the LUT auto + dp pool tests (spin 0 = futex wake). */
    setenv("KERNA_THREADS", "4", 1);
    setenv("KERNA_PAR_MIN_WORK", "1", 1);
    setenv("KERNA_POOL_SPIN", "0", 1);
    KernaCtx c4;
    kerna_ctx_init(&c4, (size_t)1 << 22);

    run_d4_lut_auto_tests(&c4);
    run_d5_d8_dp_tests(&c4);
    run_d9_bench(quick);

    kerna_ctx_free(&c4);

    printf("V145_TESTS=%d\nV145_FAILS=%d\n", g_tests, g_fails);
    if (g_fails == 0) printf("V145_DISPATCH_TESTS_PASS\n");
    return g_fails == 0 ? 0 : 1;
}
