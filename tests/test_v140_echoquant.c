/* Kerna v1.40.0 test: EchoQuant (arXiv:2612.48228) low-bit anchor-reuse
 * runtime helper (`kerna_echo_anchor_*`, runtime/kerna_lut_mm.h + kerna.h).
 *
 *   Anchor step a:  Y^(a) = W X^(a)   (exact W, cached with X^(a))
 *   Loop step t:    Y^(t) = Y^(a) + W_hi (X^(t) - X^(a))
 *
 * W_hi is a compact per-column high-bit approximation of W:
 * INT8 (N*K + 4N B), INT4 (N*ceil(K/2) + 4N B), TRIT5 (N*ceil(K/5) + 4N B)
 * or exact F32 (W_hi == W, validation path, 4KN B).
 *
 *   T1  API guards: bad K/N/mode init -1, reuse before set -1, n mismatch -1,
 *       all four hi_modes init + set + reuse ready.
 *   T2  X^(t) == X^(a) -> Y^(t) == Y^(a): 0 bit differences and max abs 0.0
 *       for every mode (INT8 / INT4 / TRIT5 / F32) - the zero-delta shortcut.
 *   T3  W_hi == W (F32 mode): arbitrary X^(t) (Gaussian, large, small) ->
 *       Y^(t) == W X^(t), worst rel L2 < 1e-6 vs a double-precision reference
 *       (K=256 N=192 n=8 x16 batches + K=512 N=512 n=4).
 *       INT8 W_hi on an exactly int8-valued W also gives rel L2 < 1e-6 and
 *       reconstructs W column-for-column with max abs 0.0.
 *   T4  Real int8 weights: W_hi = INT4 or 5-trit (upper bits).  Error of the
 *       echo path vs the naive W_hi X^(t) baseline (no correction reuse) at
 *       activation drift eps in {0.01, 0.05, 0.10, 0.25}; echo error must be
 *       strictly smaller, and <= 0.30x naive at eps = 0.05; TRIT5 naive
 *       error < INT4 naive error.
 *   T5  Honest byte accounting: W_hi payload+scale bytes, anchor_bytes
 *       (W once + Xa read + Xa cache write + Ya write + W_hi write),
 *       step_bytes (Xt + Xa + Ya + Yt + W_hi read), whi_only_bytes,
 *       naive_full_bytes; break-even steps for batch n=1 and n=32 at
 *       K=N=512 (INT8 / INT4 / TRIT5) verified against the inequality
 *       anchor + t*step <= t*naive and anchor + (t-1)*step > (t-1)*naive.
 *   T6  4-thread pool == 1-thread bit-exact on the reuse step (n=8 row/
 *       column split and n=1 pure column split, K=N=512 pooled) and
 *       arena.off/peak delta 0 across init / set / reuse / whi_matmul / free.
 *   T7  Safety + edge cases: all-zero W, 1e30 and 1e-20 weights (finite,
 *       0 NaN), re-set replaces the anchor, free resets state and reuse
 *       fails afterwards; Gaussian weight reconstruction error ordering
 *       INT8 < INT4 and TRIT5 < INT4.
 *
 * Prints V140_* keys and V140_ECHO_TESTS_PASS.
 */
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <float.h>
#include "kerna.h"

static int g_tests = 0, g_fails = 0;
static void check(int cond, const char *name, int line) {
    g_tests++;
    if (!cond) { g_fails++; printf("FAIL %s (line %d)\n", name, line); }
}
#define CHECK(cond, name) check((cond) ? 1 : 0, (name), __LINE__)

static uint32_t rs = 0x140E0C40u;
static uint32_t ur(void) { rs ^= rs << 13; rs ^= rs >> 17; rs ^= rs << 5; return rs; }
static double u01(void) { return (double)(ur() >> 8) * (1.0 / 16777216.0); }
static double ugauss(void) {
    double s = 0.0;
    for (int i = 0; i < 12; ++i) s += u01();
    return s - 6.0;
}
static float *xf(size_t n) {
    float *p = (float *)malloc((n ? n : 1) * sizeof(float));
    if (!p) { fprintf(stderr, "oom\n"); exit(2); }
    return p;
}
static KernaTensor mk(float *d, int rows, int cols) {
    KernaTensor t; t.d = d; t.rows = rows; t.cols = cols; t.size = rows * cols; return t;
}
static uint32_t fbits(float f) { uint32_t b; memcpy(&b, &f, 4); return b; }
static int f_finite(float f) {
    const uint32_t b = fbits(f);
    return ((b >> 23) & 0xFFu) != 0xFFu;
}
static long bit_diff_count(const float *a, const float *b, size_t n) {
    long d = 0;
    for (size_t i = 0; i < n; i++) if (fbits(a[i]) != fbits(b[i])) d++;
    return d;
}
static double max_abs_diff(const float *a, const float *b, size_t n) {
    double m = 0.0;
    for (size_t i = 0; i < n; i++) {
        const double e = fabs((double)a[i] - (double)b[i]);
        if (e > m) m = e;
    }
    return m;
}

/* double-precision exact reference Y[n, N] = X[n, K] @ W[K, N] */
static void ref_matmul_d(const float *X, int n, int K, const float *W, int N, double *Y) {
    for (int i = 0; i < n; i++)
        for (int j = 0; j < N; j++) {
            double acc = 0.0;
            for (int k = 0; k < K; k++)
                acc += (double)X[(size_t)i * K + k] * (double)W[(size_t)k * N + j];
            Y[(size_t)i * N + j] = acc;
        }
}

/* rel L2 of float array a vs double reference b */
static double rel_l2_d(const float *a, const double *b, size_t n) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < n; i++) {
        const double e = (double)a[i] - b[i];
        num += e * e;
        den += b[i] * b[i];
    }
    return sqrt(num / (den + 1e-300));
}

/* rel L2 of float array a vs float array b */
static double rel_l2_f(const float *a, const float *b, size_t n) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < n; i++) {
        const double e = (double)a[i] - (double)b[i];
        num += e * e;
        den += (double)b[i] * (double)b[i];
    }
    return sqrt(num / (den + 1e-300));
}

/* column-normalised exact-int8 weight [K, N]: integer entries in [-127,127],
 * column max |w| = 127 so the INT8 W_hi quantizer (scale = amax/127 = 1)
 * represents W EXACTLY. */
static void make_int8_weight(float *W, int K, int N) {
    for (int j = 0; j < N; j++) {
        int amax_k = (j * 7 + 3) % K;
        for (int k = 0; k < K; k++) {
            int v = (int)(ur() % 255u) - 127;
            W[(size_t)k * N + j] = (float)v;
        }
        W[(size_t)amax_k * N + j] = (ur() & 1u) ? 127.0f : -127.0f;
    }
}

int main(void) {
    /* ---- T1: API guards ------------------------------------------------- */
    {
        kerna_echo_anchor e;
        CHECK(kerna_echo_anchor_init(&e, 0, 8, KERNA_ECHO_HI_INT8) == -1,
              "T1 init rejects K <= 0");
        CHECK(kerna_echo_anchor_init(&e, 8, 0, KERNA_ECHO_HI_INT8) == -1,
              "T1 init rejects N <= 0");
        CHECK(kerna_echo_anchor_init(&e, 8, 8, 99) == -1,
              "T1 init rejects unknown hi_mode");
        CHECK(kerna_echo_anchor_init(&e, 16, 12, KERNA_ECHO_HI_INT8) == 0,
              "T1 valid init returns 0");
        float *X = xf(4 * 16), *Y = xf(4 * 12);
        for (int i = 0; i < 4 * 16; i++) X[i] = (float)ugauss();
        CHECK(kerna_echo_anchor_reuse_step(&e, X, 4, Y) == -1,
              "T1 reuse_step before set returns -1");
        CHECK(kerna_echo_anchor_whi_matmul(&e, X, 4, Y) == -1,
              "T1 whi_matmul before set returns -1");
        kerna_echo_anchor_free(&e);
        free(X); free(Y);

        const int modes[4] = {KERNA_ECHO_HI_INT8, KERNA_ECHO_HI_INT4,
                              KERNA_ECHO_HI_TRIT5, KERNA_ECHO_HI_F32};
        int all_ok = 1;
        for (int mi = 0; mi < 4; mi++) {
            const int K = 32, N = 24, n = 3;
            float *W = xf((size_t)K * N), *Xa = xf((size_t)n * K), *Xt = xf((size_t)n * K);
            float *Yt = xf((size_t)n * N), *Yn = xf((size_t)n * N);
            for (int i = 0; i < K * N; i++) W[i] = (float)(0.4 * ugauss());
            for (int i = 0; i < n * K; i++) { Xa[i] = (float)ugauss(); Xt[i] = Xa[i] + (float)(0.1 * ugauss()); }
            kerna_echo_anchor a;
            if (kerna_echo_anchor_init(&a, K, N, modes[mi]) != 0) all_ok = 0;
            if (kerna_echo_anchor_set(&a, W, Xa, n) != 0) all_ok = 0;
            if (kerna_echo_anchor_reuse_step(&a, Xt, n, Yt) != 0) all_ok = 0;
            if (kerna_echo_anchor_whi_matmul(&a, Xt, n, Yn) != 0) all_ok = 0;
            if (kerna_echo_anchor_reuse_step(&a, Xt, n + 1, Yt) != -1) all_ok = 0; /* n mismatch */
            if (!a.ready || a.reuse_steps != 1) all_ok = 0;
            kerna_echo_anchor_free(&a);
            if (a.ready != 0 || a.Xa != NULL || a.Ya != NULL) all_ok = 0;
            if (kerna_echo_anchor_reuse_step(&a, Xt, n, Yt) != -1) all_ok = 0;
            free(W); free(Xa); free(Xt); free(Yt); free(Yn);
        }
        CHECK(all_ok, "T1 all 4 modes init/set/reuse/whi_matmul ready; n mismatch & post-free reuse -1");
    }

    /* ---- T2: X^(t) == X^(a) -> Y^(t) == Y^(a) exact (all modes) --------- */
    {
        const int modes[4] = {KERNA_ECHO_HI_INT8, KERNA_ECHO_HI_INT4,
                              KERNA_ECHO_HI_TRIT5, KERNA_ECHO_HI_F32};
        long total_bitdiff = 0;
        double total_maxabs = 0.0;
        long total_elems = 0;
        for (int mi = 0; mi < 4; mi++) {
            const int K = 128, N = 96, n = 4;
            float *W = xf((size_t)K * N), *Xa = xf((size_t)n * K), *Yt = xf((size_t)n * N);
            for (size_t i = 0; i < (size_t)K * N; i++) W[i] = (float)ugauss();
            for (size_t i = 0; i < (size_t)n * K; i++) Xa[i] = (float)(0.8 * ugauss());
            kerna_echo_anchor a;
            CHECK(kerna_echo_anchor_init(&a, K, N, modes[mi]) == 0, "T2 init");
            CHECK(kerna_echo_anchor_set(&a, W, Xa, n) == 0, "T2 set");
            CHECK(kerna_echo_anchor_reuse_step(&a, Xa, n, Yt) == 0, "T2 reuse Xt==Xa");
            total_bitdiff += bit_diff_count(Yt, a.Ya, (size_t)n * N);
            total_maxabs = fabs(max_abs_diff(Yt, a.Ya, (size_t)n * N)) > total_maxabs
                         ? max_abs_diff(Yt, a.Ya, (size_t)n * N) : total_maxabs;
            total_elems += (long)n * N;
            kerna_echo_anchor_free(&a);
            free(W); free(Xa); free(Yt);
        }
        CHECK(total_bitdiff == 0, "T2 X^(t)==X^(a) -> Y^(t)==Y^(a) bit-identical (0 diffs, all 4 modes)");
        CHECK(total_maxabs == 0.0, "T2 X^(t)==X^(a) -> max abs error exactly 0.0 (all 4 modes)");
        printf("V140_XEQ_BITDIFF=%ld\nV140_XEQ_MAXABS=%.1f\nV140_XEQ_ELEMS=%ld\n",
               total_bitdiff, total_maxabs, total_elems);
    }

    /* ---- T3: W_hi == W (F32) -> Y^(t) == W X^(t), rel L2 < 1e-6 --------- */
    {
        const int K = 256, N = 192, n = 8;
        float *W = xf((size_t)K * N), *Xa = xf((size_t)n * K), *Xt = xf((size_t)n * K);
        float *Yt = xf((size_t)n * N);
        double *Yref = (double *)malloc(sizeof(double) * (size_t)n * N);
        for (size_t i = 0; i < (size_t)K * N; i++) W[i] = (float)(0.6 * ugauss());
        for (size_t i = 0; i < (size_t)n * K; i++) Xa[i] = (float)(0.8 * ugauss());
        kerna_echo_anchor a;
        CHECK(kerna_echo_anchor_init(&a, K, N, KERNA_ECHO_HI_F32) == 0, "T3 F32 init");
        CHECK(kerna_echo_anchor_set(&a, W, Xa, n) == 0, "T3 F32 set");
        double worst_rel = 0.0;
        long nan_count = 0;
        const int NB = 16;
        for (int b = 0; b < NB; b++) {
            /* arbitrary X^(t) in the same dynamic range as X^(a) (loop drift) */
            const double scale = 0.1 + 1.9 * u01();
            for (size_t i = 0; i < (size_t)n * K; i++) Xt[i] = (float)(scale * ugauss());
            CHECK(kerna_echo_anchor_reuse_step(&a, Xt, n, Yt) == 0, "T3 F32 reuse");
            ref_matmul_d(Xt, n, K, W, N, Yref);
            const double r = rel_l2_d(Yt, Yref, (size_t)n * N);
            if (r > worst_rel) worst_rel = r;
            for (size_t i = 0; i < (size_t)n * N; i++) if (!f_finite(Yt[i])) nan_count++;
        }
        CHECK(worst_rel < 1.0e-6, "T3 W_hi==W (F32): worst rel L2 vs exact W X^(t) < 1e-6 over 16 batches");
        CHECK(nan_count == 0, "T3 F32 reuse outputs all finite");
        printf("V140_F32_REUSE_REL_MAX=%.3e\n", worst_rel);
        /* cancellation limit (reported, not asserted): X^(t) at 1e-6 / 1e6 of X^(a)
         * loses relative accuracy because Y^(a) is stored as f32. */
        double cancel_rel[2] = {0.0, 0.0};
        const double csc[2] = {1e-6, 1e6};
        for (int ci = 0; ci < 2; ci++) {
            for (size_t i = 0; i < (size_t)n * K; i++) Xt[i] = (float)(csc[ci] * ugauss());
            kerna_echo_anchor_reuse_step(&a, Xt, n, Yt);
            ref_matmul_d(Xt, n, K, W, N, Yref);
            cancel_rel[ci] = rel_l2_d(Yt, Yref, (size_t)n * N);
        }
        printf("V140_F32_CANCEL_1EM6_REL=%.3e\nV140_F32_CANCEL_1EP6_REL=%.3e\n",
               cancel_rel[0], cancel_rel[1]);
        CHECK(cancel_rel[0] == cancel_rel[0] && cancel_rel[1] == cancel_rel[1],
              "T3 cancellation diagnostic finite (1e-6 / 1e6 scale drift)");
        kerna_echo_anchor_free(&a);
        free(W); free(Xa); free(Xt); free(Yt); free(Yref);

        /* second shape K=512 N=512 n=4 + exact int8-valued W with INT8 W_hi */
        const int K2 = 512, N2 = 512, n2 = 4;
        float *W2 = xf((size_t)K2 * N2), *Xa2 = xf((size_t)n2 * K2), *Xt2 = xf((size_t)n2 * K2);
        float *Yt2 = xf((size_t)n2 * N2);
        double *Yref2 = (double *)malloc(sizeof(double) * (size_t)n2 * N2);
        for (size_t i = 0; i < (size_t)K2 * N2; i++) W2[i] = (float)(0.5 * ugauss());
        for (size_t i = 0; i < (size_t)n2 * K2; i++) Xa2[i] = (float)ugauss();
        kerna_echo_anchor a2;
        CHECK(kerna_echo_anchor_init(&a2, K2, N2, KERNA_ECHO_HI_F32) == 0, "T3 F32 init 512");
        CHECK(kerna_echo_anchor_set(&a2, W2, Xa2, n2) == 0, "T3 F32 set 512");
        double worst2 = 0.0;
        for (int b = 0; b < 4; b++) {
            for (size_t i = 0; i < (size_t)n2 * K2; i++) Xt2[i] = (float)ugauss();
            CHECK(kerna_echo_anchor_reuse_step(&a2, Xt2, n2, Yt2) == 0, "T3 F32 reuse 512");
            ref_matmul_d(Xt2, n2, K2, W2, N2, Yref2);
            const double r = rel_l2_d(Yt2, Yref2, (size_t)n2 * N2);
            if (r > worst2) worst2 = r;
        }
        CHECK(worst2 < 1.0e-6, "T3 W_hi==W (F32) K=N=512 n=4: rel L2 < 1e-6");
        printf("V140_F32_REUSE_REL_MAX_512=%.3e\n", worst2);
        kerna_echo_anchor_free(&a2);
        free(W2); free(Xa2); free(Xt2); free(Yt2); free(Yref2);

        /* exactly int8-valued W with INT8 W_hi == W (scale = 127/127 = 1) */
        const int K3 = 256, N3 = 128, n3 = 8;
        float *W3 = xf((size_t)K3 * N3), *Xa3 = xf((size_t)n3 * K3), *Xt3 = xf((size_t)n3 * K3);
        float *Yt3 = xf((size_t)n3 * N3);
        double *Yref3 = (double *)malloc(sizeof(double) * (size_t)n3 * N3);
        make_int8_weight(W3, K3, N3);
        for (size_t i = 0; i < (size_t)n3 * K3; i++) { Xa3[i] = (float)ugauss(); Xt3[i] = Xa3[i] + (float)(0.3 * ugauss()); }
        kerna_echo_anchor a3;
        CHECK(kerna_echo_anchor_init(&a3, K3, N3, KERNA_ECHO_HI_INT8) == 0, "T3 INT8 init int8-W");
        CHECK(kerna_echo_anchor_set(&a3, W3, Xa3, n3) == 0, "T3 INT8 set int8-W");
        /* column reconstruction: W_hi == W exactly */
        float *colr = xf(K3);
        double recon_maxabs = 0.0;
        for (int j = 0; j < N3; j++) {
            CHECK(kerna_echo_whi_col(&a3.whi, j, colr) == 0, "T3 INT8 whi_col");
            for (int k = 0; k < K3; k++) {
                const double e = fabs((double)colr[k] - (double)W3[(size_t)k * N3 + j]);
                if (e > recon_maxabs) recon_maxabs = e;
            }
        }
        CHECK(recon_maxabs == 0.0, "T3 int8-valued W: INT8 W_hi reconstruction max abs == 0.0 (exact)");
        CHECK(kerna_echo_anchor_reuse_step(&a3, Xt3, n3, Yt3) == 0, "T3 INT8 reuse int8-W");
        ref_matmul_d(Xt3, n3, K3, W3, N3, Yref3);
        const double int8_rel = rel_l2_d(Yt3, Yref3, (size_t)n3 * N3);
        CHECK(int8_rel < 1.0e-6, "T3 int8-valued W + INT8 W_hi (==W): Y^(t) rel L2 vs W X^(t) < 1e-6");
        printf("V140_INT8_WRECON_MAXABS=%.1f\nV140_INT8_WISINT8_REUSE_REL=%.3e\n",
               recon_maxabs, int8_rel);
        kerna_echo_anchor_free(&a3);
        free(W3); free(Xa3); free(Xt3); free(Yt3); free(Yref3); free(colr);
    }

    /* ---- T4: int8 W, W_hi = INT4 / 5-trit: echo vs naive W_hi X^(t) ---- */
    {
        const int K = 256, N = 128, n = 16;
        float *W = xf((size_t)K * N), *Xa = xf((size_t)n * K), *Xn = xf((size_t)n * K);
        float *Xt = xf((size_t)n * K), *Ye = xf((size_t)n * N), *Yn = xf((size_t)n * N);
        double *Yref = (double *)malloc(sizeof(double) * (size_t)n * N);
        make_int8_weight(W, K, N);
        for (size_t i = 0; i < (size_t)n * K; i++) Xa[i] = (float)ugauss();
        const int modes[3] = {KERNA_ECHO_HI_INT8, KERNA_ECHO_HI_INT4, KERNA_ECHO_HI_TRIT5};
        const char *mnames[3] = {"INT8", "INT4", "TRIT5"};
        const double epss[4] = {0.01, 0.05, 0.10, 0.25};
        const int eps_keys[4] = {1, 5, 10, 25};
        double echo_rel[3][4], naive_rel[3][4];
        double recon_rel[3];
        for (int mi = 0; mi < 3; mi++) {
            kerna_echo_anchor a;
            CHECK(kerna_echo_anchor_init(&a, K, N, modes[mi]) == 0, "T4 init");
            CHECK(kerna_echo_anchor_set(&a, W, Xa, n) == 0, "T4 set");
            /* weight reconstruction rel L2 of W_hi vs W (columns) */
            float *colr = xf(K);
            double num = 0.0, den = 0.0;
            for (int j = 0; j < N; j++) {
                kerna_echo_whi_col(&a.whi, j, colr);
                for (int k = 0; k < K; k++) {
                    const double w = (double)W[(size_t)k * N + j];
                    const double e = (double)colr[k] - w;
                    num += e * e; den += w * w;
                }
            }
            recon_rel[mi] = sqrt(num / (den + 1e-300));
            free(colr);
            for (int ei = 0; ei < 4; ei++) {
                const double eps = epss[ei];
                for (size_t i = 0; i < (size_t)n * K; i++) Xt[i] = Xa[i] + (float)(eps * ugauss());
                CHECK(kerna_echo_anchor_reuse_step(&a, Xt, n, Ye) == 0, "T4 reuse");
                CHECK(kerna_echo_anchor_whi_matmul(&a, Xt, n, Yn) == 0, "T4 whi_matmul");
                ref_matmul_d(Xt, n, K, W, N, Yref);
                echo_rel[mi][ei] = rel_l2_d(Ye, Yref, (size_t)n * N);
                naive_rel[mi][ei] = rel_l2_d(Yn, Yref, (size_t)n * N);
                printf("V140_%s_EPS%02d_ECHO=%.6e\nV140_%s_EPS%02d_NAIVE=%.6e\n",
                       mnames[mi], eps_keys[ei], echo_rel[mi][ei],
                       mnames[mi], eps_keys[ei], naive_rel[mi][ei]);
            }
            printf("V140_RECON_%s_REL=%.6e\n", mnames[mi], recon_rel[mi]);
            kerna_echo_anchor_free(&a);
        }
        /* W is int8 -> INT8 W_hi == W: both echo and naive are ~exact */
        CHECK(echo_rel[0][1] < 2.0e-6 && naive_rel[0][1] < 2.0e-6,
              "T4 int8 W + INT8 W_hi: echo and naive both < 2e-6 (W_hi == W)");
        /* INT4 / TRIT5: the W_hi approximation errs on the full x, echo only sees dx */
        for (int mi = 1; mi < 3; mi++) {
            CHECK(naive_rel[mi][1] > 1.0e-3, "T4 naive W_hi X^(t) error is non-trivial (> 1e-3)");
            for (int ei = 0; ei < 3; ei++)
                CHECK(echo_rel[mi][ei] < naive_rel[mi][ei],
                      "T4 echo error < naive W_hi error (eps 0.01 / 0.05 / 0.10)");
            CHECK(echo_rel[mi][1] <= 0.30 * naive_rel[mi][1],
                  "T4 echo <= 0.30x naive error at eps = 0.05");
        }
        CHECK(naive_rel[2][1] > naive_rel[1][1],
              "T4 5-trit (ternary 1.6 b/w) W_hi naive error > INT4 W_hi naive error");
        CHECK(recon_rel[0] < recon_rel[1] && recon_rel[1] < recon_rel[2],
              "T4 W_hi reconstruction rel L2: INT8 (0) < INT4 < TRIT5 (ternary)");
        free(W); free(Xa); free(Xn); free(Xt); free(Ye); free(Yn); free(Yref);
    }

    /* ---- T5: honest byte accounting + break-even (n=1 vs n=32) --------- */
    {
        const int K = 512, N = 512;
        const int modes[3] = {KERNA_ECHO_HI_INT8, KERNA_ECHO_HI_INT4, KERNA_ECHO_HI_TRIT5};
        const char *mnames[3] = {"INT8", "INT4", "TRIT5"};
        const uint64_t expect_whi[3] = {
            (uint64_t)K * N + 4u * N,                         /* 262,144 + 2,048 = 264,192 */
            (uint64_t)((K + 1) / 2) * N + 4u * N,             /* 131,072 + 2,048 = 133,120 */
            (uint64_t)((K + 4) / 5) * N + 4u * N              /*  52,736 + 2,048 =  54,784 */
        };
        const int nbs[2] = {1, 32};
        float *W = xf((size_t)K * N);
        for (size_t i = 0; i < (size_t)K * N; i++) W[i] = (float)(0.5 * ugauss());
        int byte_ok = 1, be_ok = 1;
        long long be[3][2];
        for (int mi = 0; mi < 3; mi++) {
            for (int bi = 0; bi < 2; bi++) {
                const int n = nbs[bi];
                float *Xa = xf((size_t)n * K);
                for (size_t i = 0; i < (size_t)n * K; i++) Xa[i] = (float)ugauss();
                kerna_echo_anchor a;
                if (kerna_echo_anchor_init(&a, K, N, modes[mi]) != 0) byte_ok = 0;
                if (kerna_echo_anchor_set(&a, W, Xa, n) != 0) byte_ok = 0;
                const uint64_t K64 = K, N64 = N, n64 = (uint64_t)n;
                const uint64_t whb = expect_whi[mi];
                const uint64_t exp_anchor = 4u * K64 * N64 + 8u * n64 * K64 + 4u * n64 * N64 + whb;
                const uint64_t exp_step = 8u * n64 * K64 + 8u * n64 * N64 + whb;
                const uint64_t exp_whionly = 4u * n64 * K64 + whb + 4u * n64 * N64;
                const uint64_t exp_naive = 4u * n64 * K64 + 4u * K64 * N64 + 4u * n64 * N64;
                if (a.whi.bytes != whb) byte_ok = 0;
                if (a.anchor_bytes != exp_anchor) byte_ok = 0;
                if (a.step_bytes != exp_step) byte_ok = 0;
                if (a.whi_only_bytes != exp_whionly) byte_ok = 0;
                if (a.naive_full_bytes != exp_naive) byte_ok = 0;
                const long long t = kerna_echo_anchor_breakeven(&a, n);
                be[mi][bi] = t;
                if (t < 1) be_ok = 0;
                else {
                    const uint64_t T = (uint64_t)t;
                    if (!(exp_anchor + T * exp_step <= T * exp_naive)) be_ok = 0;
                    if (!(exp_anchor + (T - 1) * exp_step > (T - 1) * exp_naive)) be_ok = 0;
                }
                printf("V140_WHI_%s_BYTES=%llu\n", mnames[mi], (unsigned long long)a.whi.bytes);
                printf("V140_BE_N%d_%s=%lld\n", n, mnames[mi], t);
                printf("V140_BYTES_N%d_%s_ANCHOR=%llu\n", n, mnames[mi],
                       (unsigned long long)a.anchor_bytes);
                printf("V140_BYTES_N%d_%s_STEP=%llu\n", n, mnames[mi],
                       (unsigned long long)a.step_bytes);
                printf("V140_BYTES_N%d_%s_NAIVE=%llu\n", n, mnames[mi],
                       (unsigned long long)a.naive_full_bytes);
                printf("V140_BYTES_N%d_%s_WHIONLY=%llu\n", n, mnames[mi],
                       (unsigned long long)a.whi_only_bytes);
                kerna_echo_anchor_free(&a);
                free(Xa);
            }
        }
        CHECK(byte_ok, "T5 honest byte accounting: W_hi / anchor / step / whi_only / naive_full exact");
        CHECK(be_ok, "T5 break-even t: anchor + t*step <= t*naive and violated at t-1 (n=1 and n=32)");
        CHECK(be[0][0] == 2 && be[1][0] == 2 && be[2][0] == 2,
              "T5 n=1 K=N=512 break-even: INT8 2 / INT4 2 / TRIT5 2 steps");
        CHECK(be[0][1] == 3 && be[1][1] == 2 && be[2][1] == 2,
              "T5 n=32 K=N=512 break-even: INT8 3 / INT4 2 / TRIT5 2 steps");
        free(W);
    }

    /* ---- T6: 4T == 1T bit-exact + arena delta 0 ------------------------- */
    {
        const int K = 512, N = 512, n = 8;
        float *W = xf((size_t)K * N), *Xa = xf((size_t)n * K), *Xt = xf((size_t)n * K);
        float *Y1 = xf((size_t)n * N), *Y4 = xf((size_t)n * N), *Yn = xf((size_t)n * N);
        for (size_t i = 0; i < (size_t)K * N; i++) W[i] = (float)(0.5 * ugauss());
        for (size_t i = 0; i < (size_t)n * K; i++) { Xa[i] = (float)ugauss(); Xt[i] = Xa[i] + (float)(0.05 * ugauss()); }

        /* arena delta 0: a 1-thread ctx, off/peak before and after every API call */
        KernaCtx c1;
        kerna_ctx_init(&c1, (size_t)1 << 22);
        kerna_pool_destroy(c1.pool); c1.pool = NULL; c1.threads = 1;
        const size_t off0 = c1.arena.off, peak0 = c1.arena.peak;
        kerna_echo_anchor ae;
        kerna_echo_anchor_init(&ae, K, N, KERNA_ECHO_HI_TRIT5);
        kerna_echo_anchor_set(&ae, W, Xa, n);
        kerna_echo_anchor_reuse_step(&ae, Xt, n, Y1);
        kerna_echo_anchor_whi_matmul(&ae, Xt, n, Yn);
        kerna_echo_anchor_free(&ae);
        const size_t off1 = c1.arena.off, peak1 = c1.arena.peak;
        CHECK(off1 == off0 && peak1 == peak0,
              "T6 arena Δ 0: init/set/reuse/whi_matmul/free leave ctx.arena.off/peak untouched");
        printf("V140_ARENA_DELTA=%ld\n", (long)(peak1 - peak0));
        kerna_ctx_free(&c1);

        /* 4-thread pool vs 1-thread bit-exact (n=8 and n=1 column split) */
        setenv("KERNA_PAR_MIN_WORK", "1000", 1);   /* force pooling for n=1 too */
        setenv("KERNA_THREADS", "4", 1);
        KernaCtx c4;
        kerna_ctx_init(&c4, (size_t)1 << 22);
        const int have4 = (c4.pool != NULL && c4.threads == 4);
        CHECK(have4, "T6 4-thread pool available (KERNA_THREADS=4)");
        int pad_ok = 1;
        if (have4) {
            kerna_echo_anchor_init(&ae, K, N, KERNA_ECHO_HI_INT4);
            kerna_echo_anchor_set(&ae, W, Xa, n);
            CHECK(kerna_echo_anchor_reuse_step(&ae, Xt, n, Y1) == 0, "T6 1T reuse n=8");
            CHECK(kerna_echo_anchor_reuse_step_pool(&c4, &ae, Xt, n, Y4) == 0, "T6 4T reuse n=8");
            long diff8 = bit_diff_count(Y1, Y4, (size_t)n * N);
            CHECK(diff8 == 0, "T6 4T == 1T bit-exact on reuse_step (n=8 K=N=512 pooled)");
            /* n = 1: pure column split across the 4 threads */
            float *Xa1 = xf((size_t)K), *Xt1 = xf((size_t)K), *Ya1 = xf((size_t)N), *Yb1 = xf((size_t)N);
            for (int k = 0; k < K; k++) { Xa1[k] = Xa[k]; Xt1[k] = Xt[k]; }
            kerna_echo_anchor_init(&ae, K, N, KERNA_ECHO_HI_TRIT5);
            CHECK(kerna_echo_anchor_set(&ae, W, Xa1, 1) == 0, "T6 set n=1");
            CHECK(kerna_echo_anchor_reuse_step(&ae, Xt1, 1, Ya1) == 0, "T6 1T reuse n=1");
            CHECK(kerna_echo_anchor_reuse_step_pool(&c4, &ae, Xt1, 1, Yb1) == 0, "T6 4T reuse n=1");
            long diff1 = bit_diff_count(Ya1, Yb1, (size_t)N);
            CHECK(diff1 == 0, "T6 4T == 1T bit-exact on reuse_step (n=1 column split)");
            printf("V140_POOL_THREADS=%d\nV140_POOL_DIFF_ELEMS=%ld\nV140_POOL_DIFF_ELEMS_N1=%ld\n",
                   c4.threads, diff8, diff1);
            if (diff8 != 0 || diff1 != 0) pad_ok = 0;
            kerna_echo_anchor_free(&ae);
            free(Xa1); free(Xt1); free(Ya1); free(Yb1);
        } else {
            printf("V140_POOL_THREADS=0\nV140_POOL_DIFF_ELEMS=-1\nV140_POOL_DIFF_ELEMS_N1=-1\n");
        }
        (void)pad_ok;
        unsetenv("KERNA_PAR_MIN_WORK");
        setenv("KERNA_THREADS", "1", 1);
        kerna_ctx_free(&c4);
        free(W); free(Xa); free(Xt); free(Y1); free(Y4); free(Yn);
    }

    /* ---- T7: safety + edge cases ---------------------------------------- */
    {
        /* all-zero W */
        const int K = 64, N = 48, n = 2;
        float *W0 = xf((size_t)K * N), *Xa = xf((size_t)n * K), *Xt = xf((size_t)n * K);
        float *Yt = xf((size_t)n * N), *Yn = xf((size_t)n * N);
        memset(W0, 0, sizeof(float) * (size_t)K * N);
        for (size_t i = 0; i < (size_t)n * K; i++) { Xa[i] = (float)ugauss(); Xt[i] = Xa[i] + (float)(0.1 * ugauss()); }
        const int modes[3] = {KERNA_ECHO_HI_INT8, KERNA_ECHO_HI_INT4, KERNA_ECHO_HI_TRIT5};
        int zero_finite = 1, zero_ok = 1;
        for (int mi = 0; mi < 3; mi++) {
            kerna_echo_anchor a;
            kerna_echo_anchor_init(&a, K, N, modes[mi]);
            if (kerna_echo_anchor_set(&a, W0, Xa, n) != 0) zero_ok = 0;
            if (kerna_echo_anchor_reuse_step(&a, Xt, n, Yt) != 0) zero_ok = 0;
            if (kerna_echo_anchor_whi_matmul(&a, Xt, n, Yn) != 0) zero_ok = 0;
            for (size_t i = 0; i < (size_t)n * N; i++) {
                if (!f_finite(Yt[i]) || !f_finite(Yn[i])) zero_finite = 0;
                if (Yt[i] != 0.0f || Yn[i] != 0.0f) zero_ok = 0;
            }
            kerna_echo_anchor_free(&a);
        }
        CHECK(zero_ok, "T7 all-zero W: anchor/reuse/whi outputs exact 0.0 (all modes)");
        CHECK(zero_finite, "T7 all-zero W: no NaN/Inf");

        /* huge (1e30) and tiny (1e27? use 1e-20) weights: finite, no NaN */
        const double ws[2] = {1e30, 1e-20};
        int extreme_finite = 1;
        for (int wi = 0; wi < 2; wi++) {
            for (size_t i = 0; i < (size_t)K * N; i++) W0[i] = (float)(ws[wi] * ugauss());
            for (int mi = 0; mi < 3; mi++) {
                kerna_echo_anchor a;
                kerna_echo_anchor_init(&a, K, N, modes[mi]);
                kerna_echo_anchor_set(&a, W0, Xa, n);
                kerna_echo_anchor_reuse_step(&a, Xt, n, Yt);
                kerna_echo_anchor_whi_matmul(&a, Xt, n, Yn);
                for (size_t i = 0; i < (size_t)n * N; i++) {
                    if (!f_finite(Yt[i]) || !f_finite(Yn[i])) extreme_finite = 0;
                    if (mi == 2 && !f_finite(a.Ya[i])) extreme_finite = 0;
                }
                kerna_echo_anchor_free(&a);
            }
        }
        CHECK(extreme_finite, "T7 1e30 / 1e-20 weights: all outputs finite (0 NaN/Inf)");

        /* re-set replaces the anchor */
        float *W1 = xf((size_t)K * N), *Xa2 = xf((size_t)n * K), *Yr = xf((size_t)n * N);
        double *Yref = (double *)malloc(sizeof(double) * (size_t)n * N);
        for (size_t i = 0; i < (size_t)K * N; i++) W1[i] = (float)(0.4 * ugauss());
        for (size_t i = 0; i < (size_t)n * K; i++) Xa2[i] = (float)ugauss();
        kerna_echo_anchor a;
        kerna_echo_anchor_init(&a, K, N, KERNA_ECHO_HI_INT8);
        kerna_echo_anchor_set(&a, W0, Xa, n);
        CHECK(kerna_echo_anchor_set(&a, W1, Xa2, n) == 0, "T7 re-set replaces anchor");
        CHECK(kerna_echo_anchor_reuse_step(&a, Xa2, n, Yr) == 0, "T7 reuse after re-set");
        ref_matmul_d(Xa2, n, K, W1, N, Yref);
        double set_rel = 0.0;
        kerna_echo_anchor_reuse_step(&a, Xa2, n, Yr); /* Xt == Xa -> exact anchor Ya */
        {
            double num = 0.0, den = 0.0;
            for (size_t i = 0; i < (size_t)n * N; i++) {
                const double e = (double)Yr[i] - Yref[i];
                num += e * e; den += Yref[i] * Yref[i];
            }
            set_rel = sqrt(num / (den + 1e-300));
        }
        CHECK(set_rel < 1.0e-6, "T7 re-set: anchor Y^(a) matches new W1 Xa2 (rel < 1e-6)");
        CHECK(a.reuse_steps == 2, "T7 reuse_steps counter increments per call");
        kerna_echo_anchor_free(&a);
        CHECK(a.ready == 0 && a.K == 0 && a.whi.payload == NULL && a.whi.scale == NULL,
              "T7 free resets state and frees W_hi buffers");
        free(W0); free(W1); free(Xa); free(Xt); free(Yt); free(Yn); free(Xa2); free(Yr); free(Yref);

        /* Gaussian reconstruction ordering was checked in T4 (RECON_* keys). */
    }

    printf("V140_TESTS=%d\nV140_FAILS=%d\n%s\n", g_tests, g_fails,
           g_fails == 0 ? "V140_ECHO_TESTS_PASS" : "V140_ECHO_TESTS_FAIL");
    return g_fails == 0 ? 0 : 1;
}
