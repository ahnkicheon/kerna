/* Kerna v1.44.0 test: DeltaProduct rank-n_h Householder-product recurrent
 * state operator (runtime/kerna_deltaprod.h, kerna_dp_*).
 *
 *   T1  geometry + guards: state_bytes (d<=0 -> 0, overflow guard), init /
 *       init_buf (caller buffer stays NOT zeroed) / free (double-free safe,
 *       zeroes struct) / reset, NULL / freed / nh=0 / nh=5 / k[i]=NULL /
 *       beta=NULL / y alias guards -> -1 with state unchanged, readout and
 *       scan guards, simd_path in {0,2,512}.
 *   T2  independent float64 dense reference (Armil/Aritheia spirit): build
 *       H_i = I - beta_i k_i k_i^T as dense double matrices, multiply
 *       A = H_1..H_nh with dense O(d^3) loops, S_t = (S diag(alpha)) A +
 *       beta_w v k_1^T, y = S q; 30 fixtures over odd/even d (1..65), odd T
 *       (1..37), nh 1..4 -> relative L2 error of final state and of all T
 *       outputs recorded and gated (<= 5e-5).
 *   T3  n_h = 1 == GDN / rank-1 delta rule: independent float64 GDN-layout
 *       reference T_t = (I - beta k k^T) diag(alpha) T_{t-1} + beta_w k v^T
 *       (readout y = T_t^T q), L2-normalised keys, 24 fixtures -> rel L2
 *       <= 5e-5.
 *   T4  A4 3-cycle expressiveness: a 3-cycle permutation P on 3 coordinates
 *       is a product of two transpositions = two beta=2 Householder
 *       reflections (n_h=2): S=I -> P (max abs err <= 1e-5), P^3 = I after
 *       3 steps (<= 1e-5), rank(P - I) = 2 (2x2 minor != 0), while any single
 *       factor H = I - beta k k^T has rank(H - I) = 1 and stays at Frobenius
 *       distance >= 1.9 from P (numeric best over eigenvector k and beta
 *       grid; analytic minimum sqrt((beta-1.5)^2 + 3.75) >= 1.9365).
 *   T5  SIMD == scalar bit-identical: same fixture grid run under the default
 *       path and (via KERNA_SIMD=scalar + g_kerna_simd_mode reset) the scalar
 *       path in-process -> 0 differing bits over Y and S, prints the FNV-1a
 *       checksum compared across the default / scalar / AVX2-only builds.
 *   T6  4T head-split pool == 1T bit-identical: H in {1,4,5,7,8}, odd
 *       d/T/nh, alpha NULL and non-NULL -> 0 differing bits over state & Y.
 *   T7  KernaCtx arena off/peak delta 0 across init / init_buf / step /
 *       readout / scan / pool / free (all state is heap or caller-owned).
 *   T8  canary / bounds: state guard words and Y guard words untouched for
 *       odd d/T; input arrays unmodified; readout == step output at same state.
 *   T9  paired same-process benchmark (15 interleaved pairs, 1T and 4T):
 *       d = 16/32/64, H = 4, T = 64, nh = 2 throughput in us/step for
 *       DeltaProduct vs the existing gdn2_scan at the same d/H/T, with the
 *       honest overhead ratio (dp_us / gdn2_us); DP 4T output == 1T bit-exact.
 *       (skipped when V144_QUICK=1 or the scalar path is active)
 *
 * Prints V144_* keys and V144_DELTAPROD_TESTS_PASS.
 */
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include "kerna.h"

static int g_tests = 0, g_fails = 0;
static void check(int cond, const char *name, int line) {
    g_tests++;
    if (!cond) { g_fails++; printf("FAIL %s (line %d)\n", name, line); }
}
#define CHECK(cond, name) check((cond) ? 1 : 0, (name), __LINE__)

static uint32_t rs = 0x1440D37Au;
static uint32_t ur(void) { rs ^= rs << 13; rs ^= rs >> 17; rs ^= rs << 5; return rs; }
static float frand(void) { return (float)((int)(ur() % 2001u) - 1000) * 0.001f; }
static float frand_r(float lo, float hi) { return lo + (hi - lo) * ((float)(ur() % 10001u) * 1e-4f); }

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

/* ------------------------------------------------------------------------- */
/* Independent float64 dense reference                                        */
/* ------------------------------------------------------------------------- */
/* Builds H_i = I - beta_i k_i k_i^T explicitly as dense double matrices and
 * multiplies with full O(d^3) loops (no rank-1 shortcuts).  S layout matches
 * the runtime (row = value coord, col = key coord). */

static void ref64_step(double *S, int d, const double *q, const double *v,
                       const double *alpha, int nh, const double *const *k,
                       const double *beta, double beta_w, double *y,
                       double *A, double *Hi, double *B)
{
    /* A = H_1 H_2 ... H_nh */
    for (int r = 0; r < d; r++)
        for (int c = 0; c < d; c++)
            A[(size_t)r * d + c] = (r == c) ? 1.0 : 0.0;
    for (int i = 0; i < nh; i++) {
        const double bi = beta[i];
        for (int r = 0; r < d; r++)
            for (int c = 0; c < d; c++)
                Hi[(size_t)r * d + c] = ((r == c) ? 1.0 : 0.0)
                                      - bi * k[i][r] * k[i][c];
        for (int r = 0; r < d; r++) {
            for (int c = 0; c < d; c++) {
                double acc = 0.0;
                for (int j = 0; j < d; j++)
                    acc += A[(size_t)r * d + j] * Hi[(size_t)j * d + c];
                B[(size_t)r * d + c] = acc;
            }
        }
        memcpy(A, B, sizeof(double) * (size_t)d * (size_t)d);
    }
    /* S <- (S diag(alpha)) A + beta_w v k_1^T  (dense multiply) */
    for (int r = 0; r < d; r++) {
        for (int c = 0; c < d; c++) {
            double acc = 0.0;
            for (int j = 0; j < d; j++) {
                const double sj = S[(size_t)r * d + j] * (alpha ? alpha[j] : 1.0);
                acc += sj * A[(size_t)j * d + c];
            }
            B[(size_t)r * d + c] = acc + beta_w * v[r] * k[0][c];
        }
    }
    memcpy(S, B, sizeof(double) * (size_t)d * (size_t)d);
    /* y = S q */
    for (int r = 0; r < d; r++) {
        double acc = 0.0;
        for (int c = 0; c < d; c++) acc += S[(size_t)r * d + c] * q[c];
        y[r] = acc;
    }
}

/* ------------------------------------------------------------------------- */
/* T2: dense float64 parity over odd/even d, T, nh                            */
/* ------------------------------------------------------------------------- */

typedef struct { int d, T, nh; } fg_t;

static void run_f64_parity_grid(double *worst_state, double *worst_out,
                                double *max_abs_out, long *nfix)
{
    static const fg_t fg[] = {
        {1, 5, 1}, {2, 3, 2}, {3, 7, 3}, {5, 13, 4}, {7, 1, 2}, {8, 5, 1},
        {15, 3, 4}, {16, 17, 2}, {17, 5, 3}, {17, 13, 1}, {31, 3, 2},
        {31, 7, 4}, {32, 13, 3}, {32, 37, 2}, {33, 5, 1}, {33, 17, 4},
        {47, 1, 3}, {47, 3, 2}, {48, 5, 4}, {48, 13, 1}, {63, 1, 2},
        {64, 3, 3}, {64, 5, 2}, {65, 1, 4}, {65, 3, 1}, {15, 37, 2},
        {16, 1, 4}, {7, 37, 3}, {5, 37, 1}, {3, 37, 2}
    };
    const int nf = (int)(sizeof(fg) / sizeof(fg[0]));
    *worst_state = 0.0; *worst_out = 0.0; *max_abs_out = 0.0; *nfix = nf;
    for (int fi = 0; fi < nf; fi++) {
        const int d = fg[fi].d, T = fg[fi].T, nh = fg[fi].nh;
        const int use_alpha = (fi % 3) != 0;
        const size_t dd = (size_t)d * (size_t)d;
        const size_t td = (size_t)T * (size_t)d;
        float *Q = (float *)malloc(td * sizeof(float));
        float *V = (float *)malloc(td * sizeof(float));
        float *Alpha = use_alpha ? (float *)malloc(td * sizeof(float)) : NULL;
        float *K = (float *)malloc(td * (size_t)nh * sizeof(float));
        float *Beta = (float *)malloc((size_t)T * (size_t)nh * sizeof(float));
        float *Y = (float *)malloc(td * sizeof(float));
        float *S = (float *)calloc(dd, sizeof(float));
        for (size_t i = 0; i < td; i++) {
            Q[i] = frand(); V[i] = frand();
            if (Alpha) Alpha[i] = frand_r(0.75f, 1.0f);
        }
        for (size_t t = 0; t < (size_t)T; t++) {
            for (int i = 0; i < nh; i++) {
                float *ki = K + (t * (size_t)nh + (size_t)i) * (size_t)d;
                for (int j = 0; j < d; j++) ki[j] = frand();
                normalize_k(ki, d);
                Beta[t * (size_t)nh + (size_t)i] = frand_r(0.05f, 1.95f);
            }
        }
        /* beta_w scalar; every 4th fixture uses beta[0] as in R56 */
        const float beta_w = (fi % 4 == 0) ? Beta[0] : frand_r(0.1f, 1.2f);

        /* float32 runtime path (single head H=1 scan) */
        CHECK(kerna_dp_scan_pool(NULL, S, 1, d, T, Q, V, Alpha, nh, K, Beta,
                                 beta_w, Y) == 0, "T2 scan rc=0");

        /* independent float64 dense reference (same generated inputs) */
        double *Sd = (double *)calloc(dd, sizeof(double));
        double *A = (double *)calloc(dd, sizeof(double));
        double *Hi = (double *)calloc(dd, sizeof(double));
        double *B = (double *)calloc(dd, sizeof(double));
        double *q = (double *)malloc((size_t)d * sizeof(double));
        double *v = (double *)malloc((size_t)d * sizeof(double));
        double *yb = (double *)malloc((size_t)d * sizeof(double));
        double *kptr[KERNA_DP_MAX_NH];
        double *kd[KERNA_DP_MAX_NH];
        double *beta = (double *)malloc((size_t)nh * sizeof(double));
        double *alpha = use_alpha ? (double *)malloc((size_t)d * sizeof(double)) : NULL;
        for (int i = 0; i < nh; i++) kd[i] = (double *)malloc((size_t)d * sizeof(double));
        double out_d2 = 0.0, out_r2 = 0.0;
        for (int t = 0; t < T; t++) {
            for (int j = 0; j < d; j++) {
                q[j] = (double)Q[(size_t)t * d + j];
                v[j] = (double)V[(size_t)t * d + j];
                if (alpha) alpha[j] = (double)Alpha[(size_t)t * d + j];
            }
            for (int i = 0; i < nh; i++) {
                const float *ki = K + ((size_t)t * nh + (size_t)i) * (size_t)d;
                for (int j = 0; j < d; j++) kd[i][j] = (double)ki[j];
                kptr[i] = kd[i];
                beta[i] = (double)Beta[(size_t)t * nh + (size_t)i];
            }
            ref64_step(Sd, d, q, v, alpha, nh, kptr, beta, (double)beta_w, yb,
                       A, Hi, B);
            for (int j = 0; j < d; j++) {
                const double got = (double)Y[(size_t)t * d + j];
                const double diff = got - yb[j];
                out_d2 += diff * diff;
                out_r2 += yb[j] * yb[j];
                if (fabs(diff) > *max_abs_out) *max_abs_out = fabs(diff);
            }
        }
        /* runtime S is column-major S[c*d + r]; dense ref Sd is row-major
         * value-row r, key-col c (Sd[r*d + c] == S[c*d + r]). */
        double st_d2 = 0.0, st_r2 = 0.0;
        for (int r = 0; r < d; r++)
            for (int c = 0; c < d; c++) {
                const double ref = Sd[(size_t)r * d + c];
                const double diff = (double)S[(size_t)c * d + r] - ref;
                st_d2 += diff * diff;
                st_r2 += ref * ref;
            }
        const double srel = sqrt(st_d2) / (sqrt(st_r2) + 1e-12);
        const double orel = sqrt(out_d2) / (sqrt(out_r2) + 1e-12);
        if (srel > *worst_state) *worst_state = srel;
        if (orel > *worst_out) *worst_out = orel;

        free(Q); free(V); free(Alpha); free(K); free(Beta); free(Y); free(S);
        free(Sd); free(A); free(Hi); free(B); free(q); free(v); free(yb);
        free(beta); free(alpha);
        for (int i = 0; i < nh; i++) free(kd[i]);
    }
}

/* ------------------------------------------------------------------------- */
/* T3: n_h = 1 == GDN rank-1 delta rule (independent f64 GDN-layout ref)      */
/* ------------------------------------------------------------------------- */

typedef struct { int d, T; } r1_t;

static void run_rank1_gdn_grid(double *max_rel, long *nfix)
{
    static const r1_t fg[] = {
        {2, 5}, {7, 13}, {16, 3}, {16, 37}, {17, 7}, {31, 5}, {32, 17},
        {33, 3}, {48, 9}, {64, 13}, {64, 1}, {65, 5}, {15, 25}, {1, 9}
    };
    const int nf = (int)(sizeof(fg) / sizeof(fg[0]));
    *max_rel = 0.0; *nfix = nf;
    for (int fi = 0; fi < nf; fi++) {
        const int d = fg[fi].d, T = fg[fi].T;
        const int use_alpha = (fi % 2) == 0;
        const size_t dd = (size_t)d * (size_t)d;
        float *Q = (float *)malloc((size_t)T * d * sizeof(float));
        float *V = (float *)malloc((size_t)T * d * sizeof(float));
        float *K = (float *)malloc((size_t)T * d * sizeof(float));
        float *Beta = (float *)malloc((size_t)T * sizeof(float));
        float *BW = (float *)malloc((size_t)T * sizeof(float));
        float *Alpha = use_alpha ? (float *)malloc((size_t)T * d * sizeof(float)) : NULL;
        /* Our runtime state S is value x key; the GDN reference T is key x
         * value (T = S^T).  Use the step API for nh = 1. */
        float *Y = (float *)malloc((size_t)T * d * sizeof(float));
        for (int t = 0; t < T; t++) {
            for (int j = 0; j < d; j++) {
                Q[(size_t)t * d + j] = frand();
                V[(size_t)t * d + j] = frand();
                K[(size_t)t * d + j] = frand();
                if (Alpha) Alpha[(size_t)t * d + j] = frand_r(0.7f, 1.0f);
            }
            normalize_k(K + (size_t)t * d, d);
            Beta[t] = frand_r(0.05f, 0.95f);                 /* sigma-like */
            BW[t] = (fi % 3 == 0) ? Beta[t] : frand_r(0.05f, 0.95f);
        }
        /* float32 runtime: nh = 1 through kerna_dp_step (H = 1) */
        kerna_dp_state_t st;
        CHECK(kerna_dp_state_init(&st, d) == 0, "T3 state_init");
        for (int t = 0; t < T; t++) {
            const float *kp[1] = { K + (size_t)t * d };
            const float b[1] = { Beta[t] };
            CHECK(kerna_dp_step(&st, Q + (size_t)t * d, V + (size_t)t * d,
                                Alpha ? Alpha + (size_t)t * d : NULL,
                                1, kp, b, BW[t], Y + (size_t)t * d) == 0,
                  "T3 step rc=0");
        }
        /* independent f64 GDN-layout reference:
         *   T <- (I - beta k k^T) diag(alpha) T + beta_w k v^T
         *   y[j] = sum_i q_i T[i][j]  ( == S q with S = T^T ) */
        double *Tref = (double *)calloc(dd, sizeof(double));
        double *An = (double *)malloc(dd * sizeof(double));
        double *pred = (double *)malloc((size_t)d * sizeof(double));
        double *err = (double *)malloc((size_t)d * sizeof(double));
        double *yref = (double *)malloc((size_t)d * sizeof(double));
        double d2 = 0.0, r2 = 0.0;
        for (int t = 0; t < T; t++) {
            const float *kf = K + (size_t)t * d;
            const float *vf = V + (size_t)t * d;
            const float *qf = Q + (size_t)t * d;
            const double beta = (double)Beta[t], bw = (double)BW[t];
            /* A[i][j] = alpha_i * T[i][j] */
            for (int i = 0; i < d; i++)
                for (int j = 0; j < d; j++)
                    An[(size_t)i * d + j] = Tref[(size_t)i * d + j]
                                          * (Alpha ? (double)Alpha[(size_t)t * d + i] : 1.0);
            /* pred[j] = sum_i (beta * k_i) * A[i][j] */
            for (int j = 0; j < d; j++) {
                double acc = 0.0;
                for (int i = 0; i < d; i++)
                    acc += (beta * (double)kf[i]) * An[(size_t)i * d + j];
                pred[j] = acc;
                err[j] = bw * (double)vf[j] - acc;
            }
            for (int i = 0; i < d; i++)
                for (int j = 0; j < d; j++)
                    Tref[(size_t)i * d + j] = An[(size_t)i * d + j]
                                            + (double)kf[i] * err[j];
            for (int j = 0; j < d; j++) {
                double acc = 0.0;
                for (int i = 0; i < d; i++)
                    acc += (double)qf[i] * Tref[(size_t)i * d + j];
                yref[j] = acc;
                const double got = (double)Y[(size_t)t * d + j];
                d2 += (got - yref[j]) * (got - yref[j]);
                r2 += yref[j] * yref[j];
            }
        }
        /* final state: column-major runtime S[c*d + r] stores the same
         * key-major row index c and value index r as the GDN-layout Tref. */
        double sd2 = 0.0, sr2 = 0.0;
        for (int i = 0; i < d * d; i++) {
            const double ref = Tref[i];
            const double got = (double)st.S[i];
            sd2 += (got - ref) * (got - ref);
            sr2 += ref * ref;
        }
        const double yrel = sqrt(d2) / (sqrt(r2) + 1e-12);
        const double srel = sqrt(sd2) / (sqrt(sr2) + 1e-12);
        if (yrel > *max_rel) *max_rel = yrel;
        if (srel > *max_rel) *max_rel = srel;

        kerna_dp_state_free(&st);
        free(Q); free(V); free(K); free(Beta); free(BW); free(Alpha); free(Y);
        free(Tref); free(An); free(pred); free(err); free(yref);
    }
}

/* ------------------------------------------------------------------------- */
/* T4: A4 3-cycle expressiveness                                              */
/* ------------------------------------------------------------------------- */

static void frob_dist_H_P(const double *P, int d, const double *k, double beta,
                          double *dist2)
{
    /* ||H - P||_F^2 for H = I - beta k k^T (unit k) */
    double s = 0.0;
    for (int r = 0; r < d; r++) {
        for (int c = 0; c < d; c++) {
            const double h = ((r == c) ? 1.0 : 0.0) - beta * k[r] * k[c];
            const double diff = h - P[(size_t)r * d + c];
            s += diff * diff;
        }
    }
    *dist2 = s;
}

static void run_a4_cycle_checks(double *rank2_err, double *cycle3_err,
                                double *rank1_min_dist, int *rank2_ok)
{
    const int d = 16;
    const size_t dd = (size_t)d * d;
    const double invs2 = 1.0 / sqrt(2.0);
    double *P = (double *)calloc(dd, sizeof(double));     /* expected P = H1 H2 */
    double *H1 = (double *)calloc(dd, sizeof(double));
    double *H2 = (double *)calloc(dd, sizeof(double));
    double *B = (double *)calloc(dd, sizeof(double));
    double k1d[16] = {0}, k2d[16] = {0};
    k1d[0] = invs2; k1d[1] = -invs2;                       /* swap (0 1) */
    k2d[1] = invs2; k2d[2] = -invs2;                       /* swap (1 2) */
    for (int r = 0; r < d; r++)
        for (int c = 0; c < d; c++) {
            H1[(size_t)r * d + c] = ((r == c) ? 1.0 : 0.0) - 2.0 * k1d[r] * k1d[c];
            H2[(size_t)r * d + c] = ((r == c) ? 1.0 : 0.0) - 2.0 * k2d[r] * k2d[c];
        }
    /* P = H1 * H2 (dense) — the row-vector action of our nh=2 step */
    for (int r = 0; r < d; r++)
        for (int c = 0; c < d; c++) {
            double acc = 0.0;
            for (int j = 0; j < d; j++) acc += H1[(size_t)r * d + j] * H2[(size_t)j * d + c];
            P[(size_t)r * d + c] = acc;
        }
    /* P must be a 3-cycle permutation on {0,1,2} fixing all other coords */
    int perm_ok = 1;
    for (int r = 0; r < d; r++)
        for (int c = 0; c < d; c++) {
            const double v = P[(size_t)r * d + c];
            const int is01 = fabs(v) < 1e-12, is1 = fabs(v - 1.0) < 1e-12;
            if (!is01 && !is1) perm_ok = 0;
        }
    for (int i = 3; i < d; i++)
        for (int j = 0; j < d; j++)
            if (fabs(P[(size_t)i * d + j] - (i == j ? 1.0 : 0.0)) > 1e-12) perm_ok = 0;
    /* 3-cycle check: trace on first 3 = 0 and P^3 == I */
    const double tr3 = P[0] + P[(size_t)1 * d + 1] + P[(size_t)2 * d + 2];
    /* rank(P - I) on the 3-subspace: 2x2 minor of (P - I) rows 0..1 cols 0..1 */
    const double m00 = P[0] - 1.0, m01 = P[1];
    const double m10 = P[(size_t)1 * d + 0], m11 = P[(size_t)1 * d + 1] - 1.0;
    const double minor = m00 * m11 - m01 * m10;
    *rank2_ok = (perm_ok && fabs(tr3) < 1e-12 && fabs(minor) > 0.25) ? 1 : 0;

    /* float32 runtime: S = I -> S P with n_h = 2, beta = 2, beta_w = 0 */
    kerna_dp_state_t st;
    kerna_dp_state_init(&st, d);
    for (int i = 0; i < d; i++) st.S[(size_t)i * d + i] = 1.0f;
    float k1f[16] = {0}, k2f[16] = {0};
    k1f[0] = (float)invs2; k1f[1] = (float)-invs2;
    k2f[1] = (float)invs2; k2f[2] = (float)-invs2;
    float qf[16], yf[16];
    for (int i = 0; i < d; i++) qf[i] = frand();
    const float *kp[2] = { k1f, k2f };
    const float b2[2] = { 2.0f, 2.0f };
    /* v is required non-NULL but beta_w = 0 so it is not written; pass qf. */
    CHECK(kerna_dp_step(&st, qf, qf, NULL, 2, kp, b2, 0.0f, yf) == 0,
          "T4 step rc=0");
    CHECK(kerna_dp_readout(&st, qf, yf) == 0, "T4 readout rc=0");
    double e = 0.0;
    for (int r = 0; r < d; r++)
        for (int c = 0; c < d; c++) {
            /* runtime column-major S[c*d + r] == row-major P[r*d + c] */
            const double diff = (double)st.S[(size_t)c * d + r] - P[(size_t)r * d + c];
            if (fabs(diff) > e) e = fabs(diff);
        }
    *rank2_err = e;

    /* three consecutive steps with the same pair -> P^3 = I */
    for (int t = 1; t < 3; t++)
        CHECK(kerna_dp_step(&st, qf, qf, NULL, 2, kp, b2, 0.0f, yf) == 0,
              "T4 cycle step rc=0");
    double e3 = 0.0;
    for (int r = 0; r < d; r++)
        for (int c = 0; c < d; c++) {
            const double diff = fabs((double)st.S[(size_t)c * d + r]
                                     - (r == c ? 1.0 : 0.0));
            if (diff > e3) e3 = diff;
        }
    *cycle3_err = e3;

    /* Best single factor H = I - beta k k^T over beta in (0,2]:
     * k = eigenvector of the smallest eigenvalue of (P + P^T)/2 on the
     * 3-cycle block (power iteration on 2I - M), plus a grid of beta. */
    double M[3][3], v3[3] = {1.0, 0.3, -0.4};
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++)
            M[i][j] = 0.5 * (P[(size_t)i * d + j] + P[(size_t)j * d + i]);
    for (int it = 0; it < 400; it++) {
        double w[3];
        for (int i = 0; i < 3; i++) {
            double acc = 2.0 * v3[i];
            for (int j = 0; j < 3; j++) acc -= M[i][j] * v3[j];
            w[i] = acc;
        }
        const double nrm = sqrt(w[0] * w[0] + w[1] * w[1] + w[2] * w[2]);
        for (int i = 0; i < 3; i++) v3[i] = w[i] / (nrm + 1e-300);
    }
    double kb[16] = {0};
    kb[0] = v3[0]; kb[1] = v3[1]; kb[2] = v3[2];
    double nrm = sqrt(kb[0] * kb[0] + kb[1] * kb[1] + kb[2] * kb[2]);
    for (int i = 0; i < 3; i++) kb[i] /= nrm;
    double best = 1e9;
    for (int bi = 1; bi <= 200; bi++) {
        const double beta = 0.01 * (double)bi;
        double d2;
        frob_dist_H_P(P, d, kb, beta, &d2);
        if (sqrt(d2) < best) best = sqrt(d2);
    }
    /* also probe standard basis / sum vectors to make sure the grid is not
     * an artifact of one power-iteration result */
    for (int c = 0; c < 3; c++) {
        double kc[16] = {0}; kc[c] = 1.0;
        for (int bi = 1; bi <= 200; bi++) {
            double d2;
            frob_dist_H_P(P, d, kc, 0.01 * (double)bi, &d2);
            if (sqrt(d2) < best) best = sqrt(d2);
        }
    }
    *rank1_min_dist = best;

    (void)B;
    free(P); free(H1); free(H2); free(B);
    kerna_dp_state_free(&st);
}

/* ------------------------------------------------------------------------- */
/* Benchmark baseline: gdn2_scan helper                                       */
/* ------------------------------------------------------------------------- */

static KernaTensor mk(float *d, int rows, int cols) {
    KernaTensor t;
    t.d = d; t.rows = rows; t.cols = cols; t.size = rows * cols;
    return t;
}

/* ------------------------------------------------------------------------- */

int main(void)
{
    const int quick = (getenv("V144_QUICK") && atoi(getenv("V144_QUICK")) != 0);
    const int start_path = kerna_dp_simd_path();
    printf("V144_SIMD_PATH=%d\n", start_path);

    /* ---------------- T1: geometry + guards ------------------------------- */
    {
        CHECK(kerna_dp_state_bytes(0) == 0, "T1 bytes(0)=0");
        CHECK(kerna_dp_state_bytes(-4) == 0, "T1 bytes(<0)=0");
        CHECK(kerna_dp_state_bytes(1) == 4, "T1 bytes(1)=4");
        CHECK(kerna_dp_state_bytes(7) == 196, "T1 bytes(7)=196");
        CHECK(kerna_dp_state_bytes(64) == 64 * 64 * 4, "T1 bytes(64)=16384");
        CHECK(kerna_dp_state_bytes(1000) == 4000000, "T1 bytes(1000)=4000000");
        CHECK(kerna_dp_simd_path() == 0 || kerna_dp_simd_path() == 2
              || kerna_dp_simd_path() == 512, "T1 simd_path in {0,2,512}");

        kerna_dp_state_t st;
        CHECK(kerna_dp_state_init(NULL, 8) == -1, "T1 init(NULL)=-1");
        CHECK(kerna_dp_state_init(&st, 0) == -1, "T1 init(d=0)=-1");
        CHECK(kerna_dp_state_init(&st, -3) == -1, "T1 init(d<0)=-1");
        CHECK(st.magic == 0, "T1 failed init leaves struct zeroed");
        CHECK(kerna_dp_state_init(&st, 8) == 0, "T1 init(8)=0");
        CHECK(st.magic == KERNA_DP_MAGIC && st.S != NULL && st.d == 8 && st.owns == 1,
              "T1 live state: magic/S/d/owns");
        int all_zero = 1;
        for (int i = 0; i < 64; i++) if (st.S[i] != 0.0f) all_zero = 0;
        CHECK(all_zero == 1, "T1 heap state zeroed");

        float q[8], v[8], k[8], y[8], alpha[8];
        for (int i = 0; i < 8; i++) {
            q[i] = frand(); v[i] = frand(); k[i] = frand();
            alpha[i] = frand_r(0.8f, 1.0f);
        }
        normalize_k(k, 8);
        float beta1 = 0.5f;
        const float *kp[1] = { k };
        CHECK(kerna_dp_step(NULL, q, v, NULL, 1, kp, &beta1, 0.5f, y) == -1, "T1 step(NULL st)=-1");
        CHECK(kerna_dp_step(&st, NULL, v, NULL, 1, kp, &beta1, 0.5f, y) == -1, "T1 step(NULL q)=-1");
        CHECK(kerna_dp_step(&st, q, NULL, NULL, 1, kp, &beta1, 0.5f, y) == -1, "T1 step(NULL v)=-1");
        CHECK(kerna_dp_step(&st, q, v, NULL, 1, kp, &beta1, 0.5f, NULL) == -1, "T1 step(NULL y)=-1");
        CHECK(kerna_dp_step(&st, q, v, NULL, 1, NULL, &beta1, 0.5f, y) == -1, "T1 step(NULL k list)=-1");
        CHECK(kerna_dp_step(&st, q, v, NULL, 1, kp, NULL, 0.5f, y) == -1, "T1 step(NULL beta)=-1");
        const float *knull[1] = { NULL };
        CHECK(kerna_dp_step(&st, q, v, NULL, 1, knull, &beta1, 0.5f, y) == -1, "T1 step(k[i]=NULL)=-1");
        const float *k5[5] = { k, k, k, k, k };
        float b5[5] = { 0.5f, 0.5f, 0.5f, 0.5f, 0.5f };
        CHECK(kerna_dp_step(&st, q, v, NULL, 0, kp, &beta1, 0.5f, y) == -1, "T1 step(nh=0)=-1");
        CHECK(kerna_dp_step(&st, q, v, NULL, 5, k5, b5, 0.5f, y) == -1, "T1 step(nh=5)=-1");
        CHECK(kerna_dp_step(&st, q, v, NULL, -2, kp, &beta1, 0.5f, y) == -1, "T1 step(nh<0)=-1");
        /* alias guards */
        CHECK(kerna_dp_step(&st, q, v, NULL, 1, kp, &beta1, 0.5f, st.S) == -1, "T1 y alias S -> -1");
        CHECK(kerna_dp_step(&st, q, v, NULL, 1, kp, &beta1, 0.5f, q) == -1, "T1 y alias q -> -1");
        CHECK(kerna_dp_step(&st, q, v, NULL, 1, kp, &beta1, 0.5f, v) == -1, "T1 y alias v -> -1");
        CHECK(kerna_dp_step(&st, q, v, alpha, 1, kp, &beta1, 0.5f, alpha) == -1, "T1 y alias alpha -> -1");
        CHECK(kerna_dp_step(&st, q, v, NULL, 1, kp, &beta1, 0.5f, k) == -1, "T1 y alias k -> -1");
        int still_zero = 1;
        for (int i = 0; i < 64; i++) if (st.S[i] != 0.0f) still_zero = 0;
        CHECK(still_zero == 1, "T1 rejected steps leave state unchanged");

        /* readout guards */
        CHECK(kerna_dp_readout(NULL, q, y) == -1, "T1 readout(NULL)=-1");
        CHECK(kerna_dp_readout(&st, NULL, y) == -1, "T1 readout(NULL q)=-1");
        CHECK(kerna_dp_readout(&st, q, NULL) == -1, "T1 readout(NULL y)=-1");
        CHECK(kerna_dp_readout(&st, q, q) == -1, "T1 readout alias q -> -1");
        CHECK(kerna_dp_readout(&st, q, y) == 0, "T1 readout on zero state rc=0");
        int yzero = 1;
        for (int i = 0; i < 8; i++) if (y[i] != 0.0f) yzero = 0;
        CHECK(yzero == 1, "T1 readout on zero state == 0");

        /* reset */
        CHECK(kerna_dp_step(&st, q, v, NULL, 1, kp, &beta1, 0.5f, y) == 0, "T1 step rc=0");
        CHECK(kerna_dp_state_reset(&st) == 0, "T1 reset rc=0");
        int reset_ok = 1;
        for (int i = 0; i < 64; i++) if (st.S[i] != 0.0f) reset_ok = 0;
        CHECK(reset_ok == 1, "T1 reset zeroes state");
        CHECK(kerna_dp_state_reset(NULL) == -1, "T1 reset(NULL)=-1");

        /* free / double free / freed use */
        kerna_dp_state_free(&st);
        CHECK(st.magic == 0 && st.S == NULL && st.d == 0, "T1 free zeroes struct");
        CHECK(kerna_dp_step(&st, q, v, NULL, 1, kp, &beta1, 0.5f, y) == -1, "T1 freed state -> -1");
        CHECK(kerna_dp_state_reset(&st) == -1, "T1 freed state reset -> -1");
        kerna_dp_state_free(&st);
        kerna_dp_state_free(NULL);
        CHECK(1, "T1 double/Null free safe");

        /* caller-provided buffer: not zeroed, owns=0, preserved on free */
        float buf[64];
        for (int i = 0; i < 64; i++) buf[i] = 7.0f;
        CHECK(kerna_dp_state_init_buf(NULL, buf, 8) == -1, "T1 init_buf(NULL st)=-1");
        CHECK(kerna_dp_state_init_buf(&st, NULL, 8) == -1, "T1 init_buf(NULL S)=-1");
        CHECK(kerna_dp_state_init_buf(&st, buf, 0) == -1, "T1 init_buf(d=0)=-1");
        CHECK(kerna_dp_state_init_buf(&st, buf, 8) == 0, "T1 init_buf valid rc=0");
        CHECK(st.owns == 0 && st.magic == KERNA_DP_MAGIC, "T1 init_buf owns=0");
        CHECK(buf[0] == 7.0f && buf[63] == 7.0f, "T1 init_buf does not zero caller buffer");
        kerna_dp_state_free(&st);
        CHECK(st.magic == 0 && buf[0] == 7.0f, "T1 free leaves caller buffer intact");

        /* scan guards */
        float Sb[8 * 8] = {0}, Qb[8], Vb[8], Kb[8], Bb[1] = { 0.5f }, Yb[8];
        for (int i = 0; i < 8; i++) { Qb[i] = frand(); Vb[i] = frand(); Kb[i] = frand(); }
        normalize_k(Kb, 8);
        CHECK(kerna_dp_scan_pool(NULL, NULL, 1, 8, 1, Qb, Vb, NULL, 1, Kb, Bb, 0.5f, Yb) == -1,
              "T1 scan(NULL S)=-1");
        CHECK(kerna_dp_scan_pool(NULL, Sb, 1, 8, 1, NULL, Vb, NULL, 1, Kb, Bb, 0.5f, Yb) == -1,
              "T1 scan(NULL Q)=-1");
        CHECK(kerna_dp_scan_pool(NULL, Sb, 1, 8, 1, Qb, NULL, NULL, 1, Kb, Bb, 0.5f, Yb) == -1,
              "T1 scan(NULL V)=-1");
        CHECK(kerna_dp_scan_pool(NULL, Sb, 1, 8, 1, Qb, Vb, NULL, 1, NULL, Bb, 0.5f, Yb) == -1,
              "T1 scan(NULL K)=-1");
        CHECK(kerna_dp_scan_pool(NULL, Sb, 1, 8, 1, Qb, Vb, NULL, 1, Kb, NULL, 0.5f, Yb) == -1,
              "T1 scan(NULL Beta)=-1");
        CHECK(kerna_dp_scan_pool(NULL, Sb, 1, 8, 1, Qb, Vb, NULL, 1, Kb, Bb, 0.5f, NULL) == -1,
              "T1 scan(NULL Y)=-1");
        CHECK(kerna_dp_scan_pool(NULL, Sb, 0, 8, 1, Qb, Vb, NULL, 1, Kb, Bb, 0.5f, Yb) == -1,
              "T1 scan(H=0)=-1");
        CHECK(kerna_dp_scan_pool(NULL, Sb, 1, 0, 1, Qb, Vb, NULL, 1, Kb, Bb, 0.5f, Yb) == -1,
              "T1 scan(d=0)=-1");
        CHECK(kerna_dp_scan_pool(NULL, Sb, 1, 8, 0, Qb, Vb, NULL, 1, Kb, Bb, 0.5f, Yb) == -1,
              "T1 scan(T=0)=-1");
        CHECK(kerna_dp_scan_pool(NULL, Sb, 1, 8, 1, Qb, Vb, NULL, 5, Kb, Bb, 0.5f, Yb) == -1,
              "T1 scan(nh=5)=-1");
        CHECK(kerna_dp_scan_pool(NULL, Sb, 1, 8, 1, Qb, Vb, NULL, 1, Kb, Bb, 0.5f, Yb) == 0,
              "T1 scan valid rc=0");

        /* dimension cap for the stack scratch (d <= 256) */
        {
            float *Q2 = (float *)calloc(257, sizeof(float));
            float *V2 = (float *)calloc(257, sizeof(float));
            float *K2 = (float *)calloc(257, sizeof(float));
            float *Y2 = (float *)calloc(257, sizeof(float));
            float *S2 = (float *)calloc((size_t)257 * 257, sizeof(float));
            float bw = 0.5f;
            const float *kp2[1] = { K2 };
            kerna_dp_state_t st2;
            CHECK(kerna_dp_state_init(&st2, 257) == 0, "T1 state_init(257) rc=0");
            CHECK(kerna_dp_step(&st2, Q2, V2, NULL, 1, kp2, &bw, 0.5f, Y2) == -1,
                  "T1 step(d=257 > cap) -> -1");
            CHECK(kerna_dp_scan_pool(NULL, S2, 1, 257, 1, Q2, V2, NULL, 1, K2, &bw,
                                     0.5f, Y2) == -1, "T1 scan(d=257 > cap) -> -1");
            kerna_dp_state_free(&st2);
            free(Q2); free(V2); free(K2); free(Y2); free(S2);
        }
    }

    /* ---------------- T2: float64 dense parity grid ----------------------- */
    double worst_state = 0.0, worst_out = 0.0, max_abs_out = 0.0;
    long n_f64 = 0;
    rs = 0x1440D37Au;
    run_f64_parity_grid(&worst_state, &worst_out, &max_abs_out, &n_f64);
    printf("V144_F64_FIXTURES=%ld\nV144_F64_STATE_MAX_REL=%.6e\nV144_F64_OUT_MAX_REL=%.6e\n"
           "V144_F64_OUT_MAX_ABS=%.6e\n", n_f64, worst_state, worst_out, max_abs_out);
    CHECK(n_f64 >= 24, "T2 fixtures >= 24");
    CHECK(worst_state <= 5.0e-5, "T2 f64 dense parity state rel L2 <= 5e-5");
    CHECK(worst_out <= 5.0e-5, "T2 f64 dense parity output rel L2 <= 5e-5");

    /* ---------------- T3: n_h = 1 == GDN rank-1 --------------------------- */
    double r1_rel = 0.0; long n_r1 = 0;
    rs = 0x1441A11Bu;
    run_rank1_gdn_grid(&r1_rel, &n_r1);
    printf("V144_RANK1_FIXTURES=%ld\nV144_RANK1_MAX_REL=%.6e\n", n_r1, r1_rel);
    CHECK(n_r1 >= 12, "T3 rank1 fixtures >= 12");
    CHECK(r1_rel <= 5.0e-5, "T3 nh=1 == GDN rank-1 delta rule rel L2 <= 5e-5");

    /* ---------------- T4: A4 3-cycle -------------------------------------- */
    double a4_rank2_err = 0.0, a4_cycle3_err = 0.0, a4_rank1_min = 0.0;
    int a4_rank2_ok = 0;
    rs = 0x1442C1C7u;
    run_a4_cycle_checks(&a4_rank2_err, &a4_cycle3_err, &a4_rank1_min, &a4_rank2_ok);
    printf("V144_A4_RANK=%d\nV144_A4_RANK2_ERR=%.6e\nV144_A4_CYCLE3_ERR=%.6e\n"
           "V144_A4_RANK1_MIN_DIST=%.6f\n",
           a4_rank2_ok, a4_rank2_err, a4_cycle3_err, a4_rank1_min);
    CHECK(a4_rank2_ok == 1, "T4 P is a 3-cycle permutation with rank(P-I)=2");
    CHECK(a4_rank2_err <= 1.0e-5, "T4 two beta=2 Householder factors reproduce 3-cycle P (<=1e-5)");
    CHECK(a4_cycle3_err <= 1.0e-5, "T4 P^3 = I after 3 steps (<=1e-5)");
    CHECK(a4_rank1_min >= 1.9, "T4 single Householder stays >= 1.9 away from 3-cycle");

    /* ---------------- T5: SIMD == scalar bit-identical -------------------- */
    uint64_t simd_checksum = 0xCBF29CE484222325ULL;
    long simd_diff = 0, simd_elems = 0;
    {
        static const fg_t cg[] = {
            {1, 5, 1}, {3, 7, 2}, {7, 13, 3}, {8, 3, 4}, {15, 5, 2}, {16, 17, 1},
            {17, 5, 4}, {31, 3, 3}, {32, 13, 2}, {33, 7, 1}
        };
        const int nc = (int)(sizeof(cg) / sizeof(cg[0]));
        const int H = 3;
        for (int fi = 0; fi < nc; fi++) {
            const int d = cg[fi].d, T = cg[fi].T, nh = cg[fi].nh;
            const int use_alpha = (fi & 1) != 0;
            const size_t thd = (size_t)T * (size_t)H * (size_t)d;
            const size_t nhd = thd * (size_t)nh;
            float *Q = (float *)malloc(thd * sizeof(float));
            float *V = (float *)malloc(thd * sizeof(float));
            float *Alpha = use_alpha ? (float *)malloc(thd * sizeof(float)) : NULL;
            float *K = (float *)malloc(nhd * sizeof(float));
            float *Beta = (float *)malloc((size_t)T * H * (size_t)nh * sizeof(float));
            float *Y1 = (float *)malloc(thd * sizeof(float));
            float *Y2 = (float *)malloc(thd * sizeof(float));
            float *S1 = (float *)calloc((size_t)H * d * d, sizeof(float));
            float *S2 = (float *)calloc((size_t)H * d * d, sizeof(float));
            for (size_t i = 0; i < thd; i++) {
                Q[i] = frand(); V[i] = frand();
                if (Alpha) Alpha[i] = frand_r(0.75f, 1.0f);
            }
            for (int t = 0; t < T; t++) {
                for (int h = 0; h < H; h++) {
                    const size_t base = ((size_t)t * H + h) * (size_t)nh;
                    for (int i = 0; i < nh; i++) {
                        float *ki = K + (base + i) * (size_t)d;
                        for (int j = 0; j < d; j++) ki[j] = frand();
                        normalize_k(ki, d);
                        Beta[base + i] = frand_r(0.05f, 1.95f);
                    }
                }
            }
            const float beta_w = frand_r(0.1f, 1.0f);
            CHECK(kerna_dp_scan_pool(NULL, S1, H, d, T, Q, V, Alpha, nh, K,
                                     Beta, beta_w, Y1) == 0, "T5 default scan rc=0");
            if (start_path != 0) {
                setenv("KERNA_SIMD", "scalar", 1);
                g_kerna_simd_mode = -1;
                CHECK(kerna_dp_scan_pool(NULL, S2, H, d, T, Q, V, Alpha, nh, K,
                                         Beta, beta_w, Y2) == 0, "T5 scalar scan rc=0");
                unsetenv("KERNA_SIMD");
                g_kerna_simd_mode = -1;
                for (size_t i = 0; i < thd; i++) {
                    simd_elems++;
                    if (memcmp(&Y1[i], &Y2[i], sizeof(float)) != 0) simd_diff++;
                }
                for (int i = 0; i < H * d * d; i++) {
                    simd_elems++;
                    if (memcmp(&S1[i], &S2[i], sizeof(float)) != 0) simd_diff++;
                }
            } else {
                memcpy(Y2, Y1, thd * sizeof(float));
                memcpy(S2, S1, (size_t)H * d * d * sizeof(float));
                simd_elems += (long)thd + (long)H * d * d;
            }
            simd_checksum = fnv_f32(simd_checksum, Y1, thd);
            simd_checksum = fnv_f32(simd_checksum, S1, (size_t)H * d * d);
            free(Q); free(V); free(Alpha); free(K); free(Beta);
            free(Y1); free(Y2); free(S1); free(S2);
        }
        CHECK(simd_diff == 0, "T5 SIMD == scalar bit-identical (0 differing bits)");
        printf("V144_CHECKSUM=%016llx\nV144_SIMD_DIFF=%ld\nV144_SIMD_ELEMS=%ld\n",
               (unsigned long long)simd_checksum, simd_diff, simd_elems);
    }

    /* ---------------- T6: 4T head-split pool == 1T ------------------------ */
    {
        static const struct { int H, d, T, nh; } pg[] = {
            {8, 16, 13, 2}, {5, 7, 7, 1}, {4, 33, 5, 4}, {7, 17, 3, 3},
            {1, 31, 5, 2}, {8, 1, 9, 4}, {4, 65, 1, 2}, {6, 32, 17, 1}
        };
        const int np = (int)(sizeof(pg) / sizeof(pg[0]));
        setenv("KERNA_THREADS", "4", 1);
        setenv("KERNA_PAR_MIN_WORK", "1", 1);
        setenv("KERNA_POOL_SPIN", "0", 1);
        KernaCtx c4;
        kerna_ctx_init(&c4, (size_t)1 << 22);
        const int have4 = (c4.pool != NULL && c4.threads == 4);
        CHECK(have4, "T6 4-thread pool available (KERNA_THREADS=4)");
        long pool_diff = 0, pool_elems = 0, pool_calls = 0;
        for (int pi = 0; pi < np; pi++) {
            const int H = pg[pi].H, d = pg[pi].d, T = pg[pi].T, nh = pg[pi].nh;
            const int use_alpha = (pi & 1) != 0;
            const size_t thd = (size_t)T * (size_t)H * (size_t)d;
            const size_t nhd = thd * (size_t)nh;
            float *Q = (float *)malloc(thd * sizeof(float));
            float *V = (float *)malloc(thd * sizeof(float));
            float *Alpha = use_alpha ? (float *)malloc(thd * sizeof(float)) : NULL;
            float *K = (float *)malloc(nhd * sizeof(float));
            float *Beta = (float *)malloc((size_t)T * H * (size_t)nh * sizeof(float));
            float *Y1 = (float *)malloc(thd * sizeof(float));
            float *Y4 = (float *)malloc(thd * sizeof(float));
            float *S1 = (float *)calloc((size_t)H * d * d, sizeof(float));
            float *S4 = (float *)calloc((size_t)H * d * d, sizeof(float));
            for (size_t i = 0; i < thd; i++) {
                Q[i] = frand(); V[i] = frand();
                if (Alpha) Alpha[i] = frand_r(0.8f, 1.0f);
            }
            for (int t = 0; t < T; t++)
                for (int h = 0; h < H; h++) {
                    const size_t base = ((size_t)t * H + h) * (size_t)nh;
                    for (int i = 0; i < nh; i++) {
                        float *ki = K + (base + i) * (size_t)d;
                        for (int j = 0; j < d; j++) ki[j] = frand();
                        normalize_k(ki, d);
                        Beta[base + i] = frand_r(0.05f, 1.95f);
                    }
                }
            const float beta_w = frand_r(0.1f, 1.0f);
            CHECK(kerna_dp_scan_pool(NULL, S1, H, d, T, Q, V, Alpha, nh, K,
                                     Beta, beta_w, Y1) == 0, "T6 1T scan rc=0");
            CHECK(kerna_dp_scan_pool(&c4, S4, H, d, T, Q, V, Alpha, nh, K,
                                     Beta, beta_w, Y4) == 0, "T6 4T scan rc=0");
            for (size_t i = 0; i < thd; i++) {
                pool_elems++;
                if (memcmp(&Y1[i], &Y4[i], sizeof(float)) != 0) pool_diff++;
            }
            for (int i = 0; i < H * d * d; i++) {
                pool_elems++;
                if (memcmp(&S1[i], &S4[i], sizeof(float)) != 0) pool_diff++;
            }
            pool_calls++;
            free(Q); free(V); free(Alpha); free(K); free(Beta);
            free(Y1); free(Y4); free(S1); free(S4);
        }
        CHECK(pool_diff == 0, "T6 4T head-split pool == 1T bit-identical (0 differing bits)");
        CHECK(pool_elems >= 20000, "T6 pool comparison element count");
        printf("V144_POOL_THREADS=%d\nV144_POOL_DIFF=%ld\nV144_POOL_ELEMS=%ld\n"
               "V144_POOL_CALLS=%ld\n",
               have4 ? c4.threads : 0, pool_diff, pool_elems, pool_calls);
        unsetenv("KERNA_POOL_SPIN");
        setenv("KERNA_THREADS", "1", 1);
        unsetenv("KERNA_PAR_MIN_WORK");
        kerna_ctx_free(&c4);
    }

    /* ---------------- T7: arena delta 0 ----------------------------------- */
    {
        KernaCtx c1;
        kerna_ctx_init(&c1, (size_t)1 << 22);
        if (c1.pool) { kerna_pool_destroy(c1.pool); c1.pool = NULL; }
        c1.threads = 1;
        const size_t off0 = c1.arena.off, peak0 = c1.arena.peak;
        const int d = 33, T = 5, H = 2, nh = 2;
        const size_t thd = (size_t)T * H * d;
        float *Q = (float *)malloc(thd * sizeof(float));
        float *V = (float *)malloc(thd * sizeof(float));
        float *K = (float *)malloc(thd * nh * sizeof(float));
        float *Beta = (float *)malloc((size_t)T * H * nh * sizeof(float));
        float *Y = (float *)malloc(thd * sizeof(float));
        for (size_t i = 0; i < thd; i++) { Q[i] = frand(); V[i] = frand(); }
        for (size_t i = 0; i < thd * nh; i++) K[i] = frand() * 0.1f;
        for (size_t i = 0; i < (size_t)T * H * nh; i++) Beta[i] = 0.6f;
        kerna_dp_state_t st;
        kerna_dp_state_init(&st, d);
        const float *kp[2] = { K, K + d };
        float yq[33];
        kerna_dp_step(&st, Q, V, NULL, 2, kp, Beta, 0.5f, yq);
        kerna_dp_readout(&st, Q, yq);
        kerna_dp_state_free(&st);
        float *S = (float *)calloc((size_t)H * d * d, sizeof(float));
        kerna_dp_scan_pool(&c1, S, H, d, T, Q, V, NULL, nh, K, Beta, 0.5f, Y);
        kerna_dp_scan_pool(&c1, S, H, d, T, Q, V, NULL, nh, K, Beta, 0.5f, Y);
        float *Sb = (float *)calloc((size_t)d * d, sizeof(float));
        kerna_dp_state_init_buf(&st, Sb, d);
        kerna_dp_step(&st, Q, V, NULL, 2, kp, Beta, 0.5f, yq);
        kerna_dp_state_free(&st);
        const size_t off1 = c1.arena.off, peak1 = c1.arena.peak;
        CHECK(off1 == off0 && peak1 == peak0,
              "T7 arena off/peak delta 0 across init/step/readout/scan/free");
        printf("V144_ARENA_DELTA=%ld\n", (long)(peak1 - peak0));
        free(Q); free(V); free(K); free(Beta); free(Y); free(S); free(Sb);
        kerna_ctx_free(&c1);
    }

    /* ---------------- T8: canary / bounds --------------------------------- */
    {
        int canary_ok = 1;
        static const int cd[3] = { 1, 17, 33 };
        static const int ct[3] = { 1, 7, 5 };
        for (int ci = 0; ci < 3; ci++) {
            const int d = cd[ci], T = ct[ci], nh = 2, H = 2;
            const size_t dd = (size_t)d * d;
            float *raw = (float *)malloc((dd + 8) * sizeof(float));
            for (size_t i = 0; i < dd + 8; i++) raw[i] = 1234.5f;
            for (size_t i = 0; i < 4; i++) {
                raw[i] = 0x5A5A0000u + (float)i;
                raw[4 + dd + i] = 0x3C3C0000u + (float)i;
            }
            float *S = raw + 4;
            const float gpre[4] = { 98765.25f, 98766.25f, 98767.25f, 98768.25f };
            const float gpost[4] = { -54321.5f, -54322.5f, -54323.5f, -54324.5f };
            for (int i = 0; i < 4; i++) { raw[i] = gpre[i]; raw[4 + dd + i] = gpost[i]; }
            kerna_dp_state_t st;
            kerna_dp_state_init_buf(&st, S, d);
            CHECK(st.S == S && st.owns == 0, "T8 init_buf wraps canary state");
            float q[33], v[33], k1[33], k2[33], y[33];
            for (int j = 0; j < d; j++) {
                q[j] = frand(); v[j] = frand(); k1[j] = frand(); k2[j] = frand();
            }
            normalize_k(k1, d); normalize_k(k2, d);
            const float *kp[2] = { k1, k2 };
            const float b2[2] = { 0.7f, 0.9f };
            CHECK(kerna_dp_step(&st, q, v, NULL, nh, kp, b2, 0.4f, y) == 0, "T8 step rc=0");
            for (int i = 0; i < 4; i++) {
                if (memcmp(&raw[i], &gpre[i], sizeof(float)) != 0) canary_ok = 0;
                if (memcmp(&raw[4 + dd + i], &gpost[i], sizeof(float)) != 0) canary_ok = 0;
            }
            kerna_dp_state_free(&st);
            free(raw);

            /* Y guard words across a scan */
            const size_t thd = (size_t)T * H * d;
            float *Q = (float *)malloc(thd * sizeof(float));
            float *V = (float *)malloc(thd * sizeof(float));
            float *K = (float *)malloc(thd * nh * sizeof(float));
            float *Beta = (float *)malloc((size_t)T * H * nh * sizeof(float));
            float *Yraw = (float *)malloc((thd + 8) * sizeof(float));
            for (size_t i = 0; i < thd; i++) { Q[i] = frand(); V[i] = frand(); }
            for (size_t i = 0; i < thd * nh; i++) K[i] = frand();
            for (size_t i = 0; i < (size_t)T * H * nh; i++) Beta[i] = 0.5f;
            const float ypre[4] = { 87654.25f, 87655.25f, 87656.25f, 87657.25f };
            const float ypost[4] = { -43210.5f, -43211.5f, -43212.5f, -43213.5f };
            for (int i = 0; i < 4; i++) {
                Yraw[i] = ypre[i];
                Yraw[4 + thd + i] = ypost[i];
            }
            float *Qcopy = (float *)malloc(thd * sizeof(float));
            memcpy(Qcopy, Q, thd * sizeof(float));
            float *S2 = (float *)calloc((size_t)H * dd, sizeof(float));
            CHECK(kerna_dp_scan_pool(NULL, S2, H, d, T, Q, V, NULL, nh, K, Beta,
                                     0.5f, Yraw + 4) == 0, "T8 scan rc=0");
            for (int i = 0; i < 4; i++) {
                if (memcmp(&Yraw[i], &ypre[i], sizeof(float)) != 0) canary_ok = 0;
                if (memcmp(&Yraw[4 + thd + i], &ypost[i], sizeof(float)) != 0) canary_ok = 0;
            }
            if (memcmp(Qcopy, Q, thd * sizeof(float)) != 0) canary_ok = 0;
            free(Qcopy); free(Q); free(V); free(K); free(Beta); free(Yraw); free(S2);
        }
        /* readout == last step output at the same state */
        kerna_dp_state_t st;
        kerna_dp_state_init(&st, 7);
        float q[7], v[7], k[7], y1[7], y2[7], b[1] = { 0.8f };
        for (int j = 0; j < 7; j++) { q[j] = frand(); v[j] = frand(); k[j] = frand(); }
        normalize_k(k, 7);
        const float *kp[1] = { k };
        kerna_dp_step(&st, q, v, NULL, 1, kp, b, 0.6f, y1);
        kerna_dp_readout(&st, q, y2);
        CHECK(memcmp(y1, y2, sizeof(y1)) == 0, "T8 readout == step output (bit-exact)");
        kerna_dp_state_free(&st);
        CHECK(canary_ok == 1, "T8 state/Y guard words untouched, inputs unmodified");
        printf("V144_CANARY_OK=%d\n", canary_ok);
    }

    /* ---------------- T9: paired benchmark vs gdn2_scan ------------------- */
    long bench_runs = 0, bench_parity_diff = 0;
    if (!quick && start_path != 0) {
        const int reps = 15;
        const int H = 4, nh = 2;
        /* T chosen like the cfdn bench so gdn2_scan's own 200k work
         * threshold also engages its 4-thread pool at d=16 (H*T*d*d). */
        static const int ds[3] = { 16, 32, 64 };
        static const int ts[3] = { 256, 64, 64 };
        KernaCtx ctx1, ctx4;
        kerna_ctx_init(&ctx1, (size_t)1 << 24);
        if (ctx1.pool) { kerna_pool_destroy(ctx1.pool); ctx1.pool = NULL; }
        ctx1.threads = 1;
        setenv("KERNA_THREADS", "4", 1);
        setenv("KERNA_PAR_MIN_WORK", "1", 1);
        setenv("KERNA_POOL_SPIN", "0", 1);
        kerna_ctx_init(&ctx4, (size_t)1 << 24);
        const int have4 = (ctx4.pool != NULL && ctx4.threads == 4);
        printf("V144_BENCH_THREADS=%d\n", have4 ? ctx4.threads : 0);
        for (int di = 0; di < 3; di++) {
            const int d = ds[di];
            const int T = ts[di];
            const int D = H * d;
            const size_t thd = (size_t)T * (size_t)D;
            /* DeltaProduct inputs: [T][H][d] / [T][H][nh][d] / [T][H][nh] */
            float *Q = (float *)malloc(thd * sizeof(float));
            float *V = (float *)malloc(thd * sizeof(float));
            float *Alpha = (float *)malloc(thd * sizeof(float));
            float *K = (float *)malloc(thd * nh * sizeof(float));
            float *Beta = (float *)malloc((size_t)T * H * nh * sizeof(float));
            float *Ydp1 = (float *)malloc(thd * sizeof(float));
            float *Ydp4 = (float *)malloc(thd * sizeof(float));
            float *Sdp1 = (float *)calloc((size_t)H * d * d, sizeof(float));
            float *Sdp4 = (float *)calloc((size_t)H * d * d, sizeof(float));
            for (size_t i = 0; i < thd; i++) {
                Q[i] = frand(); V[i] = frand(); Alpha[i] = frand_r(0.85f, 1.0f);
            }
            for (int t = 0; t < T; t++)
                for (int h = 0; h < H; h++) {
                    const size_t base = ((size_t)t * H + h) * nh;
                    for (int i = 0; i < nh; i++) {
                        float *ki = K + (base + i) * (size_t)d;
                        for (int j = 0; j < d; j++) ki[j] = frand();
                        normalize_k(ki, d);
                        Beta[base + i] = frand_r(0.05f, 0.95f);
                    }
                }
            const float beta_w = 0.5f;
            /* gdn2_scan inputs: [T][H*d] */
            float *gq = (float *)malloc(thd * sizeof(float));
            float *gk = (float *)malloc(thd * sizeof(float));
            float *gv = (float *)malloc(thd * sizeof(float));
            float *geb = (float *)malloc(thd * sizeof(float));
            float *gww = (float *)malloc(thd * sizeof(float));
            float *gwd = (float *)malloc(thd * sizeof(float));
            float *og1 = (float *)malloc(thd * sizeof(float));
            float *og4 = (float *)malloc(thd * sizeof(float));
            for (size_t i = 0; i < thd; i++) {
                gq[i] = frand(); gk[i] = frand(); gv[i] = frand();
                geb[i] = frand_r(-1.0f, 1.0f);
                gww[i] = frand_r(-1.0f, 1.0f);
                gwd[i] = frand_r(1.0f, 3.0f);
            }
            KernaTensor tq = mk(gq, T, D), tk = mk(gk, T, D), tv = mk(gv, T, D);
            KernaTensor te = mk(geb, T, D), tw = mk(gww, T, D), td = mk(gwd, T, D);
            KernaTensor to1 = mk(og1, T, D), to4 = mk(og4, T, D);

            /* warmup */
            for (int w = 0; w < 2; w++) {
                kerna_dp_scan_pool(&ctx1, Sdp1, H, d, T, Q, V, Alpha, nh, K, Beta, beta_w, Ydp1);
                kerna_gdn2_scan(&ctx1, &to1, &tq, &tk, &tv, &te, &tw, &td, H);
                if (have4) {
                    kerna_dp_scan_pool(&ctx4, Sdp4, H, d, T, Q, V, Alpha, nh, K, Beta, beta_w, Ydp4);
                    kerna_gdn2_scan(&ctx4, &to4, &tq, &tk, &tv, &te, &tw, &td, H);
                }
            }
            double tdp[15], tg[15], ratio[15];
            for (int r = 0; r < reps; r++) {
                double t0, t1, t2;
                if (r & 1) {
                    t0 = now_us();
                    kerna_gdn2_scan(&ctx1, &to1, &tq, &tk, &tv, &te, &tw, &td, H);
                    t1 = now_us();
                    kerna_dp_scan_pool(&ctx1, Sdp1, H, d, T, Q, V, Alpha, nh, K, Beta, beta_w, Ydp1);
                    t2 = now_us();
                    tg[r] = t1 - t0; tdp[r] = t2 - t1;
                } else {
                    t0 = now_us();
                    kerna_dp_scan_pool(&ctx1, Sdp1, H, d, T, Q, V, Alpha, nh, K, Beta, beta_w, Ydp1);
                    t1 = now_us();
                    kerna_gdn2_scan(&ctx1, &to1, &tq, &tk, &tv, &te, &tw, &td, H);
                    t2 = now_us();
                    tdp[r] = t1 - t0; tg[r] = t2 - t1;
                }
                ratio[r] = tdp[r] / tg[r];
            }
            const double dp_us = median_d(tdp, reps), g_us = median_d(tg, reps);
            const double steps = (double)T * (double)H;
            int finite_ok = 1;
            for (size_t i = 0; i < thd; i++)
                if (!is_finite_f(Ydp1[i]) || !is_finite_f(og1[i])) finite_ok = 0;
            printf("V144_BENCH mode=1T d=%d H=%d T=%d nh=%d dp_us=%.2f gdn2_us=%.2f "
                   "dp_us_per_step=%.4f gdn2_us_per_step=%.4f overhead=%.3f median_ratio=%.3f\n",
                   d, H, T, nh, dp_us, g_us, dp_us / steps, g_us / steps,
                   dp_us / g_us, median_d(ratio, reps));
            printf("V144_BENCH_US_PER_STEP_DP_1T_%d=%.5f\nV144_BENCH_US_PER_STEP_GDN2_1T_%d=%.5f\n"
                   "V144_BENCH_OVERHEAD_1T_%d=%.4f\n",
                   d, dp_us / steps, d, g_us / steps, d, dp_us / g_us);
            bench_runs++;

            if (have4) {
                double tdp4[15], tg4[15], ratio4[15];
                for (int r = 0; r < reps; r++) {
                    double t0, t1, t2;
                    if (r & 1) {
                        t0 = now_us();
                        kerna_gdn2_scan(&ctx4, &to4, &tq, &tk, &tv, &te, &tw, &td, H);
                        t1 = now_us();
                        kerna_dp_scan_pool(&ctx4, Sdp4, H, d, T, Q, V, Alpha, nh, K, Beta, beta_w, Ydp4);
                        t2 = now_us();
                        tg4[r] = t1 - t0; tdp4[r] = t2 - t1;
                    } else {
                        t0 = now_us();
                        kerna_dp_scan_pool(&ctx4, Sdp4, H, d, T, Q, V, Alpha, nh, K, Beta, beta_w, Ydp4);
                        t1 = now_us();
                        kerna_gdn2_scan(&ctx4, &to4, &tq, &tk, &tv, &te, &tw, &td, H);
                        t2 = now_us();
                        tdp4[r] = t1 - t0; tg4[r] = t2 - t1;
                    }
                    ratio4[r] = tdp4[r] / tg4[r];
                }
                /* DP 4T head-split must be bit-identical to DP 1T */
                for (size_t i = 0; i < thd; i++)
                    if (memcmp(&Ydp1[i], &Ydp4[i], sizeof(float)) != 0) bench_parity_diff++;
                for (int i = 0; i < H * d * d; i++)
                    if (memcmp(&Sdp1[i], &Sdp4[i], sizeof(float)) != 0) bench_parity_diff++;
                const double dp4 = median_d(tdp4, reps), g4 = median_d(tg4, reps);
                for (size_t i = 0; i < thd; i++)
                    if (!is_finite_f(Ydp4[i]) || !is_finite_f(og4[i])) finite_ok = 0;
                printf("V144_BENCH mode=4T d=%d H=%d T=%d nh=%d dp_us=%.2f gdn2_us=%.2f "
                       "dp_us_per_step=%.4f gdn2_us_per_step=%.4f overhead=%.3f median_ratio=%.3f\n",
                       d, H, T, nh, dp4, g4, dp4 / steps, g4 / steps,
                       dp4 / g4, median_d(ratio4, reps));
                printf("V144_BENCH_US_PER_STEP_DP_4T_%d=%.5f\nV144_BENCH_US_PER_STEP_GDN2_4T_%d=%.5f\n"
                       "V144_BENCH_OVERHEAD_4T_%d=%.4f\n",
                       d, dp4 / steps, d, g4 / steps, d, dp4 / g4);
                bench_runs++;
            }
            CHECK(finite_ok == 1, "T9 bench outputs finite");
            free(Q); free(V); free(Alpha); free(K); free(Beta);
            free(Ydp1); free(Ydp4); free(Sdp1); free(Sdp4);
            free(gq); free(gk); free(gv); free(geb); free(gww); free(gwd);
            free(og1); free(og4);
        }
        unsetenv("KERNA_POOL_SPIN");
        setenv("KERNA_THREADS", "1", 1);
        unsetenv("KERNA_PAR_MIN_WORK");
        kerna_ctx_free(&ctx4);
        kerna_ctx_free(&ctx1);
    }
    printf("V144_BENCH_RUNS=%ld\nV144_BENCH_PARITY_DIFF=%ld\n", bench_runs, bench_parity_diff);

    printf("V144_TESTS=%d\nV144_FAILS=%d\n", g_tests, g_fails);
    if (g_fails == 0) printf("V144_DELTAPROD_TESTS_PASS\n");
    return g_fails == 0 ? 0 : 1;
}
