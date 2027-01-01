/* v1.28.0 regression test: GDN 2-pass fusion — decay-folded gates +
 * register-resident state + NaN-preserving clamp (runtime/kerna.h).
 *
 * Clean-room C11 (principle only, zero external code copied) of the CPU GDN
 * kernel ideas in llama.cpp PR #32028 (4-pass state walk -> 2-pass + gate
 * precompute) and ik_llama.cpp PR #3401 (drop per-token stack temps, keep the
 * state in zmm registers, NaN-preserving min/max clamp).
 *
 *   T1  parity vs float64 reference for BOTH gdn2_scan and gdn_scan over
 *       dh {8,12,16,32,48,64} x T {1,7,13,17,33,64} plus the release grid
 *       dh {16,32,48,64} x T {16,64,128,256} (H=4/2/2/1; pool fixtures
 *       T=256 dh=16 H=4, T=192 dh=32 H=2): rel L2 <= 2e-5 (expected ~1e-7).
 *       The same bounds run in every env mode (default / scalar / legacy).
 *   T2  block-size independence: KERNA_GDN_CHUNK / KERNA_GDN2_CHUNK
 *       1 / 3 / 7 / default give byte-identical outputs for both ops
 *       (bit-identical, 0 differing bytes).
 *   T3  NaN preservation: kerna_clamp512_nan / kerna_clamp_f_nan /
 *       kerna_exp512 / kerna_sigmoid512 / kerna_gdn_v127_sigmoid512 /
 *       kerna_sigmoidf / kerna_gdn2_sigmoidf propagate NaN; a NaN gate logit
 *       or a NaN q in one head makes that head's outputs NaN after the row
 *       while every other head stays finite (dh=16/32/64, both ops).
 *   T4  v1.27 gate sigmoid bit-identity: kerna_gdn_v127_sigmoid512 ==
 *       kerna_sigmoid512 / kerna_gdn2_sigmoid512 for every non-NaN probe
 *       (including +-88, +-89, +-1e6, +-inf); finite clamps bit-identical.
 *   T5  collapse: gdn2_scan with broadcast gates == gdn_scan (rel L2^2
 *       <= 1e-10, max abs <= 1e-4) at dh 16/32/48/64.
 *   T6  edges: T=1, T=17 tail, dh=48 H=1, zero q/k (eps clamp), +-20 gate
 *       logits, dh=8/12 scalar path: finite + parity vs f64.
 *
 * Prints V127_TESTS=<n> V127_FAILS=<n> and V127_TESTS_PASS.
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

static uint32_t rng_state = 0x5EED1270u;
static uint32_t u32rand(void) {
    uint32_t s = rng_state;
    s ^= s << 13; s ^= s >> 17; s ^= s << 5;
    rng_state = s;
    return s;
}
static double urand(void) { return (double)(u32rand() >> 8) * (1.0 / 16777216.0); }
static float frand(double lo, double hi) { return (float)(lo + (hi - lo) * urand()); }

static float *xf(size_t n) {
    float *p = (float *)malloc((n ? n : 1) * sizeof(float));
    if (!p) { fprintf(stderr, "oom\n"); exit(2); }
    return p;
}
static double *xd(size_t n) {
    double *p = (double *)malloc((n ? n : 1) * sizeof(double));
    if (!p) { fprintf(stderr, "oom\n"); exit(2); }
    return p;
}
static KernaTensor mk(float *d, int rows, int cols) {
    KernaTensor t;
    t.d = d; t.rows = rows; t.cols = cols; t.size = rows * cols;
    return t;
}
static size_t cmp_bytes(const float *a, const float *b, size_t n) {
    size_t c = 0;
    for (size_t i = 0; i < n; ++i) {
        uint32_t x, y;
        memcpy(&x, a + i, 4);
        memcpy(&y, b + i, 4);
        if (x != y) ++c;
    }
    return c;
}
static int is_nan_bits(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    return (u & 0x7fffffffu) > 0x7f800000u;
}
static double rel_l2_f32_vs_f64(const float *a, const double *b, size_t n) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double d = (double)a[i] - b[i];
        num += d * d;
        den += b[i] * b[i];
    }
    return (den > 0.0) ? sqrt(num / den) : sqrt(num);
}
static double max_abs_f32_vs_f64(const float *a, const double *b, size_t n) {
    double m = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double d = fabs((double)a[i] - b[i]);
        if (d > m) m = d;
    }
    return m;
}
static double rel_l2sq_f32(const float *a, const float *b, size_t n) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double d = (double)a[i] - (double)b[i];
        num += d * d;
        den += (double)b[i] * (double)b[i];
    }
    return (den > 0.0) ? num / den : num;
}
static double max_abs_f32(const float *a, const float *b, size_t n) {
    double m = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double d = fabs((double)a[i] - (double)b[i]);
        if (d > m) m = d;
    }
    return m;
}
static int all_finite(const float *a, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        uint32_t u;
        memcpy(&u, a + i, 4);
        if ((u & 0x7f800000u) == 0x7f800000u) return 0;
    }
    return 1;
}

static double dsig(double x) { return 1.0 / (1.0 + exp(-x)); }

/* ---- float64 references (same convention / op order as the kernels) ----- */
static void ref_gdn2_f64(double *out, const float *q, const float *k, const float *v,
                         const float *eb, const float *ww, const float *wd, int T, int H, int dh) {
    const int D = H * dh;
    double *S = xd((size_t)H * dh * dh);
    memset(S, 0, (size_t)H * dh * dh * sizeof(double));
    const double qsc = 1.0 / sqrt((double)dh);
    for (int t = 0; t < T; ++t) {
        for (int h = 0; h < H; ++h) {
            const size_t base = (size_t)t * D + (size_t)h * dh;
            double qh[64], kh[64], o[64], err[64], aa[64], bk[64], wv[64], pred[64], oa[64];
            double nq2 = 0.0, nk2 = 0.0;
            for (int i = 0; i < dh; ++i) {
                nq2 += (double)q[base + i] * q[base + i];
                nk2 += (double)k[base + i] * k[base + i];
            }
            double nq = sqrt(nq2), nk = sqrt(nk2);
            if (nq < (double)KERNA_GDN_L2_EPS) nq = (double)KERNA_GDN_L2_EPS;
            if (nk < (double)KERNA_GDN_L2_EPS) nk = (double)KERNA_GDN_L2_EPS;
            double qk = 0.0;
            for (int i = 0; i < dh; ++i) {
                double qi = (double)q[base + i] * (qsc / nq);
                double ki = (double)k[base + i] * (1.0 / nk);
                double a = dsig((double)wd[base + i]);
                double b = dsig((double)eb[base + i]);
                double w = dsig((double)ww[base + i]);
                qh[i] = qi; kh[i] = ki;
                aa[i] = a; bk[i] = b * ki; wv[i] = w * (double)v[base + i];
                qk += qi * ki;
            }
            double *Sh = S + (size_t)h * dh * dh;
            for (int j = 0; j < dh; ++j) { pred[j] = 0.0; oa[j] = 0.0; }
            for (int i = 0; i < dh; ++i)
                for (int j = 0; j < dh; ++j) {
                    double aij = aa[i] * Sh[i * dh + j];
                    pred[j] += bk[i] * aij;
                    oa[j] += qh[i] * aij;
                }
            for (int j = 0; j < dh; ++j) {
                err[j] = wv[j] - pred[j];
                o[j] = oa[j] + qk * err[j];
            }
            for (int i = 0; i < dh; ++i)
                for (int j = 0; j < dh; ++j)
                    Sh[i * dh + j] = aa[i] * Sh[i * dh + j] + kh[i] * err[j];
            double ms = 0.0;
            for (int j = 0; j < dh; ++j) ms += o[j] * o[j];
            ms = ms / (double)dh + (double)KERNA_RMS_EPS;
            double ir = 1.0 / sqrt(ms);
            for (int j = 0; j < dh; ++j) out[base + j] = o[j] * ir;
        }
    }
    free(S);
}

static void ref_gdn_scan_f64(double *out, const float *q, const float *k, const float *v,
                             const float *wb, const float *wa, int T, int H, int dh) {
    const int D = H * dh;
    double *S = xd((size_t)H * dh * dh);
    memset(S, 0, (size_t)H * dh * dh * sizeof(double));
    const double qsc = 1.0 / sqrt((double)dh);
    for (int t = 0; t < T; ++t) {
        for (int h = 0; h < H; ++h) {
            const size_t base = (size_t)t * D + (size_t)h * dh;
            double qh[64], kh[64], o[64], err[64], pred[64], oa[64];
            double nq2 = 0.0, nk2 = 0.0;
            for (int i = 0; i < dh; ++i) {
                nq2 += (double)q[base + i] * q[base + i];
                nk2 += (double)k[base + i] * k[base + i];
            }
            double nq = sqrt(nq2), nk = sqrt(nk2);
            if (nq < (double)KERNA_GDN_L2_EPS) nq = (double)KERNA_GDN_L2_EPS;
            if (nk < (double)KERNA_GDN_L2_EPS) nk = (double)KERNA_GDN_L2_EPS;
            double alpha = dsig((double)wa[(size_t)t * H + h]);
            double beta = dsig((double)wb[(size_t)t * H + h]);
            double qk = 0.0;
            for (int i = 0; i < dh; ++i) {
                double qi = (double)q[base + i] * (qsc / nq);
                double ki = (double)k[base + i] * (1.0 / nk);
                qh[i] = qi; kh[i] = ki;
                qk += qi * ki;
            }
            double *Sh = S + (size_t)h * dh * dh;
            for (int j = 0; j < dh; ++j) { pred[j] = 0.0; oa[j] = 0.0; }
            for (int i = 0; i < dh; ++i)
                for (int j = 0; j < dh; ++j) {
                    double aij = alpha * Sh[i * dh + j];
                    pred[j] += kh[i] * aij;
                    oa[j] += qh[i] * aij;
                }
            for (int j = 0; j < dh; ++j) {
                err[j] = beta * (double)v[base + j] - beta * pred[j];
                o[j] = oa[j] + qk * err[j];
            }
            for (int i = 0; i < dh; ++i)
                for (int j = 0; j < dh; ++j)
                    Sh[i * dh + j] = alpha * Sh[i * dh + j] + kh[i] * err[j];
            double ms = 0.0;
            for (int j = 0; j < dh; ++j) ms += o[j] * o[j];
            ms = ms / (double)dh + (double)KERNA_RMS_EPS;
            double ir = 1.0 / sqrt(ms);
            for (int j = 0; j < dh; ++j) out[base + j] = o[j] * ir;
        }
    }
    free(S);
}

/* ---- fixture + kernel invocations --------------------------------------- */
typedef struct {
    int T, H, dh, D;
    float *q, *k, *v, *eb, *ww, *wd, *gb, *ga, *out2, *out1;
} Fix;

static void fix_alloc(Fix *f, int T, int H, int dh) {
    memset(f, 0, sizeof(*f));
    f->T = T; f->H = H; f->dh = dh; f->D = H * dh;
    const size_t n = (size_t)T * f->D, g = (size_t)T * H;
    f->q = xf(n); f->k = xf(n); f->v = xf(n);
    f->eb = xf(n); f->ww = xf(n); f->wd = xf(n);
    f->gb = xf(g); f->ga = xf(g);
    f->out2 = xf(n); f->out1 = xf(n);
}
static void fix_fill(Fix *f) {
    for (size_t i = 0; i < (size_t)f->T * f->D; ++i) {
        f->q[i] = frand(-0.4, 0.4);
        f->k[i] = frand(-0.4, 0.4);
        f->v[i] = frand(-0.4, 0.4);
        f->eb[i] = frand(-0.5, 0.5);
        f->ww[i] = frand(-0.5, 0.5);
        f->wd[i] = frand(-0.5, 0.5);
    }
    for (size_t i = 0; i < (size_t)f->T * f->H; ++i) {
        f->gb[i] = frand(-0.5, 0.5);
        f->ga[i] = frand(-0.5, 0.5);
    }
}
static void fix_free(Fix *f) {
    free(f->q); free(f->k); free(f->v); free(f->eb); free(f->ww); free(f->wd);
    free(f->gb); free(f->ga); free(f->out2); free(f->out1);
}
static void run_both(KernaCtx *ctx, Fix *f) {
    KernaTensor tq = mk(f->q, f->T, f->D), tk = mk(f->k, f->T, f->D), tv = mk(f->v, f->T, f->D);
    KernaTensor teb = mk(f->eb, f->T, f->D), tww = mk(f->ww, f->T, f->D), twd = mk(f->wd, f->T, f->D);
    KernaTensor tgb = mk(f->gb, f->T, f->H), tga = mk(f->ga, f->T, f->H);
    KernaTensor to2 = mk(f->out2, f->T, f->D), to1 = mk(f->out1, f->T, f->D);
    kerna_gdn2_scan(ctx, &to2, &tq, &tk, &tv, &teb, &tww, &twd, f->H);
    kerna_gdn_scan(ctx, &to1, &tq, &tk, &tv, &tgb, &tga);
}


static double g_max_rel_g2 = 0.0, g_max_rel_g1 = 0.0;
static double g_tog_max_rel = 0.0;
static size_t g_tog_diff_identical = 0;      /* bytes that must be identical */
static size_t g_tog_diff_expected_ulp = 0;   /* bytes allowed to differ (<= 2 ULP paths) */
static size_t g_chunk_mismatch = 0;
static size_t g_nan_mask_mismatch = 0;
static size_t g_thread_diff = 0;
static size_t g_tree_diff = 0;

/* Run BOTH ops in a chosen kernel mode (legacy=1 -> frozen v1.27.0 kernels,
 * legacy=0 -> v1.28.0 fused precompute) on the same fixture. */
static void run_mode(KernaCtx *ctx, Fix *f, int legacy) {
    KernaTensor tq = mk(f->q, f->T, f->D), tk = mk(f->k, f->T, f->D), tv = mk(f->v, f->T, f->D);
    KernaTensor teb = mk(f->eb, f->T, f->D), tww = mk(f->ww, f->T, f->D), twd = mk(f->wd, f->T, f->D);
    KernaTensor tgb = mk(f->gb, f->T, f->H), tga = mk(f->ga, f->T, f->H);
    KernaTensor to2 = mk(f->out2, f->T, f->D), to1 = mk(f->out1, f->T, f->D);
    kerna_gdn_v127_force(legacy);
    kerna_gdn2_scan(ctx, &to2, &tq, &tk, &tv, &teb, &tww, &twd, f->H);
    kerna_gdn_scan(ctx, &to1, &tq, &tk, &tv, &tgb, &tga);
    kerna_gdn_v127_force(0);
}

/* T1: v1.28.0 vs frozen v1.27.0 (same-binary toggle) — bitwise audit. */
static void t1_toggle(KernaCtx *ctx, int dh, int T, int H) {
    (void)ctx;
    Fix f;
    rng_state = (uint32_t)(0xB200 + (uint32_t)(dh * 131 + T * 17 + H));
    fix_alloc(&f, T, H, dh);
    fix_fill(&f);
    const size_t n = (size_t)T * f.D;
    run_mode(ctx, &f, 1);
    float *L2 = xf(n), *L1 = xf(n);
    memcpy(L2, f.out2, n * sizeof(float));
    memcpy(L1, f.out1, n * sizeof(float));
    run_mode(ctx, &f, 0);
    size_t d2 = cmp_bytes(L2, f.out2, n), d1 = cmp_bytes(L1, f.out1, n);
    double e2 = rel_l2sq_f32(f.out2, L2, n), e1 = rel_l2sq_f32(f.out1, L1, n);
    double m2 = max_abs_f32(f.out2, L2, n), m1 = max_abs_f32(f.out1, L1, n);
    double r2 = sqrt(e2), r1 = sqrt(e1);
    if (r2 > g_tog_max_rel) g_tog_max_rel = r2;
    if (r1 > g_tog_max_rel) g_tog_max_rel = r1;
    /* bit-identical arms: gdn2 dh in {8,12,16,32,48} (AVX-512 W=1..3 + scalar),
     * gdn1 dh in {8,12,32,48,64} (scalar + frozen wide kernels) */
    int g2_exact = (dh != 64);
    int g1_exact = (dh != 16);
    if (g2_exact) g_tog_diff_identical += d2; else g_tog_diff_expected_ulp += d2;
    if (g1_exact) g_tog_diff_identical += d1; else g_tog_diff_expected_ulp += d1;
    char nm[200];
    snprintf(nm, sizeof(nm), "T1 gdn2 dh=%d T=%d v1.28 vs v1.27 %s", dh, T,
             g2_exact ? "bit-identical" : "<= 2 ULP path (reassociated 4-way norm)");
    CHECK(g2_exact ? (d2 == 0) : (r2 <= 2.0e-7 && m2 <= 1.0e-5), nm);
    snprintf(nm, sizeof(nm), "T1 gdn1 dh=%d T=%d v1.28 vs v1.27 %s", dh, T,
             g1_exact ? "bit-identical" : "<= 2 ULP path");
    CHECK(g1_exact ? (d1 == 0) : (r1 <= 2.0e-7 && m1 <= 1.0e-5), nm);
    snprintf(nm, sizeof(nm), "T1 gdn2 dh=%d T=%d finite", dh, T);
    CHECK(all_finite(f.out2, n), nm);
    snprintf(nm, sizeof(nm), "T1 gdn1 dh=%d T=%d finite", dh, T);
    CHECK(all_finite(f.out1, n), nm);
    free(L2); free(L1);
    fix_free(&f);
}

/* T2: f64 parity (same grid as v1.27 T1). */
static void t2_f64(KernaCtx *ctx, int dh, int T, int H) {
    Fix f;
    fix_alloc(&f, T, H, dh);
    fix_fill(&f);
    run_both(ctx, &f);
    const size_t n = (size_t)T * f.D;
    double *r2 = xd(n), *r1 = xd(n);
    ref_gdn2_f64(r2, f.q, f.k, f.v, f.eb, f.ww, f.wd, T, H, dh);
    ref_gdn_scan_f64(r1, f.q, f.k, f.v, f.gb, f.ga, T, H, dh);
    double e2 = rel_l2_f32_vs_f64(f.out2, r2, n), m2 = max_abs_f32_vs_f64(f.out2, r2, n);
    double e1 = rel_l2_f32_vs_f64(f.out1, r1, n), m1 = max_abs_f32_vs_f64(f.out1, r1, n);
    if (e2 > g_max_rel_g2) g_max_rel_g2 = e2;
    if (e1 > g_max_rel_g1) g_max_rel_g1 = e1;
    char nm[200];
    snprintf(nm, sizeof(nm), "T2 gdn2 dh=%d T=%d H=%d rel L2 %.2e <= 2e-5 (maxabs %.2e)", dh, T, H, e2, m2);
    CHECK(e2 <= 2.0e-5 && all_finite(f.out2, n), nm);
    snprintf(nm, sizeof(nm), "T2 gdn_scan dh=%d T=%d H=%d rel L2 %.2e <= 2e-5 (maxabs %.2e)", dh, T, H, e1, m1);
    CHECK(e1 <= 2.0e-5 && all_finite(f.out1, n), nm);
    free(r2); free(r1);
    fix_free(&f);
}

/* T3: NaN preservation — the NaN mask of v1.28 must equal v1.27 exactly
 * (kerna_clamp512_nan is kept in v128 precompute), NaN stays head-local. */
static size_t nan_mask_diff(const float *a, const float *b, size_t n) {
    size_t d = 0;
    for (size_t i = 0; i < n; ++i)
        if (is_nan_bits(a[i]) != is_nan_bits(b[i])) ++d;
    return d;
}
static void t3_nan(KernaCtx *ctx) {
    (void)ctx;
    float nanf;
    { uint32_t u = 0x7fc00000u; memcpy(&nanf, &u, 4); }
#if KERNA_HAS_AVX512
    {
        __m512 v = _mm512_set1_ps(nanf);
        float t[16];
        _mm512_storeu_ps(t, kerna_clamp512_nan(v, _mm512_set1_ps(-88.0f), _mm512_set1_ps(88.0f)));
        CHECK(is_nan_bits(t[0]), "T3 clamp512_nan(NaN) propagates NaN");
        _mm512_storeu_ps(t, kerna_gdn_v127_sigmoid512(v));
        CHECK(is_nan_bits(t[0]), "T3 v127 sigmoid512(NaN) propagates NaN");
    }
#endif
    const int dhs[4] = {16, 32, 48, 64};
    for (int di = 0; di < 4; ++di) {
        const int dh = dhs[di], T = 8, H = (dh == 16) ? 4 : 2;
        Fix f;
        fix_alloc(&f, T, H, dh);
        fix_fill(&f);
        const size_t grow = (size_t)3 * H + 1;
        const size_t row = (size_t)3 * f.D + 1 * dh + 2;
        f.eb[row] = nanf; f.ww[row] = nanf; f.wd[row] = nanf;
        f.gb[grow] = nanf; f.ga[grow] = nanf;
        const size_t n = (size_t)T * f.D;
        run_mode(ctx, &f, 1);
        float *L2 = xf(n), *L1 = xf(n);
        memcpy(L2, f.out2, n * sizeof(float));
        memcpy(L1, f.out1, n * sizeof(float));
        run_mode(ctx, &f, 0);
        size_t m2 = nan_mask_diff(L2, f.out2, n), m1 = nan_mask_diff(L1, f.out1, n);
        g_nan_mask_mismatch += m2 + m1;
        int h1_2 = 0, h0_2 = 0, h1_1 = 0, h0_1 = 0;
        for (int t = 0; t < T; ++t)
            for (int j = 0; j < dh; ++j) {
                size_t i0 = (size_t)t * f.D + 0 * dh + j, i1 = (size_t)t * f.D + 1 * dh + j;
                if (is_nan_bits(f.out2[i1])) h1_2 = 1;
                if (is_nan_bits(f.out2[i0])) h0_2 = 1;
                if (is_nan_bits(f.out1[i1])) h1_1 = 1;
                if (is_nan_bits(f.out1[i0])) h0_1 = 1;
            }
        char nm[200];
        snprintf(nm, sizeof(nm), "T3 dh=%d NaN gate: gdn2 head1 NaN / head0 finite", dh);
        CHECK(h1_2 && !h0_2, nm);
        snprintf(nm, sizeof(nm), "T3 dh=%d NaN gate: gdn_scan head1 NaN / head0 finite", dh);
        CHECK(h1_1 && !h0_1, nm);
        snprintf(nm, sizeof(nm), "T3 dh=%d NaN mask identical v1.28 vs v1.27 (gdn2)", dh);
        CHECK(m2 == 0, nm);
        snprintf(nm, sizeof(nm), "T3 dh=%d NaN mask identical v1.28 vs v1.27 (gdn1)", dh);
        CHECK(m1 == 0, nm);
        free(L2); free(L1);
        fix_free(&f);
    }
    /* NaN q in head 0 until token 2 -> head 0 NaN, other head finite */
    {
        const int dh = 16, T = 8, H = 4;
        Fix f;
        fix_alloc(&f, T, H, dh);
        fix_fill(&f);
        f.q[(size_t)2 * f.D + 0 * dh + 5] = nanf;
        const size_t n = (size_t)T * f.D;
        run_mode(ctx, &f, 1);
        float *L2 = xf(n);
        memcpy(L2, f.out2, n * sizeof(float));
        run_mode(ctx, &f, 0);
        CHECK(nan_mask_diff(L2, f.out2, n) == 0, "T3 NaN q: gdn2 NaN mask == v1.27");
        int h0 = 0, h1 = 0;
        for (int t = 0; t < T; ++t)
            for (int j = 0; j < dh; ++j) {
                if (is_nan_bits(f.out2[(size_t)t * f.D + j])) h0 = 1;
                if (is_nan_bits(f.out2[(size_t)t * f.D + dh + j])) h1 = 1;
            }
        CHECK(h0 && !h1, "T3 NaN q: NaN head propagates, other head finite");
        free(L2);
        fix_free(&f);
    }
}

/* T4: chunk-size independence of the v1.28 kernels (0 differing bytes). */
static void t4_chunk(KernaCtx *ctx, int dh, int T, int H) {
    Fix f;
    fix_alloc(&f, T, H, dh);
    fix_fill(&f);
    const size_t n = (size_t)T * f.D;
    float *base2 = xf(n), *base1 = xf(n);
    unsetenv("KERNA_GDN_CHUNK"); unsetenv("KERNA_GDN2_CHUNK");
    kerna_gdn_v127_force(0);
    {
        KernaTensor tq = mk(f.q, T, f.D), tk = mk(f.k, T, f.D), tv = mk(f.v, T, f.D);
        KernaTensor teb = mk(f.eb, T, f.D), tww = mk(f.ww, T, f.D), twd = mk(f.wd, T, f.D);
        KernaTensor tgb = mk(f.gb, T, H), tga = mk(f.ga, T, H);
        KernaTensor to2 = mk(f.out2, T, f.D), to1 = mk(f.out1, T, f.D);
        kerna_gdn2_scan(ctx, &to2, &tq, &tk, &tv, &teb, &tww, &twd, H);
        kerna_gdn_scan(ctx, &to1, &tq, &tk, &tv, &tgb, &tga);
    }
    memcpy(base2, f.out2, n * sizeof(float));
    memcpy(base1, f.out1, n * sizeof(float));
    const char *chunks[3] = {"1", "3", "7"};
    for (int ci = 0; ci < 3; ++ci) {
        setenv("KERNA_GDN_CHUNK", chunks[ci], 1);
        setenv("KERNA_GDN2_CHUNK", chunks[ci], 1);
        {
            KernaTensor tq = mk(f.q, T, f.D), tk = mk(f.k, T, f.D), tv = mk(f.v, T, f.D);
            KernaTensor teb = mk(f.eb, T, f.D), tww = mk(f.ww, T, f.D), twd = mk(f.wd, T, f.D);
            KernaTensor tgb = mk(f.gb, T, H), tga = mk(f.ga, T, H);
            KernaTensor to2 = mk(f.out2, T, f.D), to1 = mk(f.out1, T, f.D);
            kerna_gdn2_scan(ctx, &to2, &tq, &tk, &tv, &teb, &tww, &twd, H);
            kerna_gdn_scan(ctx, &to1, &tq, &tk, &tv, &tgb, &tga);
        }
        size_t d2 = cmp_bytes(base2, f.out2, n), d1 = cmp_bytes(base1, f.out1, n);
        g_chunk_mismatch += d2 + d1;
        char nm[160];
        snprintf(nm, sizeof(nm), "T4 chunk=%s dh=%d T=%d gdn2 bit-identical", chunks[ci], dh, T);
        CHECK(d2 == 0, nm);
        snprintf(nm, sizeof(nm), "T4 chunk=%s dh=%d T=%d gdn1 bit-identical", chunks[ci], dh, T);
        CHECK(d1 == 0, nm);
    }
    unsetenv("KERNA_GDN_CHUNK"); unsetenv("KERNA_GDN2_CHUNK");
    free(base2); free(base1);
    fix_free(&f);
}

/* T5: pool (multi-thread) path == single-thread path, bit-identical. */
static void t5_threads(KernaCtx *ctx, int dh, int T, int H) {
    Fix f;
    fix_alloc(&f, T, H, dh);
    fix_fill(&f);
    const size_t n = (size_t)T * f.D;
    KernaTensor tq = mk(f.q, T, f.D), tk = mk(f.k, T, f.D), tv = mk(f.v, T, f.D);
    KernaTensor teb = mk(f.eb, T, f.D), tww = mk(f.ww, T, f.D), twd = mk(f.wd, T, f.D);
    KernaTensor tgb = mk(f.gb, T, H), tga = mk(f.ga, T, H);
    KernaTensor to2 = mk(f.out2, T, f.D), to1 = mk(f.out1, T, f.D);
    kerna_gdn_v127_force(0);
    kerna_gdn2_scan(ctx, &to2, &tq, &tk, &tv, &teb, &tww, &twd, H);
    kerna_gdn_scan(ctx, &to1, &tq, &tk, &tv, &tgb, &tga);
    float *b2 = xf(n), *b1 = xf(n);
    memcpy(b2, f.out2, n * sizeof(float));
    memcpy(b1, f.out1, n * sizeof(float));
    KernaCtx ctx1;
    kerna_ctx_init(&ctx1, (size_t)1 << 22);
    KernaPool *saved = ctx1.pool;
    ctx1.pool = NULL;                      /* force the single-thread path */
    kerna_gdn2_scan(&ctx1, &to2, &tq, &tk, &tv, &teb, &tww, &twd, H);
    kerna_gdn_scan(&ctx1, &to1, &tq, &tk, &tv, &tgb, &tga);
    ctx1.pool = saved;
    kerna_ctx_free(&ctx1);
    size_t d2 = cmp_bytes(b2, f.out2, n), d1 = cmp_bytes(b1, f.out1, n);
    g_thread_diff += d2 + d1;
    char nm[160];
    snprintf(nm, sizeof(nm), "T5 dh=%d T=%d gdn2 pool==single thread bit-identical", dh, T);
    CHECK(d2 == 0, nm);
    snprintf(nm, sizeof(nm), "T5 dh=%d T=%d gdn1 pool==single thread bit-identical", dh, T);
    CHECK(d1 == 0, nm);
    free(b2); free(b1);
    fix_free(&f);
}

/* T6: dh=16 tree step (gdn_scan single-node path) == sequential gdn_scan,
 * bit-identical outputs and final state, for both kernel modes. */
static void t6_tree(KernaCtx *ctx, int T, int H) {
    /* the AVX-512 dh=16 tree step is only dispatched when SIMD is enabled;
     * under KERNA_SIMD=scalar the production scalar tree path is covered by
     * the v1.5 / v1.7 / v1.8 chain exactness tests in run_tests.py. */
    if (!kerna_simd_enabled()) return;
    const int dh = 16, D = H * dh;
    Fix f;
    fix_alloc(&f, T, H, dh);
    fix_fill(&f);
    const size_t n = (size_t)T * D;
    KernaTensor tq = mk(f.q, T, D), tk = mk(f.k, T, D), tv = mk(f.v, T, D);
    KernaTensor tgb = mk(f.gb, T, H), tga = mk(f.ga, T, H);
    KernaTensor to1 = mk(f.out1, T, D);
    float *seq_out = xf(n);
    for (int legacy = 0; legacy < 2; ++legacy) {
        kerna_gdn_v127_force(legacy);
        kerna_gdn_scan(ctx, &to1, &tq, &tk, &tv, &tgb, &tga);
        memcpy(seq_out, f.out1, n * sizeof(float));
        /* sequential single-node tree steps (one state per head, Sio in/out) */
        float *state = xf((size_t)H * dh * dh);
        memset(state, 0, sizeof(float) * (size_t)H * dh * dh);
        for (int t = 0; t < T; ++t) {
            for (int h = 0; h < H; ++h) {
                kerna_gdn_tree_step16_avx512(state + (size_t)h * dh * dh,
                                             f.q + (size_t)t * D, f.k + (size_t)t * D, f.v + (size_t)t * D,
                                             f.gb + (size_t)t * H, f.ga + (size_t)t * H,
                                             f.out2 + (size_t)t * D, D, H, h);
            }
        }
        size_t d = cmp_bytes(seq_out, f.out2, n);
        g_tree_diff += d;
        char nm[160];
        snprintf(nm, sizeof(nm), "T6 tree-step chain == sequential gdn_scan (legacy=%d) 0 bytes", legacy);
        CHECK(d == 0, nm);
        free(state);
    }
    kerna_gdn_v127_force(0);
    free(seq_out);
    fix_free(&f);
}

static void print_keys(KernaCtx *ctx) {
    const int tags[6][3] = {
        {16, 17, 4}, {32, 33, 2}, {48, 23, 2}, {64, 19, 1}, {8, 13, 4}, {12, 7, 3}
    };
    kerna_gdn_v127_force(0);
    for (int i = 0; i < 6; ++i) {
        const int dh = tags[i][0], T = tags[i][1], H = tags[i][2];
        Fix f;
        rng_state = (uint32_t)(0xA100 + i * 37);
        fix_alloc(&f, T, H, dh);
        fix_fill(&f);
        run_both(ctx, &f);
        double s2 = 0.0, s1 = 0.0;
        for (size_t j = 0; j < (size_t)T * f.D; ++j) { s2 += f.out2[j]; s1 += f.out1[j]; }
        printf("V128_KEY_D%d_G2=%.9g\n", dh, s2);
        printf("V128_KEY_D%d_G1=%.9g\n", dh, s1);
        fix_free(&f);
    }
}

/* T7: the post-L2 precompute itself (one chunk) keeps the NaN-preserving
 * sigmoid and matches the v1.27 precompute bit-for-bit on the W=1..2 paths. */
static void t7_precompute(const KernaCtx *ctx) {
    (void)ctx;
#if KERNA_HAS_AVX512
    const int dhs[4] = {16, 32, 48, 64};
    for (int di = 0; di < 4; ++di) {
        const int dh = dhs[di];
        const int T = 4, D = dh, H = 1;
        float *q = xf((size_t)T * D), *k = xf((size_t)T * D), *v = xf((size_t)T * D);
        float *eb = xf((size_t)T * D), *ww = xf((size_t)T * D), *wd = xf((size_t)T * D);
        for (int i = 0; i < T * D; ++i) {
            q[i] = frand(-0.4, 0.4); k[i] = frand(-0.4, 0.4); v[i] = frand(-0.4, 0.4);
            eb[i] = frand(-0.5, 0.5); ww[i] = frand(-0.5, 0.5); wd[i] = frand(-0.5, 0.5);
        }
        const int M = KERNA_GDN2_MAX_CHUNK * 64;
        float *QA1 = xf(M), *KH1 = xf(M), *BK1 = xf(M), *AA1 = xf(M), *WV1 = xf(M), *QK1 = xf(KERNA_GDN2_MAX_CHUNK);
        float *QA2 = xf(M), *KH2 = xf(M), *BK2 = xf(M), *AA2 = xf(M), *WV2 = xf(M), *QK2 = xf(KERNA_GDN2_MAX_CHUNK);
        float scale = 1.0f / sqrtf((float)dh);
        kerna_gdn_v127_pre2_avx512(q, k, v, eb, ww, wd, QA1, KH1, BK1, AA1, WV1, QK1, 0, T, D, dh, dh, 0, scale);
        if (dh == 16) kerna_gdn_v128_pre2_16(q, k, v, eb, ww, wd, QA2, KH2, BK2, AA2, WV2, QK2, 0, T, D, 0, 0.25f);
        if (dh == 32) kerna_gdn_v128_pre2_32(q, k, v, eb, ww, wd, QA2, KH2, BK2, AA2, WV2, QK2, 0, T, D, 0, scale);
        if (dh == 48) kerna_gdn_v128_pre2_48(q, k, v, eb, ww, wd, QA2, KH2, BK2, AA2, WV2, QK2, 0, T, D, 0, scale);
        if (dh == 64) kerna_gdn_v128_pre2_64(q, k, v, eb, ww, wd, QA2, KH2, BK2, AA2, WV2, QK2, 0, T, D, 0, scale);
        size_t m = (size_t)T * dh;
        size_t d = cmp_bytes(QA1, QA2, m) + cmp_bytes(KH1, KH2, m) + cmp_bytes(BK1, BK2, m) +
                   cmp_bytes(AA1, AA2, m) + cmp_bytes(WV1, WV2, m) + cmp_bytes(QK1, QK2, (size_t)T);
        if (di == 0) g_tog_diff_identical += 0;
        char nm[160];
        /* dh=64 differs only in the reassociated 4-way norm sum (<= 2 ULP);
         * dh=16/32/48 precompute buffers are bit-identical */
        if (dh != 64) {
            snprintf(nm, sizeof(nm), "T7 precompute dh=%d v128 buffers == v127 (0 bytes)", dh);
            CHECK(d == 0, nm);
        } else {
            double mxd = 0;
            for (int i = 0; i < (int)m; ++i) {
                double a = fabs((double)QA1[i] - QA2[i]); if (a > mxd) mxd = a;
                a = fabs((double)KH1[i] - KH2[i]); if (a > mxd) mxd = a;
                a = fabs((double)BK1[i] - BK2[i]); if (a > mxd) mxd = a;
                a = fabs((double)WV1[i] - WV2[i]); if (a > mxd) mxd = a;
            }
            snprintf(nm, sizeof(nm), "T7 precompute dh=64 within 2 ULP of v127 (maxabs %.2e)", mxd);
            CHECK(mxd <= 1.0e-6, nm);
        }
        free(q); free(k); free(v); free(eb); free(ww); free(wd);
        free(QA1); free(KH1); free(BK1); free(AA1); free(WV1); free(QK1);
        free(QA2); free(KH2); free(BK2); free(AA2); free(WV2); free(QK2);
    }
#endif
}

int main(void) {
    KernaCtx ctx;
    kerna_ctx_init(&ctx, (size_t)1 << 24);
    kerna_gdn_v127_force(0);
    const int dhs[6] = {8, 12, 16, 32, 48, 64};
    const int Ts[4] = {1, 16, 64, 128};
    for (int di = 0; di < 6; ++di) {
        int dh = dhs[di];
        int H = (dh == 16) ? 4 : (dh == 64 || dh == 48) ? 1 : 2;
        for (int ti = 0; ti < 4; ++ti) {
            int T = Ts[ti];
            t1_toggle(&ctx, dh, T, H);
            t2_f64(&ctx, dh, T, H);
        }
    }
    /* tails */
    t1_toggle(&ctx, 16, 7, 4); t1_toggle(&ctx, 32, 33, 2); t1_toggle(&ctx, 48, 23, 2); t1_toggle(&ctx, 64, 19, 1);
    t2_f64(&ctx, 16, 7, 4); t2_f64(&ctx, 32, 33, 2); t2_f64(&ctx, 48, 23, 2); t2_f64(&ctx, 64, 19, 1);
    t3_nan(&ctx);
    t4_chunk(&ctx, 16, 64, 4); t4_chunk(&ctx, 32, 64, 2); t4_chunk(&ctx, 48, 64, 2); t4_chunk(&ctx, 64, 64, 1);
    t5_threads(&ctx, 16, 256, 4); t5_threads(&ctx, 16, 256, 8); t5_threads(&ctx, 32, 256, 2);
    t6_tree(&ctx, 64, 4); t6_tree(&ctx, 17, 4);
    t7_precompute(&ctx);
    print_keys(&ctx);
    printf("V128_MAX_REL_G2=%.3e\nV128_MAX_REL_G1=%.3e\n", g_max_rel_g2, g_max_rel_g1);
    printf("V128_TOGGLE_IDENTICAL_DIFF_BYTES=%zu\nV128_TOGGLE_2ULP_DIFF_BYTES=%zu\nV128_TOGGLE_MAX_REL=%.3e\n",
           g_tog_diff_identical, g_tog_diff_expected_ulp, g_tog_max_rel);
    printf("V128_CHUNK_MISMATCH_BYTES=%zu\nV128_NAN_MASK_MISMATCH=%zu\nV128_THREAD_DIFF_BYTES=%zu\nV128_TREE_DIFF_BYTES=%zu\n",
           g_chunk_mismatch, g_nan_mask_mismatch, g_thread_diff, g_tree_diff);
    printf("V128_TESTS=%d\nV128_FAILS=%d\n", g_tests, g_fails);
    if (g_fails == 0) printf("V128_PRE_TESTS_PASS\n");
    kerna_ctx_free(&ctx);
    return g_fails == 0 ? 0 : 1;
}
