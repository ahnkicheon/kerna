/* v1.27.0 regression test: GDN 2-pass fusion — decay-folded gates +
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
static double g_max_abs_g2 = 0.0, g_max_abs_g1 = 0.0;

/* T1: parity for one (dh, T, H) fixture, both ops, f64 references. */
static void t1_case(KernaCtx *ctx, int dh, int T, int H) {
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
    if (m2 > g_max_abs_g2) g_max_abs_g2 = m2;
    if (m1 > g_max_abs_g1) g_max_abs_g1 = m1;
    char nm[160];
    snprintf(nm, sizeof(nm), "T1 gdn2 dh=%d T=%d H=%d rel L2 %.2e <= 2e-5", dh, T, H, e2);
    CHECK(e2 <= 2.0e-5 && all_finite(f.out2, n), nm);
    snprintf(nm, sizeof(nm), "T1 gdn_scan dh=%d T=%d H=%d rel L2 %.2e <= 2e-5", dh, T, H, e1);
    CHECK(e1 <= 2.0e-5 && all_finite(f.out1, n), nm);
    free(r2); free(r1);
    fix_free(&f);
}

/* cross-mode checksum keys: derived from one fixed fixture per tag */
static void print_keys(KernaCtx *ctx) {
    const int tags[6][3] = {
        {16, 17, 4}, {32, 33, 2}, {48, 23, 2}, {64, 19, 1}, {8, 13, 4}, {12, 7, 3}
    };
    for (int i = 0; i < 6; ++i) {
        const int dh = tags[i][0], T = tags[i][1], H = tags[i][2];
        Fix f;
        rng_state = (uint32_t)(0xA100 + i * 37);
        fix_alloc(&f, T, H, dh);
        fix_fill(&f);
        run_both(ctx, &f);
        double s2 = 0.0, s1 = 0.0;
        for (size_t j = 0; j < (size_t)T * f.D; ++j) { s2 += f.out2[j]; s1 += f.out1[j]; }
        printf("V127_KEY_D%d_G2=%.9g\n", dh, s2);
        printf("V127_KEY_D%d_G1=%.9g\n", dh, s1);
        fix_free(&f);
    }
}

/* T2: chunk-size independence (byte-identical outputs). */
static size_t g_chunk_mismatch = 0;
static void t2_chunk_case(KernaCtx *ctx, int dh, int T, int H) {
    Fix f;
    fix_alloc(&f, T, H, dh);
    fix_fill(&f);
    const size_t n = (size_t)T * f.D;
    float *base2 = xf(n), *base1 = xf(n);
    unsetenv("KERNA_GDN_CHUNK"); unsetenv("KERNA_GDN2_CHUNK");
    run_both(ctx, &f);
    memcpy(base2, f.out2, n * sizeof(float));
    memcpy(base1, f.out1, n * sizeof(float));
    const char *chunks[3] = {"1", "3", "7"};
    for (int ci = 0; ci < 3; ++ci) {
        setenv("KERNA_GDN_CHUNK", chunks[ci], 1);
        setenv("KERNA_GDN2_CHUNK", chunks[ci], 1);
        run_both(ctx, &f);
        size_t d2 = cmp_bytes(base2, f.out2, n);
        size_t d1 = cmp_bytes(base1, f.out1, n);
        g_chunk_mismatch += d2 + d1;
        char nm[160];
        snprintf(nm, sizeof(nm), "T2 chunk=%s dh=%d T=%d gdn2 bit-identical (0 bytes)", chunks[ci], dh, T);
        CHECK(d2 == 0, nm);
        snprintf(nm, sizeof(nm), "T2 chunk=%s dh=%d T=%d gdn_scan bit-identical (0 bytes)", chunks[ci], dh, T);
        CHECK(d1 == 0, nm);
    }
    unsetenv("KERNA_GDN_CHUNK"); unsetenv("KERNA_GDN2_CHUNK");
    free(base2); free(base1);
    fix_free(&f);
}

/* T3: NaN preservation. */
static void t3_nan(KernaCtx *ctx) {
    float nanf;
    {
        uint32_t u = 0x7fc00000u;
        memcpy(&nanf, &u, 4);
    }
    /* clamp helpers: NaN propagates, finite values clamp exactly */
#if KERNA_HAS_AVX512
    {
        __m512 v = _mm512_set1_ps(nanf);
        float t[16];
        _mm512_storeu_ps(t, kerna_clamp512_nan(v, _mm512_set1_ps(-88.0f), _mm512_set1_ps(88.0f)));
        CHECK(is_nan_bits(t[0]), "T3 clamp512_nan(NaN) propagates NaN");
        _mm512_storeu_ps(t, kerna_clamp512_nan(_mm512_set1_ps(-1000.0f), _mm512_set1_ps(-88.0f), _mm512_set1_ps(88.0f)));
        CHECK(t[0] == -88.0f, "T3 clamp512_nan(-1000) == -88");
        _mm512_storeu_ps(t, kerna_clamp512_nan(_mm512_set1_ps(1000.0f), _mm512_set1_ps(-88.0f), _mm512_set1_ps(88.0f)));
        CHECK(t[0] == 88.0f, "T3 clamp512_nan(1000) == 88");
        _mm512_storeu_ps(t, kerna_clamp512_nan(_mm512_set1_ps(0.25f), _mm512_set1_ps(-88.0f), _mm512_set1_ps(88.0f)));
        CHECK(t[0] == 0.25f, "T3 clamp512_nan(0.25) == 0.25");
    }
#endif
    CHECK(is_nan_bits(kerna_clamp_f_nan(nanf, -88.0f, 88.0f)), "T3 clamp_f_nan(NaN) propagates NaN");
    CHECK(kerna_clamp_f_nan(-1000.0f, -88.0f, 88.0f) == -88.0f, "T3 clamp_f_nan(-1000) == -88");
    CHECK(kerna_clamp_f_nan(1000.0f, -88.0f, 88.0f) == 88.0f, "T3 clamp_f_nan(1000) == 88");
    CHECK(kerna_clamp_f_nan(0.25f, -88.0f, 88.0f) == 0.25f, "T3 clamp_f_nan(0.25) == 0.25");
#if KERNA_HAS_AVX512
    {
        __m512 v = _mm512_set1_ps(nanf);
        float t[16];
        _mm512_storeu_ps(t, kerna_exp512(v));
        CHECK(is_nan_bits(t[0]), "T3 exp512(NaN) propagates NaN");
        _mm512_storeu_ps(t, kerna_sigmoid512(v));
        CHECK(is_nan_bits(t[0]), "T3 sigmoid512(NaN) propagates NaN");
        _mm512_storeu_ps(t, kerna_gdn_v127_exp512(v));
        CHECK(is_nan_bits(t[0]), "T3 v127_exp512(NaN) propagates NaN");
        _mm512_storeu_ps(t, kerna_gdn_v127_sigmoid512(v));
        CHECK(is_nan_bits(t[0]), "T3 v127_sigmoid512(NaN) propagates NaN");
    }
#endif
    CHECK(is_nan_bits(kerna_sigmoidf(nanf)), "T3 kerna_sigmoidf(NaN) propagates NaN");
    CHECK(is_nan_bits(kerna_gdn2_sigmoidf(nanf)), "T3 kerna_gdn2_sigmoidf(NaN) propagates NaN");

    /* kernel-level: one NaN gate logit in head 1 at token 3 -> head 1 NaN, head 0 finite */
    const int dhs[3] = {16, 32, 64};
    for (int di = 0; di < 3; ++di) {
        const int dh = dhs[di], T = 8, H = (dh == 16) ? 4 : 2;
        Fix f;
        fix_alloc(&f, T, H, dh);
        fix_fill(&f);
        const size_t grow = (size_t)3 * H + 1;
        const size_t row = (size_t)3 * f.D + 1 * dh + 2;
        f.eb[row] = nanf; f.ww[row] = nanf; f.wd[row] = nanf;
        f.gb[grow] = nanf; f.ga[grow] = nanf;
        run_both(ctx, &f);
        int h1_2 = 0, h0_2 = 0, h1_1 = 0, h0_1 = 0;
        for (int t = 0; t < T; ++t)
            for (int j = 0; j < dh; ++j) {
                size_t i0 = (size_t)t * f.D + 0 * dh + j, i1 = (size_t)t * f.D + 1 * dh + j;
                if (is_nan_bits(f.out2[i1])) h1_2 = 1;
                if (is_nan_bits(f.out2[i0])) h0_2 = 1;
                if (is_nan_bits(f.out1[i1])) h1_1 = 1;
                if (is_nan_bits(f.out1[i0])) h0_1 = 1;
            }
        char nm[160];
        snprintf(nm, sizeof(nm), "T3 dh=%d NaN gate -> gdn2 head1 NaN, head0 finite", dh);
        CHECK(h1_2 && !h0_2, nm);
        snprintf(nm, sizeof(nm), "T3 dh=%d NaN gate -> gdn_scan head1 NaN, head0 finite", dh);
        CHECK(h1_1 && !h0_1, nm);
        fix_free(&f);
    }

    /* kernel-level: NaN q in head 0 until token 2 -> head 0 NaN, other head finite */
    {
        const int dh = 16, T = 8, H = 4;
        Fix f;
        fix_alloc(&f, T, H, dh);
        fix_fill(&f);
        f.q[(size_t)2 * f.D + 0 * dh + 5] = nanf;
        run_both(ctx, &f);
        int h0_2 = 0, h1_2 = 0, h0_1 = 0, h1_1 = 0;
        for (int t = 0; t < T; ++t)
            for (int j = 0; j < dh; ++j) {
                size_t i0 = (size_t)t * f.D + 0 * dh + j, i1 = (size_t)t * f.D + 1 * dh + j;
                if (is_nan_bits(f.out2[i0])) h0_2 = 1;
                if (is_nan_bits(f.out2[i1])) h1_2 = 1;
                if (is_nan_bits(f.out1[i0])) h0_1 = 1;
                if (is_nan_bits(f.out1[i1])) h1_1 = 1;
            }
        CHECK(h0_2 && !h1_2, "T3 NaN q -> gdn2 NaN head propagates, other head finite");
        CHECK(h0_1 && !h1_1, "T3 NaN q -> gdn_scan NaN head propagates, other head finite");
        fix_free(&f);
    }
}

/* T4: gate sigmoid bit identity for every non-NaN input. */
static size_t g_sig_mismatch = 0;
static double g_sig_maxdiff = 0.0;
static void t4_sigmoid_identity(void) {
#if KERNA_HAS_AVX512
    float probes[4096];
    int np = 0;
    for (int i = 0; i < 2048; ++i) probes[np++] = -120.0f + (float)i * (240.0f / 2047.0f);
    const float specials[] = {0.0f, -0.0f, 88.0f, -88.0f, 88.5f, -88.5f, 89.0f, -89.0f,
                              1000.0f, -1000.0f, 1.0e6f, -1.0e6f, 1.0e-30f, -1.0e-30f,
                              1.17549435e-38f, 3.40282347e+38f, -3.40282347e+38f};
    for (size_t i = 0; i < sizeof(specials) / sizeof(specials[0]); ++i) probes[np++] = specials[i];
    probes[np++] = INFINITY;
    probes[np++] = -INFINITY;
    for (int i = 0; i < np; ++i) {
        __m512 x = _mm512_set1_ps(probes[i]);
        float a[16], b[16], c[16];
        _mm512_storeu_ps(a, kerna_sigmoid512(x));
        _mm512_storeu_ps(b, kerna_gdn_v127_sigmoid512(x));
        _mm512_storeu_ps(c, kerna_gdn2_sigmoid512(x));
        for (int l = 0; l < 16; ++l) {
            uint32_t ua, ub, uc;
            memcpy(&ua, &a[l], 4); memcpy(&ub, &b[l], 4); memcpy(&uc, &c[l], 4);
            /* v1.27 gate sigmoid must be bit-identical to the v1.16 rcp14 gate
             * sigmoid (same polynomial, underflow mask dropped); the v0.7
             * divider sigmoid is the exact-division reference (~1e-7 apart). */
            if (ub != uc) g_sig_mismatch++;
            double dd = fabs((double)a[l] - (double)b[l]);
            if (dd > g_sig_maxdiff) g_sig_maxdiff = dd;
        }
    }
    CHECK(g_sig_mismatch == 0, "T4 v127 gate sigmoid bit-identical to v1.16 gdn2 sigmoid512 (non-NaN)");
    CHECK(g_sig_maxdiff <= 1.0e-6, "T4 v127 sigmoid within 1e-6 of the divider sigmoid512");
#endif
}

/* T5: gdn2 broadcast gates collapse to gdn_scan. */
static void t5_collapse(KernaCtx *ctx, int dh, int T, int H) {
    Fix f;
    fix_alloc(&f, T, H, dh);
    fix_fill(&f);
    for (int t = 0; t < T; ++t)
        for (int h = 0; h < H; ++h) {
            float bv = f.gb[(size_t)t * H + h];
            float av = f.ga[(size_t)t * H + h];
            for (int i = 0; i < dh; ++i) {
                size_t idx = (size_t)t * f.D + (size_t)h * dh + i;
                f.eb[idx] = bv; f.ww[idx] = bv; f.wd[idx] = av;
            }
        }
    run_both(ctx, &f);
    double rl2sq = rel_l2sq_f32(f.out2, f.out1, (size_t)T * f.D);
    double ma = max_abs_f32(f.out2, f.out1, (size_t)T * f.D);
    char nm[160];
    snprintf(nm, sizeof(nm), "T5 collapse dh=%d rel L2^2 %.2e <= 1e-10, maxabs %.2e <= 1e-4", dh, rl2sq, ma);
    CHECK(rl2sq <= 1.0e-10 && ma <= 1.0e-4, nm);
    fix_free(&f);
}

/* T6: edges (T=1, tail T=17, dh=48 H=1, zero q/k eps clamp, +-20 logits). */
static void t6_edges(KernaCtx *ctx) {
    {
        Fix f;
        fix_alloc(&f, 1, 4, 16);
        fix_fill(&f);
        run_both(ctx, &f);
        CHECK(all_finite(f.out2, 64) && all_finite(f.out1, 64), "T6 T=1 outputs finite");
        fix_free(&f);
    }
    {
        Fix f;
        fix_alloc(&f, 17, 4, 16);
        fix_fill(&f);
        run_both(ctx, &f);
        double *r2 = xd((size_t)17 * 64), *r1 = xd((size_t)17 * 64);
        ref_gdn2_f64(r2, f.q, f.k, f.v, f.eb, f.ww, f.wd, 17, 4, 16);
        ref_gdn_scan_f64(r1, f.q, f.k, f.v, f.gb, f.ga, 17, 4, 16);
        CHECK(rel_l2_f32_vs_f64(f.out2, r2, (size_t)17 * 64) <= 2e-5, "T6 T=17 gdn2 tail parity");
        CHECK(rel_l2_f32_vs_f64(f.out1, r1, (size_t)17 * 64) <= 2e-5, "T6 T=17 gdn_scan tail parity");
        free(r2); free(r1);
        fix_free(&f);
    }
    {
        Fix f;
        fix_alloc(&f, 20, 1, 48);
        fix_fill(&f);
        run_both(ctx, &f);
        double *r2 = xd((size_t)20 * 48), *r1 = xd((size_t)20 * 48);
        ref_gdn2_f64(r2, f.q, f.k, f.v, f.eb, f.ww, f.wd, 20, 1, 48);
        ref_gdn_scan_f64(r1, f.q, f.k, f.v, f.gb, f.ga, 20, 1, 48);
        CHECK(rel_l2_f32_vs_f64(f.out2, r2, (size_t)20 * 48) <= 2e-5, "T6 dh=48 H=1 gdn2 parity");
        CHECK(rel_l2_f32_vs_f64(f.out1, r1, (size_t)20 * 48) <= 2e-5, "T6 dh=48 H=1 gdn_scan parity");
        free(r2); free(r1);
        fix_free(&f);
    }
    /* zero q/k -> L2 eps clamp keeps outputs finite; f64 ref uses the same eps */
    {
        Fix f;
        fix_alloc(&f, 12, 2, 32);
        fix_fill(&f);
        for (int t = 0; t < 5; ++t)
            for (int j = 0; j < f.D; ++j) { f.q[t * f.D + j] = 0.0f; f.k[t * f.D + j] = 0.0f; }
        run_both(ctx, &f);
        double *r2 = xd((size_t)12 * f.D), *r1 = xd((size_t)12 * f.D);
        ref_gdn2_f64(r2, f.q, f.k, f.v, f.eb, f.ww, f.wd, 12, 2, 32);
        ref_gdn_scan_f64(r1, f.q, f.k, f.v, f.gb, f.ga, 12, 2, 32);
        CHECK(all_finite(f.out2, (size_t)12 * f.D) && all_finite(f.out1, (size_t)12 * f.D),
              "T6 zero q/k eps clamp finite");
        CHECK(rel_l2_f32_vs_f64(f.out2, r2, (size_t)12 * f.D) <= 2e-5, "T6 zero q/k gdn2 parity");
        CHECK(rel_l2_f32_vs_f64(f.out1, r1, (size_t)12 * f.D) <= 2e-5, "T6 zero q/k gdn_scan parity");
        free(r2); free(r1);
        fix_free(&f);
    }
    /* extreme +-20 gate logits: sigmoid saturates, outputs finite */
    {
        Fix f;
        fix_alloc(&f, 12, 2, 32);
        for (size_t i = 0; i < (size_t)12 * f.D; ++i) {
            f.q[i] = frand(-0.4, 0.4); f.k[i] = frand(-0.4, 0.4); f.v[i] = frand(-0.4, 0.4);
            f.eb[i] = (i & 1) ? 20.0f : -20.0f;
            f.ww[i] = (i & 2) ? 20.0f : -20.0f;
            f.wd[i] = (i & 4) ? 20.0f : -20.0f;
        }
        for (size_t i = 0; i < (size_t)12 * 2; ++i) {
            f.gb[i] = (i & 1) ? 20.0f : -20.0f;
            f.ga[i] = (i & 1) ? -20.0f : 20.0f;
        }
        run_both(ctx, &f);
        CHECK(all_finite(f.out2, (size_t)12 * f.D) && all_finite(f.out1, (size_t)12 * f.D),
              "T6 +-20 gate logits finite");
        fix_free(&f);
    }
}

int main(void) {
    KernaCtx ctx;
    kerna_ctx_init(&ctx, (size_t)1 << 20);

    /* T1 parity grid: scalar-path dh + AVX dh, short tails + release grid */
    const int dhs[6] = {8, 12, 16, 32, 48, 64};
    const int ts_short[6] = {1, 7, 13, 17, 33, 64};
    for (int di = 0; di < 6; ++di)
        for (int ti = 0; ti < 6; ++ti) {
            int dh = dhs[di], T = ts_short[ti];
            int H = (dh == 64) ? 1 : (dh == 48 || dh == 32) ? 2 : 4;
            t1_case(&ctx, dh, T, H);
        }
    const int grid_dh[4] = {16, 32, 48, 64};
    const int grid_T[4] = {16, 64, 128, 256};
    const int grid_H[4] = {4, 2, 2, 1};
    for (int di = 0; di < 4; ++di)
        for (int ti = 0; ti < 4; ++ti)
            t1_case(&ctx, grid_dh[di], grid_T[ti], grid_H[di]);
    /* pool fixtures (work = T*H*dh^2 >= 200,000 with H > 1) */
    t1_case(&ctx, 16, 256, 4);
    t1_case(&ctx, 32, 192, 2);

    print_keys(&ctx);

    /* T2 chunk independence */
    t2_chunk_case(&ctx, 16, 64, 4);
    t2_chunk_case(&ctx, 32, 64, 2);
    t2_chunk_case(&ctx, 48, 64, 2);
    t2_chunk_case(&ctx, 64, 64, 1);
    t2_chunk_case(&ctx, 16, 17, 4);
    t2_chunk_case(&ctx, 8, 13, 4);

    t3_nan(&ctx);
    t4_sigmoid_identity();
    t5_collapse(&ctx, 16, 16, 4);
    t5_collapse(&ctx, 32, 16, 2);
    t5_collapse(&ctx, 48, 16, 2);
    t5_collapse(&ctx, 64, 16, 1);
    t6_edges(&ctx);

    printf("V127_MAX_REL_G2=%.3e\n", g_max_rel_g2);
    printf("V127_MAX_REL_G1=%.3e\n", g_max_rel_g1);
    printf("V127_MAX_ABS_G2=%.3e\n", g_max_abs_g2);
    printf("V127_MAX_ABS_G1=%.3e\n", g_max_abs_g1);
    printf("V127_CHUNK_MISMATCH_BYTES=%zu\n", g_chunk_mismatch);
    printf("V127_SIG_MISMATCH=%zu\n", g_sig_mismatch);
    printf("V127_SIG_MAXDIFF=%.3e\n", g_sig_maxdiff);
    printf("V127_TESTS=%d\n", g_tests);
    printf("V127_FAILS=%d\n", g_fails);
    if (g_fails == 0) printf("V127_TESTS_PASS\n");
    return g_fails == 0 ? 0 : 1;
}
