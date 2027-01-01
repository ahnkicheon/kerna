/* Kerna v1.37.0 test: forward cfdn_scan late-scalar dh16/wide kernels.
 *
 *   T1  float64 parity (reference written directly from CFDN paper eqs 4-10)
 *       over dh16 (T=64 H=4, T=33 H=3, T=17 H=2), dh32 (T=64 H=2),
 *       dh48 (T=64 H=2), dh64 (T=64 H=1): worst rel L2 <= 1e-6.
 *   T2  collapse fixture (theta=-100, u=0, broadcast gates) cfdn == gdn2
 *       <= 1e-6 for dh 16/32/48/64.
 *   T3  scalar path vs AVX-512 path rel L2 <= 1e-6.
 *   T4  4T-pool vs 1T bit-identical (0 differing output bytes) at T=256 H=4
 *       dh16 (work 262,144 >= 200,000 -> pool splits heads).
 *   T5  arena_peak() unchanged around kerna_cfdn_scan (Δ 0).
 *
 * Prints V137_CFDN_* keys and V137_CFDN_TESTS_PASS.
 */
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>
#include "kerna.h"

static int g_tests = 0, g_fails = 0;
static void check(int cond, const char *name, int line) {
    g_tests++;
    if (!cond) { g_fails++; printf("FAIL %s (line %d)\n", name, line); }
}
#define CHECK(cond, name) check((cond) ? 1 : 0, (name), __LINE__)

static uint32_t rs = 0x1370F00Du;
static uint32_t ur(void) { rs ^= rs << 13; rs ^= rs >> 17; rs ^= rs << 5; return rs; }
static double u01(void) { return (double)(ur() >> 8) * (1.0 / 16777216.0); }
static float frand(double a, double b) { return (float)(a + (b - a) * u01()); }
static float *xf(size_t n) {
    float *p = (float *)malloc((n ? n : 1) * 4);
    if (!p) { fprintf(stderr, "oom\n"); exit(2); }
    return p;
}
static double *xd(size_t n) {
    double *p = (double *)malloc((n ? n : 1) * 8);
    if (!p) { fprintf(stderr, "oom\n"); exit(2); }
    return p;
}
static KernaTensor mk(float *d, int rows, int cols) {
    KernaTensor t; t.d = d; t.rows = rows; t.cols = cols; t.size = rows * cols; return t;
}
static double dsig(double x) { return 1.0 / (1.0 + exp(-x)); }
static double rel_l2_f32_f64(const float *a, const double *b, size_t n) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double d = (double)a[i] - b[i];
        num += d * d; den += b[i] * b[i];
    }
    return (den > 0.0) ? sqrt(num / den) : sqrt(num);
}
static double rel_l2_f32_f32(const float *a, const float *b, size_t n) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double d = (double)a[i] - (double)b[i];
        num += d * d; den += (double)b[i] * (double)b[i];
    }
    return (den > 0.0) ? sqrt(num / den) : sqrt(num);
}
static int all_finite(const float *a, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        uint32_t u; memcpy(&u, a + i, 4);
        if ((u & 0x7f800000u) == 0x7f800000u) return 0;
    }
    return 1;
}

static void ref_cfdn_f64(double *out, const float *q, const float *k, const float *v,
                         const float *eb, const float *ww, const float *wd,
                         const float *theta, const float *u, int T, int H, int dh) {
    const int D = H * dh;
    double *S = xd((size_t)H * dh * dh), *m = xd((size_t)H * dh);
    double *mu = xd((size_t)dh), *Sbar = xd((size_t)dh * dh);
    memset(S, 0, (size_t)H * dh * dh * sizeof(double));
    memset(m, 0, (size_t)H * dh * sizeof(double));
    const double qsc = 1.0 / sqrt((double)dh);
    for (int t = 0; t < T; ++t) {
        for (int h = 0; h < H; ++h) {
            const double rho = dsig((double)theta[h]) / 8.0;
            const double sr = sqrt(1.0 - rho), cs = sqrt(rho);
            double uu = 0.0, mu2 = 0.0;
            for (int i = 0; i < dh; ++i) uu += (double)u[(size_t)h * dh + i] * u[(size_t)h * dh + i];
            const double un = 8.0 * sqrt(1.0 + uu);
            for (int i = 0; i < dh; ++i) { mu[i] = (double)u[(size_t)h * dh + i] / un; mu2 += mu[i] * mu[i]; }
            double *Sh = S + (size_t)h * dh * dh, *mh = m + (size_t)h * dh;
            const size_t base = (size_t)t * D + (size_t)h * dh;
            double qh[64], kh[64], b[64], w[64], a[64], adr[64], wv[64], qd[64];
            double pred[64], delta[64], drem[64], o[64];
            double nq2 = 0.0, nk2 = 0.0, beta = 0.0, km = 0.0;
            for (int i = 0; i < dh; ++i) {
                nq2 += (double)q[base + i] * q[base + i];
                nk2 += (double)k[base + i] * k[base + i];
            }
            double nq = sqrt(nq2), nk = sqrt(nk2);
            if (nq < (double)KERNA_GDN_L2_EPS) nq = (double)KERNA_GDN_L2_EPS;
            if (nk < (double)KERNA_GDN_L2_EPS) nk = (double)KERNA_GDN_L2_EPS;
            for (int i = 0; i < dh; ++i) {
                qh[i] = (double)q[base + i] / nq; kh[i] = (double)k[base + i] / nk;
                b[i] = dsig((double)eb[base + i]); w[i] = dsig((double)ww[base + i]);
                a[i] = dsig((double)wd[base + i]);
                beta += b[i]; km += kh[i] * mu[i];
            }
            beta /= (double)dh;
            const double kappa = 1.0 + (1.0 - rho) * (mu2 - 2.0 * km);
            for (int i = 0; i < dh; ++i) { adr[i] = sr * (kh[i] - mu[i]); qd[i] = qh[i] - mu[i]; }
            for (int i = 0; i < dh; ++i)
                for (int j = 0; j < dh; ++j) Sbar[i * dh + j] = a[i] * Sh[i * dh + j];
            for (int j = 0; j < dh; ++j) {
                pred[j] = 0.0;
                for (int i = 0; i < dh; ++i) pred[j] += b[i] * adr[i] * Sbar[i * dh + j];
                wv[j] = w[j] * (double)v[base + j];
                delta[j] = wv[j] - pred[j] - cs * beta * mh[j];
            }
            for (int j = 0; j < dh; ++j) mh[j] = mh[j] + (cs / kappa) * delta[j];
            for (int j = 0; j < dh; ++j) drem[j] = wv[j] - pred[j] - cs * beta * mh[j];
            for (int i = 0; i < dh; ++i)
                for (int j = 0; j < dh; ++j)
                    Sh[i * dh + j] = Sbar[i * dh + j] + (adr[i] / kappa) * drem[j];
            double ms = 0.0;
            for (int j = 0; j < dh; ++j) {
                double acc = 0.0;
                for (int i = 0; i < dh; ++i) acc += Sh[i * dh + j] * qd[i];
                o[j] = (sr * acc + cs * mh[j]) * qsc;
                ms += o[j] * o[j];
            }
            ms = ms / (double)dh + (double)KERNA_RMS_EPS;
            const double ir = 1.0 / sqrt(ms);
            for (int j = 0; j < dh; ++j) out[base + j] = o[j] * ir;
        }
    }
    free(S); free(m); free(mu); free(Sbar);
}

typedef struct { int T, H, dh, D; float *q, *k, *v, *eb, *ww, *wd, *th, *u; } Fix;
static void fix_alloc(Fix *f, int T, int H, int dh) {
    f->T = T; f->H = H; f->dh = dh; f->D = H * dh;
    size_t n = (size_t)T * f->D;
    f->q = xf(n); f->k = xf(n); f->v = xf(n);
    f->eb = xf(n); f->ww = xf(n); f->wd = xf(n);
    f->th = xf((size_t)H); f->u = xf((size_t)H * dh);
}
static void fix_fill(Fix *f, double gate_range, int broadcast_gates) {
    size_t n = (size_t)f->T * f->D;
    for (size_t i = 0; i < n; ++i) {
        f->q[i] = frand(-0.4, 0.4); f->k[i] = frand(-0.4, 0.4); f->v[i] = frand(-0.4, 0.4);
    }
    if (broadcast_gates) {
        for (int h = 0; h < f->H; ++h) {
            const float be = frand(-gate_range, gate_range), we = frand(-gate_range, gate_range), de = frand(-gate_range, gate_range);
            for (int t = 0; t < f->T; ++t)
                for (int i = 0; i < f->dh; ++i) {
                    size_t k = (size_t)t * f->D + (size_t)h * f->dh + i;
                    f->eb[k] = be; f->ww[k] = we; f->wd[k] = de;
                }
        }
    } else {
        for (size_t i = 0; i < n; ++i) {
            f->eb[i] = frand(-gate_range, gate_range);
            f->ww[i] = frand(-gate_range, gate_range);
            f->wd[i] = frand(-gate_range, gate_range);
        }
    }
    for (int h = 0; h < f->H; ++h) f->th[h] = frand(-3.0, 0.0);
    for (int i = 0; i < f->H * f->dh; ++i) f->u[i] = frand(-1.0, 1.0);
}
static void fix_free(Fix *f) {
    free(f->q); free(f->k); free(f->v); free(f->eb); free(f->ww); free(f->wd);
    free(f->th); free(f->u);
}
static void run_cfdn(KernaCtx *ctx, Fix *f, float *out) {
    KernaTensor tq = mk(f->q, f->T, f->D), tk = mk(f->k, f->T, f->D), tv = mk(f->v, f->T, f->D);
    KernaTensor te = mk(f->eb, f->T, f->D), tw = mk(f->ww, f->T, f->D), td = mk(f->wd, f->T, f->D);
    KernaTensor tt = mk(f->th, f->H, 1), tu = mk(f->u, f->H, f->dh), to = mk(out, f->T, f->D);
    kerna_cfdn_scan(ctx, &to, &tq, &tk, &tv, &te, &tw, &td, &tt, &tu, f->H);
}
static void run_gdn2(KernaCtx *ctx, Fix *f, float *out) {
    KernaTensor tq = mk(f->q, f->T, f->D), tk = mk(f->k, f->T, f->D), tv = mk(f->v, f->T, f->D);
    KernaTensor te = mk(f->eb, f->T, f->D), tw = mk(f->ww, f->T, f->D), td = mk(f->wd, f->T, f->D);
    KernaTensor to = mk(out, f->T, f->D);
    kerna_gdn2_scan(ctx, &to, &tq, &tk, &tv, &te, &tw, &td, f->H);
}

int main(void) {
    KernaCtx ctx, ctx4;
    kerna_ctx_init(&ctx, (size_t)1 << 24);
    kerna_pool_destroy(ctx.pool); ctx.pool = NULL; ctx.threads = 1;
    kerna_ctx_init(&ctx4, (size_t)1 << 24);
    kerna_pool_destroy(ctx4.pool); ctx4.pool = NULL; ctx4.threads = 1;

    /* ---- T1: float64 parity ------------------------------------------- */
    {
        static const int cfg[6][3] = {{64, 4, 16}, {33, 3, 16}, {17, 2, 16},
                                      {64, 2, 32}, {64, 2, 48}, {64, 1, 64}};
        double worst = 0.0, worst_sv = 0.0;
        for (int a = 0; a < 6; ++a) {
            const int T = cfg[a][0], H = cfg[a][1], dh = cfg[a][2], D = H * dh;
            const size_t n = (size_t)T * D;
            Fix f; fix_alloc(&f, T, H, dh); fix_fill(&f, 1.5, 0);
            float *o = xf(n), *os = xf(n); double *r = xd(n);
            run_cfdn(&ctx, &f, o); ref_cfdn_f64(r, f.q, f.k, f.v, f.eb, f.ww, f.wd, f.th, f.u, T, H, dh);
            const double rel = rel_l2_f32_f64(o, r, n);
            if (rel > worst) worst = rel;
            CHECK(all_finite(o, n), "T1 cfdn output finite");
            CHECK(rel <= 1.0e-6, "T1 cfdn rel L2 vs float64 <= 1e-6");
            /* scalar vs AVX */
            g_kerna_simd_mode = 0;
            run_cfdn(&ctx, &f, os);
            g_kerna_simd_mode = -1;
            const double rsv = rel_l2_f32_f32(o, os, n);
            if (rsv > worst_sv) worst_sv = rsv;
            CHECK(rsv <= 1.0e-6, "T3 scalar vs AVX rel L2 <= 1e-6");
            printf("V137_CFDN_ARM dh=%d T=%d H=%d rel_f64=%.3e rel_scalar=%.3e\n", dh, T, H, rel, rsv);
            free(o); free(os); free(r); fix_free(&f);
        }
        printf("V137_CFDN_MAX_REL_F64=%.6e\nV137_CFDN_MAX_REL_SCALAR_SIMD=%.6e\n", worst, worst_sv);
    }

    /* ---- T2: collapse cfdn == gdn2 (theta=-100, u=0, broadcast gates) -- */
    {
        static const int dh_list[4] = {16, 32, 48, 64};
        double worst = 0.0;
        for (int i = 0; i < 4; ++i) {
            const int dh = dh_list[i], H = (dh == 16) ? 2 : 1, T = 21, D = H * dh;
            const size_t n = (size_t)T * D;
            Fix f; fix_alloc(&f, T, H, dh); fix_fill(&f, 1.0, 1);
            for (int h = 0; h < H; ++h) f.th[h] = -100.0f;
            memset(f.u, 0, (size_t)H * dh * 4);
            float *oc = xf(n), *og = xf(n);
            run_cfdn(&ctx, &f, oc); run_gdn2(&ctx, &f, og);
            const double rel = rel_l2_f32_f32(oc, og, n);
            if (rel > worst) worst = rel;
            CHECK(rel <= 1.0e-6, "T2 collapse cfdn == gdn2 <= 1e-6");
            free(oc); free(og); fix_free(&f);
        }
        printf("V137_CFDN_MAX_REL_COLLAPSE=%.6e\n", worst);
    }

    /* ---- T4: 4T pool vs 1T bit-identical (T=256 H=4 dh16) ------------- */
    {
        const int T = 256, H = 4, dh = 16, D = H * dh;
        const size_t n = (size_t)T * D;
        Fix f; fix_alloc(&f, T, H, dh); fix_fill(&f, 1.5, 0);
        float *o1 = xf(n), *o4 = xf(n);
        run_cfdn(&ctx, &f, o1);
        /* a real 4-thread pool */
        kerna_pool_destroy(ctx4.pool);
        ctx4.pool = (KernaPool *)kerna_pool_create(4);
        ctx4.threads = 4;
        run_cfdn(&ctx4, &f, o4);
        int diff = memcmp(o1, o4, n * 4) != 0;
        const double rel = rel_l2_f32_f32(o1, o4, n);
        CHECK(diff == 0 && rel == 0.0, "T4 4T pool == 1T bit-identical (0.0)");
        printf("V137_CFDN_POOL_REL=%.3e\n", rel);
        free(o1); free(o4); fix_free(&f);
        kerna_pool_destroy(ctx4.pool); ctx4.pool = NULL; ctx4.threads = 1;
    }

    /* ---- T5: arena untouched by cfdn_scan ----------------------------- */
    {
        const int T = 16, H = 4, dh = 16;
        Fix f; fix_alloc(&f, T, H, dh); fix_fill(&f, 1.0, 0);
        float *o = xf((size_t)T * f.D);
        const size_t pk0 = ctx.arena.peak;
        run_cfdn(&ctx, &f, o);
        char *a0 = (char *)kerna_arena_alloc(&ctx.arena, 64);
        const size_t pk1 = ctx.arena.peak;
        (void)a0;
        CHECK(pk1 == pk0 + 64, "T5 cfdn_scan arena delta 0");
        printf("V137_CFDN_ARENA_DELTA=%lld\n", (long long)pk1 - (long long)pk0 - 64);
        free(o); fix_free(&f);
    }

    kerna_ctx_free(&ctx);
    kerna_ctx_free(&ctx4);
    printf("V137_CFDN_TESTS=%d\nV137_CFDN_FAILS=%d\n%s\n", g_tests, g_fails,
           g_fails == 0 ? "V137_CFDN_TESTS_PASS" : "V137_CFDN_TESTS_FAIL");
    return g_fails == 0 ? 0 : 1;
}
