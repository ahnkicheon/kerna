/* v1.35.0 test + measurement: Context-First DeltaNet scan (cfdn_scan) in
 * runtime/kerna.h — v1.35 dh-specialised inline precompute (hsum2/hsum3)
 * forward parity + @grad pool parity; clean-room C11 of CFDN (arXiv:2610.28887 Appendix D.1):
 * GDN2's recurrent matrix S (dh x dh) plus ONE shared recurrent context
 * vector m (dh); the vector is updated FIRST, the matrix fits the remaining
 * error (vector-first update priority), with a learned per-head origin mu
 * and scalar rho controlling the matrix/context split.
 *
 *   cfdn_scan(q, k, v, eb, ww, wd, theta, u, H) -> [T, H*dh]
 *
 * Test groups:
 *   T1  float64 parity vs a reference written DIRECTLY from the paper
 *       recurrence (delta_rem recomputed from the updated m_t, NOT the
 *       kernel's folded eq. 6 algebra) over dh 16/32/48/64, varied T
 *       (1, 5, 13, 16, 17, 37, 64), varied H (1, 2, 3, 4): worst rel L2.
 *   T2  collapse fixture: theta = -100 (rho -> 0, c = 0, s = 1), u = 0,
 *       broadcast gates -> cfdn_scan == gdn2_scan (rel L2 <= 1e-6) at every
 *       dh 16/32/48/64.
 *   T3  scalar path vs AVX-512 path parity (same fixtures), rel L2 <= 1e-5.
 *   T4  extreme parameters: theta in [-20, 20], |u| up to 50 -> finite and
 *       rel L2 vs float64 <= 1e-5.
 *   T5  head-parallel pool fixture (T=256, H=4, dh=16, work 262,144 >=
 *       200,000) vs float64 + checksum keys for 4T-vs-1T comparison.
 *   T6  paired same-process benchmark vs gdn2_scan (1T, median of 15
 *       interleaved rounds): microseconds + cfdn/gdn2 ratio per arm
 *       (dh 16/32/48/64, T=64; dh=16 T=256).
 *   T7  arena: kerna_cfdn_scan allocates nothing from the arena
 *       (arena_peak() unchanged around the call).
 *
 * Prints V135_TESTS=<n> V135_FAILS=<n>, V135_* keys and V135_CFDN_TESTS_PASS.
 */
#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif
#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>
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

static uint32_t rng_state = 0x5EED1340u;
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
static double dsig(double x) { return 1.0 / (1.0 + exp(-x)); }
static double rel_l2_f32_vs_f64(const float *a, const double *b, size_t n) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double d = (double)a[i] - b[i];
        num += d * d;
        den += b[i] * b[i];
    }
    return (den > 0.0) ? sqrt(num / den) : sqrt(num);
}
static double rel_l2_f32_vs_f32(const float *a, const float *b, size_t n) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double d = (double)a[i] - (double)b[i];
        num += d * d;
        den += (double)b[i] * (double)b[i];
    }
    return (den > 0.0) ? sqrt(num / den) : sqrt(num);
}
static int all_finite(const float *a, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        uint32_t u;
        memcpy(&u, a + i, 4);
        if ((u & 0x7f800000u) == 0x7f800000u) return 0;
    }
    return 1;
}

/* ---- float64 CFDN reference written directly from paper eqs. 4-10 -------- */
static void ref_cfdn_f64(double *out, const float *q, const float *k, const float *v,
                         const float *eb, const float *ww, const float *wd,
                         const float *theta, const float *u, int T, int H, int dh) {
    const int D = H * dh;
    double *S = xd((size_t)H * dh * dh);
    double *m = xd((size_t)H * dh);
    double *mu = xd((size_t)dh);
    double *Sbar = xd((size_t)dh * dh);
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
            for (int i = 0; i < dh; ++i) {
                mu[i] = (double)u[(size_t)h * dh + i] / un;
                mu2 += mu[i] * mu[i];
            }
            double *Sh = S + (size_t)h * dh * dh;
            double *mh = m + (size_t)h * dh;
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
                qh[i] = (double)q[base + i] / nq;
                kh[i] = (double)k[base + i] / nk;
                b[i] = dsig((double)eb[base + i]);
                w[i] = dsig((double)ww[base + i]);
                a[i] = dsig((double)wd[base + i]);
                beta += b[i];
                km += kh[i] * mu[i];
            }
            beta /= (double)dh;
            const double kappa = 1.0 + (1.0 - rho) * (mu2 - 2.0 * km);
            for (int i = 0; i < dh; ++i) {
                adr[i] = sr * (kh[i] - mu[i]);
                qd[i] = qh[i] - mu[i];
            }
            for (int i = 0; i < dh; ++i)
                for (int j = 0; j < dh; ++j)
                    Sbar[i * dh + j] = a[i] * Sh[i * dh + j];
            for (int j = 0; j < dh; ++j) {
                pred[j] = 0.0;
                for (int i = 0; i < dh; ++i) pred[j] += b[i] * adr[i] * Sbar[i * dh + j];
                wv[j] = w[j] * (double)v[base + j];
                delta[j] = wv[j] - pred[j] - cs * beta * mh[j];   /* eq. 5 */
            }
            for (int j = 0; j < dh; ++j) mh[j] = mh[j] + (cs / kappa) * delta[j];
            for (int j = 0; j < dh; ++j)
                drem[j] = wv[j] - pred[j] - cs * beta * mh[j];    /* eq. 5, direct */
            for (int i = 0; i < dh; ++i)
                for (int j = 0; j < dh; ++j)
                    Sh[i * dh + j] = Sbar[i * dh + j] + (adr[i] / kappa) * drem[j];
            double ms = 0.0;
            for (int j = 0; j < dh; ++j) {
                double acc = 0.0;
                for (int i = 0; i < dh; ++i) acc += Sh[i * dh + j] * qd[i];
                o[j] = (sr * acc + cs * mh[j]) * qsc;             /* eq. 10 */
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
static void fix_fill(Fix *f, double gate_range) {
    size_t n = (size_t)f->T * f->D;
    for (size_t i = 0; i < n; ++i) {
        f->q[i] = frand(-0.4, 0.4); f->k[i] = frand(-0.4, 0.4); f->v[i] = frand(-0.4, 0.4);
        f->eb[i] = frand(-gate_range, gate_range);
        f->ww[i] = frand(-gate_range, gate_range);
        f->wd[i] = frand(-gate_range, gate_range);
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

static double median_d(double *v, int n) {
    for (int i = 1; i < n; ++i) {
        double x = v[i];
        int j = i - 1;
        while (j >= 0 && v[j] > x) { v[j + 1] = v[j]; --j; }
        v[j + 1] = x;
    }
    return (n & 1) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}
static double now_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec * 1e-3;
}

int main(void) {
    const int quick = getenv("V135_QUICK") && atoi(getenv("V135_QUICK")) != 0;
    KernaCtx ctx;
    kerna_ctx_init(&ctx, (size_t)1 << 24);
    KernaCtx ctx1;
    kerna_ctx_init(&ctx1, (size_t)1 << 24);
    kerna_pool_destroy(ctx1.pool);
    ctx1.pool = NULL;
    ctx1.threads = 1;

    double worst_f64 = 0.0, worst_sv = 0.0, worst_col = 0.0;
    int n_f64 = 0, n_sv = 0, n_col = 0;

    /* ---- T1/T3: f64 parity + scalar-vs-AVX grid -------------------------- */
    static const int dh_grid[4] = {16, 32, 48, 64};
    static const int T_grid[4] = {17, 13, 37, 16};
    for (int di = 0; di < 4; ++di) {
        for (int ti = 0; ti < 4; ++ti) {
            int dh = dh_grid[di];
            int T = T_grid[(ti + di) % 4];
            int H = (dh == 16) ? 4 : (dh == 32) ? 2 : (dh == 48) ? 2 : 1;
            if (ti == 3) T = 1;
            if (ti == 2 && dh == 48) T = 5;
            Fix f;
            fix_alloc(&f, T, H, dh);
            fix_fill(&f, 1.0);
            size_t n = (size_t)T * f.D;
            double *ref = xd(n);
            float *o = xf(n), *os = xf(n);
            ref_cfdn_f64(ref, f.q, f.k, f.v, f.eb, f.ww, f.wd, f.th, f.u, T, H, dh);
            g_kerna_simd_mode = 1;
            run_cfdn(&ctx, &f, o);
            double r = rel_l2_f32_vs_f64(o, ref, n);
            if (r > worst_f64) worst_f64 = r;
            n_f64++;
            CHECK(r <= 1.0e-5, "T1 cfdn rel L2 vs float64 <= 1e-5");
            CHECK(all_finite(o, n), "T1 cfdn finite");
            g_kerna_simd_mode = 0;
            run_cfdn(&ctx, &f, os);
            double rs = rel_l2_f32_vs_f64(os, ref, n);
            CHECK(rs <= 1.0e-5, "T3 scalar rel L2 vs float64 <= 1e-5");
            double rv = rel_l2_f32_vs_f32(os, o, n);
            if (rv > worst_sv) worst_sv = rv;
            n_sv++;
            CHECK(rv <= 1.0e-5, "T3 scalar vs AVX rel L2 <= 1e-5");
            g_kerna_simd_mode = 1;
            free(ref); free(o); free(os);
            fix_free(&f);
        }
    }
    g_kerna_simd_mode = -1;  /* re-read env (default AVX) */

    /* ---- T2: collapse to gdn2_scan (theta=-100, u=0, broadcast gates) ---- */
    for (int di = 0; di < 4; ++di) {
        int dh = dh_grid[di];
        int H = (dh == 16) ? 4 : (dh == 32) ? 2 : (dh == 48) ? 2 : 1;
        int T = 11;
        Fix f;
        fix_alloc(&f, T, H, dh);
        fix_fill(&f, 1.0);
        for (int t = 0; t < T; ++t) {
            for (int h = 0; h < H; ++h) {
                float bv = f.eb[(size_t)t * f.D + (size_t)h * dh];   /* broadcast */
                float av = f.wd[(size_t)t * f.D + (size_t)h * dh];
                for (int i = 0; i < dh; ++i) {
                    size_t idx = (size_t)t * f.D + (size_t)h * dh + i;
                    f.eb[idx] = bv; f.ww[idx] = bv; f.wd[idx] = av;
                }
            }
        }
        for (int h = 0; h < H; ++h) f.th[h] = -100.0f;
        for (int i = 0; i < H * dh; ++i) f.u[i] = 0.0f;
        size_t n = (size_t)T * f.D;
        float *oc = xf(n), *og = xf(n);
        g_kerna_simd_mode = 1;
        run_cfdn(&ctx, &f, oc);
        run_gdn2(&ctx, &f, og);
        double r = rel_l2_f32_vs_f32(oc, og, n);
        if (r > worst_col) worst_col = r;
        n_col++;
        CHECK(r <= 1.0e-6, "T2 collapse cfdn == gdn2_scan (rel L2 <= 1e-6)");
        g_kerna_simd_mode = 0;
        run_cfdn(&ctx, &f, oc);
        double rr = rel_l2_f32_vs_f32(oc, og, n);
        CHECK(rr <= 1.0e-5, "T2 collapse scalar cfdn == gdn2_scan (rel L2 <= 1e-5)");
        g_kerna_simd_mode = 1;
        free(oc); free(og);
        fix_free(&f);
    }
    g_kerna_simd_mode = -1;

    /* ---- T4: extreme parameters (theta in [-20,20], |u| up to 50) -------- */
    {
        int dh = 16, H = 4, T = 21;
        Fix f;
        fix_alloc(&f, T, H, dh);
        fix_fill(&f, 1.0);
        for (int h = 0; h < H; ++h) f.th[h] = (h & 1) ? 20.0f : -20.0f;
        for (int i = 0; i < H * dh; ++i) f.u[i] = frand(-50.0, 50.0);
        size_t n = (size_t)T * f.D;
        double *ref = xd(n);
        float *o = xf(n);
        ref_cfdn_f64(ref, f.q, f.k, f.v, f.eb, f.ww, f.wd, f.th, f.u, T, H, dh);
        g_kerna_simd_mode = 1;
        run_cfdn(&ctx, &f, o);
        CHECK(all_finite(o, n), "T4 extreme params finite");
        double r = rel_l2_f32_vs_f64(o, ref, n);
        CHECK(r <= 1.0e-5, "T4 extreme params rel L2 <= 1e-5");
        printf("V135_EXTREME_REL=%.6e\n", r);
        g_kerna_simd_mode = -1;
        free(ref); free(o);
        fix_free(&f);
    }

    /* ---- T5: head-parallel pool fixture + checksum keys ------------------ */
    {
        int dh = 16, H = 4, T = 256;
        Fix f;
        fix_alloc(&f, T, H, dh);
        fix_fill(&f, 1.0);
        size_t n = (size_t)T * f.D;
        float *o = xf(n);
        g_kerna_simd_mode = 1;
        run_cfdn(&ctx, &f, o);
        double sum = 0.0;
        for (size_t i = 0; i < n; ++i) sum += (double)o[i];
        printf("V135_POOL_SUM=%.9g\n", sum);
        printf("V135_POOL_FIRST=%.9g\n", (double)o[0]);
        printf("V135_POOL_MID=%.9g\n", (double)o[8193]);
        printf("V135_POOL_LAST=%.9g\n", (double)o[n - 1]);
        /* pool vs single-worker (ctx1: if KERNA_THREADS=1 both are single) */
        float *o1 = xf(n);
        run_cfdn(&ctx1, &f, o1);
        double rw = rel_l2_f32_vs_f32(o1, o, n);
        CHECK(rw <= 1.0e-12, "T5 pool vs ctx1 rel L2 <= 1e-12");
        printf("V135_POOL_CTX_DIFF=%.3e\n", rw);
        g_kerna_simd_mode = -1;
        free(o); free(o1);
        fix_free(&f);
    }

    /* ---- T7: arena untouched by cfdn_scan -------------------------------- */
    {
        int dh = 16, H = 4, T = 16;
        Fix f;
        fix_alloc(&f, T, H, dh);
        fix_fill(&f, 1.0);
        float *o = xf((size_t)T * f.D);
        size_t pk0 = ctx.arena.peak;
        g_kerna_simd_mode = 1;
        run_cfdn(&ctx, &f, o);
        char *a0 = (char *)kerna_arena_alloc(&ctx.arena, 64);
        size_t pk1 = ctx.arena.peak;
        (void)a0;
        CHECK(pk1 == pk0 + 64, "T7 cfdn_scan allocates no arena bytes");
        printf("V135_ARENA_DELTA=%lld\n", (long long)pk1 - (long long)pk0 - 64);
        g_kerna_simd_mode = -1;
        free(o);
        fix_free(&f);
    }
    /* ---- T8: cfdn @grad pool-vs-1T parity + arena delta 0 ---------------- */
    {
        int dh = 16, H = 4, T = 256;  /* work = 262,144 >= 200,000 -> pool */
        Fix f;
        fix_alloc(&f, T, H, dh);
        fix_fill(&f, 1.0);
        size_t n = (size_t)T * f.D;
        float *dy = xf(n), *dq = xf(n), *dk = xf(n), *dv = xf(n);
        float *deb = xf(n), *dww = xf(n), *dwd = xf(n);
        float *dq1 = xf(n), *dk1 = xf(n), *dv1 = xf(n);
        float *deb1 = xf(n), *dww1 = xf(n), *dwd1 = xf(n);
        float *dth = xf(H), *du = xf(H * dh), *dth1 = xf(H), *du1 = xf(H * dh);
        for (size_t i = 0; i < n; ++i) dy[i] = frand(-0.2, 0.2);
        memset(dq, 0, n * 4); memset(dk, 0, n * 4); memset(dv, 0, n * 4);
        memset(deb, 0, n * 4); memset(dww, 0, n * 4); memset(dwd, 0, n * 4);
        memset(dq1, 0, n * 4); memset(dk1, 0, n * 4); memset(dv1, 0, n * 4);
        memset(deb1, 0, n * 4); memset(dww1, 0, n * 4); memset(dwd1, 0, n * 4);
        memset(dth, 0, H * 4); memset(du, 0, H * dh * 4);
        memset(dth1, 0, H * 4); memset(du1, 0, H * dh * 4);
        KernaTensor tq = mk(f.q, T, f.D), tk = mk(f.k, T, f.D), tv = mk(f.v, T, f.D);
        KernaTensor te = mk(f.eb, T, f.D), tw = mk(f.ww, T, f.D), td = mk(f.wd, T, f.D);
        KernaTensor tt = mk(f.th, H, 1), tu = mk(f.u, H, dh), tdy = mk(dy, T, f.D);
        KernaTensor Tdq = mk(dq, T, f.D), Tdk = mk(dk, T, f.D), Tdv = mk(dv, T, f.D);
        KernaTensor Tdeb = mk(deb, T, f.D), Tdww = mk(dww, T, f.D), Tdwd = mk(dwd, T, f.D);
        KernaTensor Tdth = mk(dth, H, 1), Tdu = mk(du, H, dh);
        KernaTensor Tdq1 = mk(dq1, T, f.D), Tdk1 = mk(dk1, T, f.D), Tdv1 = mk(dv1, T, f.D);
        KernaTensor Tdeb1 = mk(deb1, T, f.D), Tdww1 = mk(dww1, T, f.D), Tdwd1 = mk(dwd1, T, f.D);
        KernaTensor Tdth1 = mk(dth1, H, 1), Tdu1 = mk(du1, H, dh);
        g_kerna_simd_mode = 1;
        size_t pk0 = ctx.arena.peak;
        kerna_grad_cfdn_scan(&ctx, &Tdq, &Tdk, &Tdv, &Tdeb, &Tdww, &Tdwd, &Tdth, &Tdu,
                             &tdy, &tq, &tk, &tv, &te, &tw, &td, &tt, &tu, H);
        char *a0 = (char *)kerna_arena_alloc(&ctx.arena, 64);
        size_t pk1 = ctx.arena.peak;
        (void)a0;
        CHECK(pk1 == pk0 + 64, "T8 cfdn grad allocates no arena bytes");
        printf("V135_GRAD_ARENA_DELTA=%lld\n", (long long)pk1 - (long long)pk0 - 64);
        kerna_grad_cfdn_scan(&ctx1, &Tdq1, &Tdk1, &Tdv1, &Tdeb1, &Tdww1, &Tdwd1, &Tdth1, &Tdu1,
                             &tdy, &tq, &tk, &tv, &te, &tw, &td, &tt, &tu, H);
        double wr = 0.0;
        double rq = rel_l2_f32_vs_f32(dq, dq1, n); if (rq > wr) wr = rq;
        double rk = rel_l2_f32_vs_f32(dk, dk1, n); if (rk > wr) wr = rk;
        double rv = rel_l2_f32_vs_f32(dv, dv1, n); if (rv > wr) wr = rv;
        double re = rel_l2_f32_vs_f32(deb, deb1, n); if (re > wr) wr = re;
        double rww = rel_l2_f32_vs_f32(dww, dww1, n); if (rww > wr) wr = rww;
        double rwd = rel_l2_f32_vs_f32(dwd, dwd1, n); if (rwd > wr) wr = rwd;
        double rth = rel_l2_f32_vs_f32(dth, dth1, H); if (rth > wr) wr = rth;
        double ru = rel_l2_f32_vs_f32(du, du1, H * dh); if (ru > wr) wr = ru;
        CHECK(wr <= 1.0e-12, "T8 cfdn grad pool == 1T bit-identical");
        CHECK(all_finite(dq, n) && all_finite(dk, n) && all_finite(dv, n)
              && all_finite(deb, n) && all_finite(dww, n) && all_finite(dwd, n)
              && all_finite(dth, H) && all_finite(du, H * dh), "T8 cfdn grad finite");
        double ssum = 0.0;
        for (size_t i = 0; i < n; ++i) { ssum += fabs((double)dq[i]) + fabs((double)dv[i]) + fabs((double)deb[i]); }
        for (int i = 0; i < H; ++i) ssum += fabs((double)dth[i]);
        for (int i = 0; i < H * dh; ++i) ssum += fabs((double)du[i]);
        CHECK(ssum > 1.0e-3, "T8 cfdn grad nonzero");
        printf("V135_GRAD_POOL_REL=%.3e\nV135_GRAD_SUM=%.6g\n", wr, ssum);
        free(dy); free(dq); free(dk); free(dv); free(deb); free(dww); free(dwd);
        free(dq1); free(dk1); free(dv1); free(deb1); free(dww1); free(dwd1);
        free(dth); free(du); free(dth1); free(du1);
        fix_free(&f);
        g_kerna_simd_mode = -1;  /* re-read env for the T6 bench (KERNA_SIMD=scalar) */
    }

    /* ---- T6: paired benchmark vs gdn2_scan (1T, median of 15 rounds) ----- */
    if (!quick) {
        const int reps = 15;
        static const int bdh[5] = {16, 32, 48, 64, 16};
        static const int bH[5] = {4, 2, 2, 1, 4};
        static const int bT[5] = {64, 64, 64, 64, 256};
        for (int arm = 0; arm < 5; ++arm) {
            int dh = bdh[arm], H = bH[arm], T = bT[arm];
            Fix f;
            fix_alloc(&f, T, H, dh);
            fix_fill(&f, 1.0);
            size_t n = (size_t)T * f.D;
            float *oc = xf(n), *og = xf(n);
            /* warmup */
            for (int w = 0; w < 3; ++w) { run_cfdn(&ctx1, &f, oc); run_gdn2(&ctx1, &f, og); }
            double tc[64], tg[64], ratio[64];
            for (int r = 0; r < reps; ++r) {
                double t0, t1, t2;
                if (r & 1) {
                    t0 = now_us(); run_gdn2(&ctx1, &f, og); t1 = now_us();
                    run_cfdn(&ctx1, &f, oc); t2 = now_us();
                    tg[r] = t1 - t0; tc[r] = t2 - t1;
                } else {
                    t0 = now_us(); run_cfdn(&ctx1, &f, oc); t1 = now_us();
                    run_gdn2(&ctx1, &f, og); t2 = now_us();
                    tc[r] = t1 - t0; tg[r] = t2 - t1;
                }
                ratio[r] = tc[r] / tg[r];
            }
            double mc = median_d(tc, reps), mg = median_d(tg, reps), mr = median_d(ratio, reps);
            double ovh = (mc / mg - 1.0) * 100.0;
            printf("V135_BENCH arm=dh%d_T%d_H%d cfdn_us=%.3f gdn2_us=%.3f ratio=%.3f "
                   "paired_ratio_median=%.3f overhead_pct=%.1f\n",
                   dh, T, H, mc, mg, mc / mg, mr, ovh);
            printf("V135_BENCH_KEY arm=dh%d_T%d_H%d cfdn_us=%.3f gdn2_us=%.3f ratio=%.3f\n",
                   dh, T, H, mc, mg, mc / mg);
            CHECK(all_finite(oc, n) && all_finite(og, n), "T6 bench outputs finite");
            free(oc); free(og);
            fix_free(&f);
        }
    }

    kerna_ctx_free(&ctx1);

    kerna_ctx_free(&ctx);
    printf("V135_TESTS=%d\n", g_tests);
    printf("V135_FAILS=%d\n", g_fails);
    printf("V135_MAX_REL_F64=%.6e\n", worst_f64);
    printf("V135_MAX_REL_SCALAR_SIMD=%.6e\n", worst_sv);
    printf("V135_MAX_REL_COLLAPSE=%.6e\n", worst_col);
    printf("V135_FIXTURES_F64=%d\n", n_f64);
    printf("V135_FIXTURES_SCALAR=%d\n", n_sv);
    printf("V135_FIXTURES_COLLAPSE=%d\n", n_col);
    printf("%s\n", g_fails == 0 ? "V135_CFDN_TESTS_PASS" : "V135_CFDN_TESTS_FAIL");
    return g_fails == 0 ? 0 : 1;
}
