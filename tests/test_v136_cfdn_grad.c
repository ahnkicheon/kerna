/* v1.36.0 test: cfdn_scan @grad backward speedup (AVX-512 double hot loops,
 * vectorised double sigmoid, cached gate sigmoids, double state log,
 * ping-pong carry buffers).
 *
 * The v1.35.0 reverse kernel (kerna_grad_cfdn_scan) was scalar double with
 * 6*dh exp() calls per token (recomputing the sigmoids in reverse) and a
 * per-token memcpy of the dh*dh carry.  v1.36.0 keeps the exact double
 * model (same recurrence, same adjoint algebra) and changes only:
 *   - gate sigmoids b/a/w are computed once in the forward recompute with
 *     an 8-lane AVX-512 double sigmoid (Cody-Waite reduction + degree-10
 *     Taylor + vscalefpd) and cached in double scratch for the reverse;
 *   - the double state log S_t/o_t/r_t/delta_t/drem_t/m_t replaces the
 *     float log (reverse reads state directly; no Sprev convert copy);
 *   - the hot O(dh^2) loops (forward state matvec/update, reverse state
 *     adjoint, dSprev outer-product + dqr/dbk dots) are explicit AVX-512
 *     double for dh % 8 == 0 (scalar double fallback otherwise);
 *   - the state-adjoint carry ping-pongs two scratch buffers (no memcpy).
 *
 * Test groups:
 *   T1  vectorised sigmoid accuracy vs libm double sigmoid (<= 1e-12 abs,
 *       n=4096 range [-40,40] + n=13 tail + saturated +-40)
 *   T2  grad determinism: pool (4T) vs 1T bit-identical (rel L2 0.0) on
 *       T=256,H=4,dh=16 (work 262,144 -> pool) and a small 1T/4T fixture;
 *       arena delta 0; finite + nonzero
 *   T3  directional derivative vs an independent double CFDN forward
 *       reference (written directly from the paper recurrence): central
 *       finite difference of L = sum dy*out along a random direction of all
 *       8 inputs vs the kernel's float gradients (dh 8/12/16/32, vector and
 *       scalar-fallback paths)
 *   T4  in-process grad benchmark (median of 15 reps; 1T; plus 4T pool on
 *       the T=256,H=4,dh=16 arm)
 *
 * Prints V136G_TESTS=<n> V136G_FAILS=<n>, V136G_* keys, V136G_GRAD_TESTS_PASS.
 */
#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif
#include <stdio.h>
#include <stdint.h>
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

static uint32_t g_rng = 0x1360C0DEu;
static uint32_t u32r(void) { uint32_t s = g_rng; s ^= s << 13; s ^= s >> 17; s ^= s << 5; g_rng = s; return s; }
static double urand(void) { return (double)(u32r() >> 8) * (1.0 / 16777216.0); }
static float frand(double lo, double hi) { return (float)(lo + (hi - lo) * urand()); }
static float *xf(size_t n) {
    float *p = (float *)malloc((n ? n : 1) * sizeof(float));
    if (!p) { fprintf(stderr, "oom\n"); exit(2); }
    return p;
}
static KernaTensor mk(float *d, int rows, int cols) {
    KernaTensor t; t.d = d; t.rows = rows; t.cols = cols; t.size = rows * cols; return t;
}
static double now_us(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec * 1e-3;
}
static double median_d(double *v, int n) {
    for (int i = 1; i < n; ++i) {
        double x = v[i]; int j = i - 1;
        while (j >= 0 && v[j] > x) { v[j + 1] = v[j]; --j; }
        v[j + 1] = x;
    }
    return (n & 1) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}
static int all_finite(const float *a, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        uint32_t u; memcpy(&u, a + i, 4);
        if ((u & 0x7f800000u) == 0x7f800000u) return 0;
    }
    return 1;
}
static double rel_l2(const float *a, const float *b, size_t n) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double d = (double)a[i] - (double)b[i];
        num += d * d; den += (double)b[i] * (double)b[i];
    }
    return (den > 0.0) ? sqrt(num / den) : sqrt(num);
}

typedef struct { int T, H, dh, D; float *q, *k, *v, *eb, *ww, *wd, *th, *u, *dy; } Fix;
static void fix_alloc(Fix *f, int T, int H, int dh) {
    f->T = T; f->H = H; f->dh = dh; f->D = H * dh;
    const size_t n = (size_t)T * f->D;
    f->q = xf(n); f->k = xf(n); f->v = xf(n);
    f->eb = xf(n); f->ww = xf(n); f->wd = xf(n); f->dy = xf(n);
    f->th = xf((size_t)H); f->u = xf((size_t)H * dh);
}
static void fix_fill(Fix *f) {
    const size_t n = (size_t)f->T * f->D;
    for (size_t i = 0; i < n; ++i) {
        f->q[i] = frand(-0.4, 0.4); f->k[i] = frand(-0.4, 0.4); f->v[i] = frand(-0.4, 0.4);
        f->eb[i] = frand(-1.0, 1.0); f->ww[i] = frand(-1.0, 1.0); f->wd[i] = frand(-1.0, 1.0);
        f->dy[i] = frand(-0.2, 0.2);
    }
    for (int h = 0; h < f->H; ++h) f->th[h] = frand(-3.0, 0.0);
    for (int i = 0; i < f->H * f->dh; ++i) f->u[i] = frand(-1.0, 1.0);
}
static void fix_free(Fix *f) {
    free(f->q); free(f->k); free(f->v); free(f->eb); free(f->ww); free(f->wd);
    free(f->th); free(f->u); free(f->dy);
}

/* ---- independent float64 CFDN forward (paper eqs. 4-10) --------------- */
static double dsig(double x) { return 1.0 / (1.0 + exp(-x)); }
static void ref_cfdn_f64(double *out, const double *q, const double *k, const double *v,
                         const double *eb, const double *ww, const double *wd,
                         const double *theta, const double *u, int T, int H, int dh) {
    const int D = H * dh;
    double *S = (double *)calloc((size_t)H * dh * dh, sizeof(double));
    double *m = (double *)calloc((size_t)H * dh, sizeof(double));
    double mu[64], Sbar[64 * 64];
    const double qsc = 1.0 / sqrt((double)dh);
    for (int t = 0; t < T; ++t) {
        for (int h = 0; h < H; ++h) {
            const double rho = dsig((double)theta[h]) / 8.0;
            const double sr = sqrt(1.0 - rho), cs = sqrt(rho);
            double uu = 0.0, mu2 = 0.0;
            for (int i = 0; i < dh; ++i) uu += (double)u[(size_t)h * dh + i] * u[(size_t)h * dh + i];
            const double un = 8.0 * sqrt(1.0 + uu);
            for (int i = 0; i < dh; ++i) { mu[i] = (double)u[(size_t)h * dh + i] / un; mu2 += mu[i] * mu[i]; }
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
                beta += b[i]; km += kh[i] * mu[i];
            }
            beta /= (double)dh;
            const double kappa = 1.0 + (1.0 - rho) * (mu2 - 2.0 * km);
            for (int i = 0; i < dh; ++i) {
                adr[i] = sr * (kh[i] - mu[i]);
                qd[i] = qh[i] - mu[i];
            }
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
                for (int j = 0; j < dh; ++j) Sh[i * dh + j] = Sbar[i * dh + j] + (adr[i] / kappa) * drem[j];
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
    free(S); free(m);
}
static void run_grad(KernaCtx *ctx, const Fix *f, int H, float *grads[8]) {
    float *dq = grads[0], *dk = grads[1], *dv = grads[2], *deb = grads[3];
    float *dww = grads[4], *dwd = grads[5], *dth = grads[6], *du = grads[7];
    const size_t n = (size_t)f->T * f->D;
    memset(dq, 0, n * 4); memset(dk, 0, n * 4); memset(dv, 0, n * 4);
    memset(deb, 0, n * 4); memset(dww, 0, n * 4); memset(dwd, 0, n * 4);
    memset(dth, 0, (size_t)H * 4); memset(du, 0, (size_t)H * f->dh * 4);
    KernaTensor tq = mk(f->q, f->T, f->D), tk = mk(f->k, f->T, f->D), tv = mk(f->v, f->T, f->D);
    KernaTensor te = mk(f->eb, f->T, f->D), tw = mk(f->ww, f->T, f->D), td = mk(f->wd, f->T, f->D);
    KernaTensor tt = mk((float *)f->th, H, 1), tu = mk((float *)f->u, H, f->dh);
    KernaTensor tdy = mk((float *)f->dy, f->T, f->D);
    KernaTensor dqT = mk(dq, f->T, f->D), dkT = mk(dk, f->T, f->D), dvT = mk(dv, f->T, f->D);
    KernaTensor deT = mk(deb, f->T, f->D), dwT = mk(dww, f->T, f->D), ddT = mk(dwd, f->T, f->D);
    KernaTensor dtT = mk(dth, H, 1), duT = mk(du, H, f->dh);
    kerna_grad_cfdn_scan(ctx, &dqT, &dkT, &dvT, &deT, &dwT, &ddT, &dtT, &duT,
                         &tdy, &tq, &tk, &tv, &te, &tw, &td, &tt, &tu, H);
}

int main(int argc, char **argv) {
    const int quick = getenv("V136_QUICK") != NULL;
    (void)argc; (void)argv;

    /* ---- T1: vectorised double sigmoid accuracy ------------------------- */
    {
        float xs[4096]; double dst[4096];
        for (int i = 0; i < 4096; ++i) {
            if (i < 2048) xs[i] = (float)(-40.0 + 80.0 * (double)i / 2047.0);
            else xs[i] = (float)(-30.0 + 60.0 * (double)((i * 2654435761u) % 1000000u) / 1000000.0);
        }
        kerna_cfdn_sig_row(xs, 4096, dst);
        double maxerr = 0.0;
        for (int i = 0; i < 4096; ++i) {
            const double ref = 1.0 / (1.0 + exp(-(double)xs[i]));
            const double e = fabs(dst[i] - ref);
            if (e > maxerr) maxerr = e;
        }
        CHECK(maxerr <= 1.0e-12, "T1 vectorised double sigmoid max abs err <= 1e-12 vs libm");
        const float x2[13] = {-3, -1, -0.5f, 0, 0.5f, 1, 3, 10, -10, 2, -2, 7, -7};
        double d2[13]; kerna_cfdn_sig_row(x2, 13, d2);
        double me2 = 0.0;
        for (int i = 0; i < 13; ++i) {
            const double ref = 1.0 / (1.0 + exp(-(double)x2[i]));
            const double e = fabs(d2[i] - ref); if (e > me2) me2 = e;
        }
        CHECK(me2 <= 1.0e-12, "T1 sigmoid tail path n=13 <= 1e-12");
        const float x3[2] = {-88.0f, 88.0f}; double d3[2];
        kerna_cfdn_sig_row(x3, 2, d3);
        CHECK(isfinite(d3[0]) && isfinite(d3[1]) && d3[0] >= 0.0 && d3[0] < 1e-30
              && d3[1] <= 1.0 && d3[1] >= 1.0 - 1e-15, "T1 sigmoid saturated +-88 finite and in range");
        printf("V136G_SIG_MAX_ABS_ERR=%.3e V136G_SIG_TAIL_ERR=%.3e\n", maxerr, me2);
    }

    /* ---- T2: grad determinism (pool vs 1T bit-identical), arena delta --- */
    {
        KernaCtx ctx, ctx1;
        kerna_ctx_init(&ctx, (size_t)1 << 24);
        kerna_ctx_init(&ctx1, (size_t)1 << 24);
        kerna_pool_destroy(ctx1.pool); ctx1.pool = NULL; ctx1.threads = 1;
        {
            Fix f; fix_alloc(&f, 256, 4, 16); fix_fill(&f);
            const size_t n = (size_t)f.T * f.D;
            float *g1[8], *g4[8];
            const size_t gsz = (size_t)6 * n + (size_t)f.H + (size_t)f.H * f.dh;
            float *b1 = (float *)calloc(gsz, 4);
            float *b4 = (float *)calloc(gsz, 4);
            for (int i = 0; i < 8; ++i) { g1[i] = b1 + (i < 6 ? (size_t)i * n : 6 * n + (i == 6 ? 0 : f.H)); }
            for (int i = 0; i < 8; ++i) { g4[i] = b4 + (i < 6 ? (size_t)i * n : 6 * n + (i == 6 ? 0 : f.H)); }
            size_t pk0 = ctx.arena.peak;
            run_grad(&ctx, &f, f.H, g4);
            char *a0 = (char *)kerna_arena_alloc(&ctx.arena, 64); (void)a0;
            size_t pk1 = ctx.arena.peak;
            const long long adelta = (long long)pk1 - (long long)pk0 - 64;
            CHECK(adelta == 0, "T2 grad allocates no arena bytes (pool path)");
            run_grad(&ctx1, &f, f.H, g1);
            double wr = 0.0;
            for (int i = 0; i < 8; ++i) {
                const size_t len = (i < 6) ? n : ((i == 6) ? (size_t)f.H : (size_t)f.H * f.dh);
                const double r = rel_l2(g4[i], g1[i], len);
                if (r > wr) wr = r;
                CHECK(all_finite(g4[i], len), "T2 grad output finite");
            }
            CHECK(wr == 0.0, "T2 grad pool (4T) == 1T bit-identical (rel L2 0.0)");
            double ssum = 0.0;
            for (size_t i = 0; i < n; ++i) ssum += fabs((double)g1[0][i]) + fabs((double)g1[2][i]) + fabs((double)g1[3][i]);
            for (int i = 0; i < f.H; ++i) ssum += fabs((double)g1[6][i]);
            for (int i = 0; i < f.H * f.dh; ++i) ssum += fabs((double)g1[7][i]);
            CHECK(ssum > 1.0e-3, "T2 grad nonzero");
            printf("V136G_ARENA_DELTA=%lld\nV136G_POOL_REL=%.3e\nV136G_GRAD_SUM=%.6g\n",
                   adelta, wr, ssum);
            free(b1); free(b4); fix_free(&f);
        }
        {
            /* small fixture 1T vs 4T (no pool split -> identical) */
            Fix f; fix_alloc(&f, 5, 2, 16); fix_fill(&f);
            const size_t n = (size_t)f.T * f.D;
            float *g1[8], *g4[8];
            const size_t gsz = (size_t)6 * n + (size_t)f.H + (size_t)f.H * f.dh;
            float *b1 = (float *)calloc(gsz, 4);
            float *b4 = (float *)calloc(gsz, 4);
            for (int i = 0; i < 8; ++i) { g1[i] = b1 + (i < 6 ? (size_t)i * n : 6 * n + (i == 6 ? 0 : f.H)); }
            for (int i = 0; i < 8; ++i) { g4[i] = b4 + (i < 6 ? (size_t)i * n : 6 * n + (i == 6 ? 0 : f.H)); }
            run_grad(&ctx1, &f, f.H, g1);
            run_grad(&ctx, &f, f.H, g4);
            double wr = 0.0;
            for (int i = 0; i < 8; ++i) {
                const size_t len = (i < 6) ? n : ((i == 6) ? (size_t)f.H : (size_t)f.H * f.dh);
                const double r = rel_l2(g1[i], g4[i], len); if (r > wr) wr = r;
            }
            CHECK(wr == 0.0, "T2 small fixture 1T == 4T bit-identical");
            free(b1); free(b4); fix_free(&f);
        }
        kerna_ctx_free(&ctx1);
        kerna_ctx_free(&ctx);

        /* ---- T3: directional derivative vs independent f64 reference ---- */
        {
            KernaCtx cx; kerna_ctx_init(&cx, (size_t)1 << 24);
            kerna_pool_destroy(cx.pool); cx.pool = NULL; cx.threads = 1;
            static const int tT[4] = {4, 4, 5, 4};
            static const int tH[4] = {2, 2, 2, 1};
            static const int tdh[4] = {8, 12, 16, 32};   /* 12 = scalar-fallback path */
            double worst_abs = 0.0, worst_rel = 0.0;
            for (int fi = 0; fi < (quick ? 2 : 4); ++fi) {
                Fix f; fix_alloc(&f, tT[fi], tH[fi], tdh[fi]); fix_fill(&f);
                const size_t n = (size_t)f.T * f.D;
                float *g[8];
                float *buf = (float *)calloc((size_t)6 * n + (size_t)f.H + (size_t)f.H * f.dh, 4);
                for (int i = 0; i < 6; ++i) g[i] = buf + (size_t)i * n;
                g[6] = buf + (size_t)6 * n; g[7] = g[6] + f.H;
                run_grad(&cx, &f, f.H, g);
                /* everything below is float64: base inputs widened, h=1e-5
                 * central differences on the independent double forward so the
                 * finite difference itself is exact to ~1e-10. */
                const size_t np = (size_t)6 * n + (size_t)f.H + (size_t)f.H * f.dh;
                double *base = (double *)malloc(np * sizeof(double));
                double *dofs = (double *)malloc(np * sizeof(double));
                double *pp = (double *)malloc(np * sizeof(double));
                double *pm = (double *)malloc(np * sizeof(double));
                const double *basep[8];
                const double *dofp[8];
                size_t pos = 0;
                const float *srcp[6] = {f.q, f.k, f.v, f.eb, f.ww, f.wd};
                for (int i = 0; i < 6; ++i) {
                    for (size_t k = 0; k < n; ++k) base[pos + k] = (double)srcp[i][k];
                    basep[i] = base + pos; pos += n;
                }
                for (int i = 0; i < f.H; ++i) base[pos + i] = (double)f.th[i];
                basep[6] = base + pos; pos += f.H;
                for (int i = 0; i < f.H * f.dh; ++i) base[pos + i] = (double)f.u[i];
                basep[7] = base + pos;
                /* random unit-ish direction, global step h = 1e-5 */
                const double hstep = 1.0e-5;
                for (size_t k = 0; k < np; ++k) dofs[k] = hstep * (2.0 * urand() - 1.0);
                pos = 0;
                for (int i = 0; i < 8; ++i) {
                    dofp[i] = dofs + pos;
                    pos += (i < 6) ? n : ((i == 6) ? (size_t)f.H : (size_t)f.H * f.dh);
                }
                for (size_t k = 0; k < np; ++k) { pp[k] = base[k] + dofs[k]; pm[k] = base[k] - dofs[k]; }
                double *outp = (double *)malloc(n * sizeof(double));
                double *outm = (double *)malloc(n * sizeof(double));
                const size_t off6 = (size_t)6 * n;
                ref_cfdn_f64(outp, pp, pp + n, pp + 2 * n, pp + 3 * n, pp + 4 * n, pp + 5 * n,
                             pp + off6, pp + off6 + f.H, f.T, f.H, f.dh);
                ref_cfdn_f64(outm, pm, pm + n, pm + 2 * n, pm + 3 * n, pm + 4 * n, pm + 5 * n,
                             pm + off6, pm + off6 + f.H, f.T, f.H, f.dh);
                double Lp = 0.0, Lm = 0.0;
                for (size_t k = 0; k < n; ++k) { Lp += (double)f.dy[k] * outp[k]; Lm += (double)f.dy[k] * outm[k]; }
                const double num = 0.5 * (Lp - Lm);   /* central difference: dofs already include h */
                double ana = 0.0;
                for (int i = 0; i < 8; ++i) {
                    const size_t len = (i < 6) ? n : ((i == 6) ? (size_t)f.H : (size_t)f.H * f.dh);
                    for (size_t k = 0; k < len; ++k) ana += (double)g[i][k] * dofp[i][k];
                }
                const double dif = fabs(num - ana);
                const double rel = dif / fmax(1.0e-12, fmax(fabs(num), fabs(ana)));
                if (dif > worst_abs) worst_abs = dif;
                if (rel > worst_rel) worst_rel = rel;
                printf("V136G_DIR fi=%d dh=%d num=%.6e ana=%.6e dif=%.3e rel=%.3e\n", fi, f.dh, num, ana, dif, rel);
                CHECK(dif <= 2.0e-3 && rel <= 2.0e-4, "T3 directional derivative matches f64 finite difference");
                free(outp); free(outm); free(pp); free(pm); free(dofs); free(base);
                (void)basep;
                free(buf); fix_free(&f);
            }
            printf("V136G_DIR_MAX_ABS_ERR=%.3e V136G_DIR_MAX_REL_ERR=%.3e\n", worst_abs, worst_rel);
            kerna_ctx_free(&cx);
        }
    }

    /* ---- T4: in-process grad benchmark (1T medians; + 4T pool arm) ------ */
    if (!quick) {
        KernaCtx ctx; kerna_ctx_init(&ctx, (size_t)1 << 24);
        kerna_pool_destroy(ctx.pool); ctx.pool = NULL; ctx.threads = 1;
        static const int bT[6] = {64, 256, 64, 64, 64, 16};
        static const int bH[6] = {4, 4, 2, 2, 1, 2};
        static const int bdh[6] = {16, 16, 32, 48, 64, 12};   /* dh=12 scalar fallback */
        const int reps = 15;
        for (int arm = 0; arm < 6; ++arm) {
            Fix f; fix_alloc(&f, bT[arm], bH[arm], bdh[arm]); fix_fill(&f);
            const size_t n = (size_t)f.T * f.D;
            float *buf = (float *)calloc((size_t)6 * n + f.H + f.H * f.dh, 4);
            float *g[8];
            for (int i = 0; i < 6; ++i) g[i] = buf + (size_t)i * n;
            g[6] = buf + (size_t)6 * n; g[7] = g[6] + f.H;
            for (int w = 0; w < 3; ++w) run_grad(&ctx, &f, f.H, g);
            double us[64];
            for (int r = 0; r < reps; ++r) {
                const double t0 = now_us();
                run_grad(&ctx, &f, f.H, g);
                us[r] = now_us() - t0;
            }
            printf("V136G_BENCH arm=dh%d_T%d_H%d median_us=%.2f\n",
                   bdh[arm], bT[arm], bH[arm], median_d(us, reps));
            free(buf); fix_free(&f);
        }
        /* 4T pool arm vs 1T on T=256,H=4,dh=16 */
        {
            Fix f; fix_alloc(&f, 256, 4, 16); fix_fill(&f);
            const size_t n = (size_t)f.T * f.D;
            float *buf4 = (float *)calloc((size_t)6 * n + f.H + f.H * f.dh, 4);
            float *g4[8];
            for (int i = 0; i < 6; ++i) g4[i] = buf4 + (size_t)i * n;
            g4[6] = buf4 + (size_t)6 * n; g4[7] = g4[6] + f.H;
            /* 1T via ctx */
            double u1[64], u4[64];
            for (int w = 0; w < 2; ++w) run_grad(&ctx, &f, f.H, g4);
            for (int r = 0; r < reps; ++r) {
                const double t0 = now_us();
                run_grad(&ctx, &f, f.H, g4);
                u1[r] = now_us() - t0;
            }
            KernaCtx ctx4; kerna_ctx_init(&ctx4, (size_t)1 << 24);
            ctx4.threads = 4;
            for (int w = 0; w < 2; ++w) run_grad(&ctx4, &f, f.H, g4);
            for (int r = 0; r < reps; ++r) {
                const double t0 = now_us();
                run_grad(&ctx4, &f, f.H, g4);
                u4[r] = now_us() - t0;
            }
            const double m1 = median_d(u1, reps), m4 = median_d(u4, reps);
            printf("V136G_BENCH arm=dh16_T256_H4_pool median_us_1t=%.2f median_us_4t=%.2f speedup=%.2f\n",
                   m1, m4, m1 / m4);
            kerna_ctx_free(&ctx4);
            free(buf4); fix_free(&f);
        }
        kerna_ctx_free(&ctx);
    }

    printf("V136G_TESTS=%d\nV136G_FAILS=%d\n", g_tests, g_fails);
    printf("%s\n", g_fails == 0 ? "V136G_GRAD_TESTS_PASS" : "V136G_GRAD_TESTS_FAIL");
    return g_fails ? 1 : 0;
}
