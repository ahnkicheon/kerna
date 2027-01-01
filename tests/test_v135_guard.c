/* v1.35.0 test + measurement: cfdn_scan FP64 underflow error-bound guard
 * (runtime/kerna.h, v1.33.0-style bound guard + conditional FP64 fallback).
 *
 * Modes (KERNA_GDN_FP64, shared with the GDN guard): "0" pure FP32 |
 * "auto" FP32 + underflow bound guard (default) | "eager" FP64 for every
 * underflow-flagged chunk | "1" whole scan in FP64 (accuracy baseline).
 *
 *   T1  ordinary fast/slow decay fixtures (lam = 5, 10, 20 fast; 0.05, 0.2
 *       slow) on cfdn_scan at dh 16/32/48/64: gated == pure FP32 bit-for-bit
 *       (0 differing bytes, 0 FP64 triggers), rel L2 vs the float64 paper
 *       recurrence <= 2e-5 (expected ~1e-7).
 *   T2  adversarial long-tail fixture: the context vector m decays by
 *       fr = 1 - c^2 beta / kappa every token while the matrix rows decay by
 *       a; after ~700 tokens the raw readout falls into the float32
 *       subnormal range and pure FP32 flushes the tail rows to 0 (T=1024,
 *       tail=300, theta=10, eb=20, ww=0 -> tail ww=-60, wd=-20, v=0 tail).
 *       The gated arm restores the tail rows (window-row max rel vs float64
 *       ref) with selective triggers, the always-FP64 arm matches too, and
 *       the eager arm triggers every flagged chunk.  Run for dh 16/32/48/64
 *       (AVX-512) and dh=16 scalar (KERNA_SIMD=scalar path).
 *   T3  env modes / statistics: default env is auto; "0" gates off (no
 *       stats); "1" counts always_chunks == chunks; reset_stats works.
 *   T4  trigger statistics on ordinary fixtures (dh16 T=64 H=4): fast decay
 *       auto 0 % triggers / flagged all; eager triggers 100 % of chunks;
 *       slow decay 0 flagged in both.
 *   T5  determinism (rerun byte-identical), NaN mask parity gated vs pure
 *       FP32 (NaN gate logit and NaN q), partial trailing chunk (T=20).
 *   T6  benchmark (1 thread, median of 15): ordinary fast (lam=10, dh16,
 *       T=256) and adversarial (dh16 T=1024) x modes 0/auto/eager/always:
 *       microseconds, trigger %, always/gated speedup, gated overhead.
 *   T7  memory: arena_peak() identical across all guard modes (guard state
 *       copy uses the lazy thread-local scratch; FP64 path is a transient
 *       heap block); chunk buffer byte count reported.
 *
 * Prints V135_TESTS=<n> V135_FAILS=<n>, V135_* keys and
 * V135_GUARD_TESTS_PASS.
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

static uint32_t rng_state = 0x5EED1350u;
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
static double dsig_clamped_theta(double x) {
    if (x > 88.0) x = 88.0;
    if (x < -88.0) x = -88.0;
    return 1.0 / (1.0 + exp(-x));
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
static int all_finite(const float *a, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        uint32_t u;
        memcpy(&u, a + i, 4);
        if ((u & 0x7f800000u) == 0x7f800000u) return 0;
    }
    return 1;
}

/* float64 CFDN reference (paper recurrence, clamped theta like the FP32
 * kernel's sigmoid clamp) */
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
            const double rho = dsig_clamped_theta((double)theta[h]) / 8.0;
            const double sr = sqrt(1.0 - rho), cs = sqrt(rho);
            double uu = 0.0, mu2 = 0.0;
            for (int i = 0; i < dh; ++i) uu += (double)u[(size_t)h * dh + i] * (double)u[(size_t)h * dh + i];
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
            double aqd = 0.0;
            for (int i = 0; i < dh; ++i) {
                qh[i] = (double)q[base + i] / nq;
                kh[i] = (double)k[base + i] / nk;
                b[i] = dsig((double)eb[base + i]);
                a[i] = dsig((double)wd[base + i]);
                w[i] = dsig((double)ww[base + i]);
                beta += b[i];
                km += kh[i] * mu[i];
                qd[i] = qh[i] - mu[i];
                adr[i] = sr * (kh[i] - mu[i]);
                aqd += adr[i] * qd[i];
            }
            beta /= (double)dh;
            const double kappa = 1.0 + (1.0 - rho) * (mu2 - 2.0 * km);
            (void)aqd;
            for (int i = 0; i < dh; ++i)
                for (int j = 0; j < dh; ++j) {
                    Sbar[i * dh + j] = a[i] * Sh[i * dh + j];
                    Sh[i * dh + j] = Sbar[i * dh + j];
                }
            for (int j = 0; j < dh; ++j) {
                pred[j] = 0.0;
                for (int i = 0; i < dh; ++i) pred[j] += b[i] * adr[i] * Sh[i * dh + j];
                wv[j] = w[j] * (double)v[base + j];
                delta[j] = wv[j] - pred[j] - cs * beta * mh[j];
            }
            for (int j = 0; j < dh; ++j) mh[j] = mh[j] + (cs / kappa) * delta[j];
            for (int j = 0; j < dh; ++j)
                drem[j] = wv[j] - pred[j] - cs * beta * mh[j];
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

typedef struct {
    int T, H, dh, D;
    float *q, *k, *v, *eb, *ww, *wd, *th, *u;
    float *out;
} Fix;
static void fix_alloc(Fix *f, int T, int H, int dh) {
    memset(f, 0, sizeof(*f));
    f->T = T; f->H = H; f->dh = dh; f->D = H * dh;
    const size_t n = (size_t)T * f->D;
    f->q = xf(n); f->k = xf(n); f->v = xf(n);
    f->eb = xf(n); f->ww = xf(n); f->wd = xf(n);
    f->th = xf((size_t)H); f->u = xf((size_t)H * dh);
    f->out = xf(n);
}
static void fix_free(Fix *f) {
    free(f->q); free(f->k); free(f->v); free(f->eb); free(f->ww); free(f->wd);
    free(f->th); free(f->u); free(f->out);
}
static void run_cf(KernaCtx *ctx, Fix *f, float *out) {
    KernaTensor tq = mk(f->q, f->T, f->D), tk = mk(f->k, f->T, f->D), tv = mk(f->v, f->T, f->D);
    KernaTensor te = mk(f->eb, f->T, f->D), tw = mk(f->ww, f->T, f->D), td = mk(f->wd, f->T, f->D);
    KernaTensor tt = mk(f->th, f->H, 1), tu = mk(f->u, f->H, f->dh), to = mk(out, f->T, f->D);
    kerna_cfdn_scan(ctx, &to, &tq, &tk, &tv, &te, &tw, &td, &tt, &tu, f->H);
}
static void set_mode(int mode) {
    const char *e = mode == 0 ? "0" : (mode == 1 ? "auto" : (mode == 2 ? "1" : "eager"));
    setenv("KERNA_GDN_FP64", e, 1);
    kerna_gdn_fp64_reset_mode();
}
static void run_mode(KernaCtx *ctx, Fix *f, int mode, float *out, long long st[4]) {
    set_mode(mode);
    kerna_gdn_fp64_reset_stats();
    run_cf(ctx, f, out);
    for (int i = 0; i < 4; ++i) st[i] = kerna_gdn_fp64_stat(i);
}
static double now_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec * 1e-3;
}
static int cmp_dbl(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}
static float logit_of_lam(double lam) {
    if (lam > 40.0) return (float)(-lam);
    double a = exp(-lam);
    if (a >= 1.0) a = 1.0 - 1e-16;
    return (float)log(a / (1.0 - a));
}

/* ---- T1: ordinary fixtures, gated == pure FP32 and f64 parity ----------- */
static double g_t1_max_rel = 0.0, g_t1_max_rel_fp32 = 0.0;
static size_t g_t1_diff_bytes = 0;
static long long g_t1_triggers = 0, g_t1_chunks = 0, g_t1_flagged = 0;
static void t1_ordinary(KernaCtx *ctx, int dh, int H, int T, double lam) {
    Fix f;
    fix_alloc(&f, T, H, dh);
    rng_state = (uint32_t)(0x1100 + dh * 13 + (int)(lam * 100.0));
    const size_t n = (size_t)T * f.D;
    for (size_t i = 0; i < n; ++i) {
        f.q[i] = frand(-0.5, 0.5); f.k[i] = frand(-0.5, 0.5); f.v[i] = frand(-0.5, 0.5);
        f.eb[i] = frand(-0.5, 0.5); f.ww[i] = frand(-0.5, 0.5);
        f.wd[i] = logit_of_lam(lam);
    }
    for (int h = 0; h < H; ++h) {
        f.th[h] = frand(-2.0, 0.0);
        for (int i = 0; i < dh; ++i) f.u[(size_t)h * dh + i] = frand(-0.5, 0.5);
    }
    double *ref = xd(n);
    ref_cfdn_f64(ref, f.q, f.k, f.v, f.eb, f.ww, f.wd, f.th, f.u, T, H, dh);
    float *ofp32 = xf(n), *ogated = xf(n);
    long long st[4];
    run_mode(ctx, &f, 0, ofp32, st);
    run_mode(ctx, &f, 1, ogated, st);
    const long long trig = st[2], chunks = st[0], flagged = st[1];
    size_t db = cmp_bytes(ofp32, ogated, n);
    double rg = rel_l2_f32_vs_f64(ogated, ref, n);
    double rf = rel_l2_f32_vs_f64(ofp32, ref, n);
    if (rg > g_t1_max_rel) g_t1_max_rel = rg;
    if (rf > g_t1_max_rel_fp32) g_t1_max_rel_fp32 = rf;
    g_t1_diff_bytes += db;
    g_t1_triggers += trig;
    g_t1_chunks += chunks;
    g_t1_flagged += flagged;
    char nm[256];
    snprintf(nm, sizeof(nm), "T1 dh=%d T=%d lam=%.2f gated==FP32 bytes=%zu gated rel %.2e fp32 rel %.2e trig=%lld/%lld",
             dh, T, lam, db, rg, rf, trig, chunks);
    CHECK(db == 0, nm);
    CHECK(trig == 0, nm);
    CHECK(rg <= 2.0e-5 && rf <= 2.0e-5, nm);
    CHECK(all_finite(ogated, n), "T1 gated finite");
    free(ofp32); free(ogated); free(ref);
    fix_free(&f);
}

/* ---- T2: adversarial long-tail (m decay into the float32 floor) --------- */
#define V135_FLOAT_FLOOR 1.0e-43
static double tail_row_max_rel(const float *out, const double *ref, int T, int H, int dh,
                               int tail_start, int *bad_rows, int *window_rows) {
    const int D = H * dh;
    double mx = 0.0;
    int nb = 0, nw = 0;
    for (int t = tail_start; t < T; ++t) {
        double num = 0.0, den = 0.0;
        for (int j = 0; j < D; ++j) {
            double d = (double)out[(size_t)t * D + j] - ref[(size_t)t * D + j];
            num += d * d;
            den += ref[(size_t)t * D + j] * ref[(size_t)t * D + j];
        }
        if (sqrt(den) < V135_FLOAT_FLOOR) continue;
        ++nw;
        double rel = (den > 0.0) ? sqrt(num / den) : sqrt(num);
        if (rel > mx) mx = rel;
        if (rel > 1.0e-3) ++nb;
    }
    if (bad_rows) *bad_rows = nb;
    if (window_rows) *window_rows = nw;
    return mx;
}
static void fix_fill_adv(Fix *f, int seed, int tail) {
    rng_state = (uint32_t)seed;
    const size_t n = (size_t)f->T * f->D;
    for (size_t i = 0; i < n; ++i) {
        f->q[i] = frand(-0.5, 0.5); f->k[i] = frand(-0.5, 0.5); f->v[i] = frand(-0.5, 0.5);
        f->eb[i] = 20.0f; f->ww[i] = 0.0f; f->wd[i] = -20.0f;
    }
    for (int t = tail; t < f->T; ++t)
        for (int j = 0; j < f->D; ++j) {
            f->v[(size_t)t * f->D + j] = 0.0f;
            f->ww[(size_t)t * f->D + j] = -60.0f;
        }
    for (int h = 0; h < f->H; ++h) {
        f->th[h] = 10.0f;
        for (int i = 0; i < f->dh; ++i) f->u[(size_t)h * f->dh + i] = 0.0f;
    }
}
static double g_adv_max_gated = 0.0, g_adv_max_fp32 = 0.0;
static void t2_adversarial(KernaCtx *ctx, int dh, int H, int T, int tail, int scalar_mode) {
    Fix f;
    fix_alloc(&f, T, H, dh);
    fix_fill_adv(&f, 0x2200 + dh * 7 + scalar_mode, tail);
    const size_t n = (size_t)T * f.D;
    g_kerna_simd_mode = scalar_mode ? 0 : 1;
    double *ref = xd(n);
    ref_cfdn_f64(ref, f.q, f.k, f.v, f.eb, f.ww, f.wd, f.th, f.u, T, H, dh);
    float *ofp32 = xf(n), *ogated = xf(n), *oalways = xf(n), *oeager = xf(n);
    long long st[4];
    run_mode(ctx, &f, 0, ofp32, st);
    run_mode(ctx, &f, 1, ogated, st);
    const long long g_trig = st[2], g_chunks = st[0], g_flag = st[1];
    run_mode(ctx, &f, 2, oalways, st);
    const long long al_chunks = st[3];
    run_mode(ctx, &f, 3, oeager, st);
    const long long e_trig = st[2], e_flag = st[1];
    int bf = 0, bg = 0, ba = 0, bw = 0;
    double r_fp32 = tail_row_max_rel(ofp32, ref, T, H, dh, tail, &bf, &bw);
    double r_gated = tail_row_max_rel(ogated, ref, T, H, dh, tail, &bg, NULL);
    double r_always = tail_row_max_rel(oalways, ref, T, H, dh, tail, &ba, NULL);
    double r_eager = tail_row_max_rel(oeager, ref, T, H, dh, tail, NULL, NULL);
    double r_gated_all = rel_l2_f32_vs_f64(ogated, ref, n);
    if (r_gated > g_adv_max_gated) g_adv_max_gated = r_gated;
    if (r_fp32 > g_adv_max_fp32) g_adv_max_fp32 = r_fp32;
    char nm[320];
    snprintf(nm, sizeof(nm),
             "T2 adv %s dh=%d H=%d T=%d window=%d fp32=%.2e gated=%.2e always=%.2e eager=%.2e trig=%lld/%lld/%lld chunks=%lld flagged=%lld/%lld",
             scalar_mode ? "scalar" : "avx", dh, H, T, bw, r_fp32, r_gated, r_always, r_eager,
             g_trig, e_trig, al_chunks, g_chunks, g_flag, e_flag);
    CHECK(bw >= 100, nm);
    CHECK(r_fp32 >= 1.0e-2, nm);
    CHECK(r_fp32 >= 20.0 * r_gated, nm);
    CHECK(r_gated <= 5.0e-3, nm);
    CHECK(r_always <= 5.0e-3, nm);
    CHECK(r_eager <= 5.0e-3, nm);
    CHECK(g_trig >= 1, nm);
    CHECK(g_trig < g_chunks, nm);          /* selective: not every chunk recomputed */
    CHECK(e_trig == e_flag, nm);           /* eager: every flagged chunk recomputed */
    CHECK(r_gated_all <= 2.0e-5, nm);
    CHECK(all_finite(ogated, n) && all_finite(oalways, n), "T2 finite");
    printf("V135_ADV mode=%s dh=%d H=%d T=%d winrows=%d bad_fp32=%d bad_gated=%d maxrow_fp32=%.3e maxrow_gated=%.3e maxrow_always=%.3e maxrow_eager=%.3e gated_all_rel=%.3e trig_gated=%lld trig_eager=%lld chunks=%lld flagged=%lld eager_flagged=%lld always_chunks=%lld\n",
           scalar_mode ? "scalar" : "avx", dh, H, T, bw, bf, bg, r_fp32, r_gated, r_always, r_eager,
           r_gated_all, g_trig, e_trig, g_chunks, g_flag, e_flag, al_chunks);
    free(ofp32); free(ogated); free(oalways); free(oeager); free(ref);
    fix_free(&f);
    g_kerna_simd_mode = -1;
}

/* ---- T5: determinism, NaN mask, partial trailing chunk ------------------ */
static void t5_determinism_nan(KernaCtx *ctx) {
    int dh = 16, H = 4, T = 64;
    Fix f;
    fix_alloc(&f, T, H, dh);
    rng_state = 0x5500;
    const size_t n = (size_t)T * f.D;
    for (size_t i = 0; i < n; ++i) {
        f.q[i] = frand(-0.4, 0.4); f.k[i] = frand(-0.4, 0.4); f.v[i] = frand(-0.4, 0.4);
        f.eb[i] = frand(-1.0, 1.0); f.ww[i] = frand(-1.0, 1.0); f.wd[i] = frand(-1.0, 1.0);
    }
    for (int h = 0; h < H; ++h) { f.th[h] = frand(-2.0, 0.0); for (int i = 0; i < dh; ++i) f.u[(size_t)h * dh + i] = frand(-1.0, 1.0); }
    float *a = xf(n), *b = xf(n);
    long long st[4];
    run_mode(ctx, &f, 1, a, st);
    run_mode(ctx, &f, 1, b, st);
    CHECK(cmp_bytes(a, b, n) == 0, "T5 gated rerun byte-identical");
    /* NaN gate fixture: wd NaN at one channel of token 7 */
    f.wd[(size_t)7 * f.D + 3] = 0.0f / 0.0f;
    float *ofp = xf(n), *og = xf(n);
    run_mode(ctx, &f, 0, ofp, st);
    run_mode(ctx, &f, 1, og, st);
    int mism = 0;
    for (size_t i = 0; i < n; ++i) {
        uint32_t ua, ub2;
        memcpy(&ua, ofp + i, 4);
        memcpy(&ub2, og + i, 4);
        int na = (ua & 0x7f800000u) == 0x7f800000u && (ua & 0x007fffffu) != 0;
        int nb2 = (ub2 & 0x7f800000u) == 0x7f800000u && (ub2 & 0x007fffffu) != 0;
        if (na != nb2) ++mism;
    }
    CHECK(mism == 0, "T5 NaN gate mask gated == pure FP32");
    free(ofp); free(og);
    /* partial trailing chunk: T=20 (chunk 16 + 4) */
    Fix p;
    fix_alloc(&p, 20, H, dh);
    rng_state = 0x5501;
    const size_t pn = (size_t)20 * p.D;
    for (size_t i = 0; i < pn; ++i) {
        p.q[i] = frand(-0.4, 0.4); p.k[i] = frand(-0.4, 0.4); p.v[i] = frand(-0.4, 0.4);
        p.eb[i] = frand(-1.0, 1.0); p.ww[i] = frand(-1.0, 1.0); p.wd[i] = frand(-1.0, 1.0);
    }
    for (int h = 0; h < H; ++h) { p.th[h] = frand(-2.0, 0.0); for (int i = 0; i < dh; ++i) p.u[(size_t)h * dh + i] = frand(-1.0, 1.0); }
    float *pa = xf(pn), *pb = xf(pn);
    run_mode(ctx, &p, 0, pa, st);
    run_mode(ctx, &p, 1, pb, st);
    CHECK(cmp_bytes(pa, pb, pn) == 0, "T5 partial tail chunk gated == pure FP32");
    CHECK(all_finite(pb, pn), "T5 partial tail finite");
    free(a); free(b); free(pa); free(pb);
    fix_free(&f); fix_free(&p);
}

/* ---- T6: benchmark ------------------------------------------------------- */
typedef struct {
    double us_fp32, us_gated, us_eager, us_always;
    long long trig_gated, chunks, flagged;
    double rel_gated, rel_always;
    double x_always_gated, x_eager_gated, x_gated_fp32;
} BenchRow;

static double median_us(KernaCtx *ctx, Fix *f, int mode, int reps) {
    double t[64];
    if (reps > 64) reps = 64;
    set_mode(mode);
    for (int r = 0; r < 3; ++r) run_cf(ctx, f, f->out);
    for (int r = 0; r < reps; ++r) {
        double t0 = now_us();
        run_cf(ctx, f, f->out);
        t[r] = now_us() - t0;
    }
    qsort(t, reps, sizeof(double), cmp_dbl);
    return t[reps / 2];
}

static void run_bench(KernaCtx *ctx, const char *tag, Fix *f, const double *ref, int reps) {
    const size_t n = (size_t)f->T * f->D;
    float *og = xf(n), *oa = xf(n);
    long long st[4];
    BenchRow b;
    memset(&b, 0, sizeof(b));
    b.us_fp32 = median_us(ctx, f, 0, reps);
    b.us_gated = median_us(ctx, f, 1, reps);
    run_mode(ctx, f, 1, og, st);
    b.trig_gated = st[2]; b.chunks = st[0]; b.flagged = st[1];
    b.us_eager = median_us(ctx, f, 3, reps);
    b.us_always = median_us(ctx, f, 2, reps);
    run_mode(ctx, f, 2, oa, st);
    b.rel_gated = ref ? rel_l2_f32_vs_f64(og, ref, n) : 0.0;
    b.rel_always = ref ? rel_l2_f32_vs_f64(oa, ref, n) : 0.0;
    b.x_always_gated = b.us_always / b.us_gated;
    b.x_eager_gated = b.us_eager / b.us_gated;
    b.x_gated_fp32 = b.us_gated / b.us_fp32;
    printf("V135_BENCH tag=%s T=%d H=%d dh=%d us_fp32=%.2f us_gated=%.2f us_eager=%.2f us_always=%.2f trig_gated=%lld chunks=%lld flagged=%lld rel_gated=%.3e rel_always=%.3e x_always_gated=%.3f x_eager_gated=%.3f x_gated_fp32=%.3f\n",
           tag, f->T, f->H, f->dh, b.us_fp32, b.us_gated, b.us_eager, b.us_always,
           b.trig_gated, b.chunks, b.flagged, b.rel_gated, b.rel_always,
           b.x_always_gated, b.x_eager_gated, b.x_gated_fp32);
    CHECK(b.rel_gated <= 2.0e-5, "T6 gated rel <= 2e-5");
    CHECK(b.rel_always <= 2.0e-5, "T6 always rel <= 2e-5");
    free(og); free(oa);
}

int main(void) {
    KernaCtx ctx;
    kerna_ctx_init(&ctx, (size_t)1 << 24);
    /* 1-thread context for statistics/benchmarks */
    KernaCtx ctx1;
    kerna_ctx_init(&ctx1, (size_t)1 << 24);
    kerna_pool_destroy(ctx1.pool);
    ctx1.pool = NULL;
    ctx1.threads = 1;

    const int quick = getenv("V135_QUICK") != NULL;

    /* --- T1 ordinary fixtures --- */
    const double lams[5] = {5.0, 10.0, 20.0, 0.05, 0.2};
    const int dhs[4] = {16, 32, 48, 64};
    for (int di = 0; di < 4; ++di) {
        int dh = dhs[di];
        int H = (dh == 16) ? 4 : (dh == 64 ? 1 : 2);
        int T = (dh == 16) ? 64 : (dh == 32 ? 64 : 32);
        for (int li = 0; li < 5; ++li) t1_ordinary(&ctx1, dh, H, T, lams[li]);
    }
    printf("V135_T1_MAX_REL=%.3e\nV135_T1_MAX_REL_FP32=%.3e\nV135_T1_DIFF_BYTES=%zu\nV135_T1_TRIGGERS=%lld\nV135_T1_CHUNKS=%lld\nV135_T1_FLAGGED=%lld\n",
           g_t1_max_rel, g_t1_max_rel_fp32, g_t1_diff_bytes, g_t1_triggers, g_t1_chunks, g_t1_flagged);

    /* --- T2 adversarial long-tail fixtures (AVX-512 all dh + scalar dh16) --- */
    t2_adversarial(&ctx1, 16, 2, 1024, 300, 0);
    t2_adversarial(&ctx1, 32, 2, 1024, 300, 0);
    t2_adversarial(&ctx1, 48, 2, 1024, 300, 0);
    t2_adversarial(&ctx1, 64, 1, 1024, 300, 0);
    t2_adversarial(&ctx1, 16, 2, 1024, 300, 1);
    printf("V135_ADV_MAX_GATED=%.3e\nV135_ADV_MAX_FP32=%.3e\n", g_adv_max_gated, g_adv_max_fp32);

    /* --- T3 env / statistics API --- */
    unsetenv("KERNA_GDN_FP64"); kerna_gdn_fp64_reset_mode();
    CHECK(kerna_gdn_fp64_mode() == 1, "T3 default env is auto");
    set_mode(0);
    CHECK(kerna_gdn_fp64_mode() == 0, "T3 mode 0 parsed");
    set_mode(2);
    CHECK(kerna_gdn_fp64_mode() == 2, "T3 mode 1 (always) parsed");
    set_mode(3);
    CHECK(kerna_gdn_fp64_mode() == 3, "T3 mode eager parsed");
    set_mode(1);

    /* --- T4 trigger statistics on ordinary fixtures (dh16 T=64 H=4) --- */
    {
        int dh = 16, H = 4, T = 64;
        Fix f;
        fix_alloc(&f, T, H, dh);
        const size_t n = (size_t)T * f.D;
        rng_state = 0x4400;
        for (size_t i = 0; i < n; ++i) {
            f.q[i] = frand(-0.5, 0.5); f.k[i] = frand(-0.5, 0.5); f.v[i] = frand(-0.5, 0.5);
            f.eb[i] = frand(-0.5, 0.5); f.ww[i] = frand(-0.5, 0.5);
            f.wd[i] = logit_of_lam(20.0);
        }
        for (int h = 0; h < H; ++h) { f.th[h] = -0.5f; for (int i = 0; i < dh; ++i) f.u[(size_t)h * dh + i] = frand(-0.5, 0.5); }
        float *o = xf(n);
        long long st[4];
        run_mode(&ctx1, &f, 1, o, st);
        long long fast_auto_trig = st[2], fast_auto_chunks = st[0], fast_auto_flag = st[1];
        run_mode(&ctx1, &f, 3, o, st);
        long long fast_eager_trig = st[2], fast_eager_flag = st[1];
        CHECK(fast_auto_chunks > 0 && fast_auto_flag == fast_auto_chunks, "T4 fast ordinary: every chunk flagged");
        CHECK(fast_auto_trig == 0, "T4 fast ordinary: auto 0 triggers");
        CHECK(fast_eager_trig == fast_eager_flag, "T4 fast ordinary: eager triggers all flagged chunks");
        /* slow decay */
        for (size_t i = 0; i < n; ++i) f.wd[i] = logit_of_lam(0.2);
        run_mode(&ctx1, &f, 1, o, st);
        long long slow_auto_flag = st[1], slow_auto_trig = st[2], slow_auto_chunks = st[0];
        run_mode(&ctx1, &f, 3, o, st);
        long long slow_eager_flag = st[1], slow_eager_trig = st[2];
        CHECK(slow_auto_flag == 0, "T4 slow ordinary: 0 flagged (auto)");
        CHECK(slow_eager_flag == 0 && slow_eager_trig == 0, "T4 slow ordinary: 0 flagged/triggers (eager)");
        printf("V135_SUM_FAST_AUTO_TRIG=%lld V135_SUM_FAST_CHUNKS=%lld V135_SUM_FAST_FLAGGED=%lld V135_SUM_FAST_EAGER_TRIG=%lld V135_SUM_SLOW_AUTO_FLAGGED=%lld V135_SUM_SLOW_AUTO_TRIG=%lld V135_SUM_SLOW_CHUNKS=%lld V135_SUM_SLOW_EAGER_TRIG=%lld\n",
               fast_auto_trig, fast_auto_chunks, fast_auto_flag, fast_eager_trig,
               slow_auto_flag, slow_auto_trig, slow_auto_chunks, slow_eager_trig);
        free(o);
        fix_free(&f);
    }

    /* --- T5 determinism / NaN / partial chunk --- */
    t5_determinism_nan(&ctx1);

    /* --- T6 benchmark (1 thread, median of 15) --- */
    if (!quick) {
        const int reps = 15;
        /* ordinary fast decay lam=10: dh16 T=256 H=4, dh64 T=128 H=1 */
        for (int arm = 0; arm < 2; ++arm) {
            int dh = arm == 0 ? 16 : 64, H = arm == 0 ? 4 : 1, T = arm == 0 ? 256 : 128;
            Fix f;
            fix_alloc(&f, T, H, dh);
            rng_state = 0x6600 + arm;
            const size_t n = (size_t)T * f.D;
            for (size_t i = 0; i < n; ++i) {
                f.q[i] = frand(-0.5, 0.5); f.k[i] = frand(-0.5, 0.5); f.v[i] = frand(-0.5, 0.5);
                f.eb[i] = frand(-0.5, 0.5); f.ww[i] = frand(-0.5, 0.5);
                f.wd[i] = logit_of_lam(10.0);
            }
            for (int h = 0; h < H; ++h) { f.th[h] = -0.5f; for (int i = 0; i < dh; ++i) f.u[(size_t)h * dh + i] = frand(-0.5, 0.5); }
            double *ref = xd(n);
            ref_cfdn_f64(ref, f.q, f.k, f.v, f.eb, f.ww, f.wd, f.th, f.u, T, H, dh);
            run_bench(&ctx1, "fast10", &f, ref, reps);
            free(ref);
            fix_free(&f);
        }
        /* adversarial dh16 T=1024 H=2 */
        {
            Fix f;
            fix_alloc(&f, 1024, 2, 16);
            fix_fill_adv(&f, 0x6610, 300);
            const size_t n = (size_t)f.T * f.D;
            double *ref = xd(n);
            ref_cfdn_f64(ref, f.q, f.k, f.v, f.eb, f.ww, f.wd, f.th, f.u, f.T, f.H, f.dh);
            run_bench(&ctx1, "adversarial", &f, ref, reps);
            free(ref);
            fix_free(&f);
        }
    }

    /* --- T7 memory: arena untouched across all guard modes --- */
    {
        Fix f;
        fix_alloc(&f, 64, 4, 16);
        fix_fill_adv(&f, 0x7700, 32);
        size_t pk0 = ctx1.arena.peak, cap0 = ctx1.arena.cap;
        long long st[4];
        for (int m = 0; m <= 3; ++m) {
            set_mode(m);
            kerna_gdn_fp64_reset_stats();
            run_cf(&ctx1, &f, f.out);
        }
        size_t pk1 = ctx1.arena.peak, cap1 = ctx1.arena.cap;
        CHECK(pk1 == pk0 && cap1 == cap0, "T7 arena peak/cap unchanged across guard modes");
        printf("V135_ARENA peak0=%zu peak1=%zu cap=%zu\n", pk0, pk1, cap1);
        /* chunk buffer bytes (AVX dh16: 5 buffers [chunk*dh] f32 + 5 scalar arrays [chunk] f32) */
        const size_t dh16_buf = (size_t)KERNA_CFDN_CH16 * 16 * 5 * 4 + (size_t)KERNA_CFDN_CH16 * 5 * 4;
        const size_t wide_buf = (size_t)KERNA_CFDN_CHWIDE * 64 * 5 * 4 + (size_t)KERNA_CFDN_CHWIDE * 5 * 4;
        printf("V135_CHUNKBUF dh16=%zu dh64=%zu\n", dh16_buf, wide_buf);
        fix_free(&f);
    }

    set_mode(1);
    kerna_ctx_free(&ctx1);
    kerna_ctx_free(&ctx);
    printf("V135_TESTS=%d\nV135_FAILS=%d\n", g_tests, g_fails);
    printf("%s\n", g_fails == 0 ? "V135_GUARD_TESTS_PASS" : "V135_GUARD_TESTS_FAIL");
    return g_fails == 0 ? 0 : 1;
}
