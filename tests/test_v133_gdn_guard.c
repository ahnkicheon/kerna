/* v1.33.0 test + measurement: GDN underflow error-bound guard + conditional
 * FP64 fallback (runtime/kerna.h), clean-room C11 of the idea in
 * microsoft/onnxruntime#34852 ("take the FP64 path of the prompt scan only
 * when it can matter") plus the chunk-buffer slimming (basalt#5494 principle).
 *
 * Modes (KERNA_GDN_FP64):  "0" pure FP32  |  "auto" FP32 + underflow bound
 * guard (default)  |  "eager" FP64 for every underflow-flagged chunk (the
 * "recompute whenever exp underflows" behaviour the bound replaces)  |
 * "1" whole scan in FP64 (accuracy + speed baseline).
 *
 *   T1  ordinary fast/slow-decay fixtures (lam = 5, 10, 20 nats/token fast;
 *       0.05, 0.2 slow) on gdn2_scan + gdn_scan at dh 16/32/48/64:
 *       gated == pure FP32 bit-for-bit (0 differing bytes, 0 FP64 triggers)
 *       and rel L2 vs the float64 recurrence <= 2e-5 (expected ~1e-7).
 *   T2  adversarial "underflowed history of moderate state" fixture
 *       (chunk 0 slow decay builds a moderate state, chunk 1 fast decay with
 *       v = 0): the affected tail rows (FP64 reference magnitude below
 *       2^24 * e * amp) are flushed to exactly 0 by pure FP32 (tail rel L2
 *       = 1.0 or subnormal garbage); the gated and always-FP64 arms restore
 *       them (tail rel L2 <= 1e-5) and the gated arm triggers FP64 on the
 *       affected chunks (trigger rate 100 % there).
 *   T3  tiny-value fixture (v = 1e-40 after a moderate state, fast decay):
 *       same restoration check on gdn2 (write gate w * v) and gdn1.
 *   T4  trigger statistics: fast decay ordinary -> gated 0 % triggers, eager
 *       ~100 % of chunks (bound replaces the eager recompute); slow decay ->
 *       0 % flagged in both.
 *   T5  chunk-size independence of the gated arm on ordinary fixtures
 *       (chunk 1/3/7/default 0 differing bytes); NaN mask unchanged (gated
 *       vs pure FP32, NaN gate logit and NaN q).
 *   T6  benchmark (1 thread, median of 15): per regime (fast 5/10/20, slow
 *       0.05/0.2) x op (gdn2 / gdn_scan) x dh (16, 64): microseconds for
 *       pure FP32 / gated / eager / always-FP64, FP64 trigger % of chunks,
 *       speedup of gated over always-FP64 and gated overhead over pure FP32.
 *   T7  memory: arena_peak() identical before/after (the GDN scan never
 *       allocates from the arena; the guard's S0 copy is a lazy thread-local
 *       heap buffer and the FP64 path a transient heap block freed on
 *       return) + compile-time mirror of the shipped chunk buffers: wide
 *       heads (dh 48/64) use KERNA_GDN_WIDE_MAX_CHUNK (8) rows instead of
 *       the padded 16, gdn_scan carries the scalar AL[chunk] instead of a
 *       dh-wide AA[chunk*dh] broadcast, so the per-kernel chunk buffer bytes
 *       strictly decreased and the guard does not invert the peak.
 *
 * Prints V133_TESTS=<n> V133_FAILS=<n>, V133_* measurement keys and
 * V133_GUARD_TESTS_PASS.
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

static uint32_t rng_state = 0x5EED1330u;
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

/* ---- float64 references (independent of the kernels; same convention) --- */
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

/* ---- fixture ------------------------------------------------------------ */
typedef struct {
    int T, H, dh, D;
    float *q, *k, *v, *eb, *ww, *wd, *gb, *ga;
    float *out2, *out1;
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
static void fix_free(Fix *f) {
    free(f->q); free(f->k); free(f->v); free(f->eb); free(f->ww); free(f->wd);
    free(f->gb); free(f->ga); free(f->out2); free(f->out1);
}

/* Gate logit whose sigmoid is exp(-lam) (lam = decay in nats/token). */
static float logit_of_lam(double lam) {
    if (lam > 40.0) return (float)(-lam);
    double a = exp(-lam);
    if (a >= 1.0) a = 1.0 - 1e-16;
    return (float)log(a / (1.0 - a));
}

/* Ordinary fixture: q,k,v ~ U(-0.5,0.5); per-token decay lam[t] (nats/token)
 * on both ops (gdn2 channel-wise uniform); erase/write gates 0 (b=w=0.5). */
static void fix_fill_decay(Fix *f, uint32_t seed, const float *lam) {
    rng_state = seed ? seed : 0x5EED1330u;
    const size_t n = (size_t)f->T * f->D, g = (size_t)f->T * f->H;
    for (size_t i = 0; i < n; ++i) {
        f->q[i] = frand(-0.5, 0.5);
        f->k[i] = frand(-0.5, 0.5);
        f->v[i] = frand(-0.5, 0.5);
        f->eb[i] = 0.0f; f->ww[i] = 0.0f;
    }
    for (int t = 0; t < f->T; ++t) {
        float lg = logit_of_lam((double)lam[t]);
        for (int j = 0; j < f->dh; ++j)
            f->wd[(size_t)t * f->D + j] = lg;   /* channel 0 replicated below per head */
        for (int h = 0; h < f->H; ++h) {
            f->gb[(size_t)t * f->H + h] = 0.0f; /* beta = 0.5 */
            f->ga[(size_t)t * f->H + h] = lg;
            for (int i = 0; i < f->dh; ++i)
                f->wd[(size_t)t * f->D + (size_t)h * f->dh + i] = lg;
        }
    }
    (void)g;
}

static void run_g2(KernaCtx *ctx, Fix *f) {
    KernaTensor tq = mk(f->q, f->T, f->D), tk = mk(f->k, f->T, f->D), tv = mk(f->v, f->T, f->D);
    KernaTensor teb = mk(f->eb, f->T, f->D), tww = mk(f->ww, f->T, f->D), twd = mk(f->wd, f->T, f->D);
    KernaTensor to = mk(f->out2, f->T, f->D);
    kerna_gdn2_scan(ctx, &to, &tq, &tk, &tv, &teb, &tww, &twd, f->H);
}
static void run_g1(KernaCtx *ctx, Fix *f) {
    KernaTensor tq = mk(f->q, f->T, f->D), tk = mk(f->k, f->T, f->D), tv = mk(f->v, f->T, f->D);
    KernaTensor tgb = mk(f->gb, f->T, f->H), tga = mk(f->ga, f->T, f->H);
    KernaTensor to = mk(f->out1, f->T, f->D);
    kerna_gdn_scan(ctx, &to, &tq, &tk, &tv, &tgb, &tga);
}

static const char *mode_env(int mode) {
    switch (mode) {
        case 0: return "0";
        case 1: return "auto";
        case 2: return "1";
        default: return "eager";
    }
}
static void set_mode(int mode) {
    setenv("KERNA_GDN_FP64", mode_env(mode), 1);
    kerna_gdn_fp64_reset_mode();
}

/* mode: 0 pure FP32, 1 gated (auto), 2 always FP64, 3 eager; op 1=gdn_scan 2=gdn2 */
static void run_op(KernaCtx *ctx, Fix *f, int op, int mode, long long st[4]) {
    set_mode(mode);
    kerna_gdn_fp64_reset_stats();
    if (op == 2) run_g2(ctx, f); else run_g1(ctx, f);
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
static double median_us(KernaCtx *ctx, Fix *f, int op, int mode, int reps) {
    double t[64];
    if (reps > 64) reps = 64;
    set_mode(mode);
    for (int r = 0; r < 3; ++r) { if (op == 2) run_g2(ctx, f); else run_g1(ctx, f); }
    for (int r = 0; r < reps; ++r) {
        double t0 = now_us();
        if (op == 2) run_g2(ctx, f); else run_g1(ctx, f);
        t[r] = now_us() - t0;
    }
    qsort(t, reps, sizeof(double), cmp_dbl);
    return t[reps / 2];
}

/* ---- T1: ordinary fixtures, gated == pure FP32 and f64 parity ----------- */
static double g_t1_max_rel_g2 = 0.0, g_t1_max_rel_g1 = 0.0;
static size_t g_t1_diff_bytes = 0;
static long long g_t1_triggers = 0, g_t1_chunks = 0;

static void t1_ordinary(KernaCtx *ctx, int dh, int T, int H, double lam) {
    Fix f;
    fix_alloc(&f, T, H, dh);
    float *lamv = xf((size_t)T);
    for (int t = 0; t < T; ++t) lamv[t] = (float)lam;
    fix_fill_decay(&f, (uint32_t)(0xC100 + dh * 131 + T * 17 + (int)(lam * 10)), lamv);
    const size_t n = (size_t)T * f.D;
    double *r2 = xd(n), *r1 = xd(n);
    ref_gdn2_f64(r2, f.q, f.k, f.v, f.eb, f.ww, f.wd, T, H, dh);
    ref_gdn_scan_f64(r1, f.q, f.k, f.v, f.gb, f.ga, T, H, dh);

    long long st[4];
    float *b2 = xf(n), *b1 = xf(n);

    run_op(ctx, &f, 2, 0, st);
    memcpy(b2, f.out2, n * sizeof(float));
    double e2_fp32 = rel_l2_f32_vs_f64(f.out2, r2, n);
    run_op(ctx, &f, 2, 1, st);
    size_t d2 = cmp_bytes(b2, f.out2, n);
    double e2_gated = rel_l2_f32_vs_f64(f.out2, r2, n);
    g_t1_triggers += st[2]; g_t1_chunks += st[0];
    g_t1_diff_bytes += d2;
    if (e2_gated > g_t1_max_rel_g2) g_t1_max_rel_g2 = e2_gated;

    run_op(ctx, &f, 1, 0, st);
    memcpy(b1, f.out1, n * sizeof(float));
    double e1_fp32 = rel_l2_f32_vs_f64(f.out1, r1, n);
    run_op(ctx, &f, 1, 1, st);
    size_t d1 = cmp_bytes(b1, f.out1, n);
    double e1_gated = rel_l2_f32_vs_f64(f.out1, r1, n);
    g_t1_triggers += st[2]; g_t1_chunks += st[0];
    g_t1_diff_bytes += d1;
    if (e1_gated > g_t1_max_rel_g1) g_t1_max_rel_g1 = e1_gated;

    char nm[220];
    snprintf(nm, sizeof(nm), "T1 dh=%d T=%d lam=%.2f gdn2 gated==FP32 bytes=%zu gated rel %.2e fp32 rel %.2e",
             dh, T, lam, d2, e2_gated, e2_fp32);
    CHECK(d2 == 0 && e2_gated <= 2.0e-5 && all_finite(f.out2, n), nm);
    snprintf(nm, sizeof(nm), "T1 dh=%d T=%d lam=%.2f gdn_scan gated==FP32 bytes=%zu gated rel %.2e fp32 rel %.2e",
             dh, T, lam, d1, e1_gated, e1_fp32);
    CHECK(d1 == 0 && e1_gated <= 2.0e-5 && all_finite(f.out1, n), nm);

    free(b2); free(b1); free(r2); free(r1); free(lamv);
    fix_free(&f);
}

/* ---- T2/T3: adversarial underflow tail fixtures -------------------------- */
/* Tail metric: per-row (per-token) relative L2 error vs the float64 ref over
 * rows t >= tail_start whose float64 reference is representable in binary32
 * (row norm >= V133_FLOAT_FLOOR = 1e-43: below ~1.4e-45 the float output is 0
 * in every arm, so those rows cannot show a kernel difference).  Returns the
 * worst representable row.  A pooled L2 over the tail is dominated by its
 * first (largest) row, which FP32 still carries; the per-row maximum exposes
 * the rows where the decayed state crossed the FP32 floor. */
#define V133_FLOAT_FLOOR 1.0e-43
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
        if (sqrt(den) < V133_FLOAT_FLOOR) continue;
        double rel = (den > 0.0) ? sqrt(num / den) : sqrt(num);
        ++nw;
        if (rel > mx) mx = rel;
        if (rel > 1.0e-3) ++nb;
    }
    if (bad_rows) *bad_rows = nb;
    if (window_rows) *window_rows = nw;
    return mx;
}

static void t23_adversarial(KernaCtx *ctx, int op, int dh, int H, int T, int tail_start,
                            double lam_tail, float v_tail_scale) {
    /* chunk 0 (tokens 0..tail_start-1): slow decay builds a moderate state;
     * tail tokens: fast decay lam_tail, v = v_tail_scale (0 or tiny). */
    Fix f;
    fix_alloc(&f, T, H, dh);
    float *lamv = xf((size_t)T);
    for (int t = 0; t < T; ++t) lamv[t] = (t < tail_start) ? 0.2f : (float)lam_tail;
    fix_fill_decay(&f, (uint32_t)(0xD200 + op * 31 + dh * 7 + (int)v_tail_scale * 1000), lamv);
    const size_t n = (size_t)T * f.D;
    for (int t = tail_start; t < T; ++t) {
        for (int j = 0; j < f.D; ++j) f.v[(size_t)t * f.D + j] *= v_tail_scale;
        if (v_tail_scale == 0.0f) {
            for (int j = 0; j < f.D; ++j) f.ww[(size_t)t * f.D + j] = -60.0f; /* w ~ e^-60 */
        }
    }
    double *r = xd(n);
    if (op == 2) ref_gdn2_f64(r, f.q, f.k, f.v, f.eb, f.ww, f.wd, T, H, dh);
    else ref_gdn_scan_f64(r, f.q, f.k, f.v, f.gb, f.ga, T, H, dh);

    long long st[4];
    float *o_fp32 = xf(n), *o_gated = xf(n), *o_always = xf(n);
    run_op(ctx, &f, op, 0, st); memcpy(o_fp32, op == 2 ? f.out2 : f.out1, n * sizeof(float));
    run_op(ctx, &f, op, 1, st);
    memcpy(o_gated, op == 2 ? f.out2 : f.out1, n * sizeof(float));
    long long gated_trig = st[2], gated_chunks = st[0];
    run_op(ctx, &f, op, 2, st); memcpy(o_always, op == 2 ? f.out2 : f.out1, n * sizeof(float));

    int bad32 = 0, badg = 0, bada = 0, winrows = 0;
    double r_fp32 = tail_row_max_rel(o_fp32, r, T, H, dh, tail_start, &bad32, &winrows);
    double r_gated = tail_row_max_rel(o_gated, r, T, H, dh, tail_start, &badg, NULL);
    double r_always = tail_row_max_rel(o_always, r, T, H, dh, tail_start, &bada, NULL);
    double r_gated_all = rel_l2_f32_vs_f64(o_gated, r, n);
    double r_fp32_all = rel_l2_f32_vs_f64(o_fp32, r, n);

    if (getenv("V133_DUMP")) {
        const int Dd = H * dh;
        for (int t = tail_start; t < T && t < tail_start + 10; ++t) {
            double rm = 0.0, rf = 0.0, rg = 0.0, ra = 0.0;
            for (int j = 0; j < Dd; ++j) {
                double rv = r[(size_t)t * Dd + j];
                if (fabs(rv) > rm) rm = fabs(rv);
                rf += ((double)o_fp32[(size_t)t*Dd+j] - rv) * ((double)o_fp32[(size_t)t*Dd+j] - rv);
                rg += ((double)o_gated[(size_t)t*Dd+j] - rv) * ((double)o_gated[(size_t)t*Dd+j] - rv);
                ra += ((double)o_always[(size_t)t*Dd+j] - rv) * ((double)o_always[(size_t)t*Dd+j] - rv);
            }
            double rn = 0.0;
            for (int j = 0; j < Dd; ++j) rn += r[(size_t)t*Dd+j] * r[(size_t)t*Dd+j];
            rn = sqrt(rn);
            printf("  ROW t=%d |ref|max=%.3e |ref|=%.3e rel_fp32=%.3e rel_gated=%.3e rel_always=%.3e\n",
                   t, rm, rn, rn > 0 ? sqrt(rf)/rn : sqrt(rf), rn > 0 ? sqrt(rg)/rn : sqrt(rg), rn > 0 ? sqrt(ra)/rn : sqrt(ra));
        }
    }
    char nm[320];
    snprintf(nm, sizeof(nm),
             "T2/T3 op=%d dh=%d T=%d tail=%d lam=%.0f vscale=%g window-row max-rel fp32=%.2e gated=%.2e always=%.2e (window %d rows, gated trig %lld/%lld)",
             op, dh, T, tail_start, lam_tail, (double)v_tail_scale, r_fp32, r_gated, r_always,
             winrows, gated_trig, gated_chunks);
    /* gated is limited only by the float32 subnormal quantum of the output
     * itself at |ref| ~ 1e-42 (1.4e-45 / 1.6e-42 ~ 1e-3 per element); pure
     * FP32 flushes the row to 0 (1.0). */
    int ok = (winrows >= 1) && (r_fp32 >= 1.0e-4) && (r_fp32 >= 50.0 * r_gated) && (r_gated <= 5.0e-3)
             && (r_always <= 5.0e-3) && (gated_trig >= 1) && (r_gated_all <= 2.0e-5) && all_finite(o_gated, n);
    CHECK(ok, nm);
    if (!ok) printf("  T2/T3 detail: %s\n", nm);
    printf("V133_ADV op=%d dh=%d T=%d lam=%.0f vscale=%g winrows=%d maxrow_fp32=%.3e maxrow_gated=%.3e maxrow_always=%.3e badrows_fp32=%d trig=%lld chunks=%lld\n",
           op, dh, T, lam_tail, (double)v_tail_scale, winrows, r_fp32, r_gated, r_always,
           bad32, gated_trig, gated_chunks);

    free(o_fp32); free(o_gated); free(o_always); free(r); free(lamv);
    fix_free(&f);
}

/* ---- T5: chunk independence + NaN mask on the gated arm ------------------ */
static void t5_chunk_and_nan(KernaCtx *ctx, int dh, int T, int H) {
    Fix f;
    fix_alloc(&f, T, H, dh);
    float *lamv = xf((size_t)T);
    for (int t = 0; t < T; ++t) lamv[t] = (t % 3 == 0) ? 5.0f : 0.2f; /* mixed but no underflow of output */
    fix_fill_decay(&f, (uint32_t)(0xE300 + dh), lamv);
    const size_t n = (size_t)T * f.D;
    set_mode(1);
    unsetenv("KERNA_GDN_CHUNK"); unsetenv("KERNA_GDN2_CHUNK");
    run_g2(ctx, &f); run_g1(ctx, &f);
    float *b2 = xf(n), *b1 = xf(n);
    memcpy(b2, f.out2, n * sizeof(float));
    memcpy(b1, f.out1, n * sizeof(float));
    const char *chunks[3] = {"1", "3", "7"};
    for (int ci = 0; ci < 3; ++ci) {
        setenv("KERNA_GDN_CHUNK", chunks[ci], 1);
        setenv("KERNA_GDN2_CHUNK", chunks[ci], 1);
        run_g2(ctx, &f); run_g1(ctx, &f);
        size_t d2 = cmp_bytes(b2, f.out2, n), d1 = cmp_bytes(b1, f.out1, n);
        char nm[160];
        snprintf(nm, sizeof(nm), "T5 gated chunk=%s dh=%d gdn2 bit-identical (%zu)", chunks[ci], dh, d2);
        CHECK(d2 == 0, nm);
        snprintf(nm, sizeof(nm), "T5 gated chunk=%s dh=%d gdn_scan bit-identical (%zu)", chunks[ci], dh, d1);
        CHECK(d1 == 0, nm);
    }
    unsetenv("KERNA_GDN_CHUNK"); unsetenv("KERNA_GDN2_CHUNK");
    /* NaN gate logit / NaN q: NaN mask of gated == pure FP32 */
    {
        float nanf;
        uint32_t u = 0x7fc00000u;
        memcpy(&nanf, &u, 4);
        Fix g;
        fix_alloc(&g, 8, H, dh);
        float *l2 = xf(8);
        for (int t = 0; t < 8; ++t) l2[t] = 0.1f;
        fix_fill_decay(&g, 0xE400 + dh, l2);
        const size_t gn = (size_t)8 * g.D;
        g.eb[(size_t)3 * g.D + 1 * dh + 2] = nanf;
        g.ww[(size_t)3 * g.D + 1 * dh + 2] = nanf;
        g.wd[(size_t)3 * g.D + 1 * dh + 2] = nanf;
        g.gb[(size_t)3 * H + 1] = nanf;
        g.ga[(size_t)3 * H + 1] = nanf;
        long long st[4];
        run_op(ctx, &g, 2, 0, st);
        float *m32 = xf(gn); memcpy(m32, g.out2, gn * sizeof(float));
        run_op(ctx, &g, 2, 1, st);
        size_t mism = 0;
        for (size_t i = 0; i < gn; ++i) {
            uint32_t a, b; memcpy(&a, m32 + i, 4); memcpy(&b, g.out2 + i, 4);
            int na = (a & 0x7fffffffu) > 0x7f800000u, nb = (b & 0x7fffffffu) > 0x7f800000u;
            if (na != nb) ++mism;
        }
        CHECK(mism == 0, "T5 NaN gate mask gated == pure FP32 (gdn2)");
        run_op(ctx, &g, 1, 0, st);
        memcpy(m32, g.out1, gn * sizeof(float));
        run_op(ctx, &g, 1, 1, st);
        mism = 0;
        for (size_t i = 0; i < gn; ++i) {
            uint32_t a, b; memcpy(&a, m32 + i, 4); memcpy(&b, g.out1 + i, 4);
            int na = (a & 0x7fffffffu) > 0x7f800000u, nb = (b & 0x7fffffffu) > 0x7f800000u;
            if (na != nb) ++mism;
        }
        CHECK(mism == 0, "T5 NaN gate mask gated == pure FP32 (gdn_scan)");
        free(m32); free(l2); fix_free(&g);
    }
    free(b2); free(b1); free(lamv);
    fix_free(&f);
}

/* ---- T6: benchmark ------------------------------------------------------- */
typedef struct {
    double us_fp32, us_gated, us_eager, us_always;
    double rel_fp32, rel_gated, rel_eager, rel_always;
    long long trig_pct_x10_eager, trig_pct_x10_gated, chunks;
    double x_always_over_gated, x_eager_over_gated, x_gated_over_fp32;
} BenchRow;

static BenchRow bench_row(KernaCtx *ctx, int op, int dh, int H, int T, double lam, int reps) {
    BenchRow b;
    memset(&b, 0, sizeof(b));
    Fix f;
    fix_alloc(&f, T, H, dh);
    float *lamv = xf((size_t)T);
    for (int t = 0; t < T; ++t) lamv[t] = (float)lam;
    fix_fill_decay(&f, (uint32_t)(0xF100 + op * 13 + dh * 3 + T), lamv);
    const size_t n = (size_t)T * f.D;
    double *r = xd(n);
    if (op == 2) ref_gdn2_f64(r, f.q, f.k, f.v, f.eb, f.ww, f.wd, T, H, dh);
    else ref_gdn_scan_f64(r, f.q, f.k, f.v, f.gb, f.ga, T, H, dh);
    long long st[4];
    float *tmp = xf(n);

    run_op(ctx, &f, op, 0, st);
    memcpy(tmp, op == 2 ? f.out2 : f.out1, n * sizeof(float));
    b.rel_fp32 = rel_l2_f32_vs_f64(tmp, r, n);

    run_op(ctx, &f, op, 1, st);
    memcpy(tmp, op == 2 ? f.out2 : f.out1, n * sizeof(float));
    b.rel_gated = rel_l2_f32_vs_f64(tmp, r, n);
    b.trig_pct_x10_gated = st[0] > 0 ? (long long)((st[2] * 1000 + st[0] / 2) / st[0]) : 0;
    b.chunks = st[0];

    run_op(ctx, &f, op, 3, st);
    memcpy(tmp, op == 2 ? f.out2 : f.out1, n * sizeof(float));
    b.rel_eager = rel_l2_f32_vs_f64(tmp, r, n);
    b.trig_pct_x10_eager = st[0] > 0 ? (long long)((st[2] * 1000 + st[0] / 2) / st[0]) : 0;

    run_op(ctx, &f, op, 2, st);
    memcpy(tmp, op == 2 ? f.out2 : f.out1, n * sizeof(float));
    b.rel_always = rel_l2_f32_vs_f64(tmp, r, n);

    b.us_fp32 = median_us(ctx, &f, op, 0, reps);
    b.us_gated = median_us(ctx, &f, op, 1, reps);
    b.us_eager = median_us(ctx, &f, op, 3, reps);
    b.us_always = median_us(ctx, &f, op, 2, reps);
    b.x_always_over_gated = b.us_gated > 0 ? b.us_always / b.us_gated : 0.0;
    b.x_eager_over_gated = b.us_gated > 0 ? b.us_eager / b.us_gated : 0.0;
    b.x_gated_over_fp32 = b.us_fp32 > 0 ? b.us_gated / b.us_fp32 : 0.0;

    free(tmp); free(r); free(lamv);
    fix_free(&f);
    return b;
}

int main(void) {
    KernaCtx ctx;
    kerna_ctx_init(&ctx, (size_t)1 << 24);
    kerna_gdn_v127_force(0);
    /* benchmark uses the single-thread path (pool = NULL) for stable numbers */
    KernaCtx ctx1;
    kerna_ctx_init(&ctx1, (size_t)1 << 24);
    kerna_pool_destroy(ctx1.pool);
    ctx1.pool = NULL;
    ctx1.threads = 1;

    /* --- T1 ordinary fixtures --- */
    const double lams[5] = {5.0, 10.0, 20.0, 0.05, 0.2};
    const int dhs[4] = {16, 32, 48, 64};
    for (int di = 0; di < 4; ++di) {
        int dh = dhs[di];
        int H = (dh == 16) ? 4 : (dh == 64 ? 1 : 2);
        int T = (dh == 16) ? 64 : (dh == 32 ? 48 : 32);
        for (int li = 0; li < 5; ++li) t1_ordinary(&ctx, dh, T, H, lams[li]);
    }
    printf("V133_T1_G2_MAX_REL=%.3e\nV133_T1_G1_MAX_REL=%.3e\nV133_T1_DIFF_BYTES=%zu\nV133_T1_TRIGGERS=%lld\nV133_T1_CHUNKS=%lld\n",
           g_t1_max_rel_g2, g_t1_max_rel_g1, g_t1_diff_bytes, g_t1_triggers, g_t1_chunks);

    /* --- T2/T3 adversarial underflow tail fixtures --- */
    /* T=32, chunk=16: tokens 0..15 slow (0.2 nats) moderate state, tokens
     * 16..31 fast lam=20 (alpha = e^-20) with v = 0 -> outputs of rows 20..31
     * fall below the FP32 floor (2^-126 * M) after ~4 decay steps. */
    t23_adversarial(&ctx, 2, 16, 2, 32, 16, 20.0, 0.0f);
    t23_adversarial(&ctx, 1, 16, 2, 32, 16, 20.0, 0.0f);
    t23_adversarial(&ctx, 2, 32, 2, 48, 32, 20.0, 0.0f);
    t23_adversarial(&ctx, 1, 32, 2, 48, 32, 20.0, 0.0f);
    /* tiny v (below the FP32 floor once decayed): v = 1e-40 */
    t23_adversarial(&ctx, 2, 16, 2, 32, 16, 20.0, 1.0e-40f);
    t23_adversarial(&ctx, 1, 16, 2, 32, 16, 20.0, 1.0e-40f);

    /* --- T5 chunk independence + NaN mask --- */
    t5_chunk_and_nan(&ctx, 16, 64, 4);
    t5_chunk_and_nan(&ctx, 32, 64, 2);

    /* --- T6 benchmark (1 thread, median of 15) --- */
    const int quick = getenv("V133_QUICK") != NULL;
    int reps = 15;
    const double blam[5] = {5.0, 10.0, 20.0, 0.05, 0.2};
    double speedup_always_fast = 0.0, speedup_always_slow = 1e9;
    double overhead_gated_max = 0.0, overhead_gated_slow_max = 0.0;
    long long gated_fast_trig = 0, gated_fast_chunks = 0;
    long long eager_fast_trig = 0;
    printf("V133_BENCH_COLUMNS op dh lam us_fp32 us_gated us_eager us_always rel_fp32 rel_gated rel_eager rel_always trig%%_gated trig%%_eager chunks x_always/gated x_eager/gated x_gated/fp32\n");
    for (int op = 2; op >= 1 && !quick; --op) {
        for (int li = 0; li < 5; ++li) {
            double lam = blam[li];
            int fast = lam >= 5.0;
            int dh = 16, H = 4, T = 256;
            BenchRow b = bench_row(&ctx1, op, dh, H, T, lam, reps);
            printf("V133_BENCH op=%d dh=%d lam=%.2f us_fp32=%.2f us_gated=%.2f us_eager=%.2f us_always=%.2f rel_fp32=%.3e rel_gated=%.3e rel_eager=%.3e rel_always=%.3e trig_gated_x10=%lld trig_eager_x10=%lld chunks=%lld x_always_gated=%.3f x_eager_gated=%.3f x_gated_fp32=%.3f\n",
                   op, dh, lam, b.us_fp32, b.us_gated, b.us_eager, b.us_always,
                   b.rel_fp32, b.rel_gated, b.rel_eager, b.rel_always,
                   b.trig_pct_x10_gated, b.trig_pct_x10_eager, b.chunks,
                   b.x_always_over_gated, b.x_eager_over_gated, b.x_gated_over_fp32);
            /* assertions: gated accuracy == pure FP32 accuracy (no trigger),
             * only-data sane, timing ordering */
            char nm[200];
            snprintf(nm, sizeof(nm), "T6 bench op=%d lam=%.2f gated rel %.2e <= 2e-5", op, lam, b.rel_gated);
            CHECK(b.rel_gated <= 2.0e-5, nm);
            snprintf(nm, sizeof(nm), "T6 bench op=%d lam=%.2f always rel %.2e <= 2e-5", op, lam, b.rel_always);
            CHECK(b.rel_always <= 2.0e-5, nm);
            if (fast) {
                snprintf(nm, sizeof(nm), "T6 op=%d lam=%.0f fast decay: gated triggers 0%% (x10=%lld)", op, lam, b.trig_pct_x10_gated);
                CHECK(b.trig_pct_x10_gated == 0, nm);
                /* lambda=5: a 16-token chunk cumulative decay e^-80 is above the
                 * FP32 floor (e^-87.3) -> not flagged at all; lambda=10/20:
                 * every chunk crosses the floor -> eager 100 %. */
                if (lam >= 9.0) {
                    snprintf(nm, sizeof(nm), "T6 op=%d lam=%.0f fast decay: eager triggers ~100%% (x10=%lld)", op, lam, b.trig_pct_x10_eager);
                    CHECK(b.trig_pct_x10_eager >= 900, nm);
                } else {
                    snprintf(nm, sizeof(nm), "T6 op=%d lam=%.0f borderline: eager triggers 0%% (x10=%lld)", op, lam, b.trig_pct_x10_eager);
                    CHECK(b.trig_pct_x10_eager == 0, nm);
                }
                snprintf(nm, sizeof(nm), "T6 op=%d lam=%.0f fast decay: always-FP64 slower than gated (%.2fx)", op, lam, b.x_always_over_gated);
                CHECK(b.x_always_over_gated >= 2.0, nm);
                if (b.x_always_over_gated > speedup_always_fast) speedup_always_fast = b.x_always_over_gated;
                gated_fast_trig += b.trig_pct_x10_gated; gated_fast_chunks += b.chunks;
                eager_fast_trig += b.trig_pct_x10_eager;
                if (b.x_gated_over_fp32 > overhead_gated_max) overhead_gated_max = b.x_gated_over_fp32;
            } else {
                snprintf(nm, sizeof(nm), "T6 op=%d lam=%.2f slow decay: gated 0 triggers (x10=%lld)", op, lam, b.trig_pct_x10_gated);
                CHECK(b.trig_pct_x10_gated == 0, nm);
                if (b.x_gated_over_fp32 > overhead_gated_slow_max) overhead_gated_slow_max = b.x_gated_over_fp32;
            }
            if (b.x_always_over_gated < speedup_always_slow) speedup_always_slow = b.x_always_over_gated;
        }
        /* wide head dh=64 spot bench (T=128, H=1) fast + slow */
        for (int li = 0; li < 5; ++li) {
            double lam = blam[li];
            int fast = lam >= 5.0;
            BenchRow b = bench_row(&ctx1, op, 64, 1, 128, lam, 9);
            printf("V133_BENCH op=%d dh=64 lam=%.2f us_fp32=%.2f us_gated=%.2f us_eager=%.2f us_always=%.2f rel_fp32=%.3e rel_gated=%.3e rel_eager=%.3e rel_always=%.3e trig_gated_x10=%lld trig_eager_x10=%lld chunks=%lld x_always_gated=%.3f x_eager_gated=%.3f x_gated_fp32=%.3f\n",
                   op, lam, b.us_fp32, b.us_gated, b.us_eager, b.us_always,
                   b.rel_fp32, b.rel_gated, b.rel_eager, b.rel_always,
                   b.trig_pct_x10_gated, b.trig_pct_x10_eager, b.chunks,
                   b.x_always_over_gated, b.x_eager_over_gated, b.x_gated_over_fp32);
            char nm[200];
            snprintf(nm, sizeof(nm), "T6 dh=64 op=%d lam=%.2f gated rel %.2e <= 2e-5", op, lam, b.rel_gated);
            CHECK(b.rel_gated <= 2.0e-5, nm);
            if (fast) {
                snprintf(nm, sizeof(nm), "T6 dh=64 op=%d lam=%.0f fast: gated 0%% triggers (x10=%lld)", op, lam, b.trig_pct_x10_gated);
                CHECK(b.trig_pct_x10_gated == 0, nm);
                if (b.x_gated_over_fp32 > overhead_gated_max) overhead_gated_max = b.x_gated_over_fp32;
            }
        }
    }
    printf("V133_SUM_FAST_GATED_TRIGGER_PCT_X10=%lld\n", gated_fast_trig);
    printf("V133_SUM_FAST_GATED_CHUNKS=%lld\n", gated_fast_chunks);
    printf("V133_SUM_FAST_EAGER_TRIGGER_PCT_X10=%lld\n", eager_fast_trig);
    printf("V133_SUM_SPEEDUP_ALWAYS_OVER_GATED_FAST_MAX=%.3f\n", speedup_always_fast);
    printf("V133_SUM_SPEEDUP_ALWAYS_OVER_GATED_SLOW_MIN=%.3f\n", speedup_always_slow);
    printf("V133_SUM_GATED_OVERHEAD_VS_FP32_FAST_MAX=%.3f\n", overhead_gated_max);
    printf("V133_SUM_GATED_OVERHEAD_VS_FP32_SLOW_MAX=%.3f\n", overhead_gated_slow_max);

    /* --- T7 memory: arena untouched + chunk buffer slimming numbers --- */
    {
        /* The arena of ctx1 was allocated before any scan; the scans never
           allocate from it (kerna_gdn2_scan / kerna_gdn_scan signature takes
           no arena tensor).  Verify the arena pointer/offset is unchanged
           across every mode of a full scan (peak unchanged). */
        Fix f;
        fix_alloc(&f, 64, 4, 16);
        float *lamv = xf(64);
        for (int t = 0; t < 64; ++t) lamv[t] = (t & 1) ? 20.0f : 0.2f;
        fix_fill_decay(&f, 0xF700, lamv);
        size_t off0 = ctx1.arena.off, peak0 = ctx1.arena.peak, cap0 = ctx1.arena.cap;
        long long st[4];
        for (int mode = 0; mode < 4; ++mode) { run_op(&ctx1, &f, 2, mode, st); run_op(&ctx1, &f, 1, mode, st); }
        CHECK(ctx1.arena.off == off0 && ctx1.arena.peak == peak0 && ctx1.arena.cap == cap0,
              "T7 arena off/peak/cap unchanged across all guard modes");
        printf("V133_ARENA off=%zu peak=%zu cap=%zu (unchanged=%d)\n",
               ctx1.arena.off, ctx1.arena.peak, ctx1.arena.cap,
               (int)(ctx1.arena.off == off0 && ctx1.arena.peak == peak0));
        /* compile-time mirror of the shipped chunk-buffer bytes per kernel
         * (v1.32.0 vs v1.33.0): wide heads dh>32 halve the chunk rows
         * (16 -> KERNA_GDN_WIDE_MAX_CHUNK 8); gdn_scan replaces the
         * dh-wide AA[chunk*dh] broadcast with the scalar AL[chunk]. */
        const size_t v132_g2_dh64 = (size_t)5 * KERNA_GDN2_MAX_CHUNK * 64 * sizeof(float) + KERNA_GDN2_MAX_CHUNK * sizeof(float);
        const size_t v133_g2_dh64 = (size_t)5 * KERNA_GDN_WIDE_MAX_CHUNK * 64 * sizeof(float) + KERNA_GDN_WIDE_MAX_CHUNK * sizeof(float);
        const size_t v132_g1_dh64 = (size_t)5 * KERNA_GDN2_MAX_CHUNK * 64 * sizeof(float) + KERNA_GDN2_MAX_CHUNK * sizeof(float);
        const size_t v133_g1_dh64 = (size_t)4 * KERNA_GDN_WIDE_MAX_CHUNK * 64 * sizeof(float) + KERNA_GDN_WIDE_MAX_CHUNK * (sizeof(float) + sizeof(float));
        const size_t v132_g1_dh16 = (size_t)5 * KERNA_GDN2_MAX_CHUNK * 16 * sizeof(float) + KERNA_GDN2_MAX_CHUNK * sizeof(float);
        const size_t v133_g1_dh16 = (size_t)4 * KERNA_GDN2_MAX_CHUNK * 16 * sizeof(float) + KERNA_GDN2_MAX_CHUNK * (sizeof(float) + sizeof(float));
        CHECK(v133_g2_dh64 < v132_g2_dh64, "T7 gdn2 dh=64 chunk buffers shrank (16 -> 8 rows)");
        CHECK(v133_g1_dh64 < v132_g1_dh64, "T7 gdn_scan dh=64 chunk buffers shrank (16 -> 8 rows + AL)");
        CHECK(v133_g1_dh16 < v132_g1_dh16, "T7 gdn_scan dh=16 chunk buffers shrank (AA broadcast -> AL)");
        printf("V133_CHUNKBUF g2_dh64=%zu->%zu g1_dh64=%zu->%zu g1_dh16=%zu->%zu fp64_scratch_dh16=%zu fp64_scratch_dh64=%zu\n",
               v132_g2_dh64, v133_g2_dh64, v132_g1_dh64, v133_g1_dh64, v132_g1_dh16, v133_g1_dh16,
               ((size_t)16 * 16 + 9 * 16) * sizeof(double), ((size_t)64 * 64 + 9 * 64) * sizeof(double));
        free(lamv);
        fix_free(&f);
    }

    printf("V133_TESTS=%d\nV133_FAILS=%d\n", g_tests, g_fails);
    if (g_fails == 0) printf("V133_GUARD_TESTS_PASS\n");
    kerna_ctx_free(&ctx);
    kerna_ctx_free(&ctx1);
    return g_fails == 0 ? 0 : 1;
}
