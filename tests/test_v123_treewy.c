/* v1.23.0 regression test: TreeWY snapshot-free GDN tree verification
 * (runtime/kerna_treewy.h, included by runtime/kerna.h).
 *
 * TreeWY (hf/2608.20961) verifies the gated delta rule over a draft tree in
 * closed form: g_t = cumulative decay, (I + diag(b) G) U = R with G[t,i] =
 * (g_t/g_i)(k^_t.k^_i) [i strict ancestor of t], out_t = g_t S0^T q^_t +
 * sum_{i<=t} (g_t/g_i)(q^_t.k^_i) U_i, and commit(a) rebuilds the state at
 * the accepted node from U alone.  This runtime folds G rows on the fly by
 * walking parent[t] -> root (no O(N^2) G matrix, no per-node snapshots).
 *
 *   P1  TreeWY f32 (runtime kernel) vs float64 sequential per-node reference:
 *       rel L2 <= 1e-6 over binary_d5 / quad_d3 / chain32 / binary_d3 /
 *       forest15 x dh {8,16,32,48,64} (H=4, random non-zero state0).
 *   P2  TreeWY f64 kernel vs float64 sequential reference (<= 1e-6).
 *   P3  TreeWY f32 with zero state0 vs float64 reference (<= 1e-6).
 *   P4  v1.4.0 gdn_verify_tree (snapshot baseline) vs reference (control).
 *   P5  TreeWY f32 == gdn_verify_tree runtime baseline (<= 1e-6).
 *   P6  deep chain with tiny decay (alpha ~ 0.0067, g_31 ~ 1e-68): the f64
 *       cumulative decay keeps f32 TreeWY exact (float g would underflow).
 *   C1  commit(accepted node) f32 vs float64 sequential state (<= 1e-6),
 *       several accepted nodes incl. root and leaves, both state0 modes.
 *   C2  commit f64 vs float64 sequential state (<= 1e-6).
 *   G1  boundary guard N < dh*(dh-1): truth table at dh=8/16/32/48/64 and
 *       guard_max_N == dh*(dh-1)-1.
 *   G2  guarded dispatcher kerna_gdn_verify_tree_wy returns the path the env
 *       mode demands at every shape x dh and its output matches the reference
 *       (<= 1e-6).  v1.24.0 auto = guard && dh >= 32 && mean ancestor depth
 *       <= 20 (small dh and deep chain-like trees stay on the snapshot path);
 *       KERNA_TREEWY=1 -> TreeWY everywhere, =0 -> snapshot everywhere.
 *   G3  concrete v1.24.0 dispatch cases: dh=16 N=63 and chain32 dh=8/64 fall
 *       back to snapshot at auto; binary_d5 dh=32/64 and dh=8 N=63 (guard
 *       false) take their measured paths; only force-on overrides them.
 *   M1  exact byte accounting (binary_d5, H=4, dh=64): snapshot_all 4,128,768
 *       B vs TreeWY 131,040 B (U 64,512 + khat 64,512 + g 2,016) = 31.51x;
 *       the deleted full G matrix is 63,504 B (matches R16).
 *   M2  accounting ratios at dh=8/16/32/48/64 for binary_d5 (3.56x .. 29.0x)
 *       and scratch_bytes == treewy_total_B.
 *
 * Prints V123_TESTS=<n> V123_FAILS=<n> and V123_TESTS_PASS.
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

static uint32_t u32rand_state = 0x5EED1230u;
static uint32_t u32rand(void) {
    uint32_t s = u32rand_state;
    s ^= s << 13; s ^= s >> 17; s ^= s << 5;
    u32rand_state = s;
    return s;
}
static double urand(void) { return (double)(u32rand() >> 8) * (1.0 / 16777216.0); }

/* ------------------------------------------------------------------ */
/* trees (topological order, parent[t] < t)                           */
/* ------------------------------------------------------------------ */
#define MAXN 96
typedef struct { const char *name; int N; int par[MAXN]; } Shape;

static int build_bary(int *par, int depth, int branch) {
    int N = 1, front[MAXN], nf = 1;
    par[0] = -1; front[0] = 0;
    for (int lv = 0; lv < depth; ++lv) {
        int nxt[MAXN], nn = 0;
        for (int f = 0; f < nf; ++f)
            for (int b = 0; b < branch; ++b) {
                par[N] = front[f];
                nxt[nn++] = N++;
            }
        memcpy(front, nxt, sizeof(int) * (size_t)nn);
        nf = nn;
    }
    return N;
}

static int build_chain(int *par, int N) {
    par[0] = -1;
    for (int i = 1; i < N; ++i) par[i] = i - 1;
    return N;
}

static int build_forest15(int *par) {
    static const int p[15] = {-1, 0, 0, 1, 1, 2, 2, -1, 7, 7, 8, 8, 9, 9, 0};
    memcpy(par, p, sizeof(p));
    return 15;
}

static Shape g_shapes[] = {
    {"binary_d5", 0, {0}},
    {"quad_d3", 0, {0}},
    {"chain32", 0, {0}},
    {"binary_d3", 0, {0}},
    {"forest15", 0, {0}},
};

static void init_shapes(void) {
    g_shapes[0].N = build_bary(g_shapes[0].par, 5, 2);   /* 63 */
    g_shapes[1].N = build_bary(g_shapes[1].par, 3, 4);   /* 85 */
    g_shapes[2].N = build_chain(g_shapes[2].par, 32);    /* 32 */
    g_shapes[3].N = build_bary(g_shapes[3].par, 3, 2);   /* 15 */
    g_shapes[4].N = build_forest15(g_shapes[4].par);     /* 15, 2 roots */
}

/* ------------------------------------------------------------------ */
/* float64 sequential per-node reference (same node math as           */
/* gdn_verify_tree: per-head L2 norm, q/sqrt(dh), decay-before-pred,   */
/* RMSNorm output).  states (optional) = [N, H, dh*dh] double.        */
/* ------------------------------------------------------------------ */
static void ref_seq_f64(double *out, double *states, const float *q, const float *k,
                        const float *v, const float *wb, const float *wa,
                        const int *par, const float *s0, int N, int H, int dh) {
    const int D = H * dh, nn = dh * dh;
    const double inv_sqrt = 1.0 / sqrt((double)dh);
    double *own = NULL;
    if (states == NULL) {
        own = (double *)malloc(sizeof(double) * (size_t)N * (size_t)H * (size_t)nn);
        if (!own) { printf("OOM ref\n"); exit(2); }
        states = own;
    }
    double *S = (double *)malloc(sizeof(double) * (size_t)H * (size_t)nn);
    if (states != NULL && s0 != NULL) {
        for (int i = 0; i < H * nn; ++i) S[i] = (double)s0[i];
    } else {
        for (int i = 0; i < H * nn; ++i) S[i] = 0.0;
    }
    for (int t = 0; t < N; ++t) {
        int p = par[t];
        for (int h = 0; h < H; ++h) {
            const float *qr = q + (size_t)t * D + (size_t)h * dh;
            const float *kr = k + (size_t)t * D + (size_t)h * dh;
            const float *vr = v + (size_t)t * D + (size_t)h * dh;
            double qh[MAXN], kh[MAXN], u[MAXN], o[MAXN];
            double nq2 = 0.0, nk2 = 0.0;
            for (int d = 0; d < dh; ++d) { nq2 += (double)qr[d] * qr[d]; nk2 += (double)kr[d] * kr[d]; }
            double nq = sqrt(nq2), nk = sqrt(nk2);
            if (nq < (double)KERNA_GDN_L2_EPS) nq = (double)KERNA_GDN_L2_EPS;
            if (nk < (double)KERNA_GDN_L2_EPS) nk = (double)KERNA_GDN_L2_EPS;
            for (int d = 0; d < dh; ++d) {
                qh[d] = (double)qr[d] * inv_sqrt / nq;
                kh[d] = (double)kr[d] / nk;
            }
            double a = (double)kerna_sigmoidf(wa[(size_t)t * H + h]);
            double b = (double)kerna_sigmoidf(wb[(size_t)t * H + h]);
            double *Sh = S + (size_t)h * nn;
            if (p >= 0) {
                const double *Sp = states + ((size_t)p * H + (size_t)h) * nn;
                for (int i = 0; i < nn; ++i) Sh[i] = a * Sp[i];
            } else if (s0 != NULL) {
                for (int i = 0; i < nn; ++i) Sh[i] = a * (double)s0[(size_t)h * nn + i];
            } else {
                for (int i = 0; i < nn; ++i) Sh[i] = 0.0;
            }
            for (int j = 0; j < dh; ++j) {
                double pred = 0.0;
                for (int i = 0; i < dh; ++i) pred += Sh[i * dh + j] * kh[i];
                u[j] = b * ((double)vr[j] - pred);
            }
            for (int i = 0; i < dh; ++i)
                for (int j = 0; j < dh; ++j) Sh[i * dh + j] += kh[i] * u[j];
            double ms = 0.0;
            for (int j = 0; j < dh; ++j) {
                double s = 0.0;
                for (int i = 0; i < dh; ++i) s += Sh[i * dh + j] * qh[i];
                o[j] = s;
                ms += s * s;
            }
            ms = ms / (double)dh + (double)KERNA_RMS_EPS;
            double r = 1.0 / sqrt(ms);
            for (int j = 0; j < dh; ++j)
                out[(size_t)t * D + (size_t)h * dh + j] = o[j] * r;
            {
                double *Dst = states + ((size_t)t * H + (size_t)h) * nn;
                memcpy(Dst, Sh, sizeof(double) * (size_t)nn);
            }
        }
    }
    free(S);
    free(own);
}

static double rel_l2_d(const double *a, const double *b, size_t n) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double d = a[i] - b[i];
        num += d * d; den += b[i] * b[i];
    }
    return (den > 0.0) ? sqrt(num / den) : sqrt(num);
}
static double rel_l2_f(const float *a, const double *b, size_t n) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double d = (double)a[i] - b[i];
        num += d * d; den += b[i] * b[i];
    }
    return (den > 0.0) ? sqrt(num / den) : sqrt(num);
}

/* ------------------------------------------------------------------ */
/* fixtures                                                           */
/* ------------------------------------------------------------------ */
typedef struct {
    int N, H, dh;
    float *q, *k, *v, *wb, *wa, *par, *s0;
    KernaTensor tq, tk, tv, twb, twa, tpar, ts0;
} Fixture;

static KernaTensor mk(float *d, int rows, int cols) {
    KernaTensor t; t.d = d; t.rows = rows; t.cols = cols; t.size = rows * cols;
    return t;
}

static float *xalloc(size_t n) {
    float *p = (float *)malloc(sizeof(float) * (n ? n : 1));
    if (!p) { printf("OOM\n"); exit(2); }
    return p;
}

static void fixture_make(Fixture *fx, const Shape *sh, int H, int dh, uint32_t seed, int nonzero_s0) {
    memset(fx, 0, sizeof(*fx));
    int N = sh->N, D = H * dh, nn = dh * dh;
    fx->N = N; fx->H = H; fx->dh = dh;
    u32rand_state = seed | 1u;
    fx->q = xalloc((size_t)N * D);
    fx->k = xalloc((size_t)N * D);
    fx->v = xalloc((size_t)N * D);
    fx->wb = xalloc((size_t)N * H);
    fx->wa = xalloc((size_t)N * H);
    fx->par = xalloc((size_t)N);
    fx->s0 = xalloc((size_t)H * nn);
    for (int i = 0; i < N * D; ++i) {
        fx->q[i] = (float)(urand() * 2.0 - 1.0);
        fx->k[i] = (float)(urand() * 2.0 - 1.0);
        fx->v[i] = (float)((urand() * 2.0 - 1.0) * 0.5);
    }
    for (int i = 0; i < N * H; ++i) {
        fx->wa[i] = (float)(-1.0 + 3.0 * urand());   /* alpha 0.27..0.88 */
        fx->wb[i] = (float)(urand() * 4.0 - 2.0);    /* beta  0.12..0.88 */
    }
    for (int i = 0; i < N; ++i) fx->par[i] = (float)sh->par[i];
    for (int i = 0; i < H * nn; ++i)
        fx->s0[i] = nonzero_s0 ? (float)((urand() * 2.0 - 1.0) * 0.1) : 0.0f;
    fx->tq = mk(fx->q, N, D); fx->tk = mk(fx->k, N, D); fx->tv = mk(fx->v, N, D);
    fx->twb = mk(fx->wb, N, H); fx->twa = mk(fx->wa, N, H);
    fx->tpar = mk(fx->par, N, 1); fx->ts0 = mk(fx->s0, H, nn);
}

static void fixture_free(Fixture *fx) {
    free(fx->q); free(fx->k); free(fx->v); free(fx->wb); free(fx->wa);
    free(fx->par); free(fx->s0);
    memset(fx, 0, sizeof(*fx));
}

/* ------------------------------------------------------------------ */
/* P1-P5: parity over shapes x dh                                     */
/* ------------------------------------------------------------------ */
static void test_parity(const int *dhs, int ndh) {
    double max_f32 = 0.0, max_f64 = 0.0, max_s0 = 0.0, max_base = 0.0, max_f32_base = 0.0;
    const int H = 4;
    for (int si = 0; si < (int)(sizeof(g_shapes) / sizeof(g_shapes[0])); ++si) {
        const Shape *sh = &g_shapes[si];
        for (int di = 0; di < ndh; ++di) {
            int dh = dhs[di];
            Fixture fx;
            fixture_make(&fx, sh, H, dh, 0x123000u + (uint32_t)(si * 97 + di), 1);
            size_t nout = (size_t)fx.N * H * dh;
            double *ref = (double *)malloc(sizeof(double) * nout);
            ref_seq_f64(ref, NULL, fx.q, fx.k, fx.v, fx.wb, fx.wa, sh->par, fx.s0, fx.N, H, dh);

            /* f32 kernel */
            KernaTreeWYState st;
            kerna_treewy_state_init(&st, fx.N, H, dh);
            float *out32 = xalloc(nout);
            KernaTensor t32 = mk(out32, fx.N, H * dh);
            kerna_treewy_state_verify(&st, &t32, &fx.tq, &fx.tk, &fx.tv, &fx.twb, &fx.twa, &fx.tpar, &fx.ts0);
            double r32 = rel_l2_f(out32, ref, nout);
            if (r32 > max_f32) max_f32 = r32;

            /* f64 kernel */
            KernaTreeWYStateF64 st64;
            kerna_treewy_state64_init(&st64, fx.N, H, dh);
            double *out64 = (double *)malloc(sizeof(double) * nout);
            kerna_treewy_state64_verify(&st64, out64, &fx.tq, &fx.tk, &fx.tv, &fx.twb, &fx.twa, &fx.tpar, &fx.ts0);
            double r64 = rel_l2_d(out64, ref, nout);
            if (r64 > max_f64) max_f64 = r64;

            /* runtime baseline gdn_verify_tree (snapshot stack) */
            float *out_base = xalloc(nout);
            kerna_gdn_verify_tree(NULL, &((KernaTensor){out_base, fx.N, H * dh, fx.N * H * dh}),
                                  &fx.tq, &fx.tk, &fx.tv, &fx.twb, &fx.twa, &fx.tpar, &fx.ts0);
            double rbase = rel_l2_f(out_base, ref, nout);
            if (rbase > max_base) max_base = rbase;
            {
                double num = 0.0, den = 0.0;
                for (size_t i = 0; i < nout; ++i) {
                    double d = (double)out32[i] - (double)out_base[i];
                    num += d * d; den += (double)out_base[i] * out_base[i];
                }
                double rr = (den > 0.0) ? sqrt(num / den) : sqrt(num);
                if (rr > max_f32_base) max_f32_base = rr;
            }
            free(out32); free(out_base); free(out64); free(ref);
            kerna_treewy_state_free(&st);
            kerna_treewy_state64_free(&st64);
            fixture_free(&fx);

            /* zero state0 (new prefix) */
            fixture_make(&fx, sh, H, dh, 0x9E3700u + (uint32_t)(si * 97 + di), 0);
            ref = (double *)malloc(sizeof(double) * nout);
            ref_seq_f64(ref, NULL, fx.q, fx.k, fx.v, fx.wb, fx.wa, sh->par, NULL, fx.N, H, dh);
            kerna_treewy_state_init(&st, fx.N, H, dh);
            out32 = xalloc(nout);
            t32 = mk(out32, fx.N, H * dh);
            kerna_treewy_state_verify(&st, &t32, &fx.tq, &fx.tk, &fx.tv, &fx.twb, &fx.twa, &fx.tpar, &fx.ts0);
            double rz = rel_l2_f(out32, ref, nout);
            if (rz > max_s0) max_s0 = rz;
            free(out32); free(ref);
            kerna_treewy_state_free(&st);
            fixture_free(&fx);
        }
    }
    printf("V123_MAX_REL_F32=%.3e\n", max_f32);
    printf("V123_MAX_REL_F64=%.3e\n", max_f64);
    printf("V123_MAX_REL_ZERO_S0=%.3e\n", max_s0);
    printf("V123_MAX_REL_BASE=%.3e\n", max_base);
    printf("V123_MAX_REL_F32_VS_BASE=%.3e\n", max_f32_base);
    CHECK(max_f32 <= 1.0e-6, "P1 TreeWY f32 vs f64 sequential ref <= 1e-6 (5 shapes x 5 dh)");
    CHECK(max_f64 <= 1.0e-6, "P2 TreeWY f64 vs f64 sequential ref <= 1e-6");
    CHECK(max_s0 <= 1.0e-6, "P3 TreeWY f32 zero state0 vs f64 ref <= 1e-6");
    CHECK(max_base <= 1.0e-6, "P4 gdn_verify_tree snapshot baseline vs f64 ref <= 1e-6");
    CHECK(max_f32_base <= 1.0e-6, "P5 TreeWY f32 == gdn_verify_tree baseline <= 1e-6");
}

/* P6: deep chain with tiny decay (alpha ~ 0.0067 -> g_31 ~ 1e-68) */
static void test_tiny_decay(void) {
    const int N = 32, H = 4, dh = 16;
    Fixture fx;
    Shape ch = {"chain32", 32, {0}};
    build_chain(ch.par, N);
    fixture_make(&fx, &ch, H, dh, 0xDEEF01u, 1);
    for (int i = 0; i < N * H; ++i) fx.wa[i] = -5.0f;   /* alpha ~ 0.0067 */
    size_t nout = (size_t)N * H * dh;
    double *ref = (double *)malloc(sizeof(double) * nout);
    ref_seq_f64(ref, NULL, fx.q, fx.k, fx.v, fx.wb, fx.wa, ch.par, fx.s0, N, H, dh);
    KernaTreeWYState st;
    kerna_treewy_state_init(&st, N, H, dh);
    float *out32 = xalloc(nout);
    KernaTensor t32 = mk(out32, N, H * dh);
    kerna_treewy_state_verify(&st, &t32, &fx.tq, &fx.tk, &fx.tv, &fx.twb, &fx.twa, &fx.tpar, &fx.ts0);
    double r = rel_l2_f(out32, ref, nout);
    printf("V123_MAX_REL_TINY_DECAY=%.3e\n", r);
    CHECK(st.g[(size_t)31 * H] < 1.0e-60 && st.g[(size_t)31 * H] > 0.0,
          "P6 tiny-decay chain: g_31 ~ 1e-68 survives in f64 (float would underflow)");
    CHECK(r <= 1.0e-6, "P6 tiny-decay chain f32 TreeWY vs f64 ref <= 1e-6");
    free(out32); free(ref);
    kerna_treewy_state_free(&st);
    fixture_free(&fx);
}

/* ------------------------------------------------------------------ */
/* C1/C2: commit(accepted node) accuracy                             */
/* ------------------------------------------------------------------ */
static void test_commit(const int *dhs, int ndh) {
    double max_c32 = 0.0, max_c64 = 0.0;
    const int H = 4;
    for (int si = 0; si < (int)(sizeof(g_shapes) / sizeof(g_shapes[0])); ++si) {
        const Shape *sh = &g_shapes[si];
        for (int di = 0; di < ndh; ++di) {
            int dh = dhs[di];
            Fixture fx;
            fixture_make(&fx, sh, H, dh, 0xC00000u + (uint32_t)(si * 131 + di), 1);
            int nn = dh * dh;
            size_t nst = (size_t)fx.N * H * nn;
            double *ref_out = (double *)malloc(sizeof(double) * (size_t)fx.N * H * dh);
            double *states = (double *)malloc(sizeof(double) * nst);
            ref_seq_f64(ref_out, states, fx.q, fx.k, fx.v, fx.wb, fx.wa, sh->par, fx.s0, fx.N, H, dh);

            KernaTreeWYState st;
            KernaTreeWYStateF64 st64;
            kerna_treewy_state_init(&st, fx.N, H, dh);
            kerna_treewy_state64_init(&st64, fx.N, H, dh);
            float *out32 = xalloc((size_t)fx.N * H * dh);
            double *out64 = (double *)malloc(sizeof(double) * (size_t)fx.N * H * dh);
            KernaTensor t32 = mk(out32, fx.N, H * dh);
            kerna_treewy_state_verify(&st, &t32, &fx.tq, &fx.tk, &fx.tv, &fx.twb, &fx.twa, &fx.tpar, &fx.ts0);
            kerna_treewy_state64_verify(&st64, out64, &fx.tq, &fx.tk, &fx.tv, &fx.twb, &fx.twa, &fx.tpar, &fx.ts0);

            int nodes[3] = {fx.N - 1, fx.N / 2, 0};
            for (int k = 0; k < 3; ++k) {
                int a = nodes[k];
                float *Sc = xalloc((size_t)H * nn);
                kerna_treewy_state_commit(&st, &((KernaTensor){Sc, H, nn, H * nn}), &fx.tpar, &fx.ts0, a);
                const double *Sref = states + (size_t)a * H * nn;
                double num = 0.0, den = 0.0;
                for (size_t i = 0; i < (size_t)H * nn; ++i) {
                    double d = (double)Sc[i] - Sref[i];
                    num += d * d; den += Sref[i] * Sref[i];
                }
                double r = (den > 0.0) ? sqrt(num / den) : sqrt(num);
                if (r > max_c32) max_c32 = r;

                double *Sc64 = (double *)malloc(sizeof(double) * (size_t)H * nn);
                kerna_treewy_state64_commit(&st64, Sc64, &fx.tpar, &fx.ts0, a);
                double r64 = rel_l2_d(Sc64, Sref, (size_t)H * nn);
                if (r64 > max_c64) max_c64 = r64;
                free(Sc); free(Sc64);
            }
            /* zero state0 commit at the leaf (new prefix) */
            fixture_free(&fx);
            fixture_make(&fx, sh, H, dh, 0xC0FF00u + (uint32_t)(si * 131 + di), 0);
            ref_seq_f64(ref_out, states, fx.q, fx.k, fx.v, fx.wb, fx.wa, sh->par, NULL, fx.N, H, dh);
            kerna_treewy_state_init(&st, fx.N, H, dh);
            out32 = (float *)realloc(out32, sizeof(float) * (size_t)fx.N * H * dh);
            t32 = mk(out32, fx.N, H * dh);
            kerna_treewy_state_verify(&st, &t32, &fx.tq, &fx.tk, &fx.tv, &fx.twb, &fx.twa, &fx.tpar, &fx.ts0);
            float *Sc = xalloc((size_t)H * nn);
            kerna_treewy_state_commit(&st, &((KernaTensor){Sc, H, nn, H * nn}), &fx.tpar, &fx.ts0, fx.N - 1);
            {
                const double *Sref = states + (size_t)(fx.N - 1) * H * nn;
                double num = 0.0, den = 0.0;
                for (size_t i = 0; i < (size_t)H * nn; ++i) {
                    double d = (double)Sc[i] - Sref[i];
                    num += d * d; den += Sref[i] * Sref[i];
                }
                double r = (den > 0.0) ? sqrt(num / den) : sqrt(num);
                if (r > max_c32) max_c32 = r;
            }
            free(Sc); free(out32); free(out64); free(ref_out); free(states);
            kerna_treewy_state_free(&st);
            kerna_treewy_state64_free(&st64);
            fixture_free(&fx);
        }
    }
    printf("V123_MAX_COMMIT_F32=%.3e\n", max_c32);
    printf("V123_MAX_COMMIT_F64=%.3e\n", max_c64);
    CHECK(max_c32 <= 1.0e-6, "C1 commit f32 vs f64 sequential state <= 1e-6 (root/mid/leaf, state0 both)");
    CHECK(max_c64 <= 1.0e-6, "C2 commit f64 vs f64 sequential state <= 1e-6");
}

/* ------------------------------------------------------------------ */
/* G1-G3: boundary guard + guarded dispatcher                         */
/* ------------------------------------------------------------------ */
static void test_guard_and_dispatch(const int *dhs, int ndh) {
    int tbl_ok = 1, maxn_ok = 1;
    for (int di = 0; di < ndh; ++di) {
        int dh = dhs[di];
        int cut = dh * (dh - 1);
        if (!kerna_treewy_guard(cut - 1, dh)) tbl_ok = 0;
        if (kerna_treewy_guard(cut, dh)) tbl_ok = 0;
        if (kerna_treewy_guard(cut + 1, dh)) tbl_ok = 0;
        if (kerna_treewy_guard(1, dh) != (cut > 1 ? 1 : 0)) tbl_ok = 0;
        if (kerna_treewy_mem_accounting(63, 4, dh).guard_max_N != cut - 1) maxn_ok = 0;
    }
    CHECK(tbl_ok, "G1 guard truth table N < dh*(dh-1) at dh=8/16/32/48/64");
    CHECK(maxn_ok, "G1 guard_max_N == dh*(dh-1)-1");
    CHECK(!kerna_treewy_guard(63, 8) && kerna_treewy_guard(55, 8) && !kerna_treewy_guard(56, 8),
          "G1 dh=8: N=55 inside guard, N=56/63 outside (R16 crossover)");
    CHECK(kerna_treewy_guard(63, 16) && kerna_treewy_guard(85, 16) && kerna_treewy_guard(85, 32),
          "G1 dh=16 N=63/85 and dh=32 N=85 inside guard");

    /* dispatcher path + output at every shape x dh */
    int mode = kerna_treewy_mode();   /* 0 auto, 1 force treewy, 2 force snapshot, 3 legacy guard */
    int path_ok = 1;
    double worst = 0.0;
    const int H = 4;
    for (int si = 0; si < (int)(sizeof(g_shapes) / sizeof(g_shapes[0])); ++si) {
        const Shape *sh = &g_shapes[si];
        for (int di = 0; di < ndh; ++di) {
            int dh = dhs[di];
            /* v1.25.0 auto: memory guard && dh >= 8 && (max_depth <= 1 (star)
               || mean strict-ancestor depth <= dh-dependent cutoff).  The test
               computes the topology and cutoff itself, not via the runtime
               helper, so the rule is pinned here. */
            long sum_depth = 0;
            int max_depth = 0;
            for (int i = 0; i < sh->N; ++i) {
                int dep = 0;
                for (int q = sh->par[i]; q >= 0; q = sh->par[q]) ++dep;
                sum_depth += (long)dep;
                if (dep > max_depth) max_depth = dep;
            }
            int cut;
            if (dh == 8 || dh == 16) cut = 1;
            else if (dh == 32 || dh == 48 || dh == 64) cut = 15 + dh / 8;
            else if ((dh & 7) == 0) cut = (9 * dh) / 4 - 6;
            else cut = (7 * dh) / 4 - 4;
            int auto_path = (kerna_treewy_guard(sh->N, dh) && dh >= 8
                             && (max_depth <= 1 || sum_depth <= (long)sh->N * (long)cut)) ? 1 : 0;
            int expect = (mode == 1) ? 1 : (mode == 2 ? 0 : (mode == 3 ? (kerna_treewy_guard(sh->N, dh) ? 1 : 0) : auto_path));
            Fixture fx;
            fixture_make(&fx, sh, H, dh, 0xDA7A00u + (uint32_t)(si * 53 + di), 1);
            size_t nout = (size_t)sh->N * H * dh;
            double *ref = (double *)malloc(sizeof(double) * nout);
            ref_seq_f64(ref, NULL, fx.q, fx.k, fx.v, fx.wb, fx.wa, sh->par, fx.s0, sh->N, H, dh);
            float *out = xalloc(nout);
            KernaTensor tout = mk(out, sh->N, H * dh);
            int path = kerna_gdn_verify_tree_wy(NULL, &tout, &fx.tq, &fx.tk, &fx.tv,
                                                &fx.twb, &fx.twa, &fx.tpar, &fx.ts0);
            if (path != expect) {
                path_ok = 0;
                printf("  path mismatch shape=%s dh=%d got=%d expect=%d mode=%d\n",
                       sh->name, dh, path, expect, mode);
            }
            double r = rel_l2_f(out, ref, nout);
            if (r > worst) worst = r;
            free(out); free(ref);
            fixture_free(&fx);
        }
    }
    printf("V123_PATH_MODE=%d\n", mode);
    printf("V123_DISPATCH_MAX_REL=%.3e\n", worst);
    CHECK(path_ok, "G2 guarded dispatcher path matches env mode + guard at 25 shape x dh");
    CHECK(worst <= 1.0e-6, "G2 guarded dispatcher output vs f64 ref <= 1e-6");

    /* concrete v1.24.0 dispatch cases (path only depends on env + shape + topology) */
    CHECK((mode == 1) ? kerna_treewy_use(63, 8) == 1 : (kerna_treewy_use(63, 8) == 0),
          "G3 dh=8 N=63: snapshot at auto/off/guard, TreeWY only when forced");
    CHECK((mode == 1 || mode == 3) ? kerna_treewy_use(63, 16) == 1 : (kerna_treewy_use(63, 16) == 0),
          "G3 dh=16 N=63: snapshot at v1.24 auto (width gate); TreeWY when forced or legacy guard mode");
    CHECK((mode == 1 || mode == 3) ? kerna_treewy_use(32, 8) == 1 : (kerna_treewy_use(32, 8) == 0),
          "G3 dh=8 N=32 (chain32): snapshot at v1.24 auto (width gate); TreeWY when forced or legacy guard mode");
    CHECK((mode == 2) ? kerna_treewy_use(63, 32) == 0 : kerna_treewy_use(63, 32) == 1,
          "G3 dh=32 N=63 (binary_d5): TreeWY at auto (width gate passed; topology gate lives in decide)");
    {
        /* topology gate: chain32 (mean depth 15.5) passes, chain48 (23.5) fails */
        Shape ch32 = {"chain32", 32, {0}};
        Shape ch48 = {"chain48", 48, {0}};
        build_chain(ch32.par, 32);
        build_chain(ch48.par, 48);
        float pf32[MAXN], pf48[MAXN];
        for (int i = 0; i < 32; ++i) pf32[i] = (float)ch32.par[i];
        for (int i = 0; i < 48; ++i) pf48[i] = (float)ch48.par[i];
        int exp_ch32 = (mode == 1) ? 1 : (mode == 3 ? 1 : (mode == 2 ? 0 : 1));
        int exp_ch48 = (mode == 1) ? 1 : (mode == 3 ? 1 : 0);
        CHECK(kerna_treewy_decide(32, 64, pf32) == exp_ch32,
              "G3 chain32 dh=64: TreeWY at auto (mean depth 15.5 <= cutoff 23), snapshot when forced off");
        CHECK(kerna_treewy_decide(48, 64, pf48) == exp_ch48,
              "G3 chain48 dh=64: snapshot at auto (mean depth 23.5 > cutoff 23), TreeWY only when forced");
        CHECK(kerna_treewy_decide(48, 32, pf48) == exp_ch48,
              "G3 chain48 dh=32: snapshot at auto (topology gate)");
        KernaTreeWYTopo tp32 = kerna_treewy_topo(32, pf32);
        KernaTreeWYTopo tp48 = kerna_treewy_topo(48, pf48);
        CHECK(tp32.valid && tp32.sum_depth == 496L && tp32.max_depth == 31 && tp32.mean_depth > 15.49 && tp32.mean_depth < 15.51,
              "G3 topo stats chain32: sum 496, max 31, mean 15.5");
        CHECK(tp48.valid && tp48.sum_depth == 1128L && tp48.max_depth == 47 && tp48.mean_depth > 23.49 && tp48.mean_depth < 23.51,
              "G3 topo stats chain48: sum 1128, max 47, mean 23.5");
        CHECK(kerna_treewy_topo_ok(&tp32, 64) && !kerna_treewy_topo_ok(&tp48, 64) && !kerna_treewy_topo_ok(&tp32, 16),
              "G3 topo gate: chain32 ok at dh=64 / not at dh=16; chain48 not ok at dh=64");
    }
}

/* ------------------------------------------------------------------ */
/* M1/M2: exact memory accounting                                     */
/* ------------------------------------------------------------------ */
static void test_memory(void) {
    KernaTreeWYMem m = kerna_treewy_mem_accounting(63, 4, 64);
    CHECK(m.snapshot_all_B == 4128768u, "M1 binary_d5 dh=64 snapshot_all == 4,128,768 B");
    CHECK(m.U_B == 64512u && m.khat_B == 64512u && m.g_B == 2016u,
          "M1 U 64,512 + khat 64,512 + g 2,016 B");
    CHECK(m.treewy_total_B == 131040u, "M1 TreeWY total == 131,040 B (exact)");
    CHECK(m.fullG_extra_B == 63504u, "M1 deleted full G matrix == 63,504 B (R16 H*N^2*4)");
    CHECK(m.ratio_snapshot_over_treewy > 31.50 && m.ratio_snapshot_over_treewy < 31.52,
          "M1 snapshot_all / TreeWY == 31.51x at dh=64");
    CHECK(kerna_treewy_scratch_bytes(63, 4, 64, 0) == m.treewy_total_B,
          "M2 scratch_bytes(f32) == treewy_total_B");
    KernaTreeWYMem m8 = kerna_treewy_mem_accounting(63, 4, 8);
    KernaTreeWYMem m16 = kerna_treewy_mem_accounting(63, 4, 16);
    KernaTreeWYMem m32 = kerna_treewy_mem_accounting(63, 4, 32);
    KernaTreeWYMem m48 = kerna_treewy_mem_accounting(63, 4, 48);
    printf("V123_MEM_RATIO_D8=%.3f\n", m8.ratio_snapshot_over_treewy);
    printf("V123_MEM_RATIO_D16=%.3f\n", m16.ratio_snapshot_over_treewy);
    printf("V123_MEM_RATIO_D32=%.3f\n", m32.ratio_snapshot_over_treewy);
    printf("V123_MEM_RATIO_D64=%.3f\n", m.ratio_snapshot_over_treewy);
    CHECK(m8.treewy_total_B == 18144u && m8.ratio_snapshot_over_treewy > 3.55 && m8.ratio_snapshot_over_treewy < 3.56,
          "M2 dh=8 binary_d5: TreeWY 18,144 B vs snapshot 64,512 B = 3.56x (outside guard -> snapshot)");
    CHECK(m16.treewy_total_B == 34272u && m16.ratio_snapshot_over_treewy > 7.52 && m16.ratio_snapshot_over_treewy < 7.54,
          "M2 dh=16 binary_d5: 34,272 B vs 258,048 B = 7.53x");
    CHECK(m32.treewy_total_B == 66528u && m48.treewy_total_B == 98784u,
          "M2 dh=32 total 66,528 B, dh=48 total 98,784 B");
}

int main(void) {
    KernaCtx ctx;
    kerna_ctx_init(&ctx, 8u << 20);
    init_shapes();
    static const int dhs[5] = {8, 16, 32, 48, 64};
    test_parity(dhs, 5);
    test_tiny_decay();
    test_commit(dhs, 5);
    test_guard_and_dispatch(dhs, 5);
    test_memory();
    printf("V123_TESTS=%d\n", g_tests);
    printf("V123_FAILS=%d\n", g_fails);
    if (g_fails == 0) printf("V123_TESTS_PASS\n");
    kerna_ctx_free(&ctx);
    return g_fails == 0 ? 0 : 1;
}
