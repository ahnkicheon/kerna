/* v1.24.0 regression test: TreeWY dh x topology auto dispatch +
 * AVX-512 f32 runtime kernel (runtime/kerna_treewy.h).
 * (Updated for the v1.25.0 dispatch: the pinned rule below is now the
 * dh-dependent cutoff + star rule; the v1.24 check set is otherwise intact.)
 *
 * v1.23.0 auto only had the memory-derived guard N < dh*(dh-1), which let
 * dh=8/16 trees and chains take TreeWY although the v1.4.0 snapshot-stack
 * gdn_verify_tree was faster there.  v1.24.0 adds the topology stats
 * (mean strict-ancestor depth from parents[]), the latency dispatch
 *      auto = guard(N,dh) && dh >= 32 && mean_ancestor_depth <= 20
 * (KERNA_TREEWY=1 forces TreeWY, =0 forces snapshot, =guard restores the
 * v1.23.0 guard-only auto rule), and an AVX-512 f32 verify/commit kernel
 * (chunk-outer f64 zmm accumulators, fused ancestor walk).
 *
 *   T1  topology stats (O(N)): exact sum_depth/max_depth/mean_depth/nroots
 *       for chain32, chain48, binary_d5, quad_d3, binary_d3, forest15,
 *       star32, ladder48; invalid parents[] (non-integer, p >= i) rejected.
 *   T2  decision table (auto): dh=8/16 -> snapshot at every shape; dh=32/48/64
 *       -> TreeWY for binary_d3/binary_d5/quad_d3/forest15/chain32 (mean depth
 *       15.5 <= 20) and snapshot for chain48/chain64 (mean 23.5/31.5 > 20);
 *       memory guard boundary N = dh*(dh-1) at dh=32/64; N > 1024 topology
 *       uses the heap path (chain2000).
 *   T3  env modes: KERNA_TREEWY=1 -> TreeWY always, =0 -> snapshot always,
 *       =guard -> v1.23.0 guard-only rule.
 *   T4  dispatcher end-to-end at every shape x dh: returned path == decide(),
 *       output vs f64 sequential reference <= 1e-6, and the chosen path's
 *       output is bit-identical to the direct call of that kernel
 *       (memcmp) with TreeWY <-> snapshot numeric equivalence <= 1e-6.
 *   T5  AVX-512 f32 verify kernel vs the scalar f32 template (called
 *       directly): rel L2 <= 1e-6 for dh=8/16/32/48/64 x 5 shapes and the
 *       f32 state (U/khat/g) agrees; zero state0 as well.
 *   T6  AVX-512 f32 commit vs scalar commit template at root/mid/leaf.
 *
 * Prints V124_TESTS=<n> V124_FAILS=<n> and V124_TESTS_PASS.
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

static uint32_t u32rand_state = 0x5EED1240u;
static uint32_t u32rand(void) {
    uint32_t s = u32rand_state;
    s ^= s << 13; s ^= s >> 17; s ^= s << 5;
    u32rand_state = s;
    return s;
}
static double urand(void) { return (double)(u32rand() >> 8) * (1.0 / 16777216.0); }

#define MAXN 128
typedef struct { const char *name; int N; int par[MAXN]; } Shape;

static int build_bary(int *par, int depth, int branch) {
    int N = 1, front[MAXN], nf = 1;
    par[0] = -1; front[0] = 0;
    for (int lv = 0; lv < depth; ++lv) {
        int nxt[MAXN], nn = 0;
        for (int f = 0; f < nf; ++f)
            for (int b = 0; b < branch; ++b) { par[N] = front[f]; nxt[nn++] = N++; }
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
static int build_star(int *par, int N) {
    par[0] = -1;
    for (int i = 1; i < N; ++i) par[i] = 0;
    return N;
}
static int build_ladder(int *par, int N) {          /* spine N/2, leaf on each spine node */
    int h = N / 2;
    build_chain(par, h);
    for (int i = 0; i < N - h; ++i) par[h + i] = i;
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
    {"chain48", 0, {0}},
    {"chain64", 0, {0}},
    {"star32", 0, {0}},
    {"ladder48", 0, {0}},
};
#define NSHAPES ((int)(sizeof(g_shapes) / sizeof(g_shapes[0])))

static void init_shapes(void) {
    g_shapes[0].N = build_bary(g_shapes[0].par, 5, 2);   /* 63 */
    g_shapes[1].N = build_bary(g_shapes[1].par, 3, 4);   /* 85 */
    g_shapes[2].N = build_chain(g_shapes[2].par, 32);    /* 32 */
    g_shapes[3].N = build_bary(g_shapes[3].par, 3, 2);   /* 15 */
    g_shapes[4].N = build_forest15(g_shapes[4].par);     /* 15, 2 roots */
    g_shapes[5].N = build_chain(g_shapes[5].par, 48);    /* 48 */
    g_shapes[6].N = build_chain(g_shapes[6].par, 64);    /* 64 */
    g_shapes[7].N = build_star(g_shapes[7].par, 32);     /* 32 */
    g_shapes[8].N = build_ladder(g_shapes[8].par, 48);   /* 48 */
}

static void par_to_f32(float *dst, const Shape *sh) {
    for (int i = 0; i < sh->N; ++i) dst[i] = (float)sh->par[i];
}

/* v1.25.0 rule pinned here independently of the runtime helper:
 *   auto = guard(N,dh) && [ max_depth <= 1 (star) || mean_depth <= cutoff(dh) ]
 *   cutoff(dh) = 1 for dh 8/16, 15 + dh/8 for 32/48/64, 9*dh/4 - 6 for the
 *   other full-chunk dh (24/40/56), 7*dh/4 - 4 for the tail-chunk dh. */
static int expected_auto(const Shape *sh, int dh) {
    long sum = 0;
    int maxd = 0;
    for (int i = 0; i < sh->N; ++i) {
        int d = 0;
        for (int q = sh->par[i]; q >= 0; q = sh->par[q]) ++d;
        sum += (long)d;
        if (d > maxd) maxd = d;
    }
    int guard = (dh >= 1 && dh <= 64) ? (sh->N < dh * (dh - 1)) : 0;
    if (!guard || dh < 8) return 0;
    if (maxd <= 1) return 1;
    int cut;
    if (dh <= 16) cut = 1;
    else if (dh == 32 || dh == 48 || dh == 64) cut = 15 + dh / 8;
    else if ((dh & 7) == 0) cut = (9 * dh) / 4 - 6;
    else cut = (7 * dh) / 4 - 4;
    return (sum <= (long)sh->N * (long)cut) ? 1 : 0;
}

/* ------------------------------------------------------------------ */
/* float64 sequential per-node reference (same node math as           */
/* gdn_verify_tree / TreeWY: per-head L2 norm, q/sqrt(dh), decay-      */
/* before-prediction, RMSNorm output).                                  */
/* ------------------------------------------------------------------ */
static void ref_seq_f64(double *out, const float *q, const float *k, const float *v,
                        const float *wb, const float *wa, const int *par, const float *s0,
                        int N, int H, int dh) {
    const int D = H * dh, nn = dh * dh;
    const double inv_sqrt = 1.0 / sqrt((double)dh);
    double *states = (double *)malloc(sizeof(double) * (size_t)N * (size_t)H * (size_t)nn);
    double *S = (double *)malloc(sizeof(double) * (size_t)H * (size_t)nn);
    if (!states || !S) { printf("OOM ref\n"); exit(2); }
    for (int i = 0; i < H * nn; ++i) S[i] = (s0 != NULL) ? (double)s0[i] : 0.0;
    for (int t = 0; t < N; ++t) {
        int p = par[t];
        for (int h = 0; h < H; ++h) {
            const float *qr = q + (size_t)t * D + (size_t)h * dh;
            const float *kr = k + (size_t)t * D + (size_t)h * dh;
            const float *vr = v + (size_t)t * D + (size_t)h * dh;
            double kh[64], qh[64], u[64], o[64];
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
            memcpy(states + ((size_t)t * H + (size_t)h) * nn, Sh, sizeof(double) * (size_t)nn);
        }
    }
    free(states); free(S);
}

static double rel_l2_ff(const float *a, const float *b, size_t n) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double d = (double)a[i] - (double)b[i];
        num += d * d; den += (double)b[i] * b[i];
    }
    return (den > 0.0) ? sqrt(num / den) : sqrt(num);
}
static double rel_l2_fd(const float *a, const double *b, size_t n) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double d = (double)a[i] - b[i];
        num += d * d; den += b[i] * b[i];
    }
    return (den > 0.0) ? sqrt(num / den) : sqrt(num);
}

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
static void fixture_make(Fixture *fx, const Shape *sh, int H, int dh, uint32_t seed) {
    memset(fx, 0, sizeof(*fx));
    int N = sh->N, D = H * dh, nn = dh * dh;
    fx->N = N; fx->H = H; fx->dh = dh;
    u32rand_state = seed | 1u;
    fx->q = xalloc((size_t)N * D); fx->k = xalloc((size_t)N * D); fx->v = xalloc((size_t)N * D);
    fx->wb = xalloc((size_t)N * H); fx->wa = xalloc((size_t)N * H);
    fx->par = xalloc((size_t)N); fx->s0 = xalloc((size_t)H * nn);
    for (int i = 0; i < N * D; ++i) {
        fx->q[i] = (float)(urand() * 2.0 - 1.0);
        fx->k[i] = (float)(urand() * 2.0 - 1.0);
        fx->v[i] = (float)((urand() * 2.0 - 1.0) * 0.5);
    }
    for (int i = 0; i < N * H; ++i) {
        fx->wa[i] = (float)(-1.0 + 3.0 * urand());
        fx->wb[i] = (float)(urand() * 4.0 - 2.0);
    }
    for (int i = 0; i < N; ++i) fx->par[i] = (float)sh->par[i];
    for (int i = 0; i < H * nn; ++i) fx->s0[i] = (float)((urand() * 2.0 - 1.0) * 0.1);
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
/* T1 topology stats                                                   */
/* ------------------------------------------------------------------ */
static void test_topo(void) {
    struct { const char *name; long sum; int maxd; double mean; int nroots; } exp[] = {
        {"binary_d5", 258L, 5, 258.0 / 63.0, 1},
        {"quad_d3", 228L, 3, 228.0 / 85.0, 1},
        {"chain32", 496L, 31, 15.5, 1},
        {"binary_d3", 34L, 3, 34.0 / 15.0, 1},
        {"forest15", 21L, 2, 21.0 / 15.0, 2},
        {"chain48", 1128L, 47, 23.5, 1},
        {"chain64", 2016L, 63, 31.5, 1},
        {"star32", 31L, 1, 31.0 / 32.0, 1},
        {"ladder48", 576L, 24, 12.0, 1},
    };
    /* forest15: p = {-1,0,0,1,1,2,2,-1,7,7,8,8,9,9,0}: depths
       0:0 1:1 2:1 3:2 4:2 5:2 6:2 7:0 8:1 9:1 10:2 11:2 12:2 13:2 14:1 -> sum 21 */
    int ok = 1, roots_ok = 1;
    for (int si = 0; si < NSHAPES; ++si) {
        const Shape *sh = &g_shapes[si];
        float pf[MAXN];
        par_to_f32(pf, sh);
        KernaTreeWYTopo tp = kerna_treewy_topo(sh->N, pf);
        if (!tp.valid || tp.N != sh->N || tp.sum_depth != exp[si].sum
            || tp.max_depth != exp[si].maxd
            || fabs(tp.mean_depth - exp[si].mean) > 1e-12) {
            ok = 0;
            printf("  topo mismatch %s: valid=%d sum=%ld max=%d mean=%.6f\n",
                   sh->name, tp.valid, tp.sum_depth, tp.max_depth, tp.mean_depth);
        }
        if (tp.nroots != exp[si].nroots) roots_ok = 0;
    }
    CHECK(ok, "T1 topo stats sum/max/mean exact for 9 shapes (chain32 15.5, chain48 23.5, binary_d5 4.10, star32 0.97, ladder48 12.0)");
    CHECK(roots_ok, "T1 nroots: forest15 has 2 roots, the others 1");

    /* invalid parents: non-integer and p >= i */
    {
        float bad1[4] = {-1.0f, 0.0f, 1.5f, 2.0f};
        float bad2[4] = {-1.0f, 0.0f, 2.0f, 1.0f};
        KernaTreeWYTopo t1 = kerna_treewy_topo(4, bad1);
        KernaTreeWYTopo t2 = kerna_treewy_topo(4, bad2);
        CHECK(!t1.valid && !t2.valid, "T1 invalid parents[] (non-integer / p >= i) -> valid == 0");
        CHECK(!kerna_treewy_topo_ok(&t1, 64) && !kerna_treewy_topo_ok(&t2, 64),
              "T1 topo gate rejects invalid parents at any dh");
    }

    /* N > 1024 heap path: chain2000 mean 999.5 -> snapshot at auto */
    {
        int N = 2000;
        float *pf = xalloc((size_t)N);
        pf[0] = -1.0f;
        for (int i = 1; i < N; ++i) pf[i] = (float)(i - 1);
        KernaTreeWYTopo tp = kerna_treewy_topo(N, pf);
        CHECK(tp.valid && tp.sum_depth == (long)N * (long)(N - 1) / 2L && tp.max_depth == N - 1,
              "T1 N=2000 chain (heap path): sum_depth == 1,999,000, max_depth 1999");
        CHECK(fabs(tp.mean_depth - 999.5) < 1e-9, "T1 N=2000 chain mean depth == 999.5");
        CHECK(kerna_treewy_decide(N, 64, pf) == (kerna_treewy_mode() == 2 ? 0 : (kerna_treewy_mode() == 1 ? 1 : (kerna_treewy_mode() == 3 ? 1 : 0))),
              "T1 chain2000: snapshot at auto (deep chain, topology gate), TreeWY only when forced/legacy");
        free(pf);
    }
}

/* ------------------------------------------------------------------ */
/* T2 decision table (auto rule) + guard boundaries                    */
/* ------------------------------------------------------------------ */
static void test_decision(void) {
    static const int dhs[5] = {8, 16, 32, 48, 64};
    int mode = kerna_treewy_mode();
    int ok = 1;
    for (int si = 0; si < NSHAPES; ++si) {
        const Shape *sh = &g_shapes[si];
        float pf[MAXN];
        par_to_f32(pf, sh);
        for (int di = 0; di < 5; ++di) {
            int dh = dhs[di];
            int want;
            if (mode == 1) want = 1;
            else if (mode == 2) want = 0;
            else if (mode == 3) want = kerna_treewy_guard(sh->N, dh) ? 1 : 0;
            else want = expected_auto(sh, dh);
            int got = kerna_treewy_decide(sh->N, dh, pf);
            int got_shape = kerna_treewy_use(sh->N, dh);
            if (got != want) {
                ok = 0;
                printf("  decide mismatch %s dh=%d got=%d want=%d mode=%d\n", sh->name, dh, got, want, mode);
            }
            /* shape-only query (no parents): auto drops the topology gate only */
            int want_shape = (mode == 1) ? 1 : (mode == 2 ? 0
                             : (kerna_treewy_guard(sh->N, dh) && (mode == 3 || dh >= 32) ? 1 : 0));
            if (got_shape != want_shape) {
                ok = 0;
                printf("  use mismatch %s dh=%d got=%d want=%d mode=%d\n", sh->name, dh, got_shape, want_shape, mode);
            }
        }
    }
    CHECK(ok, "T2 decide/use table over 9 shapes x dh 8/16/32/48/64 matches the pinned v1.25 rule in the active env mode");

    if (mode == 0) {
        /* concrete auto cases */
        int c_ok = 1;
        for (int si = 0; si < NSHAPES; ++si) {
            float pf[MAXN]; par_to_f32(pf, &g_shapes[si]);
            const char *nm = g_shapes[si].name;
            int is_star = (!strcmp(nm, "star32"));
            int is_chain_deep = (!strcmp(nm, "chain48") || !strcmp(nm, "chain64"));
            for (int di = 0; di < 5; ++di) {
                int dh = dhs[di];
                int want = (dh >= 32 && !is_chain_deep) ? 1 : 0;
                if (dh < 32 && is_star) want = 1;   /* v1.25 star rule (guard holds at dh 8/16 here) */
                if (kerna_treewy_decide(g_shapes[si].N, dh, pf) != want) c_ok = 0;
            }
        }
        CHECK(c_ok, "T2 auto: star32 TreeWY at dh=8/16/32/48/64 (v1.25 star rule); other shapes snapshot at dh=8/16, TreeWY at dh=32/48/64 except chain48/chain64");

        /* guard boundaries at dh=32 (992) and dh=64 (4032) with a shallow star */
        int Nmax = 4032;
        float *pf = xalloc((size_t)Nmax);
        pf[0] = -1.0f;
        for (int i = 1; i < Nmax; ++i) pf[i] = 0.0f;
        CHECK(kerna_treewy_guard(991, 32) && !kerna_treewy_guard(992, 32) && !kerna_treewy_guard(1000, 32),
              "T2 guard dh=32: N=991 inside, N=992/1000 outside");
        CHECK(kerna_treewy_decide(991, 32, pf) == 1 && kerna_treewy_decide(992, 32, pf) == 0 && kerna_treewy_decide(1000, 32, pf) == 0,
              "T2 decide dh=32 star: TreeWY N=991, snapshot N=992/1000 (memory guard)");
        CHECK(kerna_treewy_guard(4031, 64) && !kerna_treewy_guard(4032, 64),
              "T2 guard dh=64: N=4031 inside, N=4032 outside");
        CHECK(kerna_treewy_decide(4031, 64, pf) == 1 && kerna_treewy_decide(4032, 64, pf) == 0,
              "T2 decide dh=64 star: TreeWY N=4031, snapshot N=4032 (memory guard)");
        CHECK(kerna_treewy_decide(4031, 64, pf) == 1 && kerna_treewy_decide(1000, 64, pf) == 1,
              "T2 shallow star stays TreeWY inside the guard even at N > 1024");
        free(pf);
    }
}

/* ------------------------------------------------------------------ */
/* T4 dispatcher end-to-end + numeric equivalence of both paths        */
/* ------------------------------------------------------------------ */
static void test_dispatch_e2e(void) {
    static const int dhs[5] = {8, 16, 32, 48, 64};
    const int H = 4;
    double worst_ref = 0.0, worst_tw_snap = 0.0;
    int path_ok = 1, direct_tw_ok = 1, direct_snap_ok = 1, dispatch_ok = 1;
    for (int si = 0; si < NSHAPES; ++si) {
        const Shape *sh = &g_shapes[si];
        for (int di = 0; di < 5; ++di) {
            int dh = dhs[di];
            Fixture fx;
            fixture_make(&fx, sh, H, dh, 0x124000u + (uint32_t)(si * 59 + di));
            size_t nout = (size_t)sh->N * H * dh;
            double *ref = (double *)malloc(sizeof(double) * nout);
            ref_seq_f64(ref, fx.q, fx.k, fx.v, fx.wb, fx.wa, sh->par, fx.s0, sh->N, H, dh);

            float *out_d = xalloc(nout);
            KernaTensor td = mk(out_d, sh->N, H * dh);
            int path = kerna_gdn_verify_tree_wy(NULL, &td, &fx.tq, &fx.tk, &fx.tv,
                                                &fx.twb, &fx.twa, &fx.tpar, &fx.ts0);
            int want = kerna_treewy_decide(sh->N, dh, fx.par);
            if (path != want) path_ok = 0;
            double r = rel_l2_fd(out_d, ref, nout);
            if (r > worst_ref) worst_ref = r;

            /* direct TreeWY kernel output */
            KernaTreeWYState st;
            kerna_treewy_state_init(&st, fx.N, H, dh);
            float *out_tw = xalloc(nout);
            KernaTensor ttw = mk(out_tw, fx.N, H * dh);
            kerna_treewy_state_verify(&st, &ttw, &fx.tq, &fx.tk, &fx.tv, &fx.twb, &fx.twa, &fx.tpar, &fx.ts0);
            kerna_treewy_state_free(&st);
            /* direct snapshot kernel output */
            float *out_sn = xalloc(nout);
            KernaTensor tsn = mk(out_sn, fx.N, H * dh);
            kerna_gdn_verify_tree(NULL, &tsn, &fx.tq, &fx.tk, &fx.tv, &fx.twb, &fx.twa, &fx.tpar, &fx.ts0);

            /* the dispatcher must have run exactly the kernel it reported */
            if (path == KERNA_TREEWY_PATH_TREEWY) {
                if (memcmp(out_d, out_tw, sizeof(float) * nout) != 0) direct_tw_ok = 0;
            } else {
                if (memcmp(out_d, out_sn, sizeof(float) * nout) != 0) direct_snap_ok = 0;
            }
            double rts = rel_l2_ff(out_tw, out_sn, nout);
            if (rts > worst_tw_snap) worst_tw_snap = rts;
            /* only the three shapes where a path differs need equivalence checked:
               both are compared against ref anyway (<= 1e-6 bound below) */
            if (rel_l2_fd(out_tw, ref, nout) > 1.0e-6 || rel_l2_fd(out_sn, ref, nout) > 1.0e-6) dispatch_ok = 0;

            free(out_d); free(out_tw); free(out_sn); free(ref);
            fixture_free(&fx);
        }
    }
    printf("V124_DISPATCH_MAX_REL_REF=%.3e\n", worst_ref);
    printf("V124_TREEWY_VS_SNAPSHOT_MAX_REL=%.3e\n", worst_tw_snap);
    CHECK(path_ok, "T4 dispatcher returned path == decide() at 45 shape x dh");
    CHECK(direct_tw_ok && direct_snap_ok,
          "T4 dispatcher output is bit-identical to the direct kernel of the reported path (45 arms)");
    CHECK(worst_ref <= 1.0e-6, "T4 dispatcher output vs f64 sequential ref <= 1e-6 at 45 shape x dh");
    CHECK(dispatch_ok, "T4 both kernels (TreeWY and snapshot) stay within 1e-6 of the f64 ref on every arm");
    CHECK(worst_tw_snap <= 1.0e-6, "T4 numeric equivalence: TreeWY vs snapshot-stack <= 1e-6 at every arm");
}

/* ------------------------------------------------------------------ */
/* T5 AVX-512 f32 verify vs scalar template (direct calls)             */
/* ------------------------------------------------------------------ */
#if KERNA_HAS_AVX512
static void test_avx512_kernel(void) {
    static const int dhs[6] = {8, 16, 24, 32, 48, 64};
    const int H = 4;
    double worst_out = 0.0, worst_u = 0.0, worst_k = 0.0, worst_g = 0.0;
    for (int si = 0; si < 5; ++si) {            /* binary_d5, quad_d3, chain32, binary_d3, forest15 */
        const Shape *sh = &g_shapes[si];
        for (int di = 0; di < 6; ++di) {
            int dh = dhs[di];
            Fixture fx;
            fixture_make(&fx, sh, H, dh, 0x512000u + (uint32_t)(si * 37 + di));
            size_t nout = (size_t)fx.N * H * dh;
            size_t nst = (size_t)fx.N * H * dh;
            float *out_s = xalloc(nout), *out_v = xalloc(nout);
            float *U_s = xalloc(nst), *U_v = xalloc(nst), *K_s = xalloc(nst), *K_v = xalloc(nst);
            double *g_s = (double *)malloc(sizeof(double) * (size_t)fx.N * H);
            double *g_v = (double *)malloc(sizeof(double) * (size_t)fx.N * H);
            kerna_treewy_f32_verify(out_s, U_s, K_s, g_s, &fx.tq, &fx.tk, &fx.tv, &fx.twb, &fx.twa, &fx.tpar, &fx.ts0);
            kerna_treewy_f32_verify_avx512(out_v, U_v, K_v, g_v, &fx.tq, &fx.tk, &fx.tv, &fx.twb, &fx.twa, &fx.tpar, &fx.ts0);
            double ro = rel_l2_ff(out_v, out_s, nout);
            double ru = rel_l2_ff(U_v, U_s, nst);
            double rk = rel_l2_ff(K_v, K_s, nst);
            double rg = 0.0;
            for (int i = 0; i < fx.N * H; ++i) {
                double d = g_v[i] - g_s[i];
                rg += d * d;
            }
            rg = sqrt(rg);
            if (ro > worst_out) worst_out = ro;
            if (ru > worst_u) worst_u = ru;
            if (rk > worst_k) worst_k = rk;
            if (rg > worst_g) worst_g = rg;
            free(out_s); free(out_v); free(U_s); free(U_v); free(K_s); free(K_v);
            free(g_s); free(g_v);
            fixture_free(&fx);
        }
    }
    printf("V124_AVX_VS_SCALAR_OUT=%.3e\n", worst_out);
    printf("V124_AVX_VS_SCALAR_U=%.3e\n", worst_u);
    printf("V124_AVX_VS_SCALAR_KHAT=%.3e\n", worst_k);
    printf("V124_AVX_VS_SCALAR_G=%.3e\n", worst_g);
    CHECK(worst_out <= 1.0e-6, "T5 AVX-512 verify output vs scalar template <= 1e-6 (5 shapes x dh 8/16/24/32/48/64)");
    CHECK(worst_u <= 1.0e-6 && worst_k <= 1.0e-6, "T5 AVX-512 verify state U/khat vs scalar template <= 1e-6");
    CHECK(worst_g <= 1.0e-12, "T5 AVX-512 verify cumulative decay g identical to scalar template (<= 1e-12 abs)");

    /* zero state0 path (s0_zero branch) */
    {
        const Shape *sh = &g_shapes[0];
        int dh = 48;
        Fixture fx;
        fixture_make(&fx, sh, H, dh, 0x512999u);
        for (int i = 0; i < H * dh * dh; ++i) fx.s0[i] = 0.0f;
        size_t nout = (size_t)fx.N * H * dh;
        float *out_s = xalloc(nout), *out_v = xalloc(nout);
        float *U_s = xalloc(nout), *U_v = xalloc(nout), *K_s = xalloc(nout), *K_v = xalloc(nout);
        double *g_s = (double *)malloc(sizeof(double) * (size_t)fx.N * H);
        double *g_v = (double *)malloc(sizeof(double) * (size_t)fx.N * H);
        kerna_treewy_f32_verify(out_s, U_s, K_s, g_s, &fx.tq, &fx.tk, &fx.tv, &fx.twb, &fx.twa, &fx.tpar, &fx.ts0);
        kerna_treewy_f32_verify_avx512(out_v, U_v, K_v, g_v, &fx.tq, &fx.tk, &fx.tv, &fx.twb, &fx.twa, &fx.tpar, &fx.ts0);
        double ro = rel_l2_ff(out_v, out_s, nout);
        printf("V124_AVX_VS_SCALAR_ZERO_S0=%.3e\n", ro);
        CHECK(ro <= 1.0e-6, "T5 AVX-512 zero-state0 branch vs scalar template <= 1e-6 (binary_d5 dh=48)");
        free(out_s); free(out_v); free(U_s); free(U_v); free(K_s); free(K_v);
        free(g_s); free(g_v);
        fixture_free(&fx);
    }

    /* non-multiple-of-8 dh (12, 20): state_verify keeps the scalar template */
    {
        double worst_s = 0.0;
        static const int odd_dh[2] = {12, 20};
        for (int si = 0; si < 5; ++si) {
            const Shape *sh = &g_shapes[si];
            for (int di = 0; di < 2; ++di) {
                int dh = odd_dh[di];
                Fixture fx;
                fixture_make(&fx, sh, H, dh, 0x7A1100u + (uint32_t)(si * 17 + di));
                size_t nout = (size_t)fx.N * H * dh;
                double *ref = (double *)malloc(sizeof(double) * nout);
                ref_seq_f64(ref, fx.q, fx.k, fx.v, fx.wb, fx.wa, sh->par, fx.s0, fx.N, H, dh);
                KernaTreeWYState st;
                kerna_treewy_state_init(&st, fx.N, H, dh);
                float *out = xalloc(nout);
                KernaTensor tout = mk(out, fx.N, H * dh);
                kerna_treewy_state_verify(&st, &tout, &fx.tq, &fx.tk, &fx.tv, &fx.twb, &fx.twa, &fx.tpar, &fx.ts0);
                double r = rel_l2_fd(out, ref, nout);
                if (r > worst_s) worst_s = r;
                free(out); free(ref);
                kerna_treewy_state_free(&st);
                fixture_free(&fx);
            }
        }
        printf("V124_SCALAR_ODD_DH_MAX_REL=%.3e\n", worst_s);
        CHECK(worst_s <= 1.0e-6, "T5 non-multiple-of-8 dh (12, 20): state_verify scalar template vs f64 ref <= 1e-6");
    }

    /* T6 AVX-512 commit vs scalar commit template at root/mid/leaf */
    {
        double worst_c = 0.0;
        for (int si = 0; si < 5; ++si) {
            const Shape *sh = &g_shapes[si];
            for (int di = 0; di < 6; ++di) {
                int dh = dhs[di];
                Fixture fx;
                fixture_make(&fx, sh, H, dh, 0x6C0000u + (uint32_t)(si * 13 + di));
                size_t nout = (size_t)fx.N * H * dh;
                int nn = dh * dh;
                float *out_s = xalloc(nout), *U = xalloc(nout), *K = xalloc(nout);
                double *g = (double *)malloc(sizeof(double) * (size_t)fx.N * H);
                kerna_treewy_f32_verify(out_s, U, K, g, &fx.tq, &fx.tk, &fx.tv, &fx.twb, &fx.twa, &fx.tpar, &fx.ts0);
                int nodes[3] = {fx.N - 1, fx.N / 2, 0};
                for (int k = 0; k < 3; ++k) {
                    float *Sc = xalloc((size_t)H * nn), *Sv = xalloc((size_t)H * nn);
                    kerna_treewy_f32_commit(Sc, U, K, g, &fx.tpar, &fx.ts0, nodes[k], fx.N, H, dh);
                    kerna_treewy_f32_commit_avx512(Sv, U, K, g, &fx.tpar, &fx.ts0, nodes[k], fx.N, H, dh);
                    double r = rel_l2_ff(Sv, Sc, (size_t)H * nn);
                    if (r > worst_c) worst_c = r;
                    free(Sc); free(Sv);
                }
                free(out_s); free(U); free(K); free(g);
                fixture_free(&fx);
            }
        }
        printf("V124_AVX_VS_SCALAR_COMMIT=%.3e\n", worst_c);
        CHECK(worst_c <= 1.0e-6, "T6 AVX-512 commit vs scalar commit template <= 1e-6 (5 shapes x 6 dh x root/mid/leaf)");
    }
}
#endif

int main(void) {
    KernaCtx ctx;
    kerna_ctx_init(&ctx, 8u << 20);
    init_shapes();
    test_topo();
    test_decision();
    test_dispatch_e2e();
#if KERNA_HAS_AVX512
    test_avx512_kernel();
#else
    printf("V124_SKIP_AVX512=1\n");
#endif
    printf("V124_PATH_MODE=%d\n", kerna_treewy_mode());
    printf("V124_TESTS=%d\n", g_tests);
    printf("V124_FAILS=%d\n", g_fails);
    if (g_fails == 0) printf("V124_TESTS_PASS\n");
    kerna_ctx_free(&ctx);
    return g_fails == 0 ? 0 : 1;
}
