/* v1.25.0 regression test: TreeWY dh-dependent topology cutoff + star rule +
 * masked-tail AVX-512 f32 kernel clone (runtime/kerna_treewy.h,
 * runtime/kerna_treewy_avx.inl).
 *
 * v1.24.0 used one flat cutoff `guard && dh >= 32 && mean_depth <= 20`,
 * calibrated on the 5 dh values whose snapshot step is vectorized
 * (kerna.h kerna_gdn_tree_enter: dh 8/16/32/48/64).  v1.25.0:
 *   - dh-dependent mean-depth cutoff kerna_treewy_max_mean_depth(dh)
 *     (1 for dh 8/16; 15 + dh/8 for 32/48/64; 9*dh/4 - 6 for the full-chunk
 *     dh 24/40/56; 7*dh/4 - 4 for the tail-chunk dh where the snapshot step
 *     runs scalar and the TreeWY AVX kernel wins much deeper);
 *   - star rule: max_depth <= 1 (star / star forest) -> TreeWY for every
 *     dh 8..64 inside the guard (includes the dh=16 star region);
 *   - AVX-512 f32 verify/commit kernel for every dh 8..64: the dh % 8 == 0
 *     clone (v1.24 loop) and the masked-tail clone (_avx512_tail).
 *
 *   T1  cutoff table kerna_treewy_max_mean_depth(dh) pinned for the 15 probe
 *       dh values + out-of-range; topo_ok boundary chain(2*cut+1) pass /
 *       chain(2*cut+2) fail at every one of them; star / star-forest pass at
 *       dh=8/16/24, forest15 (max depth 2) fails at dh 8/16 and passes at 32.
 *   T2  decide table: star32 TreeWY at dh 8/16/24/32/48/64; star55 dh=8
 *       inside guard -> TreeWY, star56 dh=8 outside guard -> snapshot; chain32
 *       dh 24/32/48/64 TreeWY; chain48 dh 32/48/64 snapshot, dh 24/40/56
 *       TreeWY; chain96 dh=24 TreeWY / dh=32 snapshot; binary_d5 dh=16
 *       snapshot / dh=12/20 TreeWY; quad_d3 dh=16 snapshot / dh=12 TreeWY;
 *       binary_d3 dh=8/16 snapshot / dh=12 TreeWY; forest15 dh 8/16 snapshot.
 *       Shape-only kerna_treewy_use stays conservative (guard && dh >= 32).
 *   T3  env modes: KERNA_TREEWY=1 -> 1 always, =0 -> 0 always, =guard ->
 *       v1.23.0 guard-only auto (in every mode of the run_tests matrix).
 *   T4  dispatcher end-to-end on 20 new-boundary arms: returned path ==
 *       decide(), output memcmp-identical to the direct kernel of the
 *       reported path, output vs f64 sequential ref <= 1e-6, TreeWY vs
 *       snapshot <= 1e-6.
 *   T5  AVX-512 clones vs the scalar f32 template for every dh 1..64 (dh % 8
 *       == 0 -> kerna_treewy_f32_verify_avx512, else _avx512_tail; commit
 *       likewise): out/U/khat/g rel L2 <= 1e-6, g abs <= 1e-12, commit
 *       root/mid/leaf <= 1e-6, plus odd-dh zero-state0.
 *
 * Prints V125_TESTS=<n> V125_FAILS=<n> and V125_TESTS_PASS.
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

static uint32_t u32rand_state = 0x5EED1250u;
static uint32_t u32rand(void) {
    uint32_t s = u32rand_state;
    s ^= s << 13; s ^= s >> 17; s ^= s << 5;
    u32rand_state = s;
    return s;
}
static double urand(void) { return (double)(u32rand() >> 8) * (1.0 / 16777216.0); }

#define MAXN 256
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
static int build_chain(int *par, int N) { par[0] = -1; for (int i = 1; i < N; ++i) par[i] = i - 1; return N; }
static int build_star(int *par, int N) { par[0] = -1; for (int i = 1; i < N; ++i) par[i] = 0; return N; }
static int build_ladder(int *par, int N) {
    int h = N / 2;
    build_chain(par, h);
    for (int i = 0; i < N - h; ++i) par[h + i] = i;
    return N;
}
static int build_fstar2(int *par, int N) {       /* two star roots: max_depth 1 */
    for (int i = 0; i < N; ++i) par[i] = -1;
    for (int i = 2; i < N; ++i) par[i] = (i - 2) % 2;
    return N;
}
static int build_forest15(int *par) {
    static const int p[15] = {-1, 0, 0, 1, 1, 2, 2, -1, 7, 7, 8, 8, 9, 9, 0};
    memcpy(par, p, sizeof(p));
    return 15;
}

/* pinned v1.25.0 cutoff table (independent of the runtime helper) */
static int expected_cut(int dh) {
    if (dh < 8 || dh > 64) return 0;
    if (dh == 8 || dh == 16) return 1;
    if (dh == 32 || dh == 48 || dh == 64) return 15 + dh / 8;
    if ((dh & 7) == 0) return (9 * dh) / 4 - 6;
    return (7 * dh) / 4 - 4;
}
static int expected_auto(const Shape *sh, int dh) {
    long sum = 0; int maxd = 0;
    for (int i = 0; i < sh->N; ++i) {
        int d = 0;
        for (int q = sh->par[i]; q >= 0; q = sh->par[q]) ++d;
        sum += (long)d;
        if (d > maxd) maxd = d;
    }
    if (!(dh >= 1 && dh <= 64) || !(sh->N < dh * (dh - 1))) return 0;
    if (dh < 8) return 0;
    if (maxd <= 1) return 1;
    int cut = expected_cut(dh);
    return (cut >= 1 && sum <= (long)sh->N * (long)cut) ? 1 : 0;
}

static float *xalloc(size_t n) {
    float *p = (float *)malloc(sizeof(float) * (n ? n : 1));
    if (!p) { printf("OOM\n"); exit(2); }
    return p;
}
static KernaTensor mk(float *d, int rows, int cols) {
    KernaTensor t; t.d = d; t.rows = rows; t.cols = cols; t.size = rows * cols;
    return t;
}
static void par_to_f32(float *dst, const Shape *sh) {
    for (int i = 0; i < sh->N; ++i) dst[i] = (float)sh->par[i];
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

/* float64 sequential per-node reference (same node math as gdn_verify_tree) */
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

/* ------------------------------------------------------------------ */
/* T1 cutoff table + topo_ok boundary + star rule                      */
/* ------------------------------------------------------------------ */
static void test_cutoff_table(void) {
    static const int dhs[15] = {8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48, 52, 56, 60, 64};
    static const int cuts[15] = {1, 17, 1, 31, 48, 45, 19, 59, 84, 73, 21, 87, 120, 101, 23};
    int tbl_ok = 1;
    for (int i = 0; i < 15; ++i) {
        if (kerna_treewy_max_mean_depth(dhs[i]) != cuts[i]) {
            tbl_ok = 0;
            printf("  cut mismatch dh=%d got=%d want=%d\n", dhs[i],
                   kerna_treewy_max_mean_depth(dhs[i]), cuts[i]);
        }
        if (kerna_treewy_max_mean_depth(dhs[i]) != expected_cut(dhs[i])) tbl_ok = 0;
    }
    if (kerna_treewy_max_mean_depth(7) != 0 || kerna_treewy_max_mean_depth(65) != 0) tbl_ok = 0;
    CHECK(tbl_ok, "T1 kerna_treewy_max_mean_depth(dh) == pinned table at 15 probe dh (1/17/1/31/48/45/19/59/84/73/21/87/120/101/23), 0 outside 8..64");

    /* boundary chains: mean depth == cut passes, cut + 0.5 fails */
    int bnd_ok = 1;
    for (int i = 0; i < 15; ++i) {
        int cut = cuts[i];
        Shape lo = {"lo", 0, {0}}, hi = {"hi", 0, {0}};
        lo.N = build_chain(lo.par, 2 * cut + 1);     /* mean = cut exactly */
        hi.N = build_chain(hi.par, 2 * cut + 2);     /* mean = cut + 0.5 */
        if (lo.N < 1 || lo.N > MAXN || hi.N > MAXN) { bnd_ok = 0; continue; }
        if (!(lo.N < dhs[i] * (dhs[i] - 1)) || !(hi.N < dhs[i] * (dhs[i] - 1))) { bnd_ok = 0; continue; }
        float plo[MAXN], phi[MAXN];
        par_to_f32(plo, &lo); par_to_f32(phi, &hi);
        KernaTreeWYTopo tlo = kerna_treewy_topo(lo.N, plo);
        KernaTreeWYTopo thi = kerna_treewy_topo(hi.N, phi);
        if (!kerna_treewy_topo_ok(&tlo, dhs[i])) {
            bnd_ok = 0;
            printf("  boundary lo rejected dh=%d cut=%d N=%d mean=%.2f\n", dhs[i], cut, lo.N, tlo.mean_depth);
        }
        if (kerna_treewy_topo_ok(&thi, dhs[i])) {
            bnd_ok = 0;
            printf("  boundary hi accepted dh=%d cut=%d N=%d mean=%.2f\n", dhs[i], cut, hi.N, thi.mean_depth);
        }
    }
    CHECK(bnd_ok, "T1 topo_ok boundary at all 15 dh: chain(2*cut+1) (mean == cut) passes, chain(2*cut+2) fails");

    /* star rule: max_depth <= 1 passes at dh 8/16/24 inside the guard */
    {
        Shape st = {"star32", 0, {0}}, fs = {"fstar64", 0, {0}}, fo = {"forest15", 0, {0}};
        st.N = build_star(st.par, 32);
        fs.N = build_fstar2(fs.par, 64);
        fo.N = build_forest15(fo.par);
        float pst[MAXN], pfs[MAXN], pfo[MAXN];
        par_to_f32(pst, &st); par_to_f32(pfs, &fs); par_to_f32(pfo, &fo);
        KernaTreeWYTopo tst = kerna_treewy_topo(st.N, pst);
        KernaTreeWYTopo tfs = kerna_treewy_topo(fs.N, pfs);
        KernaTreeWYTopo tfo = kerna_treewy_topo(fo.N, pfo);
        CHECK(tst.max_depth == 1 && tfs.max_depth == 1 && tfo.max_depth == 2,
              "T1 topo max_depth: star32 1, fstar64 (2 roots) 1, forest15 2");
        CHECK(kerna_treewy_topo_ok(&tst, 8) && kerna_treewy_topo_ok(&tst, 16) && kerna_treewy_topo_ok(&tst, 24),
              "T1 star rule: star32 (max_depth 1) TreeWY at dh=8/16/24");
        CHECK(kerna_treewy_topo_ok(&tfs, 16) && kerna_treewy_topo_ok(&tfs, 8),
              "T1 star forest (2 roots, max_depth 1) TreeWY at dh=8/16");
        CHECK(!kerna_treewy_topo_ok(&tfo, 8) && !kerna_treewy_topo_ok(&tfo, 16) && kerna_treewy_topo_ok(&tfo, 32),
              "T1 forest15 (mean 1.40, max_depth 2): snapshot at dh=8/16 (cutoff 1), TreeWY at dh=32 (mean <= 19)");
        CHECK(!kerna_treewy_topo_ok(&tst, 7) && !kerna_treewy_topo_ok(&tst, 65),
              "T1 topo gate rejects dh outside 8..64");
    }
}

/* ------------------------------------------------------------------ */
/* T2 decide table + shape-only gate                                  */
/* ------------------------------------------------------------------ */
static void test_decision(void) {
    struct ArmCase { const char *name; int kind; int N; int dh; int want; };
    /* kind 0 star, 1 chain, 2 binary_d5(63), 3 quad_d3(85), 4 binary_d3(15), 5 forest15 */
    static const struct ArmCase cases[] = {
        {"star32",  0, 32, 8,  1}, {"star32", 0, 32, 16, 1}, {"star32", 0, 32, 24, 1},
        {"star32",  0, 32, 32, 1}, {"star32", 0, 32, 48, 1}, {"star32", 0, 32, 64, 1},
        {"star55",  0, 55, 8,  1}, {"star56", 0, 56, 8,  0},   /* guard boundary dh=8: 55 < 56 */
        {"chain32", 1, 32, 16, 0}, {"chain32", 1, 32, 24, 1}, {"chain32", 1, 32, 32, 1},
        {"chain32", 1, 32, 48, 1}, {"chain32", 1, 32, 64, 1},
        {"chain48", 1, 48, 32, 0}, {"chain48", 1, 48, 48, 0}, {"chain48", 1, 48, 64, 0},
        {"chain48", 1, 48, 24, 1}, {"chain48", 1, 48, 40, 1}, {"chain48", 1, 48, 56, 1},
        {"chain96", 1, 96, 24, 1}, {"chain96", 1, 96, 32, 0},
        {"binary_d5", 2, 63, 16, 0}, {"binary_d5", 2, 63, 12, 1}, {"binary_d5", 2, 63, 20, 1},
        {"quad_d3", 3, 85, 16, 0}, {"quad_d3", 3, 85, 12, 1},
        {"binary_d3", 4, 15, 8, 0}, {"binary_d3", 4, 15, 16, 0}, {"binary_d3", 4, 15, 12, 1},
        {"forest15", 5, 15, 8, 0}, {"forest15", 5, 15, 16, 0}, {"forest15", 5, 15, 24, 1},
    };
    int ncase = (int)(sizeof(cases) / sizeof(cases[0]));
    int mode = kerna_treewy_mode();
    int ok = 1;
    Shape sh;
    for (int ci = 0; ci < ncase; ++ci) {
        memset(&sh, 0, sizeof(sh));
        sh.name = cases[ci].name;
        int N = cases[ci].N, dh = cases[ci].dh;
        if (cases[ci].kind == 0) sh.N = build_star(sh.par, N);
        else if (cases[ci].kind == 1) sh.N = build_chain(sh.par, N);
        else if (cases[ci].kind == 2) sh.N = build_bary(sh.par, 5, 2);
        else if (cases[ci].kind == 3) sh.N = build_bary(sh.par, 3, 4);
        else if (cases[ci].kind == 4) sh.N = build_bary(sh.par, 3, 2);
        else sh.N = build_forest15(sh.par);
        float pf[MAXN];
        par_to_f32(pf, &sh);
        int want;
        if (mode == 1) want = 1;
        else if (mode == 2) want = 0;
        else if (mode == 3) want = kerna_treewy_guard(sh.N, dh) ? 1 : 0;
        else want = cases[ci].want;
        int got = kerna_treewy_decide(sh.N, dh, pf);
        if (got != want) {
            ok = 0;
            printf("  decide mismatch %s dh=%d got=%d want=%d mode=%d\n",
                   cases[ci].name, dh, got, want, mode);
        }
        if (mode == 0 && expected_auto(&sh, dh) != want) ok = 0;
        /* shape-only query: guard && dh >= 32 (parents-independent) */
        int want_shape = (mode == 1) ? 1 : (mode == 2 ? 0
                         : (kerna_treewy_guard(sh.N, dh) && (mode == 3 || dh >= 32) ? 1 : 0));
        if (kerna_treewy_use(sh.N, dh) != want_shape) {
            ok = 0;
            printf("  use mismatch %s dh=%d got=%d want=%d mode=%d\n", cases[ci].name, dh,
                   kerna_treewy_use(sh.N, dh), want_shape, mode);
        }
        if (kerna_treewy_decide(sh.N, dh, NULL) != want_shape) ok = 0;
    }
    CHECK(ok, "T2 decide/use table (32 boundary cases: dh-dependent cutoff, star rule, guard, env mode) + shape-only gate");

    if (mode == 0) {
        CHECK(kerna_treewy_use(63, 24) == 0 && kerna_treewy_use(63, 32) == 1 && kerna_treewy_decide(63, 24, NULL) == 0,
              "T2 shape-only gate stays conservative: use(63,24)==0, use(63,32)==1, decide(NULL) == use");
    }
}

/* ------------------------------------------------------------------ */
/* T4 dispatcher end-to-end + numeric equivalence                     */
/* ------------------------------------------------------------------ */
typedef struct {
    int N, H, dh;
    float *q, *k, *v, *wb, *wa, *par, *s0;
    KernaTensor tq, tk, tv, twb, twa, tpar, ts0;
} Fixture;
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

static void test_dispatch_e2e(void) {
    struct E2E { int kind; int N; int dh; } arms[] = {
        {0, 32, 8}, {0, 32, 16}, {0, 32, 24},
        {2, 63, 12}, {2, 63, 20}, {2, 63, 24}, {2, 63, 32},
        {1, 32, 24}, {1, 32, 32}, {1, 32, 48}, {1, 32, 64},
        {1, 48, 24}, {1, 48, 48}, {1, 48, 64},
        {1, 96, 24}, {1, 96, 32},
        {3, 85, 36}, {3, 85, 44},
        {4, 15, 12}, {4, 15, 16},
    };
    int narms = (int)(sizeof(arms) / sizeof(arms[0]));
    const int H = 4;
    double worst_ref = 0.0, worst_tw_snap = 0.0;
    int path_ok = 1, direct_ok = 1, bound_ok = 1;
    for (int a = 0; a < narms; ++a) {
        Shape sh; memset(&sh, 0, sizeof(sh)); sh.name = "arm";
        if (arms[a].kind == 0) sh.N = build_star(sh.par, arms[a].N);
        else if (arms[a].kind == 1) sh.N = build_chain(sh.par, arms[a].N);
        else if (arms[a].kind == 2) sh.N = build_bary(sh.par, 5, 2);
        else if (arms[a].kind == 3) sh.N = build_bary(sh.par, 3, 4);
        else sh.N = build_bary(sh.par, 3, 2);
        int dh = arms[a].dh;
        Fixture fx;
        fixture_make(&fx, &sh, H, dh, 0x125000u + (uint32_t)(a * 37));
        size_t nout = (size_t)sh.N * H * dh;
        double *ref = (double *)malloc(sizeof(double) * nout);
        ref_seq_f64(ref, fx.q, fx.k, fx.v, fx.wb, fx.wa, sh.par, fx.s0, sh.N, H, dh);

        float *out_d = xalloc(nout);
        KernaTensor td = mk(out_d, sh.N, H * dh);
        int path = kerna_gdn_verify_tree_wy(NULL, &td, &fx.tq, &fx.tk, &fx.tv,
                                            &fx.twb, &fx.twa, &fx.tpar, &fx.ts0);
        int want = kerna_treewy_decide(sh.N, dh, fx.par);
        if (path != want) path_ok = 0;
        double r = rel_l2_fd(out_d, ref, nout);
        if (r > worst_ref) worst_ref = r;

        KernaTreeWYState st;
        kerna_treewy_state_init(&st, fx.N, H, dh);
        float *out_tw = xalloc(nout);
        KernaTensor ttw = mk(out_tw, fx.N, H * dh);
        kerna_treewy_state_verify(&st, &ttw, &fx.tq, &fx.tk, &fx.tv, &fx.twb, &fx.twa, &fx.tpar, &fx.ts0);
        kerna_treewy_state_free(&st);
        float *out_sn = xalloc(nout);
        KernaTensor tsn = mk(out_sn, fx.N, H * dh);
        kerna_gdn_verify_tree(NULL, &tsn, &fx.tq, &fx.tk, &fx.tv, &fx.twb, &fx.twa, &fx.tpar, &fx.ts0);
        if (path == KERNA_TREEWY_PATH_TREEWY) {
            if (memcmp(out_d, out_tw, sizeof(float) * nout) != 0) direct_ok = 0;
        } else {
            if (memcmp(out_d, out_sn, sizeof(float) * nout) != 0) direct_ok = 0;
        }
        double rts = rel_l2_ff(out_tw, out_sn, nout);
        if (rts > worst_tw_snap) worst_tw_snap = rts;
        if (rel_l2_fd(out_tw, ref, nout) > 1.0e-6 || rel_l2_fd(out_sn, ref, nout) > 1.0e-6) bound_ok = 0;
        free(out_d); free(out_tw); free(out_sn); free(ref);
        fixture_free(&fx);
    }
    printf("V125_DISPATCH_MAX_REL_REF=%.3e\n", worst_ref);
    printf("V125_TREEWY_VS_SNAPSHOT_MAX_REL=%.3e\n", worst_tw_snap);
    CHECK(path_ok, "T4 dispatcher returned path == decide() on 20 new-boundary arms (dh 8..64 incl. star dh=8/16 and odd dh)");
    CHECK(direct_ok, "T4 dispatcher output is bit-identical to the direct kernel of the reported path (20 arms)");
    CHECK(worst_ref <= 1.0e-6, "T4 dispatcher output vs f64 sequential ref <= 1e-6 (20 arms)");
    CHECK(bound_ok && worst_tw_snap <= 1.0e-6, "T4 both kernels within 1e-6 of f64 ref; TreeWY vs snapshot <= 1e-6");
}

/* ------------------------------------------------------------------ */
/* T5 AVX-512 clones (full-chunk + masked tail) vs scalar, dh 1..64   */
/* ------------------------------------------------------------------ */
#if KERNA_HAS_AVX512
static void test_avx_clones(void) {
    Shape sh[3]; memset(sh, 0, sizeof(sh));
    sh[0].name = "chain16";   sh[0].N = build_chain(sh[0].par, 16);
    sh[1].name = "binary_d3"; sh[1].N = build_bary(sh[1].par, 3, 2);
    sh[2].name = "quad_d3";   sh[2].N = build_bary(sh[2].par, 3, 4);
    const int H = 4;
    double worst_out = 0.0, worst_u = 0.0, worst_k = 0.0, worst_g = 0.0, worst_c = 0.0, worst_z = 0.0;
    for (int si = 0; si < 3; ++si) {
        for (int dh = 1; dh <= 64; ++dh) {
            Fixture fx;
            fixture_make(&fx, &sh[si], H, dh, 0x515000u + (uint32_t)(si * 131 + dh));
            size_t nout = (size_t)fx.N * H * dh;
            int nn = dh * dh;
            float *os = xalloc(nout), *ov = xalloc(nout);
            float *Us = xalloc(nout), *Uv = xalloc(nout), *Ks = xalloc(nout), *Kv = xalloc(nout);
            double *gs = (double *)malloc(sizeof(double) * (size_t)fx.N * H);
            double *gv = (double *)malloc(sizeof(double) * (size_t)fx.N * H);
            kerna_treewy_f32_verify(os, Us, Ks, gs, &fx.tq, &fx.tk, &fx.tv, &fx.twb, &fx.twa, &fx.tpar, &fx.ts0);
            if ((dh & 7) == 0)
                kerna_treewy_f32_verify_avx512(ov, Uv, Kv, gv, &fx.tq, &fx.tk, &fx.tv, &fx.twb, &fx.twa, &fx.tpar, &fx.ts0);
            else
                kerna_treewy_f32_verify_avx512_tail(ov, Uv, Kv, gv, &fx.tq, &fx.tk, &fx.tv, &fx.twb, &fx.twa, &fx.tpar, &fx.ts0);
            double ro = rel_l2_ff(ov, os, nout), ru = rel_l2_ff(Uv, Us, nout), rk = rel_l2_ff(Kv, Ks, nout);
            double rg = 0.0;
            for (int i = 0; i < fx.N * H; ++i) { double d = gv[i] - gs[i]; rg += d * d; }
            rg = sqrt(rg);
            if (ro > worst_out) worst_out = ro;
            if (ru > worst_u) worst_u = ru;
            if (rk > worst_k) worst_k = rk;
            if (rg > worst_g) worst_g = rg;
            int nodes[2] = {fx.N - 1, fx.N / 2};
            for (int t = 0; t < 2; ++t) {
                float *Sc = xalloc((size_t)H * nn), *Sv = xalloc((size_t)H * nn);
                kerna_treewy_f32_commit(Sc, Us, Ks, gs, &fx.tpar, &fx.ts0, nodes[t], fx.N, H, dh);
#if KERNA_HAS_AVX512
                if ((dh & 7) == 0) {
                    /* full-chunk dh: the AVX-512 commit clone vs the scalar template */
                    kerna_treewy_f32_commit_avx512(Sv, Us, Ks, gs, &fx.tpar, &fx.ts0, nodes[t], fx.N, H, dh);
                } else {
                    /* tail dh: kerna_treewy_state_commit dispatches to the scalar
                       template (the masked-AVX commit measured 2.3-3.2x slower) */
                    KernaTreeWYState st2;
                    memset(&st2, 0, sizeof(st2));
                    st2.N = fx.N; st2.H = H; st2.dh = dh; st2.U = Us; st2.khat = Ks; st2.g = gs;
                    KernaTensor tS = mk(Sv, H, nn);
                    kerna_treewy_state_commit(&st2, &tS, &fx.tpar, &fx.ts0, nodes[t]);
                }
                double rc = rel_l2_ff(Sv, Sc, (size_t)H * nn);
                if (rc > worst_c) worst_c = rc;
#else
                (void)Sv;
#endif
                free(Sc); free(Sv);
            }
            if ((dh == 9 || dh == 12 || dh == 20 || dh == 36 || dh == 44 || dh == 60 || dh == 63)) {
                for (int i = 0; i < H * nn; ++i) fx.s0[i] = 0.0f;
                kerna_treewy_f32_verify(os, Us, Ks, gs, &fx.tq, &fx.tk, &fx.tv, &fx.twb, &fx.twa, &fx.tpar, &fx.ts0);
                kerna_treewy_f32_verify_avx512_tail(ov, Uv, Kv, gv, &fx.tq, &fx.tk, &fx.tv, &fx.twb, &fx.twa, &fx.tpar, &fx.ts0);
                double rz = rel_l2_ff(ov, os, nout);
                if (rz > worst_z) worst_z = rz;
            }
            free(os); free(ov); free(Us); free(Uv); free(Ks); free(Kv); free(gs); free(gv);
            fixture_free(&fx);
        }
    }
    printf("V125_AVX_VS_SCALAR_OUT=%.3e\n", worst_out);
    printf("V125_AVX_VS_SCALAR_U=%.3e\n", worst_u);
    printf("V125_AVX_VS_SCALAR_KHAT=%.3e\n", worst_k);
    printf("V125_AVX_VS_SCALAR_G=%.3e\n", worst_g);
    printf("V125_AVX_VS_SCALAR_COMMIT=%.3e\n", worst_c);
    printf("V125_AVX_TAIL_ZERO_S0=%.3e\n", worst_z);
    CHECK(worst_out <= 1.0e-6 && worst_u <= 1.0e-6 && worst_k <= 1.0e-6,
          "T5 AVX-512 verify clones (full-chunk dh%8==0 + masked-tail) vs scalar template <= 1e-6: out/U/khat, dh 1..64 x 3 shapes");
    CHECK(worst_g <= 1.0e-12, "T5 cumulative decay g identical to scalar template (<= 1e-12 abs, dh 1..64)");
    CHECK(worst_c <= 1.0e-6, "T5 commit: AVX-512 clone (dh%8==0) / scalar dispatch (tail dh) == scalar commit template (root/mid, dh 1..64)");
    CHECK(worst_z <= 1.0e-6, "T5 masked-tail zero-state0 branch vs scalar <= 1e-6 (odd dh 9/12/20/36/44/60/63)");
    CHECK(kerna_treewy_max_mean_depth(24) == 48 && kerna_treewy_max_mean_depth(36) == 59,
          "T5 odd dh (24 full-chunk, 36 tail-chunk) cutoffs pinned");
}
#endif

int main(void) {
    KernaCtx ctx;
    kerna_ctx_init(&ctx, 8u << 20);
    test_cutoff_table();
    test_decision();
    test_dispatch_e2e();
#if KERNA_HAS_AVX512
    test_avx_clones();
#else
    printf("V125_SKIP_AVX512=1\n");
#endif
    printf("V125_PATH_MODE=%d\n", kerna_treewy_mode());
    printf("V125_TESTS=%d\n", g_tests);
    printf("V125_FAILS=%d\n", g_fails);
    if (g_fails == 0) printf("V125_TESTS_PASS\n");
    kerna_ctx_free(&ctx);
    return g_fails == 0 ? 0 : 1;
}
