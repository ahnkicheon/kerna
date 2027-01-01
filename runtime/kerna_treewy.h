/*
 * Kerna runtime (kerna_treewy.h) - v1.24.0
 * TreeWY: snapshot-free tree verification of the gated delta rule (GDN).
 *
 * Clean-room pure C11 implementation of the TreeWY closed form
 * (hf/2608.20961; predecessor Twig arXiv:2608.01651), verified in the track-B
 * probe R16 (projects/kerna-beyond-lab/r16_hybrid_treewy.py).  No external
 * code was copied; the equations below are re-derived for this runtime's GDN
 * convention (decay-before-prediction, per-head q/k L2 normalisation, q scaled
 * by 1/sqrt(dh), output RMSNorm - the exact node math of gdn_verify_tree).
 *
 * Node math (per head h; node t in topological order, parent[t] < t):
 *
 *   a_t = sigmoid(wa[t,h])   b_t = sigmoid(wb[t,h])
 *   q^_t = q_t / ||q_t|| / sqrt(dh)        k^_t = k_t / ||k_t||
 *   g_t  = prod_{path root..t} a           (cumulative decay)
 *   ratio(t,i) = g_t / g_i                 (i strict ancestor of t)
 *
 *   G[t,i] = ratio(t,i) (k^_t . k^_i) 1[i < t]
 *   (I + diag(b) G) U = R ,   R_t = b_t v_t - b_t g_t (S0^T k^_t)
 *   O_t = g_t S0^T q^_t + sum_{i <= t} ratio(t,i) (q^_t . k^_i) U_i
 *   out_t = RMSNorm(O_t)
 *   commit(a):  S_a = g_a S0 + sum_{i <= a} (g_a / g_i) k^_i U_i^T
 *
 * Deleting the O(N^2) G matrix (Musk-style): in topological order G is
 * strictly lower triangular, so row t of the unit-lower-triangular solve only
 * touches strict ancestors of t.  Both the forward substitution and the
 * output read walk the ancestor chain parent[t] -> root, so the kernel never
 * materialises G (R16's G matrix = H*N^2*4 B is deleted): its stored state is
 * only U (N*H*dh f32), khat (N*H*dh f32) and g (N*H f64).  The R16 crossover
 * bound N < dh*(dh-1) is kept as the conservative dispatch guard anyway.
 *
 * Boundary guard: TreeWY is used only when N < dh*(dh-1); smaller head dims /
 * larger trees (e.g. dh=8, N=63: 63 >= 56) automatically fall back to the
 * v1.4.0 snapshot-stack gdn_verify_tree.  KERNA_TREEWY=0|off forces the
 * snapshot path, KERNA_TREEWY=1|on forces TreeWY past the guard (same-binary
 * A/B + tests), KERNA_TREEWY=guard|legacy restores the v1.23.0 guard-only
 * auto rule, unset/auto follows the v1.24.0 dispatch below.
 *
 * v1.25.0 auto dispatch (bit/numeric-equivalent paths):
 *      guard(N,dh) && [ max_depth <= 1                       (star / star forest)
 *                       || mean_depth <= kerna_treewy_max_mean_depth(dh) ]
 * The v1.24.0 rule was `guard && dh >= 32 && mean_depth <= 20`: one flat
 * cutoff calibrated on the 5 dh values whose snapshot step is vectorized.
 * v1.25.0 replaces it with a dh-dependent cutoff (kerna_treewy_max_mean_depth:
 * 1 for dh 8/16, 15+dh/8 for 32/48/64 where both paths are AVX-512, and a
 * larger cutoff for the other dh where the snapshot step runs scalar) plus a
 * topology rule: star trees (max_depth <= 1) win at every dh 8..64 (the
 * ancestor walk is one step), including the dh=16 star region the v1.24 width
 * gate sent to snapshot.  KERNA_TREEWY=1 still forces TreeWY everywhere.
 *
 * v1.25.0 AVX-512 f32 runtime kernel (verify for all dh 8..64, commit for
 * dh % 8 == 0): two clones generated from kerna_treewy_avx.inl - plain 8-lane
 * loads for dh % 8 == 0 (the v1.24.0 kernel loop) and AVX-512VL masked tail
 * loads for dh % 8 != 0 (the scalar commit template stays for tail dh).  The S0 pass
 * (both matvecs S0 k^_t and S0 q^_t in one sweep) and the fused ancestor walk
 * (forward substitution U_t and output read O_t share one parent->root walk)
 * keep every accumulator in f64 (8 lanes per zmm); KERNA_SIMD=scalar keeps
 * the scalar template.  The f64 reference kernel is unchanged.
 *
 * Every entry point is static (single-TU runtime).  The kernels are
 * instantiated twice (f32 production storage; f64 reference/high-accuracy
 * storage) from one template body below.  Included by kerna.h after
 * gdn_verify_tree (the snapshot fallback) is defined.
 */

#ifndef KERNA_TREEWY_H
#define KERNA_TREEWY_H

/* v1.24.0 API marker (topology dispatch + AVX-512 f32 kernel); the v1.23.0
 * header did not define it, so harnesses can compile against both. */
#define KERNA_TREEWY_V124 1
/* v1.25.0 API marker (dh-dependent topology cutoff + star rule + masked-tail
 * AVX-512 kernel clone for dh % 8 != 0). */
#define KERNA_TREEWY_V125 1

#define KERNA_TREEWY_PATH_SNAPSHOT 0
#define KERNA_TREEWY_PATH_TREEWY   1
#define KERNA_TREEWY_MAX_DH 64

/* v1.25.0 dispatch constants: the conservative shape-only gate (no parents[])
 * stays dh >= 32; the topology rule (kerna_treewy_topo_ok) sees star trees
 * from dh 8 and the dh-dependent mean-depth cutoff below. */
#define KERNA_TREEWY_MIN_DH 32
#define KERNA_TREEWY_STAR_MIN_DH 8

/* ---- env mode: 0 = auto (v1.24 guard + dh + topology), 1 = force TreeWY,
 * 2 = force snapshot, 3 = legacy v1.23.0 guard-only auto ------------------ */
static int g_kerna_treewy_env = -1;

static int kerna_treewy_mode(void) {
    if (g_kerna_treewy_env < 0) {
        const char *e = getenv("KERNA_TREEWY");
        int m = 0;
        if (e) {
            if (*e == '0' || strcmp(e, "off") == 0 || strcmp(e, "snapshot") == 0) m = 2;
            else if (strcmp(e, "1") == 0 || strcmp(e, "on") == 0 || strcmp(e, "treewy") == 0) m = 1;
            else if (strcmp(e, "guard") == 0 || strcmp(e, "legacy") == 0) m = 3;
        }
        g_kerna_treewy_env = m;
    }
    return g_kerna_treewy_env;
}

/* R16 crossover guard: TreeWY total < snapshot-all  <=>  N < d(d-1). */
static int kerna_treewy_guard(int N, int dh) {
    if (dh < 1 || dh > KERNA_TREEWY_MAX_DH) return 0;
    return N < dh * (dh - 1);
}

/* ---- v1.24.0 topology stats (O(N), from parents[] in topological order) --- */
typedef struct {
    int N;
    int nroots;          /* nodes with parent < 0                       */
    int max_depth;       /* max strict-ancestor count (root = 0)        */
    long sum_depth;      /* sum over nodes of strict-ancestor count     */
    double mean_depth;   /* sum_depth / N                               */
    int valid;           /* parents[] is topological: integer [-1, t-1] */
} KernaTreeWYTopo;

static KernaTreeWYTopo kerna_treewy_topo(int N, const float *par) {
    KernaTreeWYTopo t;
    memset(&t, 0, sizeof(t));
    t.N = N;
    if (N < 1 || par == NULL) return t;
    int dep_stack[1024];
    int *dep = (N <= 1024) ? dep_stack : (int *)malloc(sizeof(int) * (size_t)N);
    if (dep == NULL) return t;
    long sum = 0;
    int maxd = 0;
    t.valid = 1;
    for (int i = 0; i < N; ++i) {
        float pf = par[i];
        int p = (int)pf;
        if (!(pf == (float)p) || p < -1 || p >= i) { t.valid = 0; break; }
        if (p < 0) { dep[i] = 0; ++t.nroots; continue; }
        int d = dep[p] + 1;
        dep[i] = d;
        sum += (long)d;
        if (d > maxd) maxd = d;
    }
    if (dep != dep_stack) free(dep);
    t.sum_depth = sum;
    t.max_depth = maxd;
    t.mean_depth = (double)sum / (double)N;
    return t;
}

/* ---- v1.25.0 dh-dependent mean-depth cutoff ------------------------------
 * Clean-probe crossover mean strict-ancestor depth (H=4, 1 thread, TreeWY vs
 * v1.4.0 snapshot-stack gdn_verify_tree, linear interpolation of the chain
 * sweep; loadavg 1m ~1.5-3.2):
 *
 *   dh   crossing mean depth                         cutoff
 *   8    star only (binary_d3 mean 2.27 -> 1.08x)       1
 *   12   18.6  (chain24 0.74, chain40 1.03)            17
 *   16    star only (forest15 mean 1.40 -> 0.97)        1
 *   20   30.8  (chain56 0.91, chain64 1.02)            31
 *   24   47.4  (chain80 0.87, chain96 1.00)            48
 *   28   45.4  (chain80 0.89, chain96 1.04)            45
 *   32   19.5-20.1 (chain40 0.99, chain48 1.08)        19
 *   36   57.6  (chain112 0.97, chain128 1.09)          59
 *   40   84.3  (chain160 0.96, chain192 1.11)          84
 *   44   74.8  (chain128 0.88, chain160 1.05)          73
 *   48   23.0  (chain40 0.90, chain48 1.02)            21
 *   52   88.6  (chain160 0.92, chain192 1.06)          87
 *   56   119.2 (chain192 0.83, chain256 1.06)         120
 *   60   107   (chain192 0.91, chain256 1.17)         101
 *   64   23.5  (chain40 0.91, chain48 1.00)            23
 *
 * Three regimes, because the runtime's snapshot node step (kerna.h
 * kerna_gdn_tree_enter) is AVX-512 only for dh = 8, 16 (register kernels) and
 * dh > 16 && dh % 16 == 0 (32/48/64) - every other dh runs the scalar step -
 * while the v1.25.0 TreeWY AVX-512 kernel covers every dh 8..64 (full-chunk
 * clone for dh % 8 == 0, masked-tail clone otherwise):
 *   - dh 8/16: the register-resident snapshot kernels win on non-star trees
 *     -> mean cutoff 1 (plus the star rule: max_depth <= 1 always TreeWY).
 *   - dh 32/48/64: both paths vectorized -> cutoff 15 + dh/8 (19/21/23).
 *   - other dh > 16: snapshot scalar, TreeWY vectorized -> cutoff grows with
 *     dh: full-chunk dh 24/40/56 -> 9*dh/4 - 6 (48/84/120); tail-chunk dh
 *     (dh % 8 != 0) -> 7*dh/4 - 4 (17/31/45/59/73/87/101).
 * The flat v1.24.0 cutoff 20 was calibrated only on the 5 vectorized-snapshot
 * dh values; on the other dh it sent 2-4x wins to the scalar snapshot path.
 */
static int kerna_treewy_max_mean_depth(int dh) {
    if (dh < KERNA_TREEWY_STAR_MIN_DH || dh > KERNA_TREEWY_MAX_DH) return 0;
    if (dh == 8 || dh == 16) return 1;                       /* register snapshot kernels */
    if (dh == 32 || dh == 48 || dh == 64) return 15 + dh / 8; /* 19/21/23 */
    if ((dh & 7) == 0) return (9 * dh) / 4 - 6;              /* 24/40/56: 48/84/120 */
    return (7 * dh) / 4 - 4;                                 /* tail dh (incl. 12): 11..101 */
}

/* Shape-only gate (no parents tensor): env override + memory guard + width.
 * v1.25.0 keeps this conservative (dh >= 32): without parents[] it cannot see
 * a star topology or the dh-dependent cutoff (kerna_treewy_decide with the
 * parents tensor is the full rule). */
static int kerna_treewy_use(int N, int dh) {
    int mode = kerna_treewy_mode();
    if (mode == 1) return 1;
    if (mode == 2) return 0;
    if (!kerna_treewy_guard(N, dh)) return 0;
    if (mode == 3) return 1;                 /* v1.23.0 guard-only auto */
    return dh >= KERNA_TREEWY_MIN_DH;
}

/* Topology gate (v1.25.0): star / star-forest (max_depth <= 1) -> TreeWY for
 * every dh in 8..64; otherwise mean strict-ancestor depth <= the dh-dependent
 * cutoff above. */
static int kerna_treewy_topo_ok(const KernaTreeWYTopo *tp, int dh) {
    if (tp == NULL || !tp->valid || tp->N < 1) return 0;
    if (dh < KERNA_TREEWY_STAR_MIN_DH || dh > KERNA_TREEWY_MAX_DH) return 0;
    if (tp->max_depth <= 1) return 1;
    int cut = kerna_treewy_max_mean_depth(dh);
    if (cut < 1) return 0;
    return tp->sum_depth <= (long)tp->N * (long)cut;
}

/* Full v1.25.0 decision given the parents tensor.  parents == NULL is the
 * conservative shape-only query (same answer as kerna_treewy_use). */
static int kerna_treewy_decide(int N, int dh, const float *parents) {
    int mode = kerna_treewy_mode();
    if (mode == 1) return 1;
    if (mode == 2) return 0;
    if (!kerna_treewy_guard(N, dh)) return 0;
    if (mode == 3) return 1;
    if (parents == NULL) return dh >= KERNA_TREEWY_MIN_DH ? 1 : 0;
    KernaTreeWYTopo tp = kerna_treewy_topo(N, parents);
    return kerna_treewy_topo_ok(&tp, dh);
}

/* ---- exact byte accounting: snapshot-all (R16 baseline) vs TreeWY -------- */
typedef struct {
    int N, H, dh;
    int f64;                  /* 0 = f32 stored state (runtime), 1 = f64      */
    size_t snapshot_all_B;    /* N*H*dh*dh*4  one full state per node          */
    size_t U_B;               /* N*H*dh*ew    pseudo-value matrix U            */
    size_t khat_B;            /* N*H*dh*ew    normalised keys (for commit)     */
    size_t g_B;               /* N*H*8        cumulative decay (f64 always)    */
    size_t treewy_total_B;    /* U + khat + g                                  */
    size_t fullG_extra_B;     /* H*N*N*4      G matrix the on-the-fly solve    */
                              /*               deletes (R16 full-G accounting) */
    double ratio_snapshot_over_treewy;
    int guard_max_N;          /* largest N inside the guard: dh*(dh-1) - 1     */
} KernaTreeWYMem;

static size_t kerna_treewy_scratch_bytes(int N, int H, int dh, int f64) {
    size_t ew = f64 ? 8u : 4u;
    size_t nd = (size_t)N * (size_t)H * (size_t)dh;
    if (N < 1 || H < 1 || dh < 1) return 0u;
    return nd * ew * 2u + (size_t)N * (size_t)H * 8u;   /* U + khat + g */
}

static KernaTreeWYMem kerna_treewy_mem_accounting(int N, int H, int dh) {
    KernaTreeWYMem m;
    memset(&m, 0, sizeof(m));
    m.N = N; m.H = H; m.dh = dh; m.f64 = 0;
    size_t ew = 4u;
    m.snapshot_all_B = (size_t)N * (size_t)H * (size_t)dh * (size_t)dh * 4u;
    m.U_B = (size_t)N * (size_t)H * (size_t)dh * ew;
    m.khat_B = (size_t)N * (size_t)H * (size_t)dh * ew;
    m.g_B = (size_t)N * (size_t)H * 8u;
    m.treewy_total_B = m.U_B + m.khat_B + m.g_B;
    m.fullG_extra_B = (size_t)H * (size_t)N * (size_t)N * 4u;
    m.ratio_snapshot_over_treewy = (m.treewy_total_B > 0u)
        ? (double)m.snapshot_all_B / (double)m.treewy_total_B : 0.0;
    m.guard_max_N = dh * (dh - 1) - 1;
    return m;
}

/* ---- f32 working state for verify -> commit ------------------------------ */
typedef struct {
    int N, H, dh;
    float *U;      /* [N*H*dh] pseudo values                                       */
    float *khat;   /* [N*H*dh] normalised keys                                     */
    double *g;     /* [N*H]    cumulative decay (root..node product of alpha)      */
} KernaTreeWYState;

static void kerna_treewy_state_init(KernaTreeWYState *st, int N, int H, int dh) {
    if (N < 1 || H < 1 || dh < 1 || dh > KERNA_TREEWY_MAX_DH)
        kerna_fatal("treewy_state_init: bad shape (need N,H >= 1, dh in 1..64)");
    memset(st, 0, sizeof(*st));
    st->N = N; st->H = H; st->dh = dh;
    size_t nd = (size_t)N * (size_t)H * (size_t)dh;
    st->U = (float *)malloc(nd * sizeof(float));
    st->khat = (float *)malloc(nd * sizeof(float));
    st->g = (double *)malloc((size_t)N * (size_t)H * sizeof(double));
    if (!st->U || !st->khat || !st->g) kerna_fatal("treewy_state_init: out of memory");
}

static void kerna_treewy_state_free(KernaTreeWYState *st) {
    free(st->U); free(st->khat); free(st->g);
    memset(st, 0, sizeof(*st));
}

/* ---- f64 working state (reference / high-accuracy verification) ---------- */
typedef struct {
    int N, H, dh;
    double *U, *khat, *g;
} KernaTreeWYStateF64;

static void kerna_treewy_state64_init(KernaTreeWYStateF64 *st, int N, int H, int dh) {
    if (N < 1 || H < 1 || dh < 1 || dh > KERNA_TREEWY_MAX_DH)
        kerna_fatal("treewy_state64_init: bad shape (need N,H >= 1, dh in 1..64)");
    memset(st, 0, sizeof(*st));
    st->N = N; st->H = H; st->dh = dh;
    size_t nd = (size_t)N * (size_t)H * (size_t)dh;
    st->U = (double *)malloc(nd * sizeof(double));
    st->khat = (double *)malloc(nd * sizeof(double));
    st->g = (double *)malloc((size_t)N * (size_t)H * sizeof(double));
    if (!st->U || !st->khat || !st->g) kerna_fatal("treewy_state64_init: out of memory");
}

static void kerna_treewy_state64_free(KernaTreeWYStateF64 *st) {
    free(st->U); free(st->khat); free(st->g);
    memset(st, 0, sizeof(*st));
}

#endif /* KERNA_TREEWY_H */

/* ========================================================================== */
/* Kernel template - instantiated for KERNA_TREEWY_REAL = float (f32) and     */
/* double (f64).  KERNA_TREEWY_SUF is the function suffix (f32 / f64).        */
/* ========================================================================== */
#ifdef KERNA_TREEWY_REAL

#define KERNA_TWY_CAT_(a, b) a##b
#define KERNA_TWY_CAT(a, b) KERNA_TWY_CAT_(a, b)
#define KERNA_TWY(suf, name) KERNA_TWY_CAT(KERNA_TWY_CAT(kerna_treewy_, suf), KERNA_TWY_CAT(_, name))
#define KERNA_TWY_N(name) KERNA_TWY(KERNA_TREEWY_SUF, name)

/* Shared argument validation (same contract as gdn_verify_tree). */
static void KERNA_TWY_N(validate)(const KernaTensor *q, const KernaTensor *k, const KernaTensor *v,
                                const KernaTensor *wb, const KernaTensor *wa,
                                const KernaTensor *parents, const KernaTensor *state0) {
    int N = parents->size;
    int H = wb->cols;
    if (N < 1) kerna_fatal("treewy: empty tree");
    if (q->rows != N || k->rows != N || v->rows != N)
        kerna_fatal("treewy: q/k/v rows must equal parents length");
    if (wb->rows != N || wa->rows != N || wb->cols != wa->cols)
        kerna_fatal("treewy: wb/wa must be [N, H]");
    if (H < 1) kerna_fatal("treewy: empty head count");
    if (q->cols % H != 0 || k->cols != q->cols || v->cols != q->cols)
        kerna_fatal("treewy: q/k/v must be [N, H*dh]");
    int dh = q->cols / H;
    if (dh < 1 || dh > KERNA_TREEWY_MAX_DH)
        kerna_fatal("treewy: head dim out of range (1..64)");
    if (state0 != NULL && (state0->rows != H || state0->cols != dh * dh))
        kerna_fatal("treewy: state0 must be [H, dh*dh]");
    for (int t = 0; t < N; ++t) {
        float pf = parents->d[t];
        int p = (int)pf;
        if (!(pf == (float)p) || p < -1 || p >= t)
            kerna_fatal("treewy: parents[t] must be an integer in [-1, t-1] (topological order)");
    }
}

/* TreeWY closed-form verify.
 *   out  [N, H*dh]     RMSNorm'ed outputs (same convention as gdn_verify_tree)
 *   U    [N*H*dh]      pseudo values (kept for commit)
 *   khat [N*H*dh]      normalised keys (kept for commit)
 *   g    [N*H]         cumulative decay (double)
 */
static void KERNA_TWY_N(verify)(KERNA_TREEWY_REAL *out, KERNA_TREEWY_REAL *U,
                              KERNA_TREEWY_REAL *khat, double *g,
                              const KernaTensor *q, const KernaTensor *k,
                              const KernaTensor *v, const KernaTensor *wb,
                              const KernaTensor *wa, const KernaTensor *parents,
                              const KernaTensor *state0) {
    KERNA_TWY_N(validate)(q, k, v, wb, wa, parents, state0);
    const int N = parents->size;
    const int H = wb->cols;
    const int D = q->cols;
    const int dh = D / H;
    const int nn = dh * dh;
    const double inv_sqrt_dh = 1.0 / sqrt((double)dh);

    int s0_zero = 1;
    if (state0 != NULL) {
        for (int i = 0; i < H * nn; ++i)
            if (state0->d[i] != 0.0f) { s0_zero = 0; break; }
    }

    for (int t = 0; t < N; ++t) {
        const int p = (int)parents->d[t];
        for (int h = 0; h < H; ++h) {
            const float *qr = q->d + (size_t)t * D + (size_t)h * dh;
            const float *kr = k->d + (size_t)t * D + (size_t)h * dh;
            const float *vr = v->d + (size_t)t * D + (size_t)h * dh;
            double nq2 = 0.0, nk2 = 0.0;
            for (int d = 0; d < dh; ++d) {
                double qv = (double)qr[d], kv = (double)kr[d];
                nq2 += qv * qv; nk2 += kv * kv;
            }
            double nq = sqrt(nq2), nk = sqrt(nk2);
            if (nq < (double)KERNA_GDN_L2_EPS) nq = (double)KERNA_GDN_L2_EPS;
            if (nk < (double)KERNA_GDN_L2_EPS) nk = (double)KERNA_GDN_L2_EPS;
            const double qs = inv_sqrt_dh / nq, ks = 1.0 / nk;
            double qt[KERNA_TREEWY_MAX_DH], kt[KERNA_TREEWY_MAX_DH];
            const size_t hs = ((size_t)t * H + (size_t)h) * (size_t)dh;
            for (int d = 0; d < dh; ++d) {
                qt[d] = (double)qr[d] * qs;
                kt[d] = (double)kr[d] * ks;
                khat[hs + (size_t)d] = (KERNA_TREEWY_REAL)kt[d];
            }
            const double alpha = (double)kerna_sigmoidf(wa->d[(size_t)t * H + h]);
            const double beta = (double)kerna_sigmoidf(wb->d[(size_t)t * H + h]);
            const double gp = (p < 0) ? 1.0 : g[(size_t)p * H + h];
            const double gt = gp * alpha;
            g[(size_t)t * H + h] = gt;

            /* R_t = b_t v_t - b_t g_t (S0^T k^_t)   and   O_t init = g_t S0^T q^_t.
               One pass over the S0 rows, axpy form (contiguous j inner loop). */
            double ut[KERNA_TREEWY_MAX_DH], ot[KERNA_TREEWY_MAX_DH];
            if (s0_zero) {
                for (int j = 0; j < dh; ++j) { ut[j] = beta * (double)vr[j]; ot[j] = 0.0; }
            } else {
                const float *Sh = state0->d + (size_t)h * nn;
                double r0[KERNA_TREEWY_MAX_DH], o0[KERNA_TREEWY_MAX_DH];
                for (int j = 0; j < dh; ++j) { r0[j] = 0.0; o0[j] = 0.0; }
                for (int i = 0; i < dh; ++i) {
                    const double kv = kt[i], qv = qt[i];
                    const float *Srow = Sh + (size_t)i * dh;
                    for (int j = 0; j < dh; ++j) {
                        const double sv = (double)Srow[j];
                        r0[j] += sv * kv;
                        o0[j] += sv * qv;
                    }
                }
                for (int j = 0; j < dh; ++j) {
                    ut[j] = beta * ((double)vr[j] - gt * r0[j]);
                    ot[j] = gt * o0[j];
                }
            }

            /* Forward substitution on the ancestor chain (row t of I + diag(b) G):
               U_t = R_t - b_t sum_{i<t ancestor} ratio(t,i) (k^_t . k^_i) U_i */
            for (int i = p; i >= 0; i = (int)parents->d[i]) {
                const double gi = g[(size_t)i * H + h];
                const double ratio = (gi > 1.0e-300) ? (gt / gi) : 0.0;
                const KERNA_TREEWY_REAL *ki = khat + ((size_t)i * H + (size_t)h) * (size_t)dh;
                double dot = 0.0;
                for (int d = 0; d < dh; ++d) dot += kt[d] * (double)ki[d];
                const double coef = beta * ratio * dot;
                const KERNA_TREEWY_REAL *Ui = U + ((size_t)i * H + (size_t)h) * (size_t)dh;
                for (int j = 0; j < dh; ++j) ut[j] -= coef * (double)Ui[j];
            }
            KERNA_TREEWY_REAL *Ut = U + hs;
            for (int j = 0; j < dh; ++j) Ut[j] = (KERNA_TREEWY_REAL)ut[j];

            /* O_t += sum_{i <= t} ratio(t,i) (q^_t . k^_i) U_i,
               i walked from t up the ancestor chain (t itself has ratio 1). */
            for (int i = t; i >= 0; i = (int)parents->d[i]) {
                const double gi = g[(size_t)i * H + h];
                const double ratio = (i == t) ? 1.0 : ((gi > 1.0e-300) ? (gt / gi) : 0.0);
                const KERNA_TREEWY_REAL *ki = khat + ((size_t)i * H + (size_t)h) * (size_t)dh;
                double dot = 0.0;
                for (int d = 0; d < dh; ++d) dot += qt[d] * (double)ki[d];
                const double coef = ratio * dot;
                const KERNA_TREEWY_REAL *Ui = U + ((size_t)i * H + (size_t)h) * (size_t)dh;
                for (int j = 0; j < dh; ++j) ot[j] += coef * (double)Ui[j];
            }
            double ms = 0.0;
            for (int j = 0; j < dh; ++j) ms += ot[j] * ot[j];
            ms = ms / (double)dh + (double)KERNA_RMS_EPS;
            const double inv_rms = 1.0 / sqrt(ms);
            KERNA_TREEWY_REAL *orow = out + (size_t)t * D + (size_t)h * dh;
            for (int j = 0; j < dh; ++j) orow[j] = (KERNA_TREEWY_REAL)(ot[j] * inv_rms);
        }
    }
}

/* Commit: reconstruct the GDN state after the accepted node a.
 *   S_out [H, dh*dh]  (layout S[i*dh + j], i = key index, j = value index)
 *   S_a = g_a S0 + sum_{i <= a} (g_a / g_i) k^_i U_i^T   (i on a's root path)
 */
static void KERNA_TWY_N(commit)(KERNA_TREEWY_REAL *S_out, const KERNA_TREEWY_REAL *U,
                              const KERNA_TREEWY_REAL *khat, const double *g,
                              const KernaTensor *parents, const KernaTensor *state0,
                              int accepted_node, int N, int H, int dh) {
    if (N < 1 || H < 1 || dh < 1 || dh > KERNA_TREEWY_MAX_DH)
        kerna_fatal("treewy_commit: bad shape");
    if (accepted_node < 0 || accepted_node >= N)
        kerna_fatal("treewy_commit: accepted node out of range");
    const int nn = dh * dh;
    int s0_zero = 1;
    if (state0 != NULL) {
        if (state0->rows != H || state0->cols != nn)
            kerna_fatal("treewy_commit: state0 must be [H, dh*dh]");
        for (int i = 0; i < H * nn; ++i)
            if (state0->d[i] != 0.0f) { s0_zero = 0; break; }
    }
    for (int h = 0; h < H; ++h) {
        KERNA_TREEWY_REAL *Sh_out = S_out + (size_t)h * nn;
        const double ga = g[(size_t)accepted_node * H + h];
        const float *Sh0 = s0_zero ? NULL : state0->d + (size_t)h * nn;
        double acc[KERNA_TREEWY_MAX_DH * KERNA_TREEWY_MAX_DH];
        for (int i = 0; i < nn; ++i)
            acc[i] = s0_zero ? 0.0 : (ga * (double)Sh0[i]);
        for (int i = accepted_node; i >= 0; i = (int)parents->d[i]) {
            const double gi = g[(size_t)i * H + h];
            const double ratio = (i == accepted_node) ? 1.0 : ((gi > 1.0e-300) ? (ga / gi) : 0.0);
            if (ratio == 0.0) continue;
            const KERNA_TREEWY_REAL *ki = khat + ((size_t)i * H + (size_t)h) * (size_t)dh;
            const KERNA_TREEWY_REAL *Ui = U + ((size_t)i * H + (size_t)h) * (size_t)dh;
            for (int r = 0; r < dh; ++r) {
                const double c = ratio * (double)ki[r];
                if (c == 0.0) continue;
                double *Srow = acc + (size_t)r * dh;
                for (int j = 0; j < dh; ++j) Srow[j] += c * (double)Ui[j];
            }
        }
        for (int i = 0; i < nn; ++i) Sh_out[i] = (KERNA_TREEWY_REAL)acc[i];
    }
}

#undef KERNA_TWY_N
#undef KERNA_TWY
#undef KERNA_TWY_CAT
#undef KERNA_TWY_CAT_

#else /* !KERNA_TREEWY_REAL: instantiate f32 then f64 */

#ifndef KERNA_TREEWY_REAL
#define KERNA_TREEWY_REAL float
#define KERNA_TREEWY_SUF f32
#include "kerna_treewy.h"
#undef KERNA_TREEWY_REAL
#undef KERNA_TREEWY_SUF

#define KERNA_TREEWY_REAL double
#define KERNA_TREEWY_SUF f64
#include "kerna_treewy.h"
#undef KERNA_TREEWY_REAL
#undef KERNA_TREEWY_SUF
#endif

/* ========================================================================== */
/* v1.25.0 AVX-512 f32 runtime kernel (dh % 8 == 0 full chunk + masked tail)  */
/* ========================================================================== */
/*
 * Two specializations generated from runtime/kerna_treewy_avx.inl:
 *   - kerna_treewy_f32_verify_avx512 / _commit_avx512 : dh % 8 == 0 only,
 *     plain 8-lane loads/stores (the v1.24.0 verify/commit loop structure).  A
 *     runtime tail mask inside these hot loops cost 13-20% on the full-chunk
 *     dh, hence the separate clone.
 *   - kerna_treewy_f32_verify_avx512_tail : any dh 8..64, AVX-512VL masked
 *     loads/stores on the tail chunk (verify only - the masked-AVX commit for
 *     tail dh measured 2.3-3.2x slower than the scalar commit template, so
 *     dh % 8 != 0 keeps the scalar commit).
 * Same node math, state layout (U, khat, g) and per-lane f64 accumulation
 * order as the scalar f32 template; KERNA_SIMD=scalar keeps the scalar
 * template.  See kerna_treewy_avx.inl for the loop structure.
 */
#if KERNA_HAS_AVX512
#define KERNA_TWY_AVX_TAIL 0
#define KERNA_TWY_AVX_SUF _avx512
#include "kerna_treewy_avx.inl"
#undef KERNA_TWY_AVX_SUF
#undef KERNA_TWY_AVX_TAIL

#define KERNA_TWY_AVX_TAIL 1
#define KERNA_TWY_AVX_SUF _avx512_tail
#include "kerna_treewy_avx.inl"
#undef KERNA_TWY_AVX_SUF
#undef KERNA_TWY_AVX_TAIL
#endif /* KERNA_HAS_AVX512 */

/* ========================================================================== */
/* f32 production wrappers (state-carrying verify -> commit) and the guarded  */
/* runtime entry point.                                                       */
/* ========================================================================== */

/* Forced TreeWY (ignores env/guard); fills st (U, khat, g) and out. */
static void kerna_treewy_state_verify(KernaTreeWYState *st, KernaTensor *out,
                                      const KernaTensor *q, const KernaTensor *k,
                                      const KernaTensor *v, const KernaTensor *wb,
                                      const KernaTensor *wa, const KernaTensor *parents,
                                      const KernaTensor *state0) {
    int N = parents->size, H = wb->cols, dh = (H > 0) ? q->cols / H : 0;
    if (st->N != N || st->H != H || st->dh != dh)
        kerna_fatal("treewy_state_verify: state shape does not match tensors");
    if (out->rows != N || out->cols != q->cols)
        kerna_fatal("treewy_state_verify: out must be [N, H*dh]");
#if KERNA_HAS_AVX512
    if (kerna_simd_enabled() && dh >= 8 && dh <= KERNA_TREEWY_MAX_DH) {
        if ((dh & 7) == 0)
            kerna_treewy_f32_verify_avx512(out->d, st->U, st->khat, st->g, q, k, v, wb, wa, parents, state0);
        else
            kerna_treewy_f32_verify_avx512_tail(out->d, st->U, st->khat, st->g, q, k, v, wb, wa, parents, state0);
        return;
    }
#endif
    kerna_treewy_f32_verify(out->d, st->U, st->khat, st->g, q, k, v, wb, wa, parents, state0);
}

/* Commit the accepted node into S_out [H, dh*dh] from a filled f32 state. */
static void kerna_treewy_state_commit(const KernaTreeWYState *st, KernaTensor *S_out,
                                      const KernaTensor *parents, const KernaTensor *state0,
                                      int accepted_node) {
    if (S_out->rows != st->H || S_out->cols != st->dh * st->dh)
        kerna_fatal("treewy_state_commit: S_out must be [H, dh*dh]");
#if KERNA_HAS_AVX512
    if (kerna_simd_enabled() && st->dh >= 8 && st->dh <= KERNA_TREEWY_MAX_DH && (st->dh & 7) == 0) {
        kerna_treewy_f32_commit_avx512(S_out->d, st->U, st->khat, st->g, parents, state0,
                                       accepted_node, st->N, st->H, st->dh);
        return;
    }
#endif
    kerna_treewy_f32_commit(S_out->d, st->U, st->khat, st->g, parents, state0,
                            accepted_node, st->N, st->H, st->dh);
}

/* f64 reference/high-accuracy wrappers (double out, double S_out). */
static void kerna_treewy_state64_verify(KernaTreeWYStateF64 *st, double *out,
                                        const KernaTensor *q, const KernaTensor *k,
                                        const KernaTensor *v, const KernaTensor *wb,
                                        const KernaTensor *wa, const KernaTensor *parents,
                                        const KernaTensor *state0) {
    int N = parents->size, H = wb->cols, dh = (H > 0) ? q->cols / H : 0;
    if (st->N != N || st->H != H || st->dh != dh)
        kerna_fatal("treewy_state64_verify: state shape does not match tensors");
    kerna_treewy_f64_verify(out, st->U, st->khat, st->g, q, k, v, wb, wa, parents, state0);
}

static void kerna_treewy_state64_commit(KernaTreeWYStateF64 *st, double *S_out,
                                        const KernaTensor *parents, const KernaTensor *state0,
                                        int accepted_node) {
    kerna_treewy_f64_commit(S_out, st->U, st->khat, st->g, parents, state0,
                            accepted_node, st->N, st->H, st->dh);
}

/* v1.24.0: grow-only reusable state for the guarded dispatcher (same pattern
 * as the v1.4.0 scratch buffers in kerna.h).  kerna_gdn_verify_tree_wy no
 * longer malloc/free's U/khat/g on every call: for N*H*dh >= ~32k floats
 * glibc's mmap/trim path made that allocation +14-19% of the verify time
 * (e.g. quad_d3 dh=64, binary_d6 dh=48/64).  Single-threaded, like the rest
 * of the runtime's tree builtins.  Callers that manage their own state keep
 * using KernaTreeWYState init/free unchanged. */
static float *g_kerna_treewy_wy_U = NULL;
static float *g_kerna_treewy_wy_K = NULL;
static double *g_kerna_treewy_wy_g = NULL;
static size_t g_kerna_treewy_wy_cap_nd = 0;
static size_t g_kerna_treewy_wy_cap_g = 0;

static void kerna_treewy_wy_state(KernaTreeWYState *st, int N, int H, int dh) {
    size_t nd = (size_t)N * (size_t)H * (size_t)dh;
    size_t ng = (size_t)N * (size_t)H;
    if (nd > g_kerna_treewy_wy_cap_nd) {
        size_t cap = g_kerna_treewy_wy_cap_nd ? g_kerna_treewy_wy_cap_nd : 1024u;
        while (cap < nd) cap *= 2u;
        float *pu = (float *)realloc(g_kerna_treewy_wy_U, cap * sizeof(float));
        if (!pu) kerna_fatal("treewy: out of memory");
        g_kerna_treewy_wy_U = pu;
        float *pk = (float *)realloc(g_kerna_treewy_wy_K, cap * sizeof(float));
        if (!pk) kerna_fatal("treewy: out of memory");
        g_kerna_treewy_wy_K = pk;
        g_kerna_treewy_wy_cap_nd = cap;
    }
    if (ng > g_kerna_treewy_wy_cap_g) {
        size_t cap = g_kerna_treewy_wy_cap_g ? g_kerna_treewy_wy_cap_g : 256u;
        while (cap < ng) cap *= 2u;
        double *pg = (double *)realloc(g_kerna_treewy_wy_g, cap * sizeof(double));
        if (!pg) kerna_fatal("treewy: out of memory");
        g_kerna_treewy_wy_g = pg;
        g_kerna_treewy_wy_cap_g = cap;
    }
    st->N = N; st->H = H; st->dh = dh;
    st->U = g_kerna_treewy_wy_U;
    st->khat = g_kerna_treewy_wy_K;
    st->g = g_kerna_treewy_wy_g;
}

/* v1.24.0 guarded runtime entry point: same arguments as gdn_verify_tree.
 * Returns KERNA_TREEWY_PATH_TREEWY (1) if the TreeWY closed form ran, or
 * KERNA_TREEWY_PATH_SNAPSHOT (0) if the v1.4.0 snapshot-stack fallback ran.
 * Auto (unset/0) = memory guard && dh >= 32 && mean ancestor depth <= 20;
 * KERNA_TREEWY=1 forces TreeWY, =0 forces snapshot, =guard restores v1.23.0
 * guard-only auto. */
static int kerna_gdn_verify_tree_wy(KernaCtx *ctx, KernaTensor *out,
                                    const KernaTensor *q, const KernaTensor *k,
                                    const KernaTensor *v, const KernaTensor *wb,
                                    const KernaTensor *wa, const KernaTensor *parents,
                                    const KernaTensor *state0) {
    int N = parents->size;
    int H = (wb->rows >= 1) ? wb->cols : 0;
    int dh = (H > 0) ? q->cols / H : 0;
    if (N >= 1 && H >= 1 && dh >= 1 && dh <= KERNA_TREEWY_MAX_DH
        && kerna_treewy_decide(N, dh, parents->d)) {
        KernaTreeWYState st;
        kerna_treewy_wy_state(&st, N, H, dh);
        kerna_treewy_state_verify(&st, out, q, k, v, wb, wa, parents, state0);
        return KERNA_TREEWY_PATH_TREEWY;
    }
    kerna_gdn_verify_tree(ctx, out, q, k, v, wb, wa, parents, state0);
    return KERNA_TREEWY_PATH_SNAPSHOT;
}

#endif /* KERNA_TREEWY_REAL */
