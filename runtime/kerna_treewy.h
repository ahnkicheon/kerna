/*
 * Kerna runtime (kerna_treewy.h) - v1.23.0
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
 * A/B + tests), unset/auto follows the guard.
 *
 * Every entry point is static (single-TU runtime).  The kernels are
 * instantiated twice (f32 production storage; f64 reference/high-accuracy
 * storage) from one template body below.  Included by kerna.h after
 * gdn_verify_tree (the snapshot fallback) is defined.
 */

#ifndef KERNA_TREEWY_H
#define KERNA_TREEWY_H

#define KERNA_TREEWY_PATH_SNAPSHOT 0
#define KERNA_TREEWY_PATH_TREEWY   1
#define KERNA_TREEWY_MAX_DH 64

/* ---- env mode: 0 = auto (guard), 1 = force TreeWY, 2 = force snapshot ---- */
static int g_kerna_treewy_env = -1;

static int kerna_treewy_mode(void) {
    if (g_kerna_treewy_env < 0) {
        const char *e = getenv("KERNA_TREEWY");
        int m = 0;
        if (e) {
            if (*e == '0' || strcmp(e, "off") == 0 || strcmp(e, "snapshot") == 0) m = 2;
            else if (strcmp(e, "1") == 0 || strcmp(e, "on") == 0 || strcmp(e, "treewy") == 0) m = 1;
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

/* Should this call shape take the TreeWY path? (env override + guard) */
static int kerna_treewy_use(int N, int dh) {
    int mode = kerna_treewy_mode();
    if (mode == 1) return 1;
    if (mode == 2) return 0;
    return kerna_treewy_guard(N, dh);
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
    kerna_treewy_f32_verify(out->d, st->U, st->khat, st->g, q, k, v, wb, wa, parents, state0);
}

/* Commit the accepted node into S_out [H, dh*dh] from a filled f32 state. */
static void kerna_treewy_state_commit(const KernaTreeWYState *st, KernaTensor *S_out,
                                      const KernaTensor *parents, const KernaTensor *state0,
                                      int accepted_node) {
    if (S_out->rows != st->H || S_out->cols != st->dh * st->dh)
        kerna_fatal("treewy_state_commit: S_out must be [H, dh*dh]");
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

/* v1.23.0 guarded runtime entry point: same arguments as gdn_verify_tree.
 * Returns KERNA_TREEWY_PATH_TREEWY (1) if the TreeWY closed form ran, or
 * KERNA_TREEWY_PATH_SNAPSHOT (0) if the v1.4.0 snapshot-stack fallback ran. */
static int kerna_gdn_verify_tree_wy(KernaCtx *ctx, KernaTensor *out,
                                    const KernaTensor *q, const KernaTensor *k,
                                    const KernaTensor *v, const KernaTensor *wb,
                                    const KernaTensor *wa, const KernaTensor *parents,
                                    const KernaTensor *state0) {
    int N = parents->size;
    int H = (wb->rows >= 1) ? wb->cols : 0;
    int dh = (H > 0) ? q->cols / H : 0;
    if (N >= 1 && H >= 1 && dh >= 1 && dh <= KERNA_TREEWY_MAX_DH
        && kerna_treewy_use(N, dh)) {
        KernaTreeWYState st;
        kerna_treewy_state_init(&st, N, H, dh);
        kerna_treewy_state_verify(&st, out, q, k, v, wb, wa, parents, state0);
        kerna_treewy_state_free(&st);
        return KERNA_TREEWY_PATH_TREEWY;
    }
    kerna_gdn_verify_tree(ctx, out, q, k, v, wb, wa, parents, state0);
    return KERNA_TREEWY_PATH_SNAPSHOT;
}

#endif /* KERNA_TREEWY_REAL */
