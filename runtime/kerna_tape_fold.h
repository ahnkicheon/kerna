/*
 * Kerna runtime (kerna_tape_fold.h) - v1.26.0
 * Tape-and-fold lossless speculative verification rollback for the GDN scan,
 * row-invariant fixed-K-split reductions and position-keyed sampling.
 *
 * Clean-room pure C11 implementation of the principle only: GGUFlash
 * (arXiv:2612.48743, chi2liu/gguflash, section 3.3 "Tape-and-Fold Rollback and
 * Sampling" and section 3.2 row-invariant reductions).  No external code was
 * copied; every equation below is re-derived for this runtime's gdn_scan
 * convention (kerna.h kerna_gdn_head_scalar): per-head q/k L2 normalisation
 * (q scaled by 1/sqrt(dh)), decay-before-prediction
 *
 *     P_t = alpha_t S_{t-1}          alpha_t = sigmoid(wa_t)
 *     err_t = v_t - P_t^T khat_t
 *     S_t = P_t + (beta_t khat_t) err_t^T      beta_t = sigmoid(wb_t)
 *     o_t = S_t^T qhat_t             out_t = RMSNorm(o_t)   (eps 1e-6)
 *
 * ------------------------------------------------------------------------- */
/* Speculative cycle (anchor-delayed, section 3.1 of the paper)               */
/* ------------------------------------------------------------------------- */
/* The caller has already emitted token x_t (the anchor); a drafter proposes  */
/* k candidates x_hat_{t+1..t+k}.  The verifier evaluates N = k+1 rows        */
/* against the committed recurrent state S_t: row 0 is the anchor, rows 1..k  */
/* are the candidates, all under the causal block.  Accepting a prefix of     */
/* length a in [0, k] commits a+1 inputs (anchor + a candidates).             */
/*                                                                            */
/*   verify : S_t is NEVER written.  One scratch working state is initialised */
/*            from S_t, walks the N rows with the ordinary delta rule and     */
/*            writes the RMSNorm'ed outputs plus, per row r and head h, only  */
/*            the delta tape entry                                                */
/*                alpha[r,h]   decay sigmoid(wa)                              */
/*                bk[r,h,:]    beta * khat           (write direction)        */
/*                err[r,h,:]   delta error           (rank-1 update vector)   */
/*            to the scratch tape.  No full state matrix is copied per        */
/*            candidate: the tape is N * H * (2*dh + 1) f32 per block instead */
/*            of N * H * dh * dh f32 candidate states.                        */
/*   accept : the target's token decisions fix a in [0, k].                  */
/*   fold   : applies ONLY rows 0..a of the tape to the committed S_t         */
/*                S <- alpha_r * S + bk_r (outer) err_r       r = 0..a        */
/*            giving S_{t+a+1}.  Rows a+1..k are never applied, so a rejected */
/*            draft leaves the committed state bit-identical (0.0 pollution). */
/*            fa == k (all drafts accepted) the verifier's working state is   */
/*            already S_{t+k+1}; kerna_tape_fold_commit copies it instead of  */
/*            re-folding (bit-identical by the rounding argument below).      */
/*                                                                            */
/* Rounding (paper 3.3: "explicit round-to-nearest intrinsics in both         */
/* kernels"): verify and fold apply the same IEEE f32 operations in the same  */
/* order through kerna_tf_mul_rn / kerna_tf_add_rn / kerna_tf_sub_rn /        */
/* kerna_tf_div_rn.  Empty asm barriers pin one rounded multiply and one      */
/* rounded add per element, so -ffast-math neither contracts a*b+c to FMA nor */
/* reassociates.  Consequently the folded state after row a is BIT-IDENTICAL */
/* to the verifier's working state at row a, and to a sequential one-row      */
/* decode whose rows are committed one by one.                                */
/*                                                                            */
/* ------------------------------------------------------------------------- */
/* Row-invariant fixed-K-split reduction (paper 3.2)                          */
/* ------------------------------------------------------------------------- */
/* kerna_tf_dot_fixed splits the inner-dimension K reduction into 16 fixed    */
/* lane accumulators (lane[j & 15] accumulates x[j]*w[j] for j ascending, one */
/* rounded mul then one rounded add per term) and combines the 16 partials   */
/* by a fixed pairwise tree.  The partition and bounds depend only on K,      */
/* never on how many rows a batch holds, so kerna_tf_proj_rowinv /           */
/* _batched give every row the same bits whether the batch is 1 row or 16.   */
/* The GDN row kernels (L2 norms, pred, readout, RMSNorm) use the same fixed */
/* reduction, which is what makes batch-block verification bit-identical to  */
/* single-row sequential decode.                                              */
/*                                                                            */
/* Position-keyed sampling (paper 3.3)                                        */
/* ------------------------------------------------------------------------- */
/* kerna_tf_pos_key_u32 / _uniform / _categorical derive each draw directly   */
/* from (seed, position, salt) by pure hashing (kerna_splitmix64) - never a   */
/* stateful counter - so rejected drafts never shift later sampling draws.    */
/*                                                                            */
/* Snapshot-per-candidate baseline (same binary, for the paired benchmark):   */
/* kerna_tf_snapshot_verify / kerna_tf_snapshot_commit keep N+1 full          */
/* [H, dh*dh] states (committed + one candidate state per row);               */
/* kerna_tape_fold_mem accounts the exact bytes of both approaches.           */
/*                                                                            */
/* Every entry point is static (single-TU runtime).  The GDN row step is      */
/* single-threaded like the other inference builtins; verification of one     */
/* block and its fold are a sequential pair on one state.                     */
/* ------------------------------------------------------------------------- */

#ifndef KERNA_TAPE_FOLD_H
#define KERNA_TAPE_FOLD_H

#define KERNA_TAPEFOLD_V126 1
#define KERNA_TAPEFOLD_MAX_K 16
#define KERNA_TAPEFOLD_MAX_DH 64
#define KERNA_TAPEFOLD_MAX_ROWS (KERNA_TAPEFOLD_MAX_K + 1)
#define KERNA_TF_ROWINV_LANES 16

/* ========================================================================== */
/* Rounding-pinned f32 primitives                                             */
/* ========================================================================== */
/* One IEEE round-to-nearest f32 op per helper.  The empty asm barrier keeps  */
/* -ffast-math (used by the test/bench builds) from contracting a*b+c into an */
/* FMA or reassociating, so verify's working-state update and fold's replay   */
/* of the same row are the same sequence of rounded f32 operations.           */
static inline float kerna_tf_mul_rn(float a, float b) {
    float r = a * b;
#if defined(__GNUC__) && (defined(__x86_64__) || defined(__i386__))
    __asm__("" : "+x"(r));
#endif
    return r;
}

static inline float kerna_tf_add_rn(float a, float b) {
    float r = a + b;
#if defined(__GNUC__) && (defined(__x86_64__) || defined(__i386__))
    __asm__("" : "+x"(r));
#endif
    return r;
}

static inline float kerna_tf_sub_rn(float a, float b) {
    float r = a - b;
#if defined(__GNUC__) && (defined(__x86_64__) || defined(__i386__))
    __asm__("" : "+x"(r));
#endif
    return r;
}

/* Exact IEEE f32 division (same rule as kerna_rb_fdiv): clang's -ffast-math
 * reciprocal-math would lower `/` to a reciprocal estimate, so the scalar
 * helper uses divss directly. */
static inline float kerna_tf_div_rn(float a, float b) {
#if defined(__GNUC__) && (defined(__x86_64__) || defined(__i386__))
    __asm__("divss %1, %0" : "+x"(a) : "x"(b));
    return a;
#else
    return a / b;
#endif
}

/* ========================================================================== */
/* Row-invariant fixed-K-split reduction                                      */
/* ========================================================================== */

/* Fixed pairwise tree over the 16 lane partials: ((l0+l1)+(l2+l3))+... */
static inline float kerna_tf_reduce_lanes_fixed(const float *lanes) {
    float a[KERNA_TF_ROWINV_LANES];
    for (int i = 0; i < KERNA_TF_ROWINV_LANES; ++i) a[i] = lanes[i];
    for (int w = KERNA_TF_ROWINV_LANES / 2; w >= 1; w >>= 1)
        for (int i = 0; i < w; ++i)
            a[i] = kerna_tf_add_rn(a[2 * i], a[2 * i + 1]);
    return a[0];
}

/* Fixed K-split dot product sum_j x[j] * w[j * wstride]:
 *   lane[j & 15] = add_rn(lane[j & 15], mul_rn(x[j], w[j*wstride]))   j ascending
 * then kerna_tf_reduce_lanes_fixed(lane).  The number of lanes (16), the lane
 * assignment (j & 15) and the tree shape are fixed and depend only on K, so
 * the result for a row never depends on the batch / row count. */
static inline float kerna_tf_dot_fixed(const float *x, const float *w, int K, int wstride) {
    float lane[KERNA_TF_ROWINV_LANES];
    for (int l = 0; l < KERNA_TF_ROWINV_LANES; ++l) lane[l] = 0.0f;
    for (int j = 0; j < K; ++j) {
        const int l = j & (KERNA_TF_ROWINV_LANES - 1);
        const float p = kerna_tf_mul_rn(x[j], w[(size_t)j * (size_t)wstride]);
        lane[l] = kerna_tf_add_rn(lane[l], p);
    }
    return kerna_tf_reduce_lanes_fixed(lane);
}

/* Row-invariant projection y[R, M] = x[R, K] @ w[K, M] (w row-major [K, M]).
 * y[r, m] = kerna_tf_dot_fixed(x + r*K, w + m, K, M).  Rows are processed
 * independently with a reduction that depends only on K. */
static void kerna_tf_proj_rowinv(float *y, const float *x, int R, const float *w, int K, int M) {
    if (R < 1 || K < 1 || M < 1) kerna_fatal("tape_fold: proj_rowinv bad shape (R,K,M >= 1)");
    for (int r = 0; r < R; ++r)
        for (int m = 0; m < M; ++m)
            y[(size_t)r * (size_t)M + (size_t)m] =
                kerna_tf_dot_fixed(x + (size_t)r * (size_t)K, w + (size_t)m, K, M);
}

/* Batched variant: 8 rows at a time, output column outer, so the weight entry
 * w[j, m] is loaded once for the 8 rows (a block-verify style kernel).  Each
 * row still runs the same fixed K-split lane accumulation, so the bits of a
 * row are identical to the one-row path (row-invariant by construction). */
static void kerna_tf_proj_rowinv_batched(float *y, const float *x, int R, const float *w, int K, int M) {
    if (R < 1 || K < 1 || M < 1) kerna_fatal("tape_fold: proj_rowinv_batched bad shape (R,K,M >= 1)");
    for (int r0 = 0; r0 < R; r0 += 8) {
        const int rb = (R - r0 < 8) ? (R - r0) : 8;
        for (int m = 0; m < M; ++m) {
            float lane[8][KERNA_TF_ROWINV_LANES];
            for (int rr = 0; rr < rb; ++rr)
                for (int l = 0; l < KERNA_TF_ROWINV_LANES; ++l) lane[rr][l] = 0.0f;
            for (int j = 0; j < K; ++j) {
                const float wv = w[(size_t)j * (size_t)M + (size_t)m];
                const int l = j & (KERNA_TF_ROWINV_LANES - 1);
                for (int rr = 0; rr < rb; ++rr)
                    lane[rr][l] = kerna_tf_add_rn(lane[rr][l],
                        kerna_tf_mul_rn(x[(size_t)(r0 + rr) * (size_t)K + (size_t)j], wv));
            }
            for (int rr = 0; rr < rb; ++rr)
                y[(size_t)(r0 + rr) * (size_t)M + (size_t)m] = kerna_tf_reduce_lanes_fixed(lane[rr]);
        }
    }
}

/* ========================================================================== */
/* Position-keyed sampling RNG                                                */
/* ========================================================================== */
/* Pure function of (seed, position, salt).  Same hash chain as the runtime's  */
/* kerna_splitmix64, domain-separated by a fixed salt constant; there is no   */
/* mutable counter, so drawing (or discarding) a sample at one position can   */
/* never shift the draw at any other position.                                */
static inline uint64_t kerna_tf_pos_key_hash(uint64_t seed, int64_t position, uint32_t salt) {
    uint64_t h = seed ^ 0x243F6A8885A308D3ULL;
    h = kerna_splitmix64(h ^ ((uint64_t)position * 0x9E3779B97F4A7C15ULL));
    h = kerna_splitmix64(h ^ (((uint64_t)salt << 32) ^ 0xD1B54A32D192ED03ULL));
    return kerna_splitmix64(h);
}

static inline uint32_t kerna_tf_pos_key_u32(uint64_t seed, int64_t position, uint32_t salt) {
    return (uint32_t)(kerna_tf_pos_key_hash(seed, position, salt) >> 32);
}

/* 24-bit uniform in [0, 1): (u32 >> 8) * 2^-24 — exact in f32. */
static inline float kerna_tf_pos_key_uniform(uint64_t seed, int64_t position, uint32_t salt) {
    const uint32_t u = kerna_tf_pos_key_u32(seed, position, salt) >> 8;
    return (float)u * (1.0f / 16777216.0f);
}

/* Deterministic categorical draw from per-position probabilities (f32
 * cumulative walk, strict u < acc); falls back to the last positive entry. */
static int kerna_tf_pos_key_categorical(uint64_t seed, int64_t position, uint32_t salt,
                                        const float *probs, int n) {
    if (n < 1 || probs == NULL) kerna_fatal("tape_fold: pos_key_categorical bad shape");
    const float u = kerna_tf_pos_key_uniform(seed, position, salt);
    float acc = 0.0f;
    for (int i = 0; i < n; ++i) {
        acc = kerna_tf_add_rn(acc, probs[i]);
        if (u < acc) return i;
    }
    for (int i = n - 1; i >= 0; --i)
        if (probs[i] > 0.0f) return i;
    return 0;
}

/* ========================================================================== */
/* Delta tape                                                                 */
/* ========================================================================== */
/* One tape entry per verified row r and head h:
 *     alpha[r,h]      decay (sigmoid of the wa logit)
 *     bk[r,h,d]       beta * khat        (write direction, dh f32)
 *     err[r,h,d]      delta error        (rank-1 update vector, dh f32)
 * Tape bytes per row: H * (2*dh + 1) * 4, versus H * dh * dh * 4 for one full
 * [dh, dh] state snapshot (= dh / (2 + 1/dh) times smaller, 7.76x at dh=16,
 * 15.75x at dh=32, 31.75x at dh=64). */
typedef struct {
    int k;          /* draft candidates, 0..KERNA_TAPEFOLD_MAX_K              */
    int N;          /* verified rows = k + 1 (anchor row 0 + k candidates)    */
    int H, dh;
    int cap_rows;
    float *alpha;   /* [N * H]                                                 */
    float *bk;      /* [N * H * dh]                                            */
    float *err;     /* [N * H * dh]                                            */
} KernaTapeFoldTape;

static void kerna_tape_fold_tape_init(KernaTapeFoldTape *tp, int k, int H, int dh) {
    if (tp == NULL) kerna_fatal("tape_fold_tape_init: null tape");
    if (k < 0 || k > KERNA_TAPEFOLD_MAX_K || H < 1 || dh < 1 || dh > KERNA_TAPEFOLD_MAX_DH)
        kerna_fatal("tape_fold_tape_init: bad shape (need k 0..16, H >= 1, dh 1..64)");
    memset(tp, 0, sizeof(*tp));
    tp->k = k;
    tp->N = k + 1;
    tp->H = H;
    tp->dh = dh;
    tp->cap_rows = k + 1;
    const size_t nh = (size_t)tp->cap_rows * (size_t)H;
    const size_t nd = nh * (size_t)dh;
    tp->alpha = (float *)malloc(nh * sizeof(float));
    tp->bk = (float *)malloc(nd * sizeof(float));
    tp->err = (float *)malloc(nd * sizeof(float));
    if (!tp->alpha || !tp->bk || !tp->err) kerna_fatal("tape_fold_tape_init: out of memory");
    memset(tp->alpha, 0, nh * sizeof(float));
    memset(tp->bk, 0, nd * sizeof(float));
    memset(tp->err, 0, nd * sizeof(float));
}

static void kerna_tape_fold_tape_free(KernaTapeFoldTape *tp) {
    if (tp == NULL) return;
    free(tp->alpha);
    free(tp->bk);
    free(tp->err);
    memset(tp, 0, sizeof(*tp));
}

/* ========================================================================== */
/* One GDN row: step IN PLACE on a state buffer, optionally logging the tape   */
/* ========================================================================== */
/* S       [H * dh * dh] in/out, layout per head Sh[i*dh + j] (i key, j value)
 * out_row [H * dh]      RMSNorm'ed output of this row
 * q_row, k_row, v_row    [H * dh] raw inputs (q/k normalised here per head, q
 *                        then scaled by 1/sqrt(dh), exactly kerna_gdn_head_scalar)
 * wb_row, wa_row         [H] write / decay gate logits (sigmoid)
 * tape_alpha/bk/err      [H], [H*dh], [H*dh] or NULL when only verifying
 *
 * Operation order per head (same as kerna_gdn_head_scalar):
 *   S *= alpha (rounded mul)  ->  pred[j] = sum_i khat[i] * S[i,j] (fixed
 *   K-split reduction, decayed state)  ->  err[j] = v[j] - pred[j]  ->
 *   S[i,j] += bk[i] * err[j] (rounded mul, rounded add)  ->  o[j] = sum_i
 *   qhat[i] * S[i,j]  ->  RMSNorm.
 */
static void kerna_tf_step_row(float *S, float *out_row,
                              const float *q_row, const float *k_row, const float *v_row,
                              const float *wb_row, const float *wa_row,
                              int H, int dh,
                              float *tape_alpha, float *tape_bk, float *tape_err) {
    const int nn = dh * dh;
    const float inv_sqrt_dh = kerna_tf_div_rn(1.0f, sqrtf((float)dh));
    float qhat[KERNA_TAPEFOLD_MAX_DH], khat[KERNA_TAPEFOLD_MAX_DH];
    float bk[KERNA_TAPEFOLD_MAX_DH], err[KERNA_TAPEFOLD_MAX_DH], o[KERNA_TAPEFOLD_MAX_DH];
    for (int h = 0; h < H; ++h) {
        const float *qr = q_row + (size_t)h * (size_t)dh;
        const float *kr = k_row + (size_t)h * (size_t)dh;
        const float *vr = v_row + (size_t)h * (size_t)dh;
        float nq = sqrtf(kerna_tf_dot_fixed(qr, qr, dh, 1));
        float nk = sqrtf(kerna_tf_dot_fixed(kr, kr, dh, 1));
        if (nq < KERNA_GDN_L2_EPS) nq = KERNA_GDN_L2_EPS;
        if (nk < KERNA_GDN_L2_EPS) nk = KERNA_GDN_L2_EPS;
        const float qs = kerna_tf_div_rn(inv_sqrt_dh, nq);
        const float ks = kerna_tf_div_rn(1.0f, nk);
        for (int i = 0; i < dh; ++i) {
            qhat[i] = kerna_tf_mul_rn(qr[i], qs);
            khat[i] = kerna_tf_mul_rn(kr[i], ks);
        }
        const float alpha = kerna_sigmoidf(wa_row[h]);
        const float beta = kerna_sigmoidf(wb_row[h]);
        for (int i = 0; i < dh; ++i) bk[i] = kerna_tf_mul_rn(beta, khat[i]);

        float *Sh = S + (size_t)h * (size_t)nn;
        for (int e = 0; e < nn; ++e) Sh[e] = kerna_tf_mul_rn(Sh[e], alpha);
        for (int j = 0; j < dh; ++j) {
            const float pred = kerna_tf_dot_fixed(khat, Sh + j, dh, dh);
            err[j] = kerna_tf_sub_rn(vr[j], pred);
        }
        for (int i = 0; i < dh; ++i) {
            const float bi = bk[i];
            float *srow = Sh + (size_t)i * (size_t)dh;
            for (int j = 0; j < dh; ++j)
                srow[j] = kerna_tf_add_rn(srow[j], kerna_tf_mul_rn(bi, err[j]));
        }
        for (int j = 0; j < dh; ++j)
            o[j] = kerna_tf_dot_fixed(qhat, Sh + j, dh, dh);
        float ms = kerna_tf_dot_fixed(o, o, dh, 1);
        ms = kerna_tf_add_rn(kerna_tf_div_rn(ms, (float)dh), KERNA_RMS_EPS);
        const float inv_rms = kerna_tf_div_rn(1.0f, sqrtf(ms));
        float *orow = out_row + (size_t)h * (size_t)dh;
        for (int j = 0; j < dh; ++j) orow[j] = kerna_tf_mul_rn(o[j], inv_rms);

        if (tape_alpha) tape_alpha[h] = alpha;
        if (tape_bk) memcpy(tape_bk + (size_t)h * (size_t)dh, bk, (size_t)dh * sizeof(float));
        if (tape_err) memcpy(tape_err + (size_t)h * (size_t)dh, err, (size_t)dh * sizeof(float));
    }
}

/* ========================================================================== */
/* Verify: committed S_t is read-only; fills out[0..k] and the delta tape      */
/* ========================================================================== */
static void kerna_tape_fold_verify_ex(KernaTapeFoldTape *tp, float *work, KernaTensor *out,
                                      const KernaTensor *state, const KernaTensor *q,
                                      const KernaTensor *k, const KernaTensor *v,
                                      const KernaTensor *wb, const KernaTensor *wa) {
    if (!tp || !work || !out || !state || !q || !k || !v || !wb || !wa)
        kerna_fatal("tape_fold_verify: null argument");
    const int N = tp->N, H = tp->H, dh = tp->dh, D = H * dh, nn = dh * dh;
    if (q->rows != N || k->rows != N || v->rows != N)
        kerna_fatal("tape_fold_verify: q/k/v rows must equal k+1 (anchor + k candidates)");
    if (q->cols != D || k->cols != D || v->cols != D)
        kerna_fatal("tape_fold_verify: q/k/v must be [N, H*dh]");
    if (wb->rows != N || wa->rows != N || wb->cols != H || wa->cols != H)
        kerna_fatal("tape_fold_verify: wb/wa must be [N, H]");
    if (state->rows != H || state->cols != nn)
        kerna_fatal("tape_fold_verify: state must be [H, dh*dh]");
    if (out->rows != N || out->cols != D)
        kerna_fatal("tape_fold_verify: out must be [N, H*dh]");
    /* One working-state copy of S_t (never written back by verify). */
    memcpy(work, state->d, (size_t)H * (size_t)nn * sizeof(float));
    for (int r = 0; r < N; ++r) {
        const size_t ro = (size_t)r * (size_t)D;
        const size_t gh = (size_t)r * (size_t)H;
        kerna_tf_step_row(work, out->d + ro, q->d + ro, k->d + ro, v->d + ro,
                          wb->d + gh, wa->d + gh, H, dh,
                          tp->alpha + gh, tp->bk + gh * (size_t)dh, tp->err + gh * (size_t)dh);
    }
}

/* Grow-only verifier working state (single-threaded, like the v1.4.0 scratch
 * buffers); avoids a malloc/free per cycle. */
static float *g_kerna_tf_work = NULL;
static size_t g_kerna_tf_work_cap = 0;

static float *kerna_tf_work_scratch(size_t need) {
    if (need > g_kerna_tf_work_cap) {
        size_t cap = g_kerna_tf_work_cap ? g_kerna_tf_work_cap : 1024u;
        while (cap < need) cap *= 2u;
        float *p = (float *)realloc(g_kerna_tf_work, cap * sizeof(float));
        if (!p) kerna_fatal("tape_fold: out of memory");
        g_kerna_tf_work = p;
        g_kerna_tf_work_cap = cap;
    }
    return g_kerna_tf_work;
}

static void kerna_tape_fold_verify(KernaTapeFoldTape *tp, KernaTensor *out,
                                   const KernaTensor *state, const KernaTensor *q,
                                   const KernaTensor *k, const KernaTensor *v,
                                   const KernaTensor *wb, const KernaTensor *wa) {
    if (!tp) kerna_fatal("tape_fold_verify: null tape");
    float *work = kerna_tf_work_scratch((size_t)tp->H * (size_t)tp->dh * (size_t)tp->dh);
    kerna_tape_fold_verify_ex(tp, work, out, state, q, k, v, wb, wa);
}

/* ========================================================================== */
/* Fold: commit only the anchor + a accepted candidate rows into S            */
/* ========================================================================== */
/* Applies tape rows r = 0..accepted (accepted = a in [0, k], i.e. a+1 rows:
 * anchor + a candidates) to the committed state, in place:
 *     S <- alpha_r * S ; S[i,j] += bk_r[i] * err_r[j]      (r = 0..a)
 * The element operation sequence is exactly the verifier's step sequence, so
 * fold(state, tape, a) is bit-identical to the verifier's working state after
 * row a.  accepted = -1 commits nothing (full rollback / reject whole block):
 * the state is not touched.  Rows > accepted are never read, so a rejected
 * candidate cannot pollute the committed state. */
static void kerna_tape_fold_fold(KernaTensor *state, const KernaTapeFoldTape *tp, int accepted) {
    if (!state || !tp) kerna_fatal("tape_fold_fold: null argument");
    const int H = tp->H, dh = tp->dh, nn = dh * dh;
    if (state->rows != H || state->cols != nn)
        kerna_fatal("tape_fold_fold: state must be [H, dh*dh]");
    if (accepted < -1 || accepted > tp->k)
        kerna_fatal("tape_fold_fold: accepted length must be in [-1, k]");
    if (accepted < 0) return;
    for (int r = 0; r <= accepted; ++r) {
        for (int h = 0; h < H; ++h) {
            const size_t gh = (size_t)r * (size_t)H + (size_t)h;
            const float alpha = tp->alpha[gh];
            const float *bk = tp->bk + gh * (size_t)dh;
            const float *er = tp->err + gh * (size_t)dh;
            float *Sh = state->d + (size_t)h * (size_t)nn;
            for (int e = 0; e < nn; ++e) Sh[e] = kerna_tf_mul_rn(Sh[e], alpha);
            for (int i = 0; i < dh; ++i) {
                const float bi = bk[i];
                float *srow = Sh + (size_t)i * (size_t)dh;
                for (int j = 0; j < dh; ++j)
                    srow[j] = kerna_tf_add_rn(srow[j], kerna_tf_mul_rn(bi, er[j]));
            }
        }
    }
}

/* Commit path: when every draft was accepted (accepted == k) the verifier's
 * working state already is S_{t+k+1} — bit-identical to fold(state, tape, k)
 * by the rounding argument — so copy it instead of re-folding k+1 rows.  Any
 * other accepted length runs the fold kernel.  work may be NULL to force the
 * fold path. */
static void kerna_tape_fold_commit(const KernaTapeFoldTape *tp, KernaTensor *state,
                                   const float *work, int accepted) {
    if (!tp || !state) kerna_fatal("tape_fold_commit: null argument");
    if (accepted < -1 || accepted > tp->k)
        kerna_fatal("tape_fold_commit: accepted length must be in [-1, k]");
    if (accepted == tp->k && work != NULL) {
        const int H = tp->H, dh = tp->dh;
        if (state->rows != H || state->cols != dh * dh)
            kerna_fatal("tape_fold_commit: state must be [H, dh*dh]");
        memcpy(state->d, work, (size_t)H * (size_t)dh * (size_t)dh * sizeof(float));
        return;
    }
    kerna_tape_fold_fold(state, tp, accepted);
}

/* One speculative cycle with the grow-only scratch: verify (fills out and the
 * tape, committed state untouched) then commit rows 0..accepted. */
static void kerna_tape_fold_cycle(KernaTapeFoldTape *tp, KernaTensor *state, KernaTensor *out,
                                  const KernaTensor *q, const KernaTensor *k, const KernaTensor *v,
                                  const KernaTensor *wb, const KernaTensor *wa, int accepted) {
    if (!tp) kerna_fatal("tape_fold_cycle: null tape");
    float *work = kerna_tf_work_scratch((size_t)tp->H * (size_t)tp->dh * (size_t)tp->dh);
    kerna_tape_fold_verify_ex(tp, work, out, state, q, k, v, wb, wa);
    kerna_tape_fold_commit(tp, state, work, accepted);
}

/* Anchor + a accepted candidates are committed for acceptance length a. */
static inline int kerna_tape_fold_committed_rows(int accepted) { return accepted + 1; }

/* ========================================================================== */
/* Exact byte accounting: snapshot-per-candidate vs tape-and-fold             */
/* ========================================================================== */
typedef struct {
    int k, N, H, dh;
    size_t state_B;                  /* H*dh*dh*4  one full recurrent state          */
    size_t snapshot_per_candidate_B; /* N*H*dh*dh*4  candidate state copies alone    */
    size_t snapshot_baseline_B;      /* (N+1)*H*dh*dh*4  committed + N candidate     */
    size_t tape_row_B;               /* H*(2*dh+1)*4  one tape row (alpha+bk+err)    */
    size_t tape_B;                   /* N*tape_row_B                                 */
    size_t working_state_B;          /* H*dh*dh*4  one verifier scratch             */
    size_t tape_fold_total_B;        /* state_B + working_state_B + tape_B          */
    double ratio_per_row;            /* state_B / tape_row_B                         */
    double ratio_total;              /* snapshot_baseline_B / tape_fold_total_B      */
} KernaTapeFoldMem;

static KernaTapeFoldMem kerna_tape_fold_mem(int k, int H, int dh) {
    KernaTapeFoldMem m;
    memset(&m, 0, sizeof(m));
    if (k < 0 || k > KERNA_TAPEFOLD_MAX_K || H < 1 || dh < 1 || dh > KERNA_TAPEFOLD_MAX_DH)
        kerna_fatal("tape_fold_mem: bad shape (need k 0..16, H >= 1, dh 1..64)");
    const int N = k + 1;
    m.k = k; m.N = N; m.H = H; m.dh = dh;
    m.state_B = (size_t)H * (size_t)dh * (size_t)dh * sizeof(float);
    m.snapshot_per_candidate_B = (size_t)N * m.state_B;
    m.snapshot_baseline_B = (size_t)(N + 1) * m.state_B;
    m.tape_row_B = (size_t)H * (size_t)(2 * dh + 1) * sizeof(float);
    m.tape_B = (size_t)N * m.tape_row_B;
    m.working_state_B = m.state_B;
    m.tape_fold_total_B = m.state_B + m.working_state_B + m.tape_B;
    m.ratio_per_row = (m.tape_row_B > 0u) ? (double)m.state_B / (double)m.tape_row_B : 0.0;
    m.ratio_total = (m.tape_fold_total_B > 0u)
        ? (double)m.snapshot_baseline_B / (double)m.tape_fold_total_B : 0.0;
    return m;
}

/* ========================================================================== */
/* Snapshot-per-candidate baseline (same binary, paired benchmark / tests)     */
/* ========================================================================== */
/* cand_states holds N+1 full states ([H*dh*dh] each): cand_states[0] is a    */
/* copy of the committed S_t, and row r writes cand_states[r+1] from a copy   */
/* of cand_states[r] (one full-state snapshot copy per candidate).            */
/* accepted a -> the committed state becomes cand_states[a+1].                */
static size_t kerna_tf_snapshot_bytes(int N, int H, int dh) {
    return (size_t)(N + 1) * (size_t)H * (size_t)dh * (size_t)dh * sizeof(float);
}

static void kerna_tf_snapshot_verify(float *cand_states, KernaTensor *out,
                                     const KernaTensor *state, const KernaTensor *q,
                                     const KernaTensor *k, const KernaTensor *v,
                                     const KernaTensor *wb, const KernaTensor *wa,
                                     int N, int H, int dh) {
    if (!cand_states || !out || !state || !q || !k || !v || !wb || !wa)
        kerna_fatal("snapshot_verify: null argument");
    const int D = H * dh, nn = dh * dh;
    const size_t ns = (size_t)H * (size_t)nn;
    if (N < 1 || H < 1 || dh < 1 || dh > KERNA_TAPEFOLD_MAX_DH)
        kerna_fatal("snapshot_verify: bad shape");
    if (q->rows != N || k->rows != N || v->rows != N || q->cols != D || k->cols != D || v->cols != D)
        kerna_fatal("snapshot_verify: q/k/v must be [N, H*dh]");
    if (wb->rows != N || wa->rows != N || wb->cols != H || wa->cols != H)
        kerna_fatal("snapshot_verify: wb/wa must be [N, H]");
    if (state->rows != H || state->cols != nn || out->rows != N || out->cols != D)
        kerna_fatal("snapshot_verify: state [H, dh*dh] / out [N, H*dh] required");
    memcpy(cand_states, state->d, ns * sizeof(float));
    for (int r = 0; r < N; ++r) {
        float *prev = cand_states + (size_t)r * ns;
        float *next = cand_states + (size_t)(r + 1) * ns;
        memcpy(next, prev, ns * sizeof(float));                 /* snapshot copy */
        const size_t ro = (size_t)r * (size_t)D;
        const size_t gh = (size_t)r * (size_t)H;
        kerna_tf_step_row(next, out->d + ro, q->d + ro, k->d + ro, v->d + ro,
                          wb->d + gh, wa->d + gh, H, dh, NULL, NULL, NULL);
    }
}

static void kerna_tf_snapshot_commit(KernaTensor *state, const float *cand_states,
                                     int N, int H, int dh, int accepted) {
    if (!state || !cand_states) kerna_fatal("snapshot_commit: null argument");
    if (N < 1 || H < 1 || dh < 1 || accepted < -1 || accepted > N - 1)
        kerna_fatal("snapshot_commit: bad accepted length");
    if (accepted < 0) return;
    if (state->rows != H || state->cols != dh * dh)
        kerna_fatal("snapshot_commit: state must be [H, dh*dh]");
    const size_t ns = (size_t)H * (size_t)dh * (size_t)dh;
    memcpy(state->d, cand_states + (size_t)(accepted + 1) * ns, ns * sizeof(float));
}

#endif /* KERNA_TAPE_FOLD_H */
