/* ------------------------------------------------------------------------- */
/* Kerna v1.49.0: runtime/kerna_rownorm.h                                      */
/*                                                                            */
/* RowNorm LM-Head Optimizer helper — pure C11, static entry points only,     */
/* caller-provided scratch (zero heap, zero KernaCtx arena use -> arena       */
/* delta 0).  Encodes R66 Part 2a (ADOPT; clean-room C11 of the projected     */
/* RowNorm LM-head update PRN(G) = P·RN(P·G) — no external code copied).      */
/*                                                                            */
/* R66 Part 2a measured (toy 2-layer LM d=48, vocab 32, Muon wd-scaled        */
/* backbone, 800 steps, 3 seeds, only the LM-head optimizer swapped):         */
/*   - adamw_head  : val CE 1.5583, final-step row diameter D(S) 0.001033,    */
/*                   Hilbert RMS perturbation 0.00532, spectral norm 0.00368  */
/*   - muon_head   : val CE 1.5524, D(S) 0.000227, Hilbert 0.00197            */
/*   - rownorm_head: val CE 1.5406, D(S) 0.0001575, Hilbert 0.001685          */
/*     -> step row diameter 6.56x lower and Hilbert RMS perturbation 3.16x    */
/*        lower than the AdamW head (worst seed also lower), CE -0.0177       */
/*        (no loss penalty), val acc TIE; 1.44x lower D(S) than Muon head.    */
/*                                                                            */
/* The update this header implements (OPT2026 Eq.7, O(V·d) per step):        */
/*   Gc    = G - 1·mean_rows(G)                    (P G;  row-centre)          */
/*   rn[i] = Gc[i] / ||Gc[i]||_2   (0 if norm <= 1e-8)                         */
/*   PRN   = rn - 1·mean_rows(rn)                  (P RN(P G))                 */
/*   S_RN  = -(eta/2) · PRN                        (applied magnitude =        */
/*              (eta/2)·PRN; rows land in a common ball -> D(S_RN) <= eta)    */
/*   W    <- W·(1 - lr·wd) - S_RN                                              */
/* With eta = lr_head = lr this is exactly R66's rownorm head step            */
/* (applied = PRN · (lr·0.5), routed through a Muon(wd-scaled) backbone).     */
/*                                                                            */
/* SIMD fast paths (AVX-512 16-lane, AVX2 8-lane, compiled when KERNA_HAS_*): */
/*   - column means / column sums vectorise across columns (each column sums  */
/*     rows ascending — bit-identical per column);                            */
/*   - the row sum-of-squares uses ONE canonical grouping for every path:     */
/*     per lane l in 0..15, lane[l] += (g[c+l]-mean[c+l])^2 over 16-wide      */
/*     chunks in ascending order, then lanes summed left to right, then the   */
/*     scalar tail — AVX-512 one 16-lane accumulator, AVX2 two 8-lane         */
/*     accumulators (lanes 0..7 / 8..15), scalar an explicit 16-float array;  */
/*   - elementwise subtract / multiply vectorised at any lane width;          */
/*   so AVX-512 == AVX2 == scalar is BIT-IDENTICAL (0 differing bits).        */
/*   The active tier comes from the v1.45.0 dispatch layer                    */
/*   (kerna_dispatch_arch + kerna_simd_enabled() scalar kill switch).         */
/*                                                                            */
/* Threading: kerna_rownorm_prn_pool(ctx,...) / _apply_pool split columns for */
/* the column reductions (each column owned by one worker) and rows for the   */
/* row-wise passes; every element is produced by one worker in the same       */
/* operation order -> 4T == 1T is BIT-EXACT.                                  */
/*                                                                            */
/* API (all static; 0 on success, -1 on invalid input unless stated):         */
/*   kerna_rownorm_version() -> int (KERNA_ROWNORM_VERSION = 14900)           */
/*   kerna_rownorm_scratch_floats(rows, cols) -> size_t (cols + rows floats)  */
/*   kerna_rownorm_simd_path() -> int  0 scalar / 2 AVX2 / 512 AVX-512        */
/*   kerna_rownorm_prn_f32(G, rows, cols, out, scratch) -> int                */
/*       out = PRN(G) = P RN(P G), G/out row-major [rows][cols]               */
/*   kerna_rownorm_prn_pool(ctx, G, rows, cols, out, scratch) -> int           */
/*   kerna_rownorm_apply_f32(W, G, rows, cols, eta, lr, wd, applied, scratch)  */
/*       applied (rows*cols caller buffer) = (eta/2)(-PRN(G));                */
/*       W <- W·(1 - lr·wd) - applied; out/applied may not alias W/G           */
/*   kerna_rownorm_apply_pool(ctx, ...) -> int                                 */
/*   kerna_rownorm_row_diameter(S, rows, cols) -> double   D(S)=max_{i<j}||si-sj||_2 */
/*   kerna_rownorm_hilbert_rms(S, rows, cols, H, n_hidden) -> double           */
/*       R66 Hilbert perturbation: sqrt(mean_k (max_i(S h_k)_i - min_i(S h_k)_i)^2) */
/*   kerna_rownorm_row_mean_max(S, rows, cols) -> double   max_c |mean_r S[r][c]| */
/*   kerna_rownorm_flops(rows, cols) -> double   analytic O(V·d) accounting    */
/*                                                                            */
/* Static data: none mutable (no tables, no globals).  No .init_array, no     */
/* constructor, no heap calls.                                                */
/* ------------------------------------------------------------------------- */
#ifndef KERNA_ROWNORM_H
#define KERNA_ROWNORM_H

#include <stdint.h>
#include <stddef.h>
#include <string.h>
#include <math.h>

#if defined(__clang__)
#define KERNA_RN_NOVEC _Pragma("clang loop vectorize(disable) interleave(disable)")
#else
#define KERNA_RN_NOVEC
#endif

#define KERNA_ROWNORM_VERSION  14900
#define KERNA_ROWNORM_EPS      1e-8f

static inline int kerna_rownorm_version(void) { return KERNA_ROWNORM_VERSION; }

/* Scratch floats for PRN of a rows x cols matrix: mean[cols] + invn[rows]. */
static inline size_t kerna_rownorm_scratch_floats(int rows, int cols)
{
    if (rows <= 0 || cols <= 0) return 0;
    return (size_t)cols + (size_t)rows;
}

/* Active SIMD path: 0 portable scalar, 2 AVX2, 512 AVX-512 (same pattern as
 * kerna_muon_simd_path / kerna_dp_simd_path). */
static int kerna_rownorm_simd_path(void)
{
#if !defined(KERNA_NO_SIMD)
    if (!kerna_simd_enabled()) return 0;
    const int lvl = kerna_dispatch_arch_simd_level(kerna_dispatch_arch());
#if KERNA_HAS_AVX512
    if (lvl >= 512) return 512;
#endif
#if KERNA_HAS_AVX2
    if (lvl >= 2) return 2;
#endif
#endif
    return 0;
}

/* ------------------------------------------------------------------------- */
/* Scalar primitives (canonical evaluation order)                             */
/* ------------------------------------------------------------------------- */

/* mean[c] = (sum_{r<rows} src[r*cols+c]) * inv_rows for columns [c0, c1). */
static void kerna_rn_mean_cols_scalar(const float *src, int rows, int cols, float inv_rows,
                                      float *mean, int c0, int c1)
{
    for (int c = c0; c < c1; c++) {
        float s = 0.0f;
        KERNA_RN_NOVEC
        for (int r = 0; r < rows; r++) s = s + src[(size_t)r * (size_t)cols + (size_t)c];
        mean[c] = s * inv_rows;
    }
}

/* Canonical row sum of squares of (g - mean): 16-lane lane[l] accumulates
 * (g[c+l]-mean[c+l])^2 over 16-wide chunks ascending, lanes summed 0..15
 * left to right, then the scalar tail.  Every path uses this grouping. */
static float kerna_rn_row_ss_scalar(const float *g, const float *mean, int cols)
{
    float lane[16];
    for (int l = 0; l < 16; l++) lane[l] = 0.0f;
    int c = 0;
    for (; c + 16 <= cols; c += 16) {
        KERNA_RN_NOVEC
        for (int l = 0; l < 16; l++) {
            const float v = g[c + l] - mean[c + l];
            lane[l] = lane[l] + v * v;
        }
    }
    float s = 0.0f;
    KERNA_RN_NOVEC
    for (int l = 0; l < 16; l++) s = s + lane[l];
    KERNA_RN_NOVEC
    for (; c < cols; c++) {
        const float v = g[c] - mean[c];
        s = s + v * v;
    }
    return s;
}

/* out[c] = (g[c] - mean[c]) * inv for c in [0, cols). */
static void kerna_rn_norm_row_scalar(const float *g, const float *mean, int cols, float inv,
                                     float *out)
{
    for (int c = 0; c < cols; c++) out[c] = (g[c] - mean[c]) * inv;
}

/* out[c] -= mean[c] for c in [0, cols). */
static void kerna_rn_sub_row_scalar(float *out, const float *mean, int cols)
{
    for (int c = 0; c < cols; c++) out[c] = out[c] - mean[c];
}

/* ------------------------------------------------------------------------- */
/* AVX2 primitives (compiled when KERNA_HAS_AVX2)                             */
/* ------------------------------------------------------------------------- */
#if KERNA_HAS_AVX2 && !defined(KERNA_NO_SIMD)
static void kerna_rn_mean_cols_avx2(const float *src, int rows, int cols, float inv_rows,
                                    float *mean, int c0, int c1)
{
    const __m256 vinv = _mm256_set1_ps(inv_rows);
    int c = c0;
    for (; c + 8 <= c1; c += 8) {
        __m256 acc = _mm256_setzero_ps();
        for (int r = 0; r < rows; r++)
            acc = _mm256_add_ps(acc, _mm256_loadu_ps(src + (size_t)r * (size_t)cols + (size_t)c));
        _mm256_storeu_ps(mean + c, _mm256_mul_ps(acc, vinv));
    }
    for (; c < c1; c++) {
        float s = 0.0f;
        KERNA_RN_NOVEC
        for (int r = 0; r < rows; r++) s = s + src[(size_t)r * (size_t)cols + (size_t)c];
        mean[c] = s * inv_rows;
    }
}

static float kerna_rn_row_ss_avx2(const float *g, const float *mean, int cols)
{
    __m256 lo = _mm256_setzero_ps();
    __m256 hi = _mm256_setzero_ps();
    int c = 0;
    for (; c + 16 <= cols; c += 16) {
        const __m256 v0 = _mm256_sub_ps(_mm256_loadu_ps(g + c), _mm256_loadu_ps(mean + c));
        const __m256 v1 = _mm256_sub_ps(_mm256_loadu_ps(g + c + 8), _mm256_loadu_ps(mean + c + 8));
        lo = _mm256_add_ps(lo, _mm256_mul_ps(v0, v0));
        hi = _mm256_add_ps(hi, _mm256_mul_ps(v1, v1));
    }
    float f[16];
    _mm256_storeu_ps(f, lo);
    _mm256_storeu_ps(f + 8, hi);
    float s = 0.0f;
    KERNA_RN_NOVEC
    for (int l = 0; l < 16; l++) s = s + f[l];
    KERNA_RN_NOVEC
    for (; c < cols; c++) {
        const float v = g[c] - mean[c];
        s = s + v * v;
    }
    return s;
}

static void kerna_rn_norm_row_avx2(const float *g, const float *mean, int cols, float inv,
                                   float *out)
{
    const __m256 vinv = _mm256_set1_ps(inv);
    int c = 0;
    for (; c + 8 <= cols; c += 8) {
        const __m256 v = _mm256_sub_ps(_mm256_loadu_ps(g + c), _mm256_loadu_ps(mean + c));
        _mm256_storeu_ps(out + c, _mm256_mul_ps(v, vinv));
    }
    for (; c < cols; c++) out[c] = (g[c] - mean[c]) * inv;
}

static void kerna_rn_sub_row_avx2(float *out, const float *mean, int cols)
{
    int c = 0;
    for (; c + 8 <= cols; c += 8) {
        const __m256 v = _mm256_sub_ps(_mm256_loadu_ps(out + c), _mm256_loadu_ps(mean + c));
        _mm256_storeu_ps(out + c, v);
    }
    for (; c < cols; c++) out[c] = out[c] - mean[c];
}
#endif /* KERNA_HAS_AVX2 && !KERNA_NO_SIMD */

/* ------------------------------------------------------------------------- */
/* AVX-512 primitives (compiled when KERNA_HAS_AVX512)                        */
/* ------------------------------------------------------------------------- */
#if KERNA_HAS_AVX512 && !defined(KERNA_NO_SIMD)
static void kerna_rn_mean_cols_avx512(const float *src, int rows, int cols, float inv_rows,
                                      float *mean, int c0, int c1)
{
    const __m512 vinv = _mm512_set1_ps(inv_rows);
    int c = c0;
    for (; c + 16 <= c1; c += 16) {
        __m512 acc = _mm512_setzero_ps();
        for (int r = 0; r < rows; r++)
            acc = _mm512_add_ps(acc, _mm512_loadu_ps(src + (size_t)r * (size_t)cols + (size_t)c));
        _mm512_storeu_ps(mean + c, _mm512_mul_ps(acc, vinv));
    }
    for (; c < c1; c++) {
        float s = 0.0f;
        KERNA_RN_NOVEC
        for (int r = 0; r < rows; r++) s = s + src[(size_t)r * (size_t)cols + (size_t)c];
        mean[c] = s * inv_rows;
    }
}

static float kerna_rn_row_ss_avx512(const float *g, const float *mean, int cols)
{
    __m512 acc = _mm512_setzero_ps();
    int c = 0;
    for (; c + 16 <= cols; c += 16) {
        const __m512 v = _mm512_sub_ps(_mm512_loadu_ps(g + c), _mm512_loadu_ps(mean + c));
        acc = _mm512_add_ps(acc, _mm512_mul_ps(v, v));
    }
    float f[16];
    _mm512_storeu_ps(f, acc);
    float s = 0.0f;
    KERNA_RN_NOVEC
    for (int l = 0; l < 16; l++) s = s + f[l];
    KERNA_RN_NOVEC
    for (; c < cols; c++) {
        const float v = g[c] - mean[c];
        s = s + v * v;
    }
    return s;
}

static void kerna_rn_norm_row_avx512(const float *g, const float *mean, int cols, float inv,
                                     float *out)
{
    const __m512 vinv = _mm512_set1_ps(inv);
    int c = 0;
    for (; c + 16 <= cols; c += 16) {
        const __m512 v = _mm512_sub_ps(_mm512_loadu_ps(g + c), _mm512_loadu_ps(mean + c));
        _mm512_storeu_ps(out + c, _mm512_mul_ps(v, vinv));
    }
    for (; c < cols; c++) out[c] = (g[c] - mean[c]) * inv;
}

static void kerna_rn_sub_row_avx512(float *out, const float *mean, int cols)
{
    int c = 0;
    for (; c + 16 <= cols; c += 16) {
        const __m512 v = _mm512_sub_ps(_mm512_loadu_ps(out + c), _mm512_loadu_ps(mean + c));
        _mm512_storeu_ps(out + c, v);
    }
    for (; c < cols; c++) out[c] = out[c] - mean[c];
}
#endif /* KERNA_HAS_AVX512 && !KERNA_NO_SIMD */

/* ------------------------------------------------------------------------- */
/* Tier dispatchers (path: 0 scalar / 2 AVX2 / 512 AVX-512)                   */
/* ------------------------------------------------------------------------- */
static void kerna_rn_mean_cols(int path, const float *src, int rows, int cols, float inv_rows,
                               float *mean, int c0, int c1)
{
#if KERNA_HAS_AVX512 && !defined(KERNA_NO_SIMD)
    if (path == 512) { kerna_rn_mean_cols_avx512(src, rows, cols, inv_rows, mean, c0, c1); return; }
#endif
#if KERNA_HAS_AVX2 && !defined(KERNA_NO_SIMD)
    if (path == 2) { kerna_rn_mean_cols_avx2(src, rows, cols, inv_rows, mean, c0, c1); return; }
#endif
    (void)path;
    kerna_rn_mean_cols_scalar(src, rows, cols, inv_rows, mean, c0, c1);
}

static float kerna_rn_row_ss(int path, const float *g, const float *mean, int cols)
{
#if KERNA_HAS_AVX512 && !defined(KERNA_NO_SIMD)
    if (path == 512) return kerna_rn_row_ss_avx512(g, mean, cols);
#endif
#if KERNA_HAS_AVX2 && !defined(KERNA_NO_SIMD)
    if (path == 2) return kerna_rn_row_ss_avx2(g, mean, cols);
#endif
    (void)path;
    return kerna_rn_row_ss_scalar(g, mean, cols);
}

static void kerna_rn_norm_row(int path, const float *g, const float *mean, int cols, float inv,
                              float *out)
{
#if KERNA_HAS_AVX512 && !defined(KERNA_NO_SIMD)
    if (path == 512) { kerna_rn_norm_row_avx512(g, mean, cols, inv, out); return; }
#endif
#if KERNA_HAS_AVX2 && !defined(KERNA_NO_SIMD)
    if (path == 2) { kerna_rn_norm_row_avx2(g, mean, cols, inv, out); return; }
#endif
    (void)path;
    kerna_rn_norm_row_scalar(g, mean, cols, inv, out);
}

static void kerna_rn_sub_row(int path, float *out, const float *mean, int cols)
{
#if KERNA_HAS_AVX512 && !defined(KERNA_NO_SIMD)
    if (path == 512) { kerna_rn_sub_row_avx512(out, mean, cols); return; }
#endif
#if KERNA_HAS_AVX2 && !defined(KERNA_NO_SIMD)
    if (path == 2) { kerna_rn_sub_row_avx2(out, mean, cols); return; }
#endif
    (void)path;
    kerna_rn_sub_row_scalar(out, mean, cols);
}

/* ------------------------------------------------------------------------- */
/* PRN core (pass workers shared by 1T and ctx->pool)                         */
/* ------------------------------------------------------------------------- */
typedef struct {
    const float *G;
    float *out;
    float *mean;      /* [cols] column mean, reused for the second centering */
    float *invn;      /* [rows] inverse centred row norms                    */
    int rows, cols;
    float inv_rows;
    int path;
} kerna_rn_job_t;

/* pass 1: column mean of G (columns split over workers). */
static void kerna_rn_w_mean(void *argp, int tid, int nth)
{
    kerna_rn_job_t *jb = (kerna_rn_job_t *)argp;
    int c0, c1;
    kerna_split_range(jb->cols, tid, nth, &c0, &c1);
    if (c0 >= c1) return;
    kerna_rn_mean_cols(jb->path, jb->G, jb->rows, jb->cols, jb->inv_rows, jb->mean, c0, c1);
}

/* pass 2: invn[r] = 1/||Gc[r]|| (0 if norm <= eps) (rows split). */
static void kerna_rn_w_invn(void *argp, int tid, int nth)
{
    kerna_rn_job_t *jb = (kerna_rn_job_t *)argp;
    int r0, r1;
    kerna_split_range(jb->rows, tid, nth, &r0, &r1);
    for (int r = r0; r < r1; r++) {
        const float *gr = jb->G + (size_t)r * (size_t)jb->cols;
        const float ss = kerna_rn_row_ss(jb->path, gr, jb->mean, jb->cols);
        const float norm = sqrtf(ss);
        jb->invn[r] = (norm > KERNA_ROWNORM_EPS) ? (1.0f / norm) : 0.0f;
    }
}

/* pass 3: out[r] = (G[r] - mean) * invn[r] (rows split). */
static void kerna_rn_w_norm(void *argp, int tid, int nth)
{
    kerna_rn_job_t *jb = (kerna_rn_job_t *)argp;
    int r0, r1;
    kerna_split_range(jb->rows, tid, nth, &r0, &r1);
    for (int r = r0; r < r1; r++) {
        kerna_rn_norm_row(jb->path,
                          jb->G + (size_t)r * (size_t)jb->cols, jb->mean, jb->cols,
                          jb->invn[r], jb->out + (size_t)r * (size_t)jb->cols);
    }
}

/* pass 4: mean2 = column mean of the normalised rows, written over mean (columns split). */
static void kerna_rn_w_mean2(void *argp, int tid, int nth)
{
    kerna_rn_job_t *jb = (kerna_rn_job_t *)argp;
    int c0, c1;
    kerna_split_range(jb->cols, tid, nth, &c0, &c1);
    if (c0 >= c1) return;
    kerna_rn_mean_cols(jb->path, jb->out, jb->rows, jb->cols, jb->inv_rows, jb->mean, c0, c1);
}

/* pass 5: out[r] -= mean2 (rows split). */
static void kerna_rn_w_sub(void *argp, int tid, int nth)
{
    kerna_rn_job_t *jb = (kerna_rn_job_t *)argp;
    int r0, r1;
    kerna_split_range(jb->rows, tid, nth, &r0, &r1);
    for (int r = r0; r < r1; r++)
        kerna_rn_sub_row(jb->path, jb->out + (size_t)r * (size_t)jb->cols, jb->mean, jb->cols);
}

static int kerna_rownorm_prn_core(const float *G, int rows, int cols, float *out,
                                  float *scratch, int path, KernaPool *pool, int threads)
{
    if (!G || !out || !scratch || rows <= 0 || cols <= 0) return -1;
    kerna_rn_job_t jb;
    jb.G = G; jb.out = out;
    jb.mean = scratch;
    jb.invn = scratch + cols;
    jb.rows = rows; jb.cols = cols;
    jb.inv_rows = 1.0f / (float)rows;
    jb.path = path;
    if (pool != NULL && threads > 1) {
        kerna_pool_run_n(pool, kerna_rn_w_mean, &jb, threads);
        kerna_pool_run_n(pool, kerna_rn_w_invn, &jb, threads);
        kerna_pool_run_n(pool, kerna_rn_w_norm, &jb, threads);
        kerna_pool_run_n(pool, kerna_rn_w_mean2, &jb, threads);
        kerna_pool_run_n(pool, kerna_rn_w_sub, &jb, threads);
    } else {
        kerna_rn_w_mean(&jb, 0, 1);
        kerna_rn_w_invn(&jb, 0, 1);
        kerna_rn_w_norm(&jb, 0, 1);
        kerna_rn_w_mean2(&jb, 0, 1);
        kerna_rn_w_sub(&jb, 0, 1);
    }
    return 0;
}

/* out = PRN(G) = P RN(P G), 1T.  G/out are row-major [rows][cols]; scratch is
 * kerna_rownorm_scratch_floats(rows, cols) floats (caller memory). */
static int kerna_rownorm_prn_f32(const float *G, int rows, int cols, float *out, float *scratch)
{
    return kerna_rownorm_prn_core(G, rows, cols, out, scratch, kerna_rownorm_simd_path(),
                                  NULL, 1);
}

/* Same kernel over ctx->pool (4T == 1T bit-exact).  Tiny work falls back to 1T. */
static int kerna_rownorm_prn_pool(KernaCtx *ctx, const float *G, int rows, int cols,
                                  float *out, float *scratch)
{
    if (!G || !out || !scratch || rows <= 0 || cols <= 0) return -1;
    KernaPool *pool = NULL;
    int threads = 1;
    if (ctx && ctx->pool && ctx->threads > 1 && rows > 1) {
        const long long work = 8LL * (long long)rows * (long long)cols;
        if (work >= kerna_par_min_work()) {
            pool = ctx->pool;
            threads = ctx->threads;
        }
    }
    return kerna_rownorm_prn_core(G, rows, cols, out, scratch, kerna_rownorm_simd_path(),
                                  pool, threads);
}

static int kerna_rownorm_apply_core(float *W, const float *G, int rows, int cols,
                                    float eta, float lr, float wd, float *applied,
                                    float *scratch, int path, KernaPool *pool, int threads)
{
    if (!W || !G || !applied || !scratch || rows <= 0 || cols <= 0) return -1;
    if (kerna_rownorm_prn_core(G, rows, cols, applied, scratch, path, pool, threads) != 0)
        return -1;
    const float half_eta = eta * 0.5f;
    const float decay = 1.0f - lr * wd;
    const size_t n = (size_t)rows * (size_t)cols;
    for (size_t i = 0; i < n; i++) {
        const float a = applied[i] * half_eta;   /* S_RN magnitude */
        applied[i] = a;
        W[i] = W[i] * decay - a;                 /* W <- W(1 - lr*wd) - S_RN */
    }
    return 0;
}

/* LM-head step: applied = (eta/2)*PRN(G) (row diameter <= eta),
 * W <- W*(1 - lr*wd) - applied.  applied is a rows*cols caller buffer. */
static int kerna_rownorm_apply_f32(float *W, const float *G, int rows, int cols,
                                   float eta, float lr, float wd, float *applied,
                                   float *scratch)
{
    return kerna_rownorm_apply_core(W, G, rows, cols, eta, lr, wd, applied, scratch,
                                    kerna_rownorm_simd_path(), NULL, 1);
}

static int kerna_rownorm_apply_pool(KernaCtx *ctx, float *W, const float *G, int rows, int cols,
                                    float eta, float lr, float wd, float *applied,
                                    float *scratch)
{
    if (!W || !G || !applied || !scratch || rows <= 0 || cols <= 0) return -1;
    KernaPool *pool = NULL;
    int threads = 1;
    if (ctx && ctx->pool && ctx->threads > 1 && rows > 1) {
        const long long work = 8LL * (long long)rows * (long long)cols;
        if (work >= kerna_par_min_work()) {
            pool = ctx->pool;
            threads = ctx->threads;
        }
    }
    return kerna_rownorm_apply_core(W, G, rows, cols, eta, lr, wd, applied, scratch,
                                    kerna_rownorm_simd_path(), pool, threads);
}

/* ------------------------------------------------------------------------- */
/* R66 Part 2a geometry metrics                                               */
/* ------------------------------------------------------------------------- */

/* D(S) = max_{i<j} ||s_i - s_j||_2 over rows (double accumulation, brute force). */
static double kerna_rownorm_row_diameter(const float *S, int rows, int cols)
{
    if (!S || rows <= 1 || cols <= 0) return 0.0;
    double dmax = 0.0;
    for (int i = 0; i < rows; i++) {
        const float *si = S + (size_t)i * (size_t)cols;
        for (int j = i + 1; j < rows; j++) {
            const float *sj = S + (size_t)j * (size_t)cols;
            double ss = 0.0;
            for (int c = 0; c < cols; c++) {
                const double d = (double)si[c] - (double)sj[c];
                ss += d * d;
            }
            const double d = sqrt(ss);
            if (d > dmax) dmax = d;
        }
    }
    return dmax;
}

/* Empirical Hilbert (projective) RMS perturbation of a head update S:
 * for each hidden h (row of H, n_hidden x cols), q(h) = max_i (S h)_i -
 * min_i (S h)_i; returns sqrt(mean_k q(h_k)^2). */
static double kerna_rownorm_hilbert_rms(const float *S, int rows, int cols,
                                        const float *H, int n_hidden)
{
    if (!S || !H || rows <= 1 || cols <= 0 || n_hidden <= 0) return 0.0;
    double acc = 0.0;
    for (int k = 0; k < n_hidden; k++) {
        const float *hk = H + (size_t)k * (size_t)cols;
        double mn = 0.0, mx = 0.0;
        for (int i = 0; i < rows; i++) {
            const float *si = S + (size_t)i * (size_t)cols;
            double dot = 0.0;
            for (int c = 0; c < cols; c++) dot += (double)si[c] * (double)hk[c];
            if (i == 0 || dot < mn) mn = dot;
            if (i == 0 || dot > mx) mx = dot;
        }
        const double q = mx - mn;
        acc += q * q;
    }
    return sqrt(acc / (double)n_hidden);
}

/* max_c |mean_r S[r][c]| (PRN's second projection makes this ~0). */
static double kerna_rownorm_row_mean_max(const float *S, int rows, int cols)
{
    if (!S || rows <= 0 || cols <= 0) return 0.0;
    double worst = 0.0;
    for (int c = 0; c < cols; c++) {
        double s = 0.0;
        for (int r = 0; r < rows; r++) s += (double)S[(size_t)r * (size_t)cols + (size_t)c];
        s /= (double)rows;
        const double a = (s < 0.0) ? -s : s;
        if (a > worst) worst = a;
    }
    return worst;
}

/* Analytic O(V*d) FLOPs of one PRN step (arithmetic count, not a hardware MFU claim):
 * col mean (Vd add + d mul) + centered square/accumulate (3Vd) + normalise
 * (2Vd) + mean2 (Vd add + d mul) + subtract (Vd) = 8*V*d + 2*d + V. */
static double kerna_rownorm_flops(int rows, int cols)
{
    if (rows <= 0 || cols <= 0) return 0.0;
    return 8.0 * (double)rows * (double)cols + 2.0 * (double)cols + (double)rows;
}

#endif /* KERNA_ROWNORM_H */
