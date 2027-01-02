/* ------------------------------------------------------------------------- */
/* Kerna v1.48.0: runtime/kerna_muon.h                                        */
/*                                                                            */
/* Muon Newton-Schulz 5-step (NS5) orthogonalisation kernel — pure C11,       */
/* static entry points only, caller-provided scratch (zero heap, zero         */
/* KernaCtx arena use -> arena delta 0).  Encodes the R65 Muon update          */
/* (arXiv:2612.45397v1 family; clean-room re-derivation of the quintic        */
/* Newton-Schulz iteration used by the Muon optimiser — no external code      */
/* copied).                                                                   */
/*                                                                            */
/* R65's measured CPU bottleneck (Part 1 bake-off, d=64 60k toy LM):          */
/*   Muon crushed AdamW on equal tokens (val acc 0.9963 vs 0.9389, state      */
/*   59.2 % of AdamW) and on equal FLOPs (-23.9 % FLOPs-to-target), and beat  */
/*   AdamW/AdaGrad in KL distillation (1.40x wall speedup) — but the Python   */
/*   NS5 (5 iterations of 3 matmuls per 64x64 matrix, 12 matrices/step) was   */
/*   the +55 % wall-clock overhead (58.1 vs 37.4 ms/step).  This header is    */
/*   the C11 kernel for that bottleneck: the exact R65 NS5 sequence            */
/*                                                                            */
/*     X <- G / (||G||_F + 1e-7)                                              */
/*     if rows > cols: X <- X^T          (work on p = min(m,n) rows)          */
/*     repeat 5 times:                                                        */
/*       A  = X X^T                                                           */
/*       B  = b*A + c*(A A)              a=3.4445 b=-4.7750 c=2.0315         */
/*       X  = a*X + B X                                                       */
/*     if transposed: X <- X^T                                                */
/*                                                                            */
/* SIMD fast paths:                                                           */
/*   - AVX-512 (16 lanes, compiled when KERNA_HAS_AVX512) and AVX2 (8 lanes,  */
/*     compiled when KERNA_HAS_AVX2) vectorise across the output-column axis  */
/*     only: each SIMD lane accumulates k = 0,1,... in the exact scalar order  */
/*     from 0.0f with separate rounded multiply + add (no FMA), so the       */
/*     AVX-512, AVX2 and scalar paths are BIT-IDENTICAL (0 differing bits).  */
/*   - the active tier comes from the v1.45.0 runtime dispatch layer          */
/*     (kerna_dispatch_arch: CPUID/XGETBV + compiled tier + KERNA_SIMD cap;   */
/*     kerna_simd_enabled() scalar kill switch), so a -march=native binary    */
/*     stays SIGILL-free on older CPUs.                                       */
/*                                                                            */
/* Threading: kerna_muon_ns5_pool(ctx, ...) splits each stage across rows of  */
/* the score/matrix stage over ctx->pool; every row is produced by exactly    */
/* one worker with the same operation order, so 4T == 1T is BIT-EXACT.        */
/*                                                                            */
/* Optional wd_scale helpers mirror R65's shrinkage-rate matching utility:    */
/*   per-update matrix shrinkage ratio   r_t = wd * ||W_t||_F / ||u_t||_F      */
/*   (the lr cancels; decoupled weight decay's Frobenius move divided by the  */
/*   optimiser update's Frobenius move).  R65 rescaled Muon's wd on the       */
/*   calibration seed so that r_t equalled AdamW's (wd 0.01916 from 0.1,      */
/*   matching 1.0003x at calibration; it drifted to 1.17x during training).   */
/*     kerna_muon_shrink_ratio(wd, W, U, count)                               */
/*     kerna_muon_wd_for_shrink(target_ratio, W, U, count)                    */
/*     kerna_muon_wd_refine(wd, r_measured, r_target)   (calibration step)    */
/*     kerna_muon_ns5_flops(m, n, steps)   (R65 analytic 2*MAC accounting)    */
/*                                                                            */
/* API (all static; 0 on success, -1 on invalid input unless stated):         */
/*   kerna_muon_version() -> int (KERNA_MUON_VERSION = 14800)                 */
/*   kerna_muon_ns5_scratch_floats(m, n) -> size_t (0 invalid)                */
/*   kerna_muon_ns5_f32(X, m, n, scratch) -> int   in-place NS5, caller buf  */
/*   kerna_muon_ns5_pool(ctx, X, m, n, scratch) -> int   4T == 1T bit-exact  */
/*   kerna_muon_simd_path() -> int   0 scalar / 2 AVX2 / 512 AVX-512          */
/*   kerna_muon_shrink_ratio(wd, W, U, count) -> float                        */
/*   kerna_muon_wd_for_shrink(target_ratio, W, U, count) -> float             */
/*   kerna_muon_wd_refine(wd, r_measured, r_target) -> float                  */
/*   kerna_muon_ns5_flops(m, n, steps) -> double                              */
/*   kerna_muon_fro_norm(M, count) -> double                                  */
/*                                                                            */
/* Static data: kerna_muon_ns5_coef[3] (12 B, const -> .rodata).  No          */
/* .init_array, no constructor, no mutable globals, no heap calls.            */
/* ------------------------------------------------------------------------- */
#ifndef KERNA_MUON_H
#define KERNA_MUON_H

#include <stdint.h>
#include <stddef.h>
#include <string.h>
#include <math.h>

/* Strict scalar evaluation order: stop the compiler from vectorising the
 * k-reductions (a reordered sum would break scalar == SIMD bit-exactness). */
#if defined(__clang__)
#define KERNA_MUON_NOVEC _Pragma("clang loop vectorize(disable) interleave(disable)")
#else
#define KERNA_MUON_NOVEC
#endif

#define KERNA_MUON_VERSION      14800
#define KERNA_MUON_NS5_STEPS    5

/* R65 NS5 quintic coefficients: a, b, c (X <- a*X + (b*A + c*A*A) X). */
static const float kerna_muon_ns5_coef[3] = { 3.4445f, -4.7750f, 2.0315f };

static inline int kerna_muon_version(void) { return KERNA_MUON_VERSION; }

/* Scratch floats needed by kerna_muon_ns5_f32 / _pool for an m x n matrix:
 *   Xw [p*q]  working matrix        (p = min(m,n), q = max(m,n))
 *   Yw [p*q]  B X product
 *   XT [p*q]  transpose of Xw (q x p rows, column-contiguous for the gram)
 *   A  [p*p]  X X^T
 *   Bm [p*p]  b*A + c*(A A)
 * Total 3*p*q + 2*p*p floats.  0 for invalid dims. */
static inline size_t kerna_muon_ns5_scratch_floats(int m, int n)
{
    if (m <= 0 || n <= 0) return 0;
    const size_t p = (size_t)(m < n ? m : n);
    const size_t q = (size_t)(m < n ? n : m);
    return (size_t)3 * p * q + (size_t)2 * p * p;
}

/* Active SIMD path: 0 portable scalar, 2 AVX2, 512 AVX-512 (same pattern as
 * kerna_dp_simd_path / kerna_reglut_simd_path: runtime dispatch arch, with
 * kerna_simd_enabled() as the scalar kill switch). */
static int kerna_muon_simd_path(void)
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
/* Scalar primitives (exact reference evaluation order)                       */
/* ------------------------------------------------------------------------- */

/* dst[c*rows + r] = src[r*cols + c] for rows r in [r0, r1). */
static void kerna_muon_transpose_rows(const float *src, int rows, int cols,
                                      float *dst, int r0, int r1)
{
    for (int r = r0; r < r1; r++) {
        const float *sr = src + (size_t)r * (size_t)cols;
        for (int c = 0; c < cols; c++)
            dst[(size_t)c * (size_t)rows + (size_t)r] = sr[c];
    }
}

/* A[i][j] = sum_{k<q} Xw[i][k] * XT[k][j], XT[k][j] = Xw[j][k]; rows [r0,r1). */
static void kerna_muon_gram_rows_scalar(const float *Xw, const float *XT, int p, int q,
                                        float *A, int r0, int r1)
{
    (void)p;
    for (int i = r0; i < r1; i++) {
        const float *xi = Xw + (size_t)i * (size_t)q;
        float *ai = A + (size_t)i * (size_t)p;
        for (int j = 0; j < p; j++) {
            float s = 0.0f;
            KERNA_MUON_NOVEC
            for (int k = 0; k < q; k++) s = s + xi[k] * XT[(size_t)k * (size_t)p + (size_t)j];
            ai[j] = s;
        }
    }
}

/* Bm[i][j] = b*A[i][j] + c*sum_k A[i][k]*A[k][j]; rows [r0,r1). */
static void kerna_muon_bquad_rows_scalar(const float *A, int p, float *Bm, int r0, int r1)
{
    const float b = kerna_muon_ns5_coef[1];
    const float c = kerna_muon_ns5_coef[2];
    for (int i = r0; i < r1; i++) {
        const float *ar = A + (size_t)i * (size_t)p;
        float *br = Bm + (size_t)i * (size_t)p;
        for (int j = 0; j < p; j++) {
            float s = 0.0f;
            KERNA_MUON_NOVEC
            for (int k = 0; k < p; k++) s = s + ar[k] * A[(size_t)k * (size_t)p + (size_t)j];
            br[j] = b * ar[j] + c * s;
        }
    }
}

/* Y[i][j] = sum_{k<p} Bm[i][k]*Xw[k][j]; rows [r0,r1). */
static void kerna_muon_bx_rows_scalar(const float *Bm, const float *Xw, int p, int q,
                                      float *Y, int r0, int r1)
{
    for (int i = r0; i < r1; i++) {
        const float *br = Bm + (size_t)i * (size_t)p;
        float *yr = Y + (size_t)i * (size_t)q;
        for (int j = 0; j < q; j++) {
            float s = 0.0f;
            KERNA_MUON_NOVEC
            for (int k = 0; k < p; k++) s = s + br[k] * Xw[(size_t)k * (size_t)q + (size_t)j];
            yr[j] = s;
        }
    }
}

/* ------------------------------------------------------------------------- */
/* AVX2 primitives (8 lanes over the output-column axis, scalar tail)        */
/* ------------------------------------------------------------------------- */
#if KERNA_HAS_AVX2 && !defined(KERNA_NO_SIMD)
static void kerna_muon_gram_rows_avx2(const float *Xw, const float *XT, int p, int q,
                                      float *A, int r0, int r1)
{
    for (int i = r0; i < r1; i++) {
        const float *xi = Xw + (size_t)i * (size_t)q;
        float *ai = A + (size_t)i * (size_t)p;
        int j = 0;
        for (; j + 8 <= p; j += 8) {
            __m256 acc = _mm256_setzero_ps();
            for (int k = 0; k < q; k++) {
                __m256 xv = _mm256_set1_ps(xi[k]);
                __m256 tv = _mm256_loadu_ps(XT + (size_t)k * (size_t)p + (size_t)j);
                acc = _mm256_add_ps(acc, _mm256_mul_ps(xv, tv));
            }
            _mm256_storeu_ps(ai + j, acc);
        }
        for (; j < p; j++) {
            float s = 0.0f;
            KERNA_MUON_NOVEC
            for (int k = 0; k < q; k++) s = s + xi[k] * XT[(size_t)k * (size_t)p + (size_t)j];
            ai[j] = s;
        }
    }
}

static void kerna_muon_bquad_rows_avx2(const float *A, int p, float *Bm, int r0, int r1)
{
    const float bf = kerna_muon_ns5_coef[1];
    const float cf = kerna_muon_ns5_coef[2];
    const __m256 vb = _mm256_set1_ps(bf);
    const __m256 vc = _mm256_set1_ps(cf);
    for (int i = r0; i < r1; i++) {
        const float *ar = A + (size_t)i * (size_t)p;
        float *br = Bm + (size_t)i * (size_t)p;
        int j = 0;
        for (; j + 8 <= p; j += 8) {
            __m256 acc = _mm256_setzero_ps();
            for (int k = 0; k < p; k++) {
                __m256 av = _mm256_set1_ps(ar[k]);
                __m256 kv = _mm256_loadu_ps(A + (size_t)k * (size_t)p + (size_t)j);
                acc = _mm256_add_ps(acc, _mm256_mul_ps(av, kv));
            }
            __m256 arow = _mm256_loadu_ps(ar + j);
            __m256 res = _mm256_add_ps(_mm256_mul_ps(vb, arow), _mm256_mul_ps(vc, acc));
            _mm256_storeu_ps(br + j, res);
        }
        for (; j < p; j++) {
            float s = 0.0f;
            KERNA_MUON_NOVEC
            for (int k = 0; k < p; k++) s = s + ar[k] * A[(size_t)k * (size_t)p + (size_t)j];
            br[j] = bf * ar[j] + cf * s;
        }
    }
}

static void kerna_muon_bx_rows_avx2(const float *Bm, const float *Xw, int p, int q,
                                    float *Y, int r0, int r1)
{
    for (int i = r0; i < r1; i++) {
        const float *br = Bm + (size_t)i * (size_t)p;
        float *yr = Y + (size_t)i * (size_t)q;
        int j = 0;
        for (; j + 8 <= q; j += 8) {
            __m256 acc = _mm256_setzero_ps();
            for (int k = 0; k < p; k++) {
                __m256 bv = _mm256_set1_ps(br[k]);
                __m256 xv = _mm256_loadu_ps(Xw + (size_t)k * (size_t)q + (size_t)j);
                acc = _mm256_add_ps(acc, _mm256_mul_ps(bv, xv));
            }
            _mm256_storeu_ps(yr + j, acc);
        }
        for (; j < q; j++) {
            float s = 0.0f;
            KERNA_MUON_NOVEC
            for (int k = 0; k < p; k++) s = s + br[k] * Xw[(size_t)k * (size_t)q + (size_t)j];
            yr[j] = s;
        }
    }
}
#endif /* KERNA_HAS_AVX2 && !KERNA_NO_SIMD */

/* ------------------------------------------------------------------------- */
/* AVX-512 primitives (16 lanes over the output-column axis, scalar tail)    */
/* ------------------------------------------------------------------------- */
#if KERNA_HAS_AVX512 && !defined(KERNA_NO_SIMD)
static void kerna_muon_gram_rows_avx512(const float *Xw, const float *XT, int p, int q,
                                        float *A, int r0, int r1)
{
    for (int i = r0; i < r1; i++) {
        const float *xi = Xw + (size_t)i * (size_t)q;
        float *ai = A + (size_t)i * (size_t)p;
        int j = 0;
        for (; j + 16 <= p; j += 16) {
            __m512 acc = _mm512_setzero_ps();
            for (int k = 0; k < q; k++) {
                __m512 xv = _mm512_set1_ps(xi[k]);
                __m512 tv = _mm512_loadu_ps(XT + (size_t)k * (size_t)p + (size_t)j);
                acc = _mm512_add_ps(acc, _mm512_mul_ps(xv, tv));
            }
            _mm512_storeu_ps(ai + j, acc);
        }
        for (; j < p; j++) {
            float s = 0.0f;
            KERNA_MUON_NOVEC
            for (int k = 0; k < q; k++) s = s + xi[k] * XT[(size_t)k * (size_t)p + (size_t)j];
            ai[j] = s;
        }
    }
}

static void kerna_muon_bquad_rows_avx512(const float *A, int p, float *Bm, int r0, int r1)
{
    const float bf = kerna_muon_ns5_coef[1];
    const float cf = kerna_muon_ns5_coef[2];
    const __m512 vb = _mm512_set1_ps(bf);
    const __m512 vc = _mm512_set1_ps(cf);
    for (int i = r0; i < r1; i++) {
        const float *ar = A + (size_t)i * (size_t)p;
        float *br = Bm + (size_t)i * (size_t)p;
        int j = 0;
        for (; j + 16 <= p; j += 16) {
            __m512 acc = _mm512_setzero_ps();
            for (int k = 0; k < p; k++) {
                __m512 av = _mm512_set1_ps(ar[k]);
                __m512 kv = _mm512_loadu_ps(A + (size_t)k * (size_t)p + (size_t)j);
                acc = _mm512_add_ps(acc, _mm512_mul_ps(av, kv));
            }
            __m512 arow = _mm512_loadu_ps(ar + j);
            __m512 res = _mm512_add_ps(_mm512_mul_ps(vb, arow), _mm512_mul_ps(vc, acc));
            _mm512_storeu_ps(br + j, res);
        }
        for (; j < p; j++) {
            float s = 0.0f;
            KERNA_MUON_NOVEC
            for (int k = 0; k < p; k++) s = s + ar[k] * A[(size_t)k * (size_t)p + (size_t)j];
            br[j] = bf * ar[j] + cf * s;
        }
    }
}

static void kerna_muon_bx_rows_avx512(const float *Bm, const float *Xw, int p, int q,
                                      float *Y, int r0, int r1)
{
    for (int i = r0; i < r1; i++) {
        const float *br = Bm + (size_t)i * (size_t)p;
        float *yr = Y + (size_t)i * (size_t)q;
        int j = 0;
        for (; j + 16 <= q; j += 16) {
            __m512 acc = _mm512_setzero_ps();
            for (int k = 0; k < p; k++) {
                __m512 bv = _mm512_set1_ps(br[k]);
                __m512 xv = _mm512_loadu_ps(Xw + (size_t)k * (size_t)q + (size_t)j);
                acc = _mm512_add_ps(acc, _mm512_mul_ps(bv, xv));
            }
            _mm512_storeu_ps(yr + j, acc);
        }
        for (; j < q; j++) {
            float s = 0.0f;
            KERNA_MUON_NOVEC
            for (int k = 0; k < p; k++) s = s + br[k] * Xw[(size_t)k * (size_t)q + (size_t)j];
            yr[j] = s;
        }
    }
}
#endif /* KERNA_HAS_AVX512 && !KERNA_NO_SIMD */

/* Tier wrappers: pick the row primitive for `path` (0/2/512). */
static void kerna_muon_gram_rows(int path, const float *Xw, const float *XT, int p, int q,
                                 float *A, int r0, int r1)
{
#if KERNA_HAS_AVX512 && !defined(KERNA_NO_SIMD)
    if (path == 512) { kerna_muon_gram_rows_avx512(Xw, XT, p, q, A, r0, r1); return; }
#endif
#if KERNA_HAS_AVX2 && !defined(KERNA_NO_SIMD)
    if (path == 2) { kerna_muon_gram_rows_avx2(Xw, XT, p, q, A, r0, r1); return; }
#endif
    (void)path;
    kerna_muon_gram_rows_scalar(Xw, XT, p, q, A, r0, r1);
}

static void kerna_muon_bquad_rows(int path, const float *A, int p, float *Bm, int r0, int r1)
{
#if KERNA_HAS_AVX512 && !defined(KERNA_NO_SIMD)
    if (path == 512) { kerna_muon_bquad_rows_avx512(A, p, Bm, r0, r1); return; }
#endif
#if KERNA_HAS_AVX2 && !defined(KERNA_NO_SIMD)
    if (path == 2) { kerna_muon_bquad_rows_avx2(A, p, Bm, r0, r1); return; }
#endif
    (void)path;
    kerna_muon_bquad_rows_scalar(A, p, Bm, r0, r1);
}

static void kerna_muon_bx_rows(int path, const float *Bm, const float *Xw, int p, int q,
                               float *Y, int r0, int r1)
{
#if KERNA_HAS_AVX512 && !defined(KERNA_NO_SIMD)
    if (path == 512) { kerna_muon_bx_rows_avx512(Bm, Xw, p, q, Y, r0, r1); return; }
#endif
#if KERNA_HAS_AVX2 && !defined(KERNA_NO_SIMD)
    if (path == 2) { kerna_muon_bx_rows_avx2(Bm, Xw, p, q, Y, r0, r1); return; }
#endif
    (void)path;
    kerna_muon_bx_rows_scalar(Bm, Xw, p, q, Y, r0, r1);
}

/* ------------------------------------------------------------------------- */
/* Stage workers (used by both the 1T path and the ctx->pool path)            */
/* ------------------------------------------------------------------------- */
typedef struct {
    const float *src;
    float *dst;
    int rows, cols;
} kerna_muon_tr_job_t;

static void kerna_muon_tr_worker(void *argp, int tid, int nth)
{
    kerna_muon_tr_job_t *jb = (kerna_muon_tr_job_t *)argp;
    int r0, r1;
    kerna_split_range(jb->rows, tid, nth, &r0, &r1);
    kerna_muon_transpose_rows(jb->src, jb->rows, jb->cols, jb->dst, r0, r1);
}

typedef struct {
    const float *Xw, *XT;
    float *A;
    int p, q, path;
} kerna_muon_gram_job_t;

static void kerna_muon_gram_worker(void *argp, int tid, int nth)
{
    kerna_muon_gram_job_t *jb = (kerna_muon_gram_job_t *)argp;
    int r0, r1;
    kerna_split_range(jb->p, tid, nth, &r0, &r1);
    kerna_muon_gram_rows(jb->path, jb->Xw, jb->XT, jb->p, jb->q, jb->A, r0, r1);
}

typedef struct {
    const float *A;
    float *Bm;
    int p, path;
} kerna_muon_bquad_job_t;

static void kerna_muon_bquad_worker(void *argp, int tid, int nth)
{
    kerna_muon_bquad_job_t *jb = (kerna_muon_bquad_job_t *)argp;
    int r0, r1;
    kerna_split_range(jb->p, tid, nth, &r0, &r1);
    kerna_muon_bquad_rows(jb->path, jb->A, jb->p, jb->Bm, r0, r1);
}

typedef struct {
    const float *Bm, *Xw;
    float *Y;
    int p, q, path;
} kerna_muon_bx_job_t;

static void kerna_muon_bx_worker(void *argp, int tid, int nth)
{
    kerna_muon_bx_job_t *jb = (kerna_muon_bx_job_t *)argp;
    int r0, r1;
    kerna_split_range(jb->p, tid, nth, &r0, &r1);
    kerna_muon_bx_rows(jb->path, jb->Bm, jb->Xw, jb->p, jb->q, jb->Y, r0, r1);
}

/* ------------------------------------------------------------------------- */
/* Core NS5                                                                   */
/* ------------------------------------------------------------------------- */
static int kerna_muon_ns5_core(float *X, int m, int n, float *scratch, int path,
                               KernaPool *pool, int threads)
{
    if (!X || !scratch || m <= 0 || n <= 0) return -1;
    const int p = (m < n) ? m : n;
    const int q = (m < n) ? n : m;
    const size_t pq = (size_t)p * (size_t)q;
    const size_t pp = (size_t)p * (size_t)p;
    float *Xw = scratch;
    float *Yw = Xw + pq;
    float *XT = Yw + pq;
    float *A = XT + pq;
    float *Bm = A + pp;
    const int use_pool = (pool != NULL && threads > 1);
    const int nthreads = (threads > p) ? p : threads;

    /* work on the p x q layout (transpose when rows > cols, as R65 does) */
    if (m <= n) {
        memcpy(Xw, X, (size_t)m * (size_t)n * sizeof(float));
    } else {
        for (int r = 0; r < p; r++)
            for (int c = 0; c < q; c++)
                Xw[(size_t)r * (size_t)q + (size_t)c] = X[(size_t)c * (size_t)n + (size_t)r];
    }

    /* X <- X / (||X||_F + 1e-7) — same scalar order for every tier */
    float ss = 0.0f;
    KERNA_MUON_NOVEC
    for (size_t i = 0; i < pq; i++) ss = ss + Xw[i] * Xw[i];
    const float den = sqrtf(ss) + 1e-7f;
    for (size_t i = 0; i < pq; i++) Xw[i] = Xw[i] / den;

    const float a = kerna_muon_ns5_coef[0];
    for (int step = 0; step < KERNA_MUON_NS5_STEPS; step++) {
        kerna_muon_tr_job_t tj;
        tj.src = Xw; tj.dst = XT; tj.rows = p; tj.cols = q;
        if (use_pool && nthreads > 1)
            kerna_pool_run_n(pool, kerna_muon_tr_worker, &tj, nthreads);
        else
            kerna_muon_tr_worker(&tj, 0, 1);

        kerna_muon_gram_job_t gj;
        gj.Xw = Xw; gj.XT = XT; gj.A = A; gj.p = p; gj.q = q; gj.path = path;
        if (use_pool && nthreads > 1)
            kerna_pool_run_n(pool, kerna_muon_gram_worker, &gj, nthreads);
        else
            kerna_muon_gram_worker(&gj, 0, 1);

        kerna_muon_bquad_job_t bj;
        bj.A = A; bj.Bm = Bm; bj.p = p; bj.path = path;
        if (use_pool && nthreads > 1)
            kerna_pool_run_n(pool, kerna_muon_bquad_worker, &bj, nthreads);
        else
            kerna_muon_bquad_worker(&bj, 0, 1);

        kerna_muon_bx_job_t xj;
        xj.Bm = Bm; xj.Xw = Xw; xj.Y = Yw; xj.p = p; xj.q = q; xj.path = path;
        if (use_pool && nthreads > 1)
            kerna_pool_run_n(pool, kerna_muon_bx_worker, &xj, nthreads);
        else
            kerna_muon_bx_worker(&xj, 0, 1);

        for (size_t i = 0; i < pq; i++) Xw[i] = a * Xw[i] + Yw[i];
    }

    if (m <= n) {
        memcpy(X, Xw, (size_t)m * (size_t)n * sizeof(float));
    } else {
        for (int r = 0; r < p; r++)
            for (int c = 0; c < q; c++)
                X[(size_t)c * (size_t)n + (size_t)r] = Xw[(size_t)r * (size_t)q + (size_t)c];
    }
    return 0;
}

/* In-place NS5 of an m x n row-major float matrix X (1T).  The caller provides
 * scratch of kerna_muon_ns5_scratch_floats(m, n) floats (no heap, no arena). */
static int kerna_muon_ns5_f32(float *X, int m, int n, float *scratch)
{
    return kerna_muon_ns5_core(X, m, n, scratch, kerna_muon_simd_path(), NULL, 1);
}

/* Same kernel over ctx->pool: each stage splits its output rows across the
 * workers (each row is computed by exactly one worker in the identical
 * operation order -> 4T == 1T BIT-EXACT).  Falls back to 1T for tiny work. */
static int kerna_muon_ns5_pool(KernaCtx *ctx, float *X, int m, int n, float *scratch)
{
    if (!X || !scratch || m <= 0 || n <= 0) return -1;
    const int p = (m < n) ? m : n;
    const int q = (m < n) ? n : m;
    const int path = kerna_muon_simd_path();
    KernaPool *pool = NULL;
    int threads = 1;
    if (ctx && ctx->pool && ctx->threads > 1 && p > 1) {
        const long long work = (long long)KERNA_MUON_NS5_STEPS
                             * (long long)p * (long long)q
                             * (long long)(p + q);
        if (work >= kerna_par_min_work()) {
            pool = ctx->pool;
            threads = ctx->threads;
        }
    }
    return kerna_muon_ns5_core(X, m, n, scratch, path, pool, threads);
}

/* ------------------------------------------------------------------------- */
/* R65 shrinkage-rate matching helpers                                        */
/* ------------------------------------------------------------------------- */
static double kerna_muon_fro_norm(const float *M, size_t count)
{
    double s = 0.0;
    if (!M) return 0.0;
    KERNA_MUON_NOVEC
    for (size_t i = 0; i < count; i++) {
        const double v = (double)M[i];
        s += v * v;
    }
    return sqrt(s);
}

/* Per-update matrix shrinkage ratio r = wd * ||W||_F / ||u||_F (lr cancels).
 * W is the parameter matrix, U the optimiser update (e.g. the NS5 output).
 * Returns 0 for invalid input or wd <= 0 (R65: wd 0 -> ratio 0). */
static float kerna_muon_shrink_ratio(float wd, const float *W, const float *U, int count)
{
    if (!W || !U || count <= 0 || !(wd > 0.0f)) return 0.0f;
    const double nw = kerna_muon_fro_norm(W, (size_t)count);
    const double nu = kerna_muon_fro_norm(U, (size_t)count);
    if (nw <= 0.0) return 0.0f;
    return (float)((double)wd * nw / (nu + 1e-30));
}

/* Weight decay that reproduces `target_ratio` for the current (W, U):
 *   wd = target_ratio * ||U||_F / ||W||_F
 * (the R65 calibration solved wd_scaled so Muon's r_t matched AdamW's). */
static float kerna_muon_wd_for_shrink(float target_ratio, const float *W, const float *U, int count)
{
    if (!W || !U || count <= 0 || !(target_ratio > 0.0f)) return 0.0f;
    const double nw = kerna_muon_fro_norm(W, (size_t)count);
    const double nu = kerna_muon_fro_norm(U, (size_t)count);
    if (nw <= 0.0) return 0.0f;
    return (float)((double)target_ratio * (nu + 1e-30) / nw);
}

/* One R65 calibration refinement step: wd_new = wd_old * (r_target / r_measured).
 * R65 iterated this until |r_now/r_target - 1| <= 0.05 (the ratio drifted as
 * the weight norm grew, so the snapshot formula was re-applied). */
static float kerna_muon_wd_refine(float wd, float r_measured, float r_target)
{
    if (!(wd > 0.0f) || !(r_measured > 0.0f) || !(r_target > 0.0f)) return wd;
    return (float)((double)wd * ((double)r_target / (double)r_measured));
}

/* R65 analytic NS5 FLOPs per optimiser step for one m x n matrix (2*MAC):
 * per iteration MAC = 2*min^2*max + min^3 (X X^T, A A, B X); FLOPs = 2x.
 * 64x64, 5 steps -> 7,864,320 FLOPs; 12 matrices / 2048 tokens = 46,080
 * (R65's Muon FLOPs/token 46,201 adds 3*numel momentum + 9*other params). */
static double kerna_muon_ns5_flops(int m, int n, int steps)
{
    if (m <= 0 || n <= 0 || steps <= 0) return 0.0;
    const double mn = (double)(m < n ? m : n);
    const double mx = (double)(m < n ? n : m);
    const double per_iter_macs = 2.0 * mn * mn * mx + mn * mn * mn;
    return (double)steps * 2.0 * per_iter_macs;
}

#endif /* KERNA_MUON_H */
