/* ------------------------------------------------------------------------- */
/* Kerna v1.44.0/v1.45.0/v1.46.0: runtime/kerna_deltaprod.h                   */
/*                                                                            */
/* v1.46.0 adds fused single-pass AVX2 fast paths for d = 16 / 32 / 64        */
/* (nh = 1..4) — the same fused/interleaved scheme as the v1.45.0 AVX-512     */
/* paths, with 8-float ymm lanes (d=16 NB=2, d=32 NB=4 interleaved; d=64      */
/* dot over all 8 blocks then axpy/fused passes in two 4-block groups).       */
/* Bit-identical to the v1.44.0 AVX2 kernel (0 differing bits, verified in    */
/* tests/test_v146_avx2.c); active when kerna_dp_simd_path() == 2            */
/* (AVX2-only build or KERNA_SIMD=avx2 on an AVX-512 host) — selected by     */
/* kerna_dp_fast_kind_avx2().                                                */
/*                                                                            */
/* v1.45.0 adds fused single-pass AVX-512 fast paths for d = 16 / 32 / 64     */
/* (nh = 1..4) — see the "v1.45.0 fused fast paths" block below.  They keep   */
/* the exact per-element operation order of the v1.44.0 kernels, so outputs   */
/* are BIT-IDENTICAL to v1.44.0 (scalar == AVX2 == AVX-512, 4T == 1T) while   */
/* removing redundant passes over the state and hiding FMA latency chains:    */
/*   - d=16: the whole 16x16 state lives in 16 zmm registers for the step     */
/*     (one load pass + one store pass per token);                           */
/*   - d=32/64: the 2 / 4 row blocks are interleaved (independent FMA        */
/*     chains), the key-axis decay is folded into the first factor's dot     */
/*     and axpy (rounded mul identical to the v1.44.0 colscale pass), and    */
/*     the last factor's axpy + write + readout are fused into one pass      */
/*     (each intermediate fma result is rounded exactly as before).          */
/* The active SIMD tier now comes from the v1.45.0 runtime dispatch layer     */
/* (kerna_dispatch_arch: CPUID/XGETBV + KERNA_SIMD=scalar|avx2|avx512 cap),   */
/* so a -march=native binary never executes AVX-512 on a non-AVX-512 host.    */
/*                                                                            */
/* DeltaProduct — rank-n_h Householder-product recurrent state operator, pure */
/* C11 (clean-room re-derivation of the DeltaProduct idea, R56 /             */
/* dl.acm.org/doi/10.52202/085713-5141 — no external code copied; every      */
/* entry point is static, one translation unit). Included by runtime/kerna.h  */
/* after the pool / arena helpers (needs KernaCtx, kerna_split_range,         */
/* kerna_pool_run_n, kerna_par_min_work and kerna_simd_enabled).             */
/*                                                                            */
/* Operator (one head, state S in R^{d x d}, float32):                        */
/*                                                                            */
/*   H_i    = I - beta_i * k_i k_i^T          (i = 1 .. n_h, n_h in 1..4)    */
/*   A_t    = H_1 H_2 ... H_{n_h}                                            */
/*   S_t    = (S_{t-1} diag(alpha_t)) A_t + beta_w * v_t k_{t,1}^T           */
/*   y_t    = S_t q_t                                                        */
/*                                                                            */
/* State layout: S[c*d + r], i.e. S[r][c] of the value-by-key matrix (row r =*/
/* value coordinate, column c = key coordinate) stored COLUMN-MAJOR: each    */
/* contiguous d-float block is one key channel's vector over the value       */
/* coordinates.  Row vectors are right-multiplied by the Householder factors.*/
/* Without decay (alpha = 1), n_h = 1 and an L2-normalised key with          */
/* beta_1 = beta_w = beta this is exactly the Gated Delta Rule (GDN /        */
/* rank-1 delta) update in transposed layout: S_t^T = (I - beta k k^T)        */
/* S_{t-1}^T + beta k v^T (the gdn2_scan step with b = w = beta, a = 1).     */
/*                                                                            */
/* Cost: every Householder factor is applied directly to the rows of S as a  */
/* rank-1 vector operation (dot(S_row, k) per row, then column axpy          */
/* S[c][:] += (-beta k[c]) * dot[:]) = O(d^2) per factor — the product matrix */
/* A_t is NEVER formed and no d x d dense matrix multiply (O(d^3)) is done.  */
/* One token step is O((n_h + 3) d^2): n_h Householder factors, optional      */
/* column decay, one outer-product write, and the readout y = S q.            */
/*                                                                            */
/* SIMD layout (column-major makes every inner step a pure lane-wise FMA):    */
/*   - a dot product with a vector is accumulated over columns c = 0..d-1:    */
/*     acc[rows] = fma(k[c], column c, acc) — each SIMD lane is one value    */
/*     coordinate, no horizontal reduction at all;                           */
/*   - every Householder / decay / write update is one lane-wise FMA or      */
/*     multiply per state element;                                           */
/*   - AVX-512 processes 16 value rows per block (masked tail for d % 16),   */
/*     AVX2 8 rows per block (masked-free since row tails are scalar),       */
/*     portable scalar one row at a time — every path performs the same      */
/*     per-element sequence c = 0,1,...,d-1 of fused multiply-adds, so       */
/*     AVX-512 == AVX2 == scalar is BIT-IDENTICAL (0 differing bits)         */
/*     (verified across default / KERNA_SIMD=scalar / AVX2-only builds).     */
/*   - KERNA_SIMD=scalar|0|off forces the scalar path via kerna_simd_enabled.*/
/*                                                                            */
/* API (all return 0 on success, -1 on invalid input):                        */
/*   kerna_dp_state_bytes(int d) -> size_t        d*d*4 bytes (0 if d <= 0)  */
/*   kerna_dp_simd_path() -> int                  0 scalar / 2 AVX2 / 512    */
/*   kerna_dp_state_init(st, d)                   heap state (zeroed)       */
/*   kerna_dp_state_init_buf(st, S, d)            caller buffer (NOT zeroed) */
/*   kerna_dp_state_free(st)                      zeroes struct (DF safe)   */
/*   kerna_dp_state_reset(st)                     zero the state            */
/*   kerna_dp_step(st, q, v, alpha, nh, k, beta, beta_w, y)                  */
/*       one token step; alpha == NULL means no decay; k is nh pointers to   */
/*       [d] key vectors (k[0] is the write key k_1); beta[nh] strengths;   */
/*       y = S_t q_t (y must not overlap S / q / v / alpha / k[i])           */
/*   kerna_dp_step_rank1(st, q, k, v, beta, beta_w, alpha, y)                */
/*       convenience wrapper: nh = 1, k[0] = k, beta[0] = beta               */
/*   kerna_dp_readout(st, q, y)                   y = S q without a step    */
/*   kerna_dp_scan_pool(ctx, S, H, d, T, Q, V, Alpha, nh, K, Beta, beta_w,   */
/*                      Y)                                                    */
/*       scan T tokens over H independent heads (states S [H][d][d] in the   */
/*       column-major layout above, Q/V/Alpha/Y [T][H][d], K [T][H][nh][d],  */
/*       Beta [T][H][nh]; Alpha may be NULL).  Heads are independent, so the */
/*       pool splits heads (a batch of B single-head sequences is H = B):    */
/*       4T == 1T bit-exact.                                                  */
/*                                                                            */
/* Contract:                                                                  */
/*   - state buffers are heap (state_init) or caller-owned (state_init_buf); */
/*     the KernaCtx arena is never touched -> arena delta 0;                 */
/*   - guards: NULL state / q / v / y / k / beta, non-live or freed state,  */
/*     d <= 0 or d > KERNA_DP_MAX_D (256, stack scratch cap), nh outside     */
/*     [1..4], k[i] == NULL, y aliasing another buffer,                     */
/*     scan NULL / H <= 0 / d <= 0 / T <= 0 / nh outside [1..4] -> -1;      */
/*     state_free is double-free safe and zeroes the struct;                */
/*   - beta_i is the raw Householder strength in H_i = I - beta_i k_i k_i^T  */
/*     (with an L2-normalised key, beta_i = 2 means an exact reflection;    */
/*     R56 uses beta = sigma in (0,1) as strength 2*sigma in (0,2));        */
/*   - no training, no projection layers, no decay/sigmoid parameterisation: */
/*     callers pass ready per-token q, v, alpha, k, beta (as in R56 the     */
/*     model's projections produce them); the CFDN vector-memory hybrid of  */
/*     R56 is not part of this operator (honest scope).                     */
/*                                                                            */
/* A4 3-cycle expressiveness (why rank-1 cannot replace rank-2): a 3-cycle  */
/* permutation P on three coordinates is a product of two transpositions,    */
/* and a transposition (i j) is the exact Householder reflection with       */
/* beta = 2 and k = (e_i - e_j)/sqrt(2).  Therefore two Householder factors  */
/* (n_h = 2) represent P exactly (S = I -> P, P^3 = I), while any single     */
/* factor H = I - beta k k^T has rank(H - I) = 1 and for unit k stays at     */
/* Frobenius distance sqrt(beta^2 - 3 beta + 6) >= sqrt(15)/2 ~ 1.9365      */
/* from a 3-cycle (beta in R; verified numerically in test_v144_deltaprod).  */
/* ------------------------------------------------------------------------- */
#ifndef KERNA_DELTAPROD_H
#define KERNA_DELTAPROD_H

#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#define KERNA_DP_MAX_NH 4
#define KERNA_DP_MAX_D  256           /* max d (stack scratch cap)     */
#define KERNA_DP_MAGIC  0x44505244u   /* "DPRD" live-state guard */

typedef struct {
    float *S;       /* d*d state, column-major: S[c*d + r], c key, r value  */
    int d;          /* head dimension (> 0)                                  */
    int owns;       /* 1 = heap allocation owned by this struct              */
    uint32_t magic; /* KERNA_DP_MAGIC when live                              */
} kerna_dp_state_t;

/* ------------------------------------------------------------------------- */
/* Geometry + guards                                                          */
/* ------------------------------------------------------------------------- */

static size_t kerna_dp_state_bytes(int d)
{
    if (d <= 0) return 0;
    if ((size_t)d > (size_t)-1 / sizeof(float)) return 0;
    if ((size_t)d > (size_t)-1 / (sizeof(float) * (size_t)d)) return 0;
    return (size_t)d * (size_t)d * sizeof(float);
}

/* Active SIMD path: 0 portable scalar, 2 AVX2, 512 AVX-512.
 * v1.45.0: the tier comes from the universal dispatch layer's runtime arch
 * detection (kerna_dispatch_arch: CPUID/XGETBV + compiled tier + env cap
 * KERNA_SIMD=scalar|avx2|avx512), with kerna_simd_enabled() still the scalar
 * kill switch.  This keeps -march=native binaries SIGILL-free on older CPUs
 * and makes KERNA_SIMD=avx2 force the AVX2 kernels on an AVX-512 host. */
static int kerna_dp_simd_path(void)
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

static int kerna_dp_state_ok(const kerna_dp_state_t *st)
{
    return st && st->magic == KERNA_DP_MAGIC && st->S && st->d > 0;
}

static int kerna_dp_state_init(kerna_dp_state_t *st, int d)
{
    if (!st) return -1;
    memset(st, 0, sizeof(*st));
    const size_t bytes = kerna_dp_state_bytes(d);
    if (bytes == 0) return -1;
    float *S = (float *)calloc(1, bytes);
    if (!S) return -1;
    st->S = S;
    st->d = d;
    st->owns = 1;
    st->magic = KERNA_DP_MAGIC;
    return 0;
}

static int kerna_dp_state_init_buf(kerna_dp_state_t *st, float *S, int d)
{
    if (!st) return -1;
    memset(st, 0, sizeof(*st));
    if (!S) return -1;
    if (kerna_dp_state_bytes(d) == 0) return -1;
    st->S = S;
    st->d = d;
    st->owns = 0;
    st->magic = KERNA_DP_MAGIC;
    return 0;
}

static void kerna_dp_state_free(kerna_dp_state_t *st)
{
    if (!st) return;
    if (st->S && st->owns) free(st->S);
    memset(st, 0, sizeof(*st));
}

static int kerna_dp_state_reset(kerna_dp_state_t *st)
{
    if (!kerna_dp_state_ok(st)) return -1;
    const size_t bytes = kerna_dp_state_bytes(st->d);
    if (bytes == 0) return -1;
    memset(st->S, 0, bytes);
    return 0;
}

/* Byte-range overlap test for the no-alias contract (uintptr_t arithmetic). */
static int kerna_dp_overlap(const void *a, size_t an, const void *b, size_t bn)
{
    if (!a || !b || an == 0 || bn == 0) return 0;
    const uintptr_t pa = (uintptr_t)a, pb = (uintptr_t)b;
    return (pa < pb + bn) && (pb < pa + an);
}

/* ------------------------------------------------------------------------- */
/* Scalar kernels (portable C11; also the KERNA_SIMD=scalar path)             */
/* ------------------------------------------------------------------------- */
/* Column-major: S[c*d + r].  Each row r accumulates its dot over c = 0..d-1
 * in increasing order with fmaf(), matching lane r of the SIMD paths. */

static void kerna_dp_dot_scalar(const float *S, int d, const float *vec, float *out)
{
    for (int r = 0; r < d; r++) {
        float acc = 0.0f;
        for (int c = 0; c < d; c++)
            acc = fmaf(vec[c], S[(size_t)c * (size_t)d + (size_t)r], acc);
        out[r] = acc;
    }
}

/* S[c][r] += (m[c]) * dot[r] for every column c and row r. */
static void kerna_dp_colaxpy_scalar(float *S, int d, const float *dot,
                                    const float *m)
{
    for (int r = 0; r < d; r++) {
        const float dr = dot[r];
        for (int c = 0; c < d; c++)
            S[(size_t)c * (size_t)d + (size_t)r] =
                fmaf(m[c], dr, S[(size_t)c * (size_t)d + (size_t)r]);
    }
}

/* S[c][:] *= alpha[c] */
static void kerna_dp_colscale_scalar(float *S, int d, const float *alpha)
{
    for (int c = 0; c < d; c++) {
        const float a = alpha[c];
        float *col = S + (size_t)c * (size_t)d;
        for (int r = 0; r < d; r++) col[r] = col[r] * a;
    }
}

/* S[c][:] += m[c] * vv[:] */
static void kerna_dp_colouter_scalar(float *S, int d, const float *vv,
                                     const float *m)
{
    for (int c = 0; c < d; c++) {
        const float mc = m[c];
        float *col = S + (size_t)c * (size_t)d;
        for (int r = 0; r < d; r++) col[r] = fmaf(mc, vv[r], col[r]);
    }
}

/* ------------------------------------------------------------------------- */
/* AVX2 kernels: 8 value rows per block (row tails scalar fmaf)               */
/* ------------------------------------------------------------------------- */
#if KERNA_HAS_AVX2
static void kerna_dp_dot_avx2(const float *S, int d, const float *vec, float *out)
{
    int r0 = 0;
    for (; r0 + 8 <= d; r0 += 8) {
        __m256 acc = _mm256_setzero_ps();
        for (int c = 0; c < d; c++)
            acc = _mm256_fmadd_ps(_mm256_set1_ps(vec[c]),
                                  _mm256_loadu_ps(S + (size_t)c * d + r0), acc);
        _mm256_storeu_ps(out + r0, acc);
    }
    for (int r = r0; r < d; r++) {
        float acc = 0.0f;
        for (int c = 0; c < d; c++)
            acc = fmaf(vec[c], S[(size_t)c * d + (size_t)r], acc);
        out[r] = acc;
    }
}

static void kerna_dp_colaxpy_avx2(float *S, int d, const float *dot,
                                  const float *m)
{
    int r0 = 0;
    for (; r0 + 8 <= d; r0 += 8) {
        const __m256 dv = _mm256_loadu_ps(dot + r0);
        for (int c = 0; c < d; c++) {
            float *col = S + (size_t)c * d + r0;
            __m256 x = _mm256_loadu_ps(col);
            _mm256_storeu_ps(col, _mm256_fmadd_ps(_mm256_set1_ps(m[c]), dv, x));
        }
    }
    for (int r = r0; r < d; r++) {
        const float dr = dot[r];
        for (int c = 0; c < d; c++)
            S[(size_t)c * d + (size_t)r] = fmaf(m[c], dr, S[(size_t)c * d + (size_t)r]);
    }
}

static void kerna_dp_colscale_avx2(float *S, int d, const float *alpha)
{
    for (int c = 0; c < d; c++) {
        float *col = S + (size_t)c * d;
        const __m256 av = _mm256_set1_ps(alpha[c]);
        int r0 = 0;
        for (; r0 + 8 <= d; r0 += 8)
            _mm256_storeu_ps(col + r0, _mm256_mul_ps(_mm256_loadu_ps(col + r0), av));
        for (int r = r0; r < d; r++) col[r] = col[r] * alpha[c];
    }
}

static void kerna_dp_colouter_avx2(float *S, int d, const float *vv,
                                   const float *m)
{
    int r0 = 0;
    for (; r0 + 8 <= d; r0 += 8) {
        const __m256 vv8 = _mm256_loadu_ps(vv + r0);
        for (int c = 0; c < d; c++) {
            float *col = S + (size_t)c * d + r0;
            __m256 x = _mm256_loadu_ps(col);
            _mm256_storeu_ps(col, _mm256_fmadd_ps(_mm256_set1_ps(m[c]), vv8, x));
        }
    }
    for (int r = r0; r < d; r++) {
        const float vr = vv[r];
        for (int c = 0; c < d; c++)
            S[(size_t)c * d + (size_t)r] = fmaf(m[c], vr, S[(size_t)c * d + (size_t)r]);
    }
}
#endif /* KERNA_HAS_AVX2 */

/* ------------------------------------------------------------------------- */
/* AVX-512 kernels: 16 value rows per block (masked tail for d % 16)          */
/* ------------------------------------------------------------------------- */
#if KERNA_HAS_AVX512
static inline __mmask16 kerna_dp_mask16(int nr)
{
    return (nr >= 16) ? (__mmask16)0xFFFFu : (__mmask16)((1u << nr) - 1u);
}

static void kerna_dp_dot_avx512(const float *S, int d, const float *vec, float *out)
{
    for (int r0 = 0; r0 < d; r0 += 16) {
        const int nr = (d - r0 < 16) ? (d - r0) : 16;
        const __mmask16 mk = kerna_dp_mask16(nr);
        __m512 acc = _mm512_setzero_ps();
        for (int c = 0; c < d; c++)
            acc = _mm512_fmadd_ps(_mm512_set1_ps(vec[c]),
                                  _mm512_maskz_loadu_ps(mk, S + (size_t)c * d + r0),
                                  acc);
        _mm512_mask_storeu_ps(out + r0, mk, acc);
    }
}

static void kerna_dp_colaxpy_avx512(float *S, int d, const float *dot,
                                    const float *m)
{
    for (int r0 = 0; r0 < d; r0 += 16) {
        const int nr = (d - r0 < 16) ? (d - r0) : 16;
        const __mmask16 mk = kerna_dp_mask16(nr);
        const __m512 dv = _mm512_maskz_loadu_ps(mk, dot + r0);
        for (int c = 0; c < d; c++) {
            float *col = S + (size_t)c * d + r0;
            __m512 x = _mm512_maskz_loadu_ps(mk, col);
            _mm512_mask_storeu_ps(col, mk,
                _mm512_fmadd_ps(_mm512_set1_ps(m[c]), dv, x));
        }
    }
}

static void kerna_dp_colscale_avx512(float *S, int d, const float *alpha)
{
    for (int c = 0; c < d; c++) {
        float *col = S + (size_t)c * d;
        const __m512 av = _mm512_set1_ps(alpha[c]);
        for (int r0 = 0; r0 < d; r0 += 16) {
            const int nr = (d - r0 < 16) ? (d - r0) : 16;
            const __mmask16 mk = kerna_dp_mask16(nr);
            _mm512_mask_storeu_ps(col + r0, mk,
                _mm512_mul_ps(_mm512_maskz_loadu_ps(mk, col + r0), av));
        }
    }
}

static void kerna_dp_colouter_avx512(float *S, int d, const float *vv,
                                     const float *m)
{
    for (int r0 = 0; r0 < d; r0 += 16) {
        const int nr = (d - r0 < 16) ? (d - r0) : 16;
        const __mmask16 mk = kerna_dp_mask16(nr);
        const __m512 vv16 = _mm512_maskz_loadu_ps(mk, vv + r0);
        for (int c = 0; c < d; c++) {
            float *col = S + (size_t)c * d + r0;
            __m512 x = _mm512_maskz_loadu_ps(mk, col);
            _mm512_mask_storeu_ps(col, mk,
                _mm512_fmadd_ps(_mm512_set1_ps(m[c]), vv16, x));
        }
    }
}
#endif /* KERNA_HAS_AVX512 */

/* ------------------------------------------------------------------------- */
/* v1.45.0 fused fast paths for d = 16 / 32 / 64 (AVX-512, nh = 1..4)          */
/*                                                                            */
/* Bit-exactness contract: every element goes through the same rounded       */
/* operations in the same order as the v1.44.0 kernels — decay mul (rounded), */
/* dot over c = 0..d-1 in ascending order with fmaf, axpy fmaf, write fmaf,   */
/* readout dot fmaf.  Fusing only removes memory passes/calls, never          */
/* re-associates an accumulation: 0 differing bits vs v1.44.0 verified in     */
/* tests/test_v145_dispatch.c (state + Y, all d/nh/alpha arms).              */
/*   - d = 16: whole 16x16 state held in 16 zmm registers (one pass load/     */
/*     store per token);                                                     */
/*   - d = 32 (NB=2) / d = 64 (NB=4): all row blocks interleaved in every     */
/*     column loop so the NB independent FMA chains hide each other's         */
/*     latency (the v1.44.0 kernel serialised row blocks r0 one after the     */
/*     other); decay is folded into factor 0's dot+axpy and the last         */
/*     factor's axpy + write + readout are one column pass.                  */
/* ------------------------------------------------------------------------- */
#if KERNA_HAS_AVX512 && !defined(KERNA_NO_SIMD)

static void kerna_dp_fast_d16_avx512(float *restrict S, const float *restrict q,
                                     const float *restrict v,
                                     const float *restrict alpha, int nh,
                                     const float *const *k,
                                     const float *restrict beta, float beta_w,
                                     float *restrict y)
{
    __m512 s[16];
#pragma unroll
    for (int c = 0; c < 16; c++) s[c] = _mm512_loadu_ps(S + c * 16);
    if (alpha) {
#pragma unroll
        for (int c = 0; c < 16; c++)
            s[c] = _mm512_mul_ps(s[c], _mm512_set1_ps(alpha[c]));
    }
    for (int i = 0; i < nh; i++) {
        const float *ki = k[i];
        __m512 acc = _mm512_setzero_ps();
#pragma unroll
        for (int c = 0; c < 16; c++)
            acc = _mm512_fmadd_ps(_mm512_set1_ps(ki[c]), s[c], acc);
        const float bi = beta[i];
#pragma unroll
        for (int c = 0; c < 16; c++)
            s[c] = _mm512_fmadd_ps(_mm512_set1_ps(-(bi * ki[c])), acc, s[c]);
    }
    {
        const float *k1 = k[0];
        const __m512 vv = _mm512_loadu_ps(v);
#pragma unroll
        for (int c = 0; c < 16; c++)
            s[c] = _mm512_fmadd_ps(_mm512_set1_ps(beta_w * k1[c]), vv, s[c]);
    }
#pragma unroll
    for (int c = 0; c < 16; c++) _mm512_storeu_ps(S + c * 16, s[c]);
    {
        __m512 acc = _mm512_setzero_ps();
#pragma unroll
        for (int c = 0; c < 16; c++)
            acc = _mm512_fmadd_ps(_mm512_set1_ps(q[c]), s[c], acc);
        _mm512_storeu_ps(y, acc);
    }
}

#define KERNA_DP_DEFINE_FUSED_AVX512(NAME, NB)                                 \
static void NAME(float *restrict S, int d, const float *restrict q,            \
                 const float *restrict v, const float *restrict alpha, int nh, \
                 const float *const *k, const float *restrict beta,            \
                 float beta_w, float *restrict y)                              \
{                                                                              \
    __m512 acc[NB], vv[NB];                                                    \
    for (int kk = 0; kk < NB; kk++) vv[kk] = _mm512_loadu_ps(v + kk * 16);    \
    /* factor 0 with the key-axis decay folded in (nh > 1 only; nh == 1 is   \
     * handled by the last-factor block below so no factor runs twice). */    \
    if (nh > 1) {                                                              \
        const float *ki = k[0];                                                \
        for (int kk = 0; kk < NB; kk++) acc[kk] = _mm512_setzero_ps();         \
        if (alpha) {                                                           \
            for (int c = 0; c < d; c++) {                                      \
                const __m512 av = _mm512_set1_ps(alpha[c]);                    \
                const __m512 kv = _mm512_set1_ps(ki[c]);                       \
                for (int kk = 0; kk < NB; kk++) {                              \
                    __m512 x = _mm512_loadu_ps(S + (size_t)c * d + kk * 16);   \
                    x = _mm512_mul_ps(x, av);                                  \
                    acc[kk] = _mm512_fmadd_ps(kv, x, acc[kk]);                 \
                }                                                              \
            }                                                                  \
        } else {                                                               \
            for (int c = 0; c < d; c++) {                                      \
                const __m512 kv = _mm512_set1_ps(ki[c]);                       \
                for (int kk = 0; kk < NB; kk++)                                \
                    acc[kk] = _mm512_fmadd_ps(kv,                              \
                        _mm512_loadu_ps(S + (size_t)c * d + kk * 16), acc[kk]);\
            }                                                                  \
        }                                                                      \
        const float bi = beta[0];                                              \
        if (alpha) {                                                           \
            for (int c = 0; c < d; c++) {                                      \
                const __m512 av = _mm512_set1_ps(alpha[c]);                    \
                const __m512 mv = _mm512_set1_ps(-(bi * ki[c]));               \
                for (int kk = 0; kk < NB; kk++) {                              \
                    float *col = S + (size_t)c * d + kk * 16;                  \
                    __m512 x = _mm512_mul_ps(_mm512_loadu_ps(col), av);        \
                    _mm512_storeu_ps(col, _mm512_fmadd_ps(mv, acc[kk], x));    \
                }                                                              \
            }                                                                  \
        } else {                                                               \
            for (int c = 0; c < d; c++) {                                      \
                const __m512 mv = _mm512_set1_ps(-(bi * ki[c]));               \
                for (int kk = 0; kk < NB; kk++) {                              \
                    float *col = S + (size_t)c * d + kk * 16;                  \
                    _mm512_storeu_ps(col, _mm512_fmadd_ps(mv, acc[kk],         \
                                          _mm512_loadu_ps(col)));              \
                }                                                              \
            }                                                                  \
        }                                                                      \
    }                                                                          \
    /* middle factors 1..nh-2: dot pass + axpy pass */                         \
    for (int i = 1; i < nh - 1; i++) {                                         \
        const float *ki = k[i];                                                \
        for (int kk = 0; kk < NB; kk++) acc[kk] = _mm512_setzero_ps();         \
        for (int c = 0; c < d; c++) {                                          \
            const __m512 kv = _mm512_set1_ps(ki[c]);                           \
            for (int kk = 0; kk < NB; kk++)                                    \
                acc[kk] = _mm512_fmadd_ps(kv,                                  \
                    _mm512_loadu_ps(S + (size_t)c * d + kk * 16), acc[kk]);    \
        }                                                                      \
        const float bi = beta[i];                                              \
        for (int c = 0; c < d; c++) {                                          \
            const __m512 mv = _mm512_set1_ps(-(bi * ki[c]));                   \
            for (int kk = 0; kk < NB; kk++) {                                  \
                float *col = S + (size_t)c * d + kk * 16;                      \
                _mm512_storeu_ps(col, _mm512_fmadd_ps(mv, acc[kk],             \
                                      _mm512_loadu_ps(col)));                  \
            }                                                                  \
        }                                                                      \
    }                                                                          \
    /* last factor: dot pass + fused (axpy + write + readout) pass */          \
    {                                                                          \
        const float *kl = k[nh - 1];                                           \
        for (int kk = 0; kk < NB; kk++) acc[kk] = _mm512_setzero_ps();         \
        if (nh == 1 && alpha) {                                                \
            for (int c = 0; c < d; c++) {                                      \
                const __m512 av = _mm512_set1_ps(alpha[c]);                    \
                const __m512 kv = _mm512_set1_ps(kl[c]);                       \
                for (int kk = 0; kk < NB; kk++)                                \
                    acc[kk] = _mm512_fmadd_ps(kv,                              \
                        _mm512_mul_ps(_mm512_loadu_ps(S + (size_t)c * d + kk * 16), av), acc[kk]); \
            }                                                                  \
        } else {                                                               \
            for (int c = 0; c < d; c++) {                                      \
                const __m512 kv = _mm512_set1_ps(kl[c]);                       \
                for (int kk = 0; kk < NB; kk++)                                \
                    acc[kk] = _mm512_fmadd_ps(kv,                              \
                        _mm512_loadu_ps(S + (size_t)c * d + kk * 16), acc[kk]);\
            }                                                                  \
        }                                                                      \
        const float bl = beta[nh - 1];                                         \
        const float *k1 = k[0];                                                \
        __m512 yacc[NB];                                                       \
        for (int kk = 0; kk < NB; kk++) yacc[kk] = _mm512_setzero_ps();        \
        for (int c = 0; c < d; c++) {                                          \
            const __m512 mv = _mm512_set1_ps(-(bl * kl[c]));                   \
            const __m512 wv = _mm512_set1_ps(beta_w * k1[c]);                  \
            const __m512 qv = _mm512_set1_ps(q[c]);                            \
            for (int kk = 0; kk < NB; kk++) {                                  \
                float *col = S + (size_t)c * d + kk * 16;                      \
                __m512 x = _mm512_loadu_ps(col);                               \
                if (nh == 1 && alpha)                                          \
                    x = _mm512_mul_ps(x, _mm512_set1_ps(alpha[c]));            \
                x = _mm512_fmadd_ps(mv, acc[kk], x);                           \
                x = _mm512_fmadd_ps(wv, vv[kk], x);                            \
                _mm512_storeu_ps(col, x);                                      \
                yacc[kk] = _mm512_fmadd_ps(qv, x, yacc[kk]);                   \
            }                                                                  \
        }                                                                      \
        for (int kk = 0; kk < NB; kk++)                                        \
            _mm512_storeu_ps(y + kk * 16, yacc[kk]);                           \
    }                                                                          \
}

KERNA_DP_DEFINE_FUSED_AVX512(kerna_dp_fast_nb2_avx512, 2)
KERNA_DP_DEFINE_FUSED_AVX512(kerna_dp_fast_nb4_avx512, 4)

/* v1.45.0 fast-path diagnostic: 16 / 32 / 64 when the fused AVX-512 kernel
 * is active for this d, else 0 (generic v1.44.0 path). */
static int kerna_dp_fast_kind(int d)
{
    if (kerna_dp_simd_path() != 512) return 0;
    if (d == 16 || d == 32 || d == 64) return d;
    return 0;
}

#endif /* KERNA_HAS_AVX512 && !KERNA_NO_SIMD */
#if !(KERNA_HAS_AVX512 && !defined(KERNA_NO_SIMD))
static int kerna_dp_fast_kind(int d)
{
    (void)d;
    return 0;
}
#endif

/* ------------------------------------------------------------------------- */
/* v1.46.0 fused fast paths for d = 16 / 32 / 64 (AVX2, nh = 1..4)            */
/*                                                                            */
/* Same bit-exactness contract as the AVX-512 block above: every element      */
/* performs the identical rounded operations in the identical order as the   */
/* v1.44.0 AVX2 kernels (kerna_dp_step_avx2) — decay mul, dot over c=0..d-1   */
/* ascending with fma, axpy fma, write fma, readout dot fma.  Only memory     */
/* passes are removed and independent row-block FMA chains interleaved.       */
/*   - d = 16 (NB=2) / d = 32 (NB=4): all 8-row blocks interleaved in every   */
/*     column loop;                                                          */
/*   - d = 64: dot accumulates all 8 blocks at once (8 independent chains),   */
/*     axpy / fused last pass run in two 4-block groups (register budget).   */
/* ------------------------------------------------------------------------- */
#if KERNA_HAS_AVX2 && !defined(KERNA_NO_SIMD)

#define KERNA_DP_DEFINE_FUSED_AVX2(NAME, NB, D)                                \
static void NAME(float *restrict S, const float *restrict q,                   \
                 const float *restrict v, const float *restrict alpha, int nh, \
                 const float *const *k, const float *restrict beta,            \
                 float beta_w, float *restrict y)                              \
{                                                                              \
    __m256 acc[NB], vv[NB];                                                    \
    for (int kk = 0; kk < NB; kk++) vv[kk] = _mm256_loadu_ps(v + kk * 8);     \
    if (nh > 1) {                                                              \
        const float *ki = k[0];                                                \
        for (int kk = 0; kk < NB; kk++) acc[kk] = _mm256_setzero_ps();         \
        if (alpha) {                                                           \
            for (int c = 0; c < D; c++) {                                      \
                const __m256 av = _mm256_set1_ps(alpha[c]);                    \
                const __m256 kv = _mm256_set1_ps(ki[c]);                       \
                for (int kk = 0; kk < NB; kk++) {                              \
                    __m256 x = _mm256_loadu_ps(S + (size_t)c * D + kk * 8);    \
                    x = _mm256_mul_ps(x, av);                                  \
                    acc[kk] = _mm256_fmadd_ps(kv, x, acc[kk]);                 \
                }                                                              \
            }                                                                  \
        } else {                                                               \
            for (int c = 0; c < D; c++) {                                      \
                const __m256 kv = _mm256_set1_ps(ki[c]);                       \
                for (int kk = 0; kk < NB; kk++)                                \
                    acc[kk] = _mm256_fmadd_ps(kv,                              \
                        _mm256_loadu_ps(S + (size_t)c * D + kk * 8), acc[kk]); \
            }                                                                  \
        }                                                                      \
        const float bi = beta[0];                                              \
        if (alpha) {                                                           \
            for (int c = 0; c < D; c++) {                                      \
                const __m256 av = _mm256_set1_ps(alpha[c]);                    \
                const __m256 mv = _mm256_set1_ps(-(bi * ki[c]));               \
                for (int kk = 0; kk < NB; kk++) {                              \
                    float *col = S + (size_t)c * D + kk * 8;                   \
                    __m256 x = _mm256_mul_ps(_mm256_loadu_ps(col), av);        \
                    _mm256_storeu_ps(col, _mm256_fmadd_ps(mv, acc[kk], x));    \
                }                                                              \
            }                                                                  \
        } else {                                                               \
            for (int c = 0; c < D; c++) {                                      \
                const __m256 mv = _mm256_set1_ps(-(bi * ki[c]));               \
                for (int kk = 0; kk < NB; kk++) {                              \
                    float *col = S + (size_t)c * D + kk * 8;                   \
                    _mm256_storeu_ps(col, _mm256_fmadd_ps(mv, acc[kk],         \
                                          _mm256_loadu_ps(col)));              \
                }                                                              \
            }                                                                  \
        }                                                                      \
    }                                                                          \
    for (int i = 1; i < nh - 1; i++) {                                         \
        const float *ki = k[i];                                                \
        for (int kk = 0; kk < NB; kk++) acc[kk] = _mm256_setzero_ps();         \
        for (int c = 0; c < D; c++) {                                          \
            const __m256 kv = _mm256_set1_ps(ki[c]);                           \
            for (int kk = 0; kk < NB; kk++)                                    \
                acc[kk] = _mm256_fmadd_ps(kv,                                  \
                    _mm256_loadu_ps(S + (size_t)c * D + kk * 8), acc[kk]);     \
        }                                                                      \
        const float bi = beta[i];                                              \
        for (int c = 0; c < D; c++) {                                          \
            const __m256 mv = _mm256_set1_ps(-(bi * ki[c]));                   \
            for (int kk = 0; kk < NB; kk++) {                                  \
                float *col = S + (size_t)c * D + kk * 8;                       \
                _mm256_storeu_ps(col, _mm256_fmadd_ps(mv, acc[kk],             \
                                      _mm256_loadu_ps(col)));                  \
            }                                                                  \
        }                                                                      \
    }                                                                          \
    {                                                                          \
        const float *kl = k[nh - 1];                                           \
        for (int kk = 0; kk < NB; kk++) acc[kk] = _mm256_setzero_ps();         \
        if (nh == 1 && alpha) {                                                \
            for (int c = 0; c < D; c++) {                                      \
                const __m256 av = _mm256_set1_ps(alpha[c]);                    \
                const __m256 kv = _mm256_set1_ps(kl[c]);                       \
                for (int kk = 0; kk < NB; kk++)                                \
                    acc[kk] = _mm256_fmadd_ps(kv,                              \
                        _mm256_mul_ps(_mm256_loadu_ps(S + (size_t)c * D + kk * 8), av), acc[kk]); \
            }                                                                  \
        } else {                                                               \
            for (int c = 0; c < D; c++) {                                      \
                const __m256 kv = _mm256_set1_ps(kl[c]);                       \
                for (int kk = 0; kk < NB; kk++)                                \
                    acc[kk] = _mm256_fmadd_ps(kv,                              \
                        _mm256_loadu_ps(S + (size_t)c * D + kk * 8), acc[kk]); \
            }                                                                  \
        }                                                                      \
        const float bl = beta[nh - 1];                                         \
        const float *k1 = k[0];                                                \
        __m256 yacc[NB];                                                       \
        for (int kk = 0; kk < NB; kk++) yacc[kk] = _mm256_setzero_ps();        \
        for (int c = 0; c < D; c++) {                                          \
            const __m256 mv = _mm256_set1_ps(-(bl * kl[c]));                   \
            const __m256 wv = _mm256_set1_ps(beta_w * k1[c]);                  \
            const __m256 qv = _mm256_set1_ps(q[c]);                            \
            for (int kk = 0; kk < NB; kk++) {                                  \
                float *col = S + (size_t)c * D + kk * 8;                       \
                __m256 x = _mm256_loadu_ps(col);                               \
                if (nh == 1 && alpha)                                          \
                    x = _mm256_mul_ps(x, _mm256_set1_ps(alpha[c]));            \
                x = _mm256_fmadd_ps(mv, acc[kk], x);                           \
                x = _mm256_fmadd_ps(wv, vv[kk], x);                            \
                _mm256_storeu_ps(col, x);                                      \
                yacc[kk] = _mm256_fmadd_ps(qv, x, yacc[kk]);                   \
            }                                                                  \
        }                                                                      \
        for (int kk = 0; kk < NB; kk++)                                        \
            _mm256_storeu_ps(y + kk * 8, yacc[kk]);                            \
    }                                                                          \
}

KERNA_DP_DEFINE_FUSED_AVX2(kerna_dp_fast_d16_avx2, 2, 16)
KERNA_DP_DEFINE_FUSED_AVX2(kerna_dp_fast_nb4_avx2, 4, 32)

/* d = 64: dot over all 8 row blocks at once; axpy / fused last pass run in
 * two 4-block groups so the live vector set stays inside the 16 ymm regs. */
static void kerna_dp_fast_d64_avx2(float *restrict S, const float *restrict q,
                                   const float *restrict v,
                                   const float *restrict alpha, int nh,
                                   const float *const *k,
                                   const float *restrict beta, float beta_w,
                                   float *restrict y)
{
    __m256 acc[8], vv[8];
    for (int kk = 0; kk < 8; kk++) vv[kk] = _mm256_loadu_ps(v + kk * 8);
    if (nh > 1) {
        const float *ki = k[0];
        for (int kk = 0; kk < 8; kk++) acc[kk] = _mm256_setzero_ps();
        if (alpha) {
            for (int c = 0; c < 64; c++) {
                const __m256 av = _mm256_set1_ps(alpha[c]);
                const __m256 kv = _mm256_set1_ps(ki[c]);
                for (int kk = 0; kk < 8; kk++) {
                    __m256 x = _mm256_loadu_ps(S + (size_t)c * 64 + kk * 8);
                    x = _mm256_mul_ps(x, av);
                    acc[kk] = _mm256_fmadd_ps(kv, x, acc[kk]);
                }
            }
        } else {
            for (int c = 0; c < 64; c++) {
                const __m256 kv = _mm256_set1_ps(ki[c]);
                for (int kk = 0; kk < 8; kk++)
                    acc[kk] = _mm256_fmadd_ps(kv,
                        _mm256_loadu_ps(S + (size_t)c * 64 + kk * 8), acc[kk]);
            }
        }
        const float bi = beta[0];
        if (alpha) {
            for (int hb = 0; hb < 2; hb++) {
                for (int c = 0; c < 64; c++) {
                    const __m256 av = _mm256_set1_ps(alpha[c]);
                    const __m256 mv = _mm256_set1_ps(-(bi * ki[c]));
                    for (int j = 0; j < 4; j++) {
                        const int kk = hb * 4 + j;
                        float *col = S + (size_t)c * 64 + kk * 8;
                        __m256 x = _mm256_mul_ps(_mm256_loadu_ps(col), av);
                        _mm256_storeu_ps(col, _mm256_fmadd_ps(mv, acc[kk], x));
                    }
                }
            }
        } else {
            for (int hb = 0; hb < 2; hb++) {
                for (int c = 0; c < 64; c++) {
                    const __m256 mv = _mm256_set1_ps(-(bi * ki[c]));
                    for (int j = 0; j < 4; j++) {
                        const int kk = hb * 4 + j;
                        float *col = S + (size_t)c * 64 + kk * 8;
                        _mm256_storeu_ps(col, _mm256_fmadd_ps(mv, acc[kk],
                                              _mm256_loadu_ps(col)));
                    }
                }
            }
        }
    }
    for (int i = 1; i < nh - 1; i++) {
        const float *ki = k[i];
        for (int kk = 0; kk < 8; kk++) acc[kk] = _mm256_setzero_ps();
        for (int c = 0; c < 64; c++) {
            const __m256 kv = _mm256_set1_ps(ki[c]);
            for (int kk = 0; kk < 8; kk++)
                acc[kk] = _mm256_fmadd_ps(kv,
                    _mm256_loadu_ps(S + (size_t)c * 64 + kk * 8), acc[kk]);
        }
        const float bi = beta[i];
        for (int hb = 0; hb < 2; hb++) {
            for (int c = 0; c < 64; c++) {
                const __m256 mv = _mm256_set1_ps(-(bi * ki[c]));
                for (int j = 0; j < 4; j++) {
                    const int kk = hb * 4 + j;
                    float *col = S + (size_t)c * 64 + kk * 8;
                    _mm256_storeu_ps(col, _mm256_fmadd_ps(mv, acc[kk],
                                          _mm256_loadu_ps(col)));
                }
            }
        }
    }
    {
        const float *kl = k[nh - 1];
        for (int kk = 0; kk < 8; kk++) acc[kk] = _mm256_setzero_ps();
        if (nh == 1 && alpha) {
            for (int c = 0; c < 64; c++) {
                const __m256 av = _mm256_set1_ps(alpha[c]);
                const __m256 kv = _mm256_set1_ps(kl[c]);
                for (int kk = 0; kk < 8; kk++)
                    acc[kk] = _mm256_fmadd_ps(kv,
                        _mm256_mul_ps(_mm256_loadu_ps(S + (size_t)c * 64 + kk * 8), av), acc[kk]);
            }
        } else {
            for (int c = 0; c < 64; c++) {
                const __m256 kv = _mm256_set1_ps(kl[c]);
                for (int kk = 0; kk < 8; kk++)
                    acc[kk] = _mm256_fmadd_ps(kv,
                        _mm256_loadu_ps(S + (size_t)c * 64 + kk * 8), acc[kk]);
            }
        }
        const float bl = beta[nh - 1];
        const float *k1 = k[0];
        for (int hb = 0; hb < 2; hb++) {
            __m256 yacc[4];
            for (int j = 0; j < 4; j++) yacc[j] = _mm256_setzero_ps();
            for (int c = 0; c < 64; c++) {
                const __m256 mv = _mm256_set1_ps(-(bl * kl[c]));
                const __m256 wv = _mm256_set1_ps(beta_w * k1[c]);
                const __m256 qv = _mm256_set1_ps(q[c]);
                for (int j = 0; j < 4; j++) {
                    const int kk = hb * 4 + j;
                    float *col = S + (size_t)c * 64 + kk * 8;
                    __m256 x = _mm256_loadu_ps(col);
                    if (nh == 1 && alpha)
                        x = _mm256_mul_ps(x, _mm256_set1_ps(alpha[c]));
                    x = _mm256_fmadd_ps(mv, acc[kk], x);
                    x = _mm256_fmadd_ps(wv, vv[kk], x);
                    _mm256_storeu_ps(col, x);
                    yacc[j] = _mm256_fmadd_ps(qv, x, yacc[j]);
                }
            }
            for (int j = 0; j < 4; j++)
                _mm256_storeu_ps(y + (hb * 4 + j) * 8, yacc[j]);
        }
    }
}

/* v1.46.0 AVX2 fast-path diagnostic: 16 / 32 / 64 when the fused AVX2 kernel
 * is active for this d (simd path == 2), else 0 (generic v1.44.0 AVX2 or
 * AVX-512 path). */
static int kerna_dp_fast_kind_avx2(int d)
{
    if (kerna_dp_simd_path() != 2) return 0;
    if (d == 16 || d == 32 || d == 64) return d;
    return 0;
}

#endif /* KERNA_HAS_AVX2 && !KERNA_NO_SIMD */
#if !(KERNA_HAS_AVX2 && !defined(KERNA_NO_SIMD))
static int kerna_dp_fast_kind_avx2(int d)
{
    (void)d;
    return 0;
}
#endif

/* ------------------------------------------------------------------------- */
/* One-token step kernels (one per SIMD tier, generated from the same body)   */
/* ------------------------------------------------------------------------- */

#define KERNA_DP_DEFINE_STEP(NAME, DOTFN, COLAXPYFN, COLSCALEFN, COLOUTERFN)   \
static void NAME(float *S, int d, const float *q, const float *v,              \
                 const float *alpha, int nh, const float *const *k,             \
                 const float *beta, float beta_w, float *y)                     \
{                                                                              \
    float dot[KERNA_DP_MAX_D];                                                 \
    float m[KERNA_DP_MAX_D];                                                   \
    /* 1. key-axis decay of the previous state: S[c][:] *= alpha[c] */         \
    if (alpha) COLSCALEFN(S, d, alpha);                                        \
    /* 2. Householder product A = H_1 H_2 ... H_nh on the row vectors:        \
     *    S <- S H_i  with  H_i = I - beta_i k_i k_i^T                         \
     *    dot[r] = S_row_r . k_i ;  S[c][r] += (-beta_i k_i[c]) dot[r] */      \
    for (int i = 0; i < nh; i++) {                                             \
        const float *ki = k[i];                                                \
        const float bi = beta[i];                                              \
        DOTFN(S, d, ki, dot);                                                  \
        for (int c = 0; c < d; c++) m[c] = -(bi * ki[c]);                      \
        COLAXPYFN(S, d, dot, m);                                               \
    }                                                                          \
    /* 3. write: S <- S + beta_w v k_1^T  (column c += (beta_w k_1[c]) v) */   \
    {                                                                          \
        const float *k1 = k[0];                                                \
        for (int c = 0; c < d; c++) m[c] = beta_w * k1[c];                     \
        COLOUTERFN(S, d, v, m);                                                \
    }                                                                          \
    /* 4. readout: y = S q */                                                  \
    DOTFN(S, d, q, y);                                                         \
}

KERNA_DP_DEFINE_STEP(kerna_dp_step_scalar, kerna_dp_dot_scalar,
                     kerna_dp_colaxpy_scalar, kerna_dp_colscale_scalar,
                     kerna_dp_colouter_scalar)
#if KERNA_HAS_AVX2
KERNA_DP_DEFINE_STEP(kerna_dp_step_avx2, kerna_dp_dot_avx2,
                     kerna_dp_colaxpy_avx2, kerna_dp_colscale_avx2,
                     kerna_dp_colouter_avx2)
#endif
#if KERNA_HAS_AVX512
KERNA_DP_DEFINE_STEP(kerna_dp_step_avx512, kerna_dp_dot_avx512,
                     kerna_dp_colaxpy_avx512, kerna_dp_colscale_avx512,
                     kerna_dp_colouter_avx512)
#endif

static void kerna_dp_step_dispatch(float *S, int d, const float *q, const float *v,
                                   const float *alpha, int nh, const float *const *k,
                                   const float *beta, float beta_w, float *y, int path)
{
#if KERNA_HAS_AVX512 && !defined(KERNA_NO_SIMD)
    if (path == 512) {
        /* v1.45.0 fused fast paths (bit-identical to the generic kernel). */
        if (d == 16) {
            kerna_dp_fast_d16_avx512(S, q, v, alpha, nh, k, beta, beta_w, y);
            return;
        }
        if (d == 32) {
            kerna_dp_fast_nb2_avx512(S, d, q, v, alpha, nh, k, beta, beta_w, y);
            return;
        }
        if (d == 64) {
            kerna_dp_fast_nb4_avx512(S, d, q, v, alpha, nh, k, beta, beta_w, y);
            return;
        }
        kerna_dp_step_avx512(S, d, q, v, alpha, nh, k, beta, beta_w, y);
        return;
    }
#endif
#if KERNA_HAS_AVX2 && !defined(KERNA_NO_SIMD)
    if (path == 2) {
        /* v1.46.0 fused AVX2 fast paths (bit-identical to the generic kernel). */
        if (d == 16) {
            kerna_dp_fast_d16_avx2(S, q, v, alpha, nh, k, beta, beta_w, y);
            return;
        }
        if (d == 32) {
            kerna_dp_fast_nb4_avx2(S, q, v, alpha, nh, k, beta, beta_w, y);
            return;
        }
        if (d == 64) {
            kerna_dp_fast_d64_avx2(S, q, v, alpha, nh, k, beta, beta_w, y);
            return;
        }
        kerna_dp_step_avx2(S, d, q, v, alpha, nh, k, beta, beta_w, y);
        return;
    }
#endif
    (void)path;
    kerna_dp_step_scalar(S, d, q, v, alpha, nh, k, beta, beta_w, y);
}

/* Readout kernels y = S q: the dot-product kernels already produce y. */
#if KERNA_HAS_AVX512
static void kerna_dp_readout_avx512(const float *S, int d, const float *q, float *y)
{ kerna_dp_dot_avx512(S, d, q, y); }
#endif
#if KERNA_HAS_AVX2
static void kerna_dp_readout_avx2(const float *S, int d, const float *q, float *y)
{ kerna_dp_dot_avx2(S, d, q, y); }
#endif
static void kerna_dp_readout_scalar(const float *S, int d, const float *q, float *y)
{ kerna_dp_dot_scalar(S, d, q, y); }

static void kerna_dp_readout_dispatch(const float *S, int d, const float *q,
                                      float *y, int path)
{
#if KERNA_HAS_AVX512
    if (path == 512) { kerna_dp_readout_avx512(S, d, q, y); return; }
#endif
#if KERNA_HAS_AVX2
    if (path == 2) { kerna_dp_readout_avx2(S, d, q, y); return; }
#endif
    (void)path;
    kerna_dp_readout_scalar(S, d, q, y);
}

/* ------------------------------------------------------------------------- */
/* Public API                                                                 */
/* ------------------------------------------------------------------------- */

static int kerna_dp_step(kerna_dp_state_t *st, const float *q, const float *v,
                         const float *alpha, int nh, const float *const *k,
                         const float *beta, float beta_w, float *y)
{
    if (!kerna_dp_state_ok(st) || !q || !v || !y || !k || !beta) return -1;
    if (nh < 1 || nh > KERNA_DP_MAX_NH) return -1;
    if (st->d > KERNA_DP_MAX_D) return -1; /* stack scratch cap */
    for (int i = 0; i < nh; i++) if (!k[i]) return -1;
    const int d = st->d;
    const size_t vb = (size_t)d * sizeof(float);
    const size_t sb = kerna_dp_state_bytes(d);
    if (kerna_dp_overlap(y, vb, st->S, sb)) return -1;
    if (kerna_dp_overlap(y, vb, q, vb)) return -1;
    if (kerna_dp_overlap(y, vb, v, vb)) return -1;
    if (alpha && kerna_dp_overlap(y, vb, alpha, vb)) return -1;
    for (int i = 0; i < nh; i++)
        if (kerna_dp_overlap(y, vb, k[i], vb)) return -1;
    const int path = kerna_dp_simd_path();
    kerna_dp_step_dispatch(st->S, d, q, v, alpha, nh, k, beta, beta_w, y, path);
    return 0;
}

static int kerna_dp_step_rank1(kerna_dp_state_t *st, const float *q, const float *k,
                               const float *v, float beta, float beta_w,
                               const float *alpha, float *y)
{
    if (!k) return -1;
    const float *kp[1] = { k };
    const float b[1] = { beta };
    return kerna_dp_step(st, q, v, alpha, 1, kp, b, beta_w, y);
}

static int kerna_dp_readout(const kerna_dp_state_t *st, const float *q, float *y)
{
    if (!kerna_dp_state_ok(st) || !q || !y) return -1;
    const int d = st->d;
    const size_t vb = (size_t)d * sizeof(float);
    if (kerna_dp_overlap(y, vb, st->S, kerna_dp_state_bytes(d))) return -1;
    if (kerna_dp_overlap(y, vb, q, vb)) return -1;
    kerna_dp_readout_dispatch(st->S, d, q, y, kerna_dp_simd_path());
    return 0;
}

typedef struct {
    int H, d, T, nh;
    float *S;
    const float *Q, *V, *Alpha;
    const float *K;
    const float *Beta;
    float beta_w;
    float *Y;
    int path;
} kerna_dp_scan_job_t;

/* Pool worker: heads h = tid, tid + nth, ... run their token loop serially.
 * Different heads never share state or output rows -> 4T == 1T bit-exact. */
static void kerna_dp_scan_worker(void *argp, int tid, int nth)
{
    kerna_dp_scan_job_t *jb = (kerna_dp_scan_job_t *)argp;
    const int H = jb->H, d = jb->d, T = jb->T, nh = jb->nh;
    /* v1.45.0/v1.46.0: select the fast kernel once per worker, not per token.
     * path 512 -> fused AVX-512 (v1.45.0); path 2 -> fused AVX2 (v1.46.0). */
    const int fast = ((jb->path == 512 || jb->path == 2)
                      && (d == 16 || d == 32 || d == 64));
    (void)fast;
    for (int h = tid; h < H; h += nth) {
        float *S = jb->S + (size_t)h * (size_t)d * (size_t)d;
        for (int t = 0; t < T; t++) {
            const size_t th = (size_t)t * (size_t)H + (size_t)h;
            const float *q = jb->Q + th * (size_t)d;
            const float *v = jb->V + th * (size_t)d;
            const float *alpha = jb->Alpha ? jb->Alpha + th * (size_t)d : NULL;
            const float *k[KERNA_DP_MAX_NH];
            for (int i = 0; i < nh; i++)
                k[i] = jb->K + (th * (size_t)nh + (size_t)i) * (size_t)d;
            const float *beta = jb->Beta + th * (size_t)nh;
            float *y = jb->Y + th * (size_t)d;
            if (fast) {
#if KERNA_HAS_AVX512 && !defined(KERNA_NO_SIMD)
                if (jb->path == 512) {
                    if (d == 16)
                        kerna_dp_fast_d16_avx512(S, q, v, alpha, nh, k, beta, jb->beta_w, y);
                    else if (d == 32)
                        kerna_dp_fast_nb2_avx512(S, d, q, v, alpha, nh, k, beta, jb->beta_w, y);
                    else
                        kerna_dp_fast_nb4_avx512(S, d, q, v, alpha, nh, k, beta, jb->beta_w, y);
                    continue;
                }
#endif
#if KERNA_HAS_AVX2 && !defined(KERNA_NO_SIMD)
                if (jb->path == 2) {
                    if (d == 16)
                        kerna_dp_fast_d16_avx2(S, q, v, alpha, nh, k, beta, jb->beta_w, y);
                    else if (d == 32)
                        kerna_dp_fast_nb4_avx2(S, q, v, alpha, nh, k, beta, jb->beta_w, y);
                    else
                        kerna_dp_fast_d64_avx2(S, q, v, alpha, nh, k, beta, jb->beta_w, y);
                    continue;
                }
#endif
            }
            kerna_dp_step_dispatch(S, d, q, v, alpha, nh, k, beta, jb->beta_w,
                                   y, jb->path);
        }
    }
}

static int kerna_dp_scan_pool(KernaCtx *ctx, float *S, int H, int d, int T,
                              const float *Q, const float *V, const float *Alpha,
                              int nh, const float *K, const float *Beta,
                              float beta_w, float *Y)
{
    if (!S || !Q || !V || !K || !Beta || !Y) return -1;
    if (H <= 0 || d <= 0 || T <= 0 || nh < 1 || nh > KERNA_DP_MAX_NH) return -1;
    if (d > KERNA_DP_MAX_D) return -1;
    /* size overflow guard for the flat element counts */
    if ((size_t)H > (size_t)-1 / sizeof(float) / (size_t)d ||
        (size_t)H > (size_t)-1 / sizeof(float) / (size_t)d / (size_t)d) return -1;
    if ((size_t)T > (size_t)-1 / ((size_t)H * (size_t)d * sizeof(float))) return -1;
    if ((size_t)T > (size_t)-1 / ((size_t)H * (size_t)nh * (size_t)d * sizeof(float))) return -1;
    kerna_dp_scan_job_t jb;
    jb.H = H; jb.d = d; jb.T = T; jb.nh = nh;
    jb.S = S; jb.Q = Q; jb.V = V; jb.Alpha = Alpha;
    jb.K = K; jb.Beta = Beta; jb.beta_w = beta_w; jb.Y = Y;
    jb.path = kerna_dp_simd_path();
    const long long work = (long long)T * (long long)H * (long long)(nh + 3)
                         * (long long)d * (long long)d;
    const int pooled = (ctx && ctx->pool && ctx->threads > 1 && H > 1
                        && work >= kerna_par_min_work());
    if (pooled) {
        int nth = (ctx->threads < H) ? ctx->threads : H;
        if (nth > 1) {
            kerna_pool_run_n(ctx->pool, kerna_dp_scan_worker, &jb, nth);
            return 0;
        }
    }
    kerna_dp_scan_worker(&jb, 0, 1);
    return 0;
}

#endif /* KERNA_DELTAPROD_H */
