/* ------------------------------------------------------------------------- */
/* Kerna v1.42.0: runtime/kerna_btc_ssm.h                                    */
/*                                                                            */
/* BTc-SSM — multiscale shift-add recurrent state-space operator, pure C11   */
/* (clean-room re-derivation of the BTc 1.0 / BTc-SSM idea — no external      */
/* code copied; every entry point is static, one translation unit).          */
/* Included by runtime/kerna.h after the system includes.                    */
/*                                                                            */
/* The operator keeps one int32 Q12 fixed-point state per channel            */
/* (1.0 == KERNA_BTC_ONE == 4096; D channels -> 4*D bytes, D=4096 -> 16 KiB) */
/* and advances every channel with ZERO multiplications, ZERO floating point */
/* and ZERO data-dependent branches in the inner step:                       */
/*                                                                            */
/*   Q12 recurrence (per channel d, once per token/step):                     */
/*     k      = shift(d) in [2..6]        (power-of-two decay, 5-scale bank) */
/*     half   = 1 << (k - 1)                                                 */
/*     v      <- v - ((v + half) >> k)    (1-op round-to-nearest decay)      */
/*     m      = (x[d] < 0) ? -1 : 0       (bitmask, branchless)              */
/*     v      <- v + ((4096 ^ m) - m)     (+1 -> +4096, -1 -> -4096, Q12)    */
/*                                                                            */
/* Equivalently in real units (v/4096): s_t = (1 - 2^-k) s_{t-1} + x_t, a    */
/* dyadic-decay EMA fed by a 1-bit polarity input x_t in {+1, -1}. The       */
/* "+half" add is the ONE-OP round-to-nearest correction: the plain          */
/* arithmetic shift `v >> k` floors toward -infinity and leaves a systematic  */
/* negative DC bias of -0.5 LSB per decay (steady-state error -0.5*2^k LSB   */
/* per channel); adding half before the shift gives round-half-up and cuts   */
/* that DC error by ~24x in the 16,384-step Q12 audit (tests/                */
/* test_v142_btc_ssm.c: naive +0.0029 -> round-to-nearest -0.00012 in +-1    */
/* units, cosine vs the FP64 EMA reference 0.999999997).                     */
/*                                                                            */
/* Multiscale bank (no stored per-channel table -> exactly 4*D state bytes): */
/*   shift(d) = 2 + floor(5*d / D)   -> group g has channels                  */
/*   [ceil(g*D/5), ceil((g+1)*D/5)) and shift 2+g (g = 0..4).                 */
/* For D = 4096: 820/819/819/819/819 channels at shifts 2/3/4/5/6.            */
/* Because the groups are contiguous, every SIMD path issues an IMMEDIATE    */
/* arithmetic shift (AVX-512 `vpsrad zmm, imm` / AVX2 `vpsrad ymm, imm`) —    */
/* no `vpsravd` variable shift is needed.                                     */
/*                                                                            */
/* SIMD paths (compiled only when the host compiler enables them):           */
/*   - KERNA_HAS_AVX512 (F+BW+VL+DQ): 16 channels/iteration, masked tail;     */
/*   - KERNA_HAS_AVX2  (AVX2+FMA):     8 channels/iteration + scalar tail;    */
/*   - portable C11 scalar fallback (also forced at runtime by               */
/*     KERNA_SIMD=scalar / 0 / off through kerna_simd_enabled()).             */
/* Every path performs the same exact int32 add/shift/sub sequence per        */
/* channel, so SIMD and scalar outputs are BIT-IDENTICAL (verified per shift  */
/* and over long trajectories in both binaries).                              */
/*                                                                            */
/* API (all return 0 on success, -1 on invalid input):                        */
/*   kerna_btc_state_bytes(int D) -> size_t        4*D bytes (0 if D <= 0)    */
/*   kerna_btc_channel_shift(int d, int D) -> int  shift of channel d or -1   */
/*   kerna_btc_ssm_init(st, D)                     heap state (calloc)        */
/*   kerna_btc_ssm_init_buf(st, state, D)          caller-provided int32[D]   */
/*   kerna_btc_ssm_free(st)                        zeroes struct (UAF guard)  */
/*   kerna_btc_ssm_reset(st)                       zero the Q12 state         */
/*   kerna_btc_ssm_step(st, const int8_t *x)       multiscale bank, x = +-1   */
/*   kerna_btc_ssm_step_shift(st, x, shift)        uniform shift in [2..6]    */
/*   kerna_btc_ssm_step_bits(st, const uint8_t *b) packed bits (bit=1 -> +1)  */
/*   kerna_btc_ssm_step_shift_bits(st, b, shift)   packed bits, uniform shift */
/*   kerna_btc_ssm_step_pool(ctx, st, x)           channel split over ctx->pool */
/*   kerna_btc_simd_path() -> int                  0 scalar / 2 AVX2 / 512 AVX-512 */
/*                                                                            */
/* Contract:                                                                  */
/*   - every buffer is caller- or heap-owned (no KernaCtx arena use) ->       */
/*     ctx.arena.off/peak delta 0;                                            */
/*   - channels are independent, so a 4-thread pool split over channels is   */
/*     bit-identical to the 1-thread path (4T == 1T);                         */
/*   - guards: NULL st / x / bits / buffer, uninitialised or freed store,     */
/*     D <= 0, shift outside [2..6] -> -1; free is double-free safe;          */
/*   - int32 arithmetic cannot overflow for the intended operating range      */
/*     (|state| <= 4096 * 2^6 = 262,144 << 2^31); callers that preload        */
/*     arbitrary states are responsible for staying inside int32 range;       */
/*   - the scalar path uses the compiler's arithmetic right shift on int32    */
/*     (GCC/Clang/zig define `>>` of negative signed ints as arithmetic,      */
/*     matching the SIMD `vpsrad`), which is what makes scalar == SIMD.       */
/*                                                                            */
/* Static contract for the inner step (checked by tests/run_tests.py section  */
/* 55 on the -S assembly of the kerna_btc_kernel_* / step functions):         */
/*   - 0 multiply instructions (no imul / mul / vpmul*);                     */
/*   - 0 floating-point instructions (no scalar or vector FP op / convert);   */
/*   - no data-dependent branch: the +-1 step is a bitmask (sar 31 / xor /    */
/*     sub), the decay is add + arithmetic shift + sub with an immediate     */
/*     shift amount; only loop-counter branches exist.                        */
/*                                                                            */
/* Honest scope: this is the isolated state-space recurrence operator (state  */
/* update + bit-packed polarity input), not a full attention replacement; no  */
/* training/QAT, no readout projection and no KV-cache eviction policy is     */
/* included here. Throughput is measured in tests/test_v142_btc_ssm.c on the  */
/* host CPU and reported with the measurement environment.                    */
/* ------------------------------------------------------------------------- */
#ifndef KERNA_BTC_SSM_H
#define KERNA_BTC_SSM_H

#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>

#define KERNA_BTC_Q12 12
#define KERNA_BTC_ONE (1 << KERNA_BTC_Q12)          /* 1.0 in Q12 = 4096        */
#define KERNA_BTC_SHIFT_MIN 2
#define KERNA_BTC_SHIFT_MAX 6
#define KERNA_BTC_N_SCALES (KERNA_BTC_SHIFT_MAX - KERNA_BTC_SHIFT_MIN + 1) /* 5 */
#define KERNA_BTC_MAGIC 0x42544353u                  /* "BTCS" live-state guard */

#if defined(__GNUC__) || defined(__clang__)
#define KERNA_BTC_NOINLINE __attribute__((noinline))
#else
#define KERNA_BTC_NOINLINE
#endif

typedef struct {
    int32_t *s;       /* D int32 Q12 channel states (heap or caller buffer)  */
    int D;            /* channel count (> 0)                                 */
    int owns;         /* 1 = heap allocation owned by this struct            */
    uint32_t magic;   /* KERNA_BTC_MAGIC when live                           */
} kerna_btc_ssm;

/* ------------------------------------------------------------------------- */
/* Geometry helpers                                                          */
/* ------------------------------------------------------------------------- */

/* Exact state size in bytes: D * sizeof(int32_t); 0 for invalid D.          */
static size_t kerna_btc_state_bytes(int D)
{
    if (D <= 0) return 0;
    if ((size_t)D > (size_t)-1 / sizeof(int32_t)) return 0;
    return (size_t)D * sizeof(int32_t);
}

/* Multiscale shift of channel d: 2 + floor(5*d / D), in [2..6]; -1 if bad.  */
static int kerna_btc_channel_shift(int d, int D)
{
    if (D <= 0 || d < 0 || d >= D) return -1;
    int g = (int)(((long long)d * (long long)KERNA_BTC_N_SCALES) / (long long)D);
    if (g < 0) g = 0;
    if (g > KERNA_BTC_N_SCALES - 1) g = KERNA_BTC_N_SCALES - 1;
    return KERNA_BTC_SHIFT_MIN + g;
}

/* Channel range [lo, hi) of shift group g (0..4): lo = ceil(g*D/5).          */
static void kerna_btc_group_bounds(int g, int D, int *lo, int *hi)
{
    const long long n = (long long)KERNA_BTC_N_SCALES;
    *lo = (int)(((long long)g * (long long)D + (n - 1)) / n);
    *hi = (int)(((long long)(g + 1) * (long long)D + (n - 1)) / n);
}

/* ------------------------------------------------------------------------- */
/* Branchless polarity step helpers (scalar contract mirror of the SIMD ops)  */
/* ------------------------------------------------------------------------- */

/* x >= 0 -> +4096, x < 0 -> -4096 (bitmask arithmetic, no branch).          */
static inline int32_t kerna_btc_pol_step(int8_t x)
{
    const uint32_t u = (uint32_t)(int32_t)x;
    const int32_t m = -(int32_t)(u >> 31);          /* x < 0 -> -1 else 0      */
    return (int32_t)(((uint32_t)KERNA_BTC_ONE ^ (uint32_t)m) - (uint32_t)m);
}

/* packed bit b in {0,1}: 1 -> +4096, 0 -> -4096 (bitmask, no branch).         */
static inline int32_t kerna_btc_pol_step_bit(int b)
{
    const int32_t m = (int32_t)(b & 1) - 1;         /* bit 0 -> -1, bit 1 -> 0 */
    return (int32_t)(((uint32_t)KERNA_BTC_ONE ^ (uint32_t)m) - (uint32_t)m);
}

/* ------------------------------------------------------------------------- */
/* Scalar kernels (portable C11 fallback)                                     */
/* ------------------------------------------------------------------------- */

/* One scalar Q12 step over channels [a, b): 0 multiply, 0 float, the only    */
/* conditional is the loop counter. `sh` is a runtime value in [2..6].        */
static KERNA_BTC_NOINLINE void kerna_btc_kernel_x_scalar(int32_t *s, const int8_t *x,
                                                         int a, int b, int sh)
{
    const int32_t half = 1 << (sh - 1);
    for (int d = a; d < b; d++) {
        int32_t v = s[d];
        v -= (v + half) >> sh;                      /* round-to-nearest decay  */
        const uint32_t u = (uint32_t)(int32_t)x[d];
        const int32_t m = -(int32_t)(u >> 31);      /* x < 0 -> -1 else 0      */
        v += (int32_t)(((uint32_t)KERNA_BTC_ONE ^ (uint32_t)m) - (uint32_t)m);
        s[d] = v;
    }
}

/* Packed 1-bit polarity input: channel d reads bit (d & 7) of bits[d >> 3]. */
static KERNA_BTC_NOINLINE void kerna_btc_kernel_bits_scalar(int32_t *s, const uint8_t *bits,
                                                            int a, int b, int sh)
{
    const int32_t half = 1 << (sh - 1);
    for (int d = a; d < b; d++) {
        int32_t v = s[d];
        v -= (v + half) >> sh;
        const int32_t m = (int32_t)((bits[d >> 3] >> (d & 7)) & 1u) - 1;
        v += (int32_t)(((uint32_t)KERNA_BTC_ONE ^ (uint32_t)m) - (uint32_t)m);
        s[d] = v;
    }
}

/* ------------------------------------------------------------------------- */
/* AVX-512 kernels: 16 int32 lanes, immediate shift, masked tail              */
/* ------------------------------------------------------------------------- */

#if KERNA_HAS_AVX512
#define KERNA_BTC_DEF_AVX512_X(SFX, SH)                                         \
static KERNA_BTC_NOINLINE void kerna_btc_kernel_x_avx512_##SFX(                 \
        int32_t *s, const int8_t *x, int a, int b)                              \
{                                                                               \
    const __m512i half = _mm512_set1_epi32(1 << ((SH) - 1));                    \
    const __m512i amp  = _mm512_set1_epi32(KERNA_BTC_ONE);                      \
    int d = a;                                                                  \
    for (; d + 16 <= b; d += 16) {                                              \
        __m512i v  = _mm512_loadu_si512((const void *)(s + d));                 \
        __m512i xb = _mm512_cvtepi8_epi32(                                      \
            _mm_loadu_si128((const __m128i *)(const void *)(x + d)));           \
        __m512i m  = _mm512_srai_epi32(xb, 31);                                 \
        __m512i st = _mm512_sub_epi32(_mm512_xor_si512(amp, m), m);             \
        v = _mm512_sub_epi32(v, _mm512_srai_epi32(_mm512_add_epi32(v, half), (SH))); \
        v = _mm512_add_epi32(v, st);                                            \
        _mm512_storeu_si512((void *)(s + d), v);                                \
    }                                                                           \
    if (d < b) {                                                                \
        const __mmask16 k = (__mmask16)((1u << (b - d)) - 1u);                  \
        __m512i v  = _mm512_maskz_loadu_epi32(k, s + d);                        \
        __m128i x8 = _mm_maskz_loadu_epi8(k, (const void *)(x + d));            \
        __m512i xb = _mm512_cvtepi8_epi32(x8);                                  \
        __m512i m  = _mm512_srai_epi32(xb, 31);                                 \
        __m512i st = _mm512_sub_epi32(_mm512_xor_si512(amp, m), m);             \
        v = _mm512_sub_epi32(v, _mm512_srai_epi32(_mm512_add_epi32(v, half), (SH))); \
        v = _mm512_add_epi32(v, st);                                            \
        _mm512_mask_storeu_epi32(s + d, k, v);                                  \
    }                                                                           \
}

KERNA_BTC_DEF_AVX512_X(s2, 2)
KERNA_BTC_DEF_AVX512_X(s3, 3)
KERNA_BTC_DEF_AVX512_X(s4, 4)
KERNA_BTC_DEF_AVX512_X(s5, 5)
KERNA_BTC_DEF_AVX512_X(s6, 6)
#endif /* KERNA_HAS_AVX512 */

/* ------------------------------------------------------------------------- */
/* AVX2 kernels: 8 int32 lanes, immediate shift, scalar tail                  */
/* ------------------------------------------------------------------------- */

#if KERNA_HAS_AVX2
#define KERNA_BTC_DEF_AVX2_X(SFX, SH)                                           \
static KERNA_BTC_NOINLINE void kerna_btc_kernel_x_avx2_##SFX(                   \
        int32_t *s, const int8_t *x, int a, int b)                              \
{                                                                               \
    const __m256i half = _mm256_set1_epi32(1 << ((SH) - 1));                    \
    const __m256i amp  = _mm256_set1_epi32(KERNA_BTC_ONE);                      \
    int d = a;                                                                  \
    for (; d + 8 <= b; d += 8) {                                                \
        __m256i v  = _mm256_loadu_si256((const __m256i *)(const void *)(s + d));\
        __m128i x8 = _mm_loadl_epi64((const __m128i *)(const void *)(x + d));   \
        __m256i xb = _mm256_cvtepi8_epi32(x8);                                  \
        __m256i m  = _mm256_srai_epi32(xb, 31);                                 \
        __m256i st = _mm256_sub_epi32(_mm256_xor_si256(amp, m), m);             \
        v = _mm256_sub_epi32(v, _mm256_srai_epi32(_mm256_add_epi32(v, half), (SH))); \
        v = _mm256_add_epi32(v, st);                                            \
        _mm256_storeu_si256((__m256i *)(void *)(s + d), v);                     \
    }                                                                           \
    for (; d < b; d++) {                                                        \
        int32_t v = s[d];                                                       \
        v -= (v + (1 << ((SH) - 1))) >> (SH);                                   \
        const uint32_t u = (uint32_t)(int32_t)x[d];                             \
        const int32_t m = -(int32_t)(u >> 31);                                  \
        v += (int32_t)(((uint32_t)KERNA_BTC_ONE ^ (uint32_t)m) - (uint32_t)m);  \
        s[d] = v;                                                               \
    }                                                                           \
}

KERNA_BTC_DEF_AVX2_X(s2, 2)
KERNA_BTC_DEF_AVX2_X(s3, 3)
KERNA_BTC_DEF_AVX2_X(s4, 4)
KERNA_BTC_DEF_AVX2_X(s5, 5)
KERNA_BTC_DEF_AVX2_X(s6, 6)
#endif /* KERNA_HAS_AVX2 */

/* ------------------------------------------------------------------------- */
/* Runtime dispatch                                                          */
/* ------------------------------------------------------------------------- */

/* Active path selector for tests / reporting: 0 scalar, 2 AVX2, 512 AVX-512. */
static int kerna_btc_simd_path(void)
{
#if KERNA_HAS_AVX2
    if (!kerna_simd_enabled()) return 0;
#if KERNA_HAS_AVX512
    return 512;
#else
    return 2;
#endif
#else
    return 0;
#endif
}

/* Advance channels [a, b) with a fixed shift [2..6].                         */
static void kerna_btc_group_x(int32_t *s, const int8_t *x, int a, int b, int shift)
{
    if (b <= a) return;
#if KERNA_HAS_AVX512
    if (kerna_simd_enabled()) {
        switch (shift) {
        case 2: kerna_btc_kernel_x_avx512_s2(s, x, a, b); return;
        case 3: kerna_btc_kernel_x_avx512_s3(s, x, a, b); return;
        case 4: kerna_btc_kernel_x_avx512_s4(s, x, a, b); return;
        case 5: kerna_btc_kernel_x_avx512_s5(s, x, a, b); return;
        case 6: kerna_btc_kernel_x_avx512_s6(s, x, a, b); return;
        default: break;
        }
    }
#elif KERNA_HAS_AVX2
    if (kerna_simd_enabled()) {
        switch (shift) {
        case 2: kerna_btc_kernel_x_avx2_s2(s, x, a, b); return;
        case 3: kerna_btc_kernel_x_avx2_s3(s, x, a, b); return;
        case 4: kerna_btc_kernel_x_avx2_s4(s, x, a, b); return;
        case 5: kerna_btc_kernel_x_avx2_s5(s, x, a, b); return;
        case 6: kerna_btc_kernel_x_avx2_s6(s, x, a, b); return;
        default: break;
        }
    }
#endif
    kerna_btc_kernel_x_scalar(s, x, a, b, shift);
}

/* ------------------------------------------------------------------------- */
/* Public API                                                                 */
/* ------------------------------------------------------------------------- */

static int kerna_btc_ssm_valid(const kerna_btc_ssm *st)
{
    return st && st->magic == KERNA_BTC_MAGIC && st->s != NULL && st->D > 0;
}

/* Heap-allocated zeroed state (calloc, not the Kerna arena -> arena delta 0). */
static int kerna_btc_ssm_init(kerna_btc_ssm *st, int D)
{
    if (!st) return -1;
    memset(st, 0, sizeof(*st));
    if (D <= 0) return -1;
    if ((size_t)D > (size_t)-1 / sizeof(int32_t)) return -1;
    int32_t *buf = (int32_t *)calloc((size_t)D, sizeof(int32_t));
    if (!buf) return -1;
    st->s = buf;
    st->D = D;
    st->owns = 1;
    st->magic = KERNA_BTC_MAGIC;
    return 0;
}

/* Caller-provided state buffer (int32[D]); the caller keeps ownership.        */
static int kerna_btc_ssm_init_buf(kerna_btc_ssm *st, int32_t *state, int D)
{
    if (!st) return -1;
    memset(st, 0, sizeof(*st));
    if (!state || D <= 0) return -1;
    st->s = state;
    st->D = D;
    st->owns = 0;
    st->magic = KERNA_BTC_MAGIC;
    return 0;
}

/* Free (only if owned) and zero the struct -> use-after-free guard.          */
static void kerna_btc_ssm_free(kerna_btc_ssm *st)
{
    if (!st) return;
    if (st->magic == KERNA_BTC_MAGIC && st->owns && st->s) free(st->s);
    memset(st, 0, sizeof(*st));
}

static int kerna_btc_ssm_reset(kerna_btc_ssm *st)
{
    if (!kerna_btc_ssm_valid(st)) return -1;
    memset(st->s, 0, (size_t)st->D * sizeof(int32_t));
    return 0;
}

/* Multiscale step: channel d uses shift 2 + floor(5*d/D).                    */
static int kerna_btc_ssm_step(kerna_btc_ssm *st, const int8_t *x)
{
    if (!kerna_btc_ssm_valid(st) || !x) return -1;
    const int D = st->D;
    for (int g = 0; g < KERNA_BTC_N_SCALES; g++) {
        int lo, hi;
        kerna_btc_group_bounds(g, D, &lo, &hi);
        kerna_btc_group_x(st->s, x, lo, hi, KERNA_BTC_SHIFT_MIN + g);
    }
    return 0;
}

/* Uniform-shift step (all channels share shift in [2..6]).                   */
static int kerna_btc_ssm_step_shift(kerna_btc_ssm *st, const int8_t *x, int shift)
{
    if (!kerna_btc_ssm_valid(st) || !x) return -1;
    if (shift < KERNA_BTC_SHIFT_MIN || shift > KERNA_BTC_SHIFT_MAX) return -1;
    kerna_btc_group_x(st->s, x, 0, st->D, shift);
    return 0;
}

/* Packed 1-bit polarity input: bit d = 1 -> +1, 0 -> -1 (multiscale bank).   */
static int kerna_btc_ssm_step_bits(kerna_btc_ssm *st, const uint8_t *bits)
{
    if (!kerna_btc_ssm_valid(st) || !bits) return -1;
    const int D = st->D;
    for (int g = 0; g < KERNA_BTC_N_SCALES; g++) {
        int lo, hi;
        kerna_btc_group_bounds(g, D, &lo, &hi);
        kerna_btc_kernel_bits_scalar(st->s, bits, lo, hi, KERNA_BTC_SHIFT_MIN + g);
    }
    return 0;
}

/* Packed bits with a uniform shift in [2..6].                                */
static int kerna_btc_ssm_step_shift_bits(kerna_btc_ssm *st, const uint8_t *bits, int shift)
{
    if (!kerna_btc_ssm_valid(st) || !bits) return -1;
    if (shift < KERNA_BTC_SHIFT_MIN || shift > KERNA_BTC_SHIFT_MAX) return -1;
    kerna_btc_kernel_bits_scalar(st->s, bits, 0, st->D, shift);
    return 0;
}

/* Pool worker: channels are independent, so any split is bit-identical to 1T. */
typedef struct {
    int32_t *s;
    const int8_t *x;
    int D;
    int uniform_shift;   /* 0 = multiscale bank, 2..6 = fixed shift          */
} KernaBtcStepJob;

static void kerna_btc_step_worker(void *argp, int tid, int nth)
{
    KernaBtcStepJob *jb = (KernaBtcStepJob *)argp;
    int d0, d1;
    kerna_split_range(jb->D, tid, nth, &d0, &d1);
    if (d1 <= d0) return;
    if (jb->uniform_shift) {
        kerna_btc_group_x(jb->s, jb->x, d0, d1, jb->uniform_shift);
        return;
    }
    for (int g = 0; g < KERNA_BTC_N_SCALES; g++) {
        int lo, hi;
        kerna_btc_group_bounds(g, jb->D, &lo, &hi);
        const int a = lo > d0 ? lo : d0;
        const int b = hi < d1 ? hi : d1;
        if (b > a) kerna_btc_group_x(jb->s, jb->x, a, b, KERNA_BTC_SHIFT_MIN + g);
    }
}

/* Optional pool variant: splits the D channels over ctx->pool. Bit-exact     */
/* with the 1-thread path for every thread count (channels are independent).  */
static int kerna_btc_ssm_step_pool(KernaCtx *ctx, kerna_btc_ssm *st, const int8_t *x)
{
    if (!kerna_btc_ssm_valid(st) || !x) return -1;
    KernaBtcStepJob jb;
    jb.s = st->s; jb.x = x; jb.D = st->D; jb.uniform_shift = 0;
    if (ctx && ctx->pool && (long long)st->D >= kerna_par_min_work())
        kerna_pool_run(ctx->pool, kerna_btc_step_worker, &jb);
    else
        kerna_btc_step_worker(&jb, 0, 1);
    return 0;
}

#endif /* KERNA_BTC_SSM_H */
