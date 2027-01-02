/* ------------------------------------------------------------------------- */
/* Kerna v1.45.0/v1.46.0: runtime/kerna_dispatch.h                            */
/*                                                                            */
/* Universal regime dispatch layer — pure C11, one translation unit, static   */
/* helpers only (included by runtime/kerna.h after kerna_reglut.h and before  */
/* kerna_deltaprod.h).  DIRECTIVE_UNIVERSAL_REGIME_DISPATCH_2027_01_02:       */
/* "our C tool should show the best performance in any environment — build a  */
/* per-regime optimisation structure; it is a universal tool and the AI is    */
/* accelerated with high efficiency in that universal environment."           */
/*                                                                            */
/* Two axes are resolved at RUNTIME (never before main — no .init_array, no   */
/* constructor attribute, no pre-main SIMD instruction; the process cannot    */
/* SIGILL on an older CPU even when the binary was compiled with -march=      */
/* native, because every SIMD path is gated on the detected level):           */
/*                                                                            */
/* 1. TARGET axis — kerna_dispatch_arch() / kerna_dispatch_hw_arch()          */
/*    kerna_arch_t level order:                                               */
/*      KERNA_ARCH_SCALAR (0) < KERNA_ARCH_NEON (1) < KERNA_ARCH_AVX2 (2)     */
/*      < KERNA_ARCH_AVX512F (3) < KERNA_ARCH_AVX512_VBMI (4)                 */
/*    - x86_64/i386: CPUID leaf 1 (OSXSAVE/AVX/FMA) + XGETBV(XCR0) + leaf 7   */
/*      (AVX2, AVX512F/BW/VL/DQ, AVX512_VBMI).  Detection is a pure integer/  */
/*      bit probe — no AVX instruction is executed by the probe itself.       */
/*    - aarch64 / __ARM_NEON: Linux getauxval(AT_HWCAP) ASIMD bit (compile-  */
/*      time NEON fallback on non-Linux).  The non-x86 branch is fully       */
/*      guarded so the header compiles cleanly for ARM targets.               */
/*    - effective arch = min(hardware, compiled tier, env cap).               */
/*    - env KERNA_SIMD manual override (cap):                                 */
/*        scalar | 0 | off  -> KERNA_ARCH_SCALAR                              */
/*        avx2              -> KERNA_ARCH_AVX2                                */
/*        avx512            -> AVX-512 tier (VBMI when detected/compiled)     */
/*        anything else / unset -> no cap                                     */
/*    - lazy 1x cache, thread-safe (C11 atomics, acquire/release);            */
/*      kerna_dispatch_reset() clears the cache (tests / in-process env       */
/*      override only; call when no other thread is using the layer).         */
/*                                                                            */
/* 2. REGIME axis — kerna_select_lut_regime(M, K, N, workers, spin_mode)     */
/*    and kerna_dispatch_summary(...)                                         */
/*    The 5-trit ternary LUT matmul (lut_mm / RegLUT, int8 X [N][K] ->        */
/*    int32 Y [N][M]) has two measured worlds (v1.43.0 / v1.44.0):            */
/*      - RegLUT output-row split pool  : best when N < workers (N=1 x1.87    */
/*        in v1.43.0), table built once per token tile and shared;           */
/*      - lut_mm token split pool       : best when N >= workers (x1.038-     */
/*        x1.074 vs RegLUT in v1.44.0 on 1024^2), each worker its own        */
/*        lut_mm_ws_t over a disjoint token range;                            */
/*      - single-thread fast path       : workers=1, tiny work (below the     */
/*        pool threshold KERNA_DISPATCH_MIN_WORK = 2,000,000, the same        */
/*        default as kerna_par_min_work()), or a host without the AVX-512     */
/*        VBMI word path when no pooling applies.                             */
/*    Memory / tile regime (heuristic working-set classes, NOT a hardware    */
/*    cache query — documented constants):                                    */
/*      KERNA_REGIME_L1   : ws <= KERNA_DISPATCH_L1_BYTES  (32 KiB)           */
/*      KERNA_REGIME_L2   : ws <= KERNA_DISPATCH_L2_BYTES  (1 MiB)            */
/*      KERNA_REGIME_DRAM : ws >  L2                                          */
/*    ws_bytes = packed 5-trit weights (ceil(M*K/5) bytes + 4 B row scale)    */
/*               + int8 activations (N*K) + int32 output (4*N*M).             */
/*    N class: 0 = single (N == 1), 1 = small batch (1 < N < workers),        */
/*             2 = large batch (N >= workers).                                */
/*    Path decision (transparent, mirrored by kerna_dispatch_summary):        */
/*      - invalid input                -> SINGLE_THREAD_FAST, workers 0       */
/*      - workers <= 1                 -> SINGLE_THREAD_FAST                  */
/*      - work < MIN_WORK              -> SINGLE_THREAD_FAST (pool overhead)  */
/*      - N < workers                   -> REGLUT_ROW_SPLIT                   */
/*      - N >= workers && VBMI active   -> LUTMM_TOKEN_SPLIT                  */
/*      - N >= workers && no VBMI       -> REGLUT_ROW_SPLIT (AVX2 world)      */
/*                                                                            */
/*    Adaptive pool_spin hint (v1.44.0 finding): on the over-subscribed       */
/*    4-vCPU VM, KERNA_POOL_SPIN=200000 cost ~10 ms PER CALL (pause is slow   */
/*    under oversubscription); no measured regime won with spinning.  So the  */
/*    AUTO mode returns spin_hint = 0 (futex wake, the safe default):         */
/*      spin_mode KERNA_SPIN_AUTO (0)        -> 0 for every regime            */
/*      spin_mode KERNA_SPIN_LOW_LATENCY (1) -> 4000 for pooled paths         */
/*                                              (kerna.h default), 0 for      */
/*                                              single-thread                */
/*      spin_mode KERNA_SPIN_ZERO (2)        -> 0 for every regime            */
/*      any other value is treated as AUTO.                                   */
/*    The hint is advisory and reported in kerna_dispatch_summary_t; the      */
/*    dispatcher never mutates a caller's pool behind its back.               */
/*                                                                            */
/* API (all static; 0 / -1 return codes where applicable):                    */
/*   kerna_dispatch_arch() -> kerna_arch_t        effective arch (cached)     */
/*   kerna_dispatch_hw_arch() -> kerna_arch_t     detected hardware arch      */
/*   kerna_dispatch_reset()                       clear both lazy caches      */
/*   kerna_dispatch_arch_name(a) -> const char*   "scalar"/"neon"/"avx2"/     */
/*                                                "avx512f"/"avx512vbmi"      */
/*   kerna_dispatch_arch_simd_level(a) -> int     0 (scalar/neon) / 2 / 512   */
/*   kerna_dispatch_env_forced() -> int           1 when KERNA_SIMD forced    */
/*   kerna_dispatch_env_value() -> const char*    raw KERNA_SIMD value ("" ok)*/
/*   kerna_dispatch_lut_ws_bytes(M, K, N) -> long long   working-set estimate */
/*   kerna_select_lut_regime(M, K, N, workers, spin_mode) -> kerna_lut_regime_t */
/*   kerna_dispatch_summary(M, K, N, workers, spin_mode,                         */
/*                          kerna_dispatch_summary_t *out) -> int (0 ok,       */
/*                          -1 couldn't fill)                                  */
/*   kerna_lut_mm_dispatch_auto(ctx, W, X, N, Y, rws, diag) -> int             */
/*       executes the selected path with the existing RegLUT / lut_mm kernels  */
/*       (bit-identical integer output across all paths; diag may be NULL);    */
/*       available when kerna_reglut.h was included before this header         */
/*       (always true through kerna.h).                                        */
/*                                                                            */
/* v1.46.0: the header is split into two preprocessing sections so kerna.h      */
/* can include the target/regime layer BEFORE kerna_reglut.h (kerna_reglut_    */
/* simd_path() now honours kerna_dispatch_arch(), i.e. KERNA_SIMD=avx2 caps    */
/* RegLUT's VBMI worker on a native build too) and include it a second time    */
/* AFTER kerna_reglut.h to emit the executor below (KERNA_DISPATCH_EXEC_H).    */
/* ------------------------------------------------------------------------- */
#ifndef KERNA_DISPATCH_H
#define KERNA_DISPATCH_H

#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include <stdatomic.h>

#if defined(__x86_64__) || defined(__i386__)
#include <cpuid.h>
#endif
#if (defined(__aarch64__) || defined(__arm__)) && defined(__linux__)
#include <sys/auxv.h>
#endif

#ifndef KERNA_HAS_AVX2
#define KERNA_HAS_AVX2 0
#endif
#ifndef KERNA_MAX_THREADS
#define KERNA_MAX_THREADS 32
#endif
#ifndef KERNA_HAS_AVX512
#define KERNA_HAS_AVX512 0
#endif

/* ------------------------------------------------------------------------- */
/* Target axis                                                                */
/* ------------------------------------------------------------------------- */

typedef enum {
    KERNA_ARCH_SCALAR = 0,
    KERNA_ARCH_NEON = 1,
    KERNA_ARCH_AVX2 = 2,
    KERNA_ARCH_AVX512F = 3,
    KERNA_ARCH_AVX512_VBMI = 4
} kerna_arch_t;

/* Highest SIMD tier actually compiled into this translation unit. */
#if !defined(KERNA_NO_SIMD) && KERNA_HAS_AVX512 && defined(__AVX512VBMI__)
#define KERNA_DISPATCH_COMPILED_ARCH KERNA_ARCH_AVX512_VBMI
#elif !defined(KERNA_NO_SIMD) && KERNA_HAS_AVX512
#define KERNA_DISPATCH_COMPILED_ARCH KERNA_ARCH_AVX512F
#elif !defined(KERNA_NO_SIMD) && KERNA_HAS_AVX2
#define KERNA_DISPATCH_COMPILED_ARCH KERNA_ARCH_AVX2
#elif !defined(KERNA_NO_SIMD) && (defined(__aarch64__) || defined(__ARM_NEON))
#define KERNA_DISPATCH_COMPILED_ARCH KERNA_ARCH_NEON
#else
#define KERNA_DISPATCH_COMPILED_ARCH KERNA_ARCH_SCALAR
#endif

#define KERNA_DISPATCH_VERSION 14500

static inline const char *kerna_dispatch_arch_name(kerna_arch_t a)
{
    switch (a) {
    case KERNA_ARCH_AVX512_VBMI: return "avx512vbmi";
    case KERNA_ARCH_AVX512F:     return "avx512f";
    case KERNA_ARCH_AVX2:        return "avx2";
    case KERNA_ARCH_NEON:        return "neon";
    default:                     return "scalar";
    }
}

/* x86 SIMD kernel level implied by an arch: 0 scalar/NEON, 2 AVX2, 512 AVX-512. */
static inline int kerna_dispatch_arch_simd_level(kerna_arch_t a)
{
    if ((int)a >= (int)KERNA_ARCH_AVX512F) return 512;
    if ((int)a >= (int)KERNA_ARCH_AVX2) return 2;
    return 0;
}

/* Pure hardware probe (no SIMD instruction executed, integer/CPUID only). */
static int kerna_dispatch_probe_hw(void)
{
#if defined(__x86_64__) || defined(__i386__)
    unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
    const unsigned int maxleaf = __get_cpuid_max(0, NULL);
    if (maxleaf < 1) return (int)KERNA_ARCH_SCALAR;
    if (!__get_cpuid(1, &eax, &ebx, &ecx, &edx)) return (int)KERNA_ARCH_SCALAR;
    const int osxsave = (int)((ecx >> 27) & 1u);
    const int avx_hw  = (int)((ecx >> 28) & 1u);
    const int fma_hw  = (int)((ecx >> 12) & 1u);
    if (!osxsave || !avx_hw) return (int)KERNA_ARCH_SCALAR;
#if defined(__x86_64__)
    unsigned int xlo = 0, xhi = 0;
    __asm__ __volatile__("xgetbv" : "=a"(xlo), "=d"(xhi) : "c"(0));
#else
    unsigned int xlo = 0, xhi = 0;
    __asm__ __volatile__(".byte 0x0f, 0x01, 0xd0" : "=a"(xlo), "=d"(xhi) : "c"(0));
#endif
    const unsigned long long xcr0 = ((unsigned long long)xhi << 32) | (unsigned long long)xlo;
    if ((xcr0 & 0x6ULL) != 0x6ULL) return (int)KERNA_ARCH_SCALAR; /* XMM+YMM off */
    if (maxleaf < 7) return fma_hw ? (int)KERNA_ARCH_AVX2 : (int)KERNA_ARCH_SCALAR;
    __cpuid_count(7, 0, eax, ebx, ecx, edx);
    const int avx2_hw   = (int)((ebx >> 5) & 1u);
    const int avx512f_hw = (int)((ebx >> 16) & 1u);
    const int avx512dq_hw = (int)((ebx >> 17) & 1u);
    const int avx512bw_hw = (int)((ebx >> 30) & 1u);
    const int avx512vl_hw = (int)((ebx >> 31) & 1u);
    const int vbmi_hw   = (int)((ecx >> 1) & 1u);
    /* XCR0 opmask + ZMM_Hi256 + Hi16_ZMM (bits 5,6,7). */
    const int zmm_ok = (xcr0 & 0xE6ULL) == 0xE6ULL;
    const int avx512_ok = avx512f_hw && avx512dq_hw && avx512bw_hw && avx512vl_hw && zmm_ok;
    if (avx512_ok && vbmi_hw) return (int)KERNA_ARCH_AVX512_VBMI;
    if (avx512_ok) return (int)KERNA_ARCH_AVX512F;
    if (avx2_hw && fma_hw) return (int)KERNA_ARCH_AVX2;
    return (int)KERNA_ARCH_SCALAR;
#elif defined(__aarch64__) || defined(__ARM_NEON)
#if defined(__linux__) && (defined(__aarch64__) || defined(__arm__))
    /* HWCAP_ASIMD = bit 1 on arm64. */
    const unsigned long hw = getauxval(AT_HWCAP);
    if (hw & (1UL << 1)) return (int)KERNA_ARCH_NEON;
    return (int)KERNA_ARCH_SCALAR;
#else
    return (int)KERNA_ARCH_NEON;
#endif
#else
    return (int)KERNA_ARCH_SCALAR;
#endif
}

/* Lazy 1x caches, encoded as arch + 1 (0 = not yet resolved).  Both are
 * static zero-initialised integers (BSS) — no dynamic initialiser, so no
 * .init_array entry and no work before main. */
static _Atomic int g_kerna_dispatch_hw_cache = 0;
static _Atomic int g_kerna_dispatch_eff_cache = 0;

static kerna_arch_t kerna_dispatch_hw_arch(void)
{
    int v = atomic_load_explicit(&g_kerna_dispatch_hw_cache, memory_order_acquire);
    if (v != 0) return (kerna_arch_t)(v - 1);
    const int hw = kerna_dispatch_probe_hw();
    int expected = 0;
    if (atomic_compare_exchange_strong_explicit(&g_kerna_dispatch_hw_cache, &expected, hw + 1,
                                                memory_order_acq_rel, memory_order_acquire))
        return (kerna_arch_t)hw;
    v = atomic_load_explicit(&g_kerna_dispatch_hw_cache, memory_order_acquire);
    return (kerna_arch_t)(v - 1);
}

/* Parse KERNA_SIMD as an upper bound on the effective arch.
 * Returns 1 when the env value was a recognised forced tier, else 0. */
static int kerna_dispatch_env_cap(kerna_arch_t *cap_out, const char **val_out)
{
    const char *e = getenv("KERNA_SIMD");
    if (val_out) *val_out = (e && *e) ? e : "";
    if (cap_out) *cap_out = KERNA_ARCH_AVX512_VBMI;
    if (!e || !*e) return 0;
    if (strcmp(e, "0") == 0 || strcmp(e, "scalar") == 0 || strcmp(e, "off") == 0) {
        if (cap_out) *cap_out = KERNA_ARCH_SCALAR;
        return 1;
    }
    if (strcmp(e, "avx2") == 0) {
        if (cap_out) *cap_out = KERNA_ARCH_AVX2;
        return 1;
    }
    if (strcmp(e, "avx512") == 0) {
        if (cap_out) *cap_out = KERNA_ARCH_AVX512_VBMI;
        return 1;
    }
    return 0;
}

static int kerna_dispatch_env_forced(void)
{
    return kerna_dispatch_env_cap(NULL, NULL);
}

static const char *kerna_dispatch_env_value(void)
{
    const char *v = "";
    kerna_dispatch_env_cap(NULL, &v);
    return v;
}

static kerna_arch_t kerna_dispatch_arch(void)
{
    int v = atomic_load_explicit(&g_kerna_dispatch_eff_cache, memory_order_acquire);
    if (v != 0) return (kerna_arch_t)(v - 1);
    kerna_arch_t eff = kerna_dispatch_hw_arch();
    const kerna_arch_t compiled = KERNA_DISPATCH_COMPILED_ARCH;
    if ((int)compiled < (int)eff) eff = compiled;
    kerna_arch_t cap = KERNA_ARCH_AVX512_VBMI;
    kerna_dispatch_env_cap(&cap, NULL);
    if ((int)cap < (int)eff) eff = cap;
    int expected = 0;
    if (atomic_compare_exchange_strong_explicit(&g_kerna_dispatch_eff_cache, &expected, (int)eff + 1,
                                                memory_order_acq_rel, memory_order_acquire))
        return eff;
    v = atomic_load_explicit(&g_kerna_dispatch_eff_cache, memory_order_acquire);
    return (kerna_arch_t)(v - 1);
}

/* Clear both lazy caches so the next call re-reads KERNA_SIMD and re-probes.
 * Single-threaded use only (tests / in-process override). */
static void kerna_dispatch_reset(void)
{
    atomic_store_explicit(&g_kerna_dispatch_eff_cache, 0, memory_order_release);
    atomic_store_explicit(&g_kerna_dispatch_hw_cache, 0, memory_order_release);
}

/* ------------------------------------------------------------------------- */
/* Regime axis                                                                */
/* ------------------------------------------------------------------------- */

typedef enum {
    KERNA_REGIME_L1 = 0,
    KERNA_REGIME_L2 = 1,
    KERNA_REGIME_DRAM = 2
} kerna_mem_regime_t;

typedef enum {
    KERNA_LUT_PATH_SINGLE_THREAD_FAST = 0,
    KERNA_LUT_PATH_REGLUT_ROW_SPLIT = 1,
    KERNA_LUT_PATH_LUTMM_TOKEN_SPLIT = 2
} kerna_lut_path_t;

typedef enum {
    KERNA_SPIN_AUTO = 0,
    KERNA_SPIN_LOW_LATENCY = 1,
    KERNA_SPIN_ZERO = 2
} kerna_spin_mode_t;

#define KERNA_DISPATCH_L1_BYTES  (32LL * 1024LL)
#define KERNA_DISPATCH_L2_BYTES  (1024LL * 1024LL)
#define KERNA_DISPATCH_MIN_WORK  2000000LL
#define KERNA_DISPATCH_SPIN_LOW_LATENCY 4000

typedef struct {
    kerna_mem_regime_t regime;
    kerna_lut_path_t path;
    int spin_hint;
    int workers;       /* effective parallel width for the chosen path */
    int n_class;       /* 0 single / 1 small batch / 2 large batch */
    long long ws_bytes;
    long long work;    /* M * K * N */
} kerna_lut_regime_t;

typedef struct {
    int valid;                  /* 1 when M,K,N,workers >= 1 */
    int M, K, N;
    int workers_in;
    int workers_eff;
    int spin_mode;              /* normalised: AUTO / LOW_LATENCY / ZERO */
    int spin_hint;
    kerna_arch_t hw_arch;
    kerna_arch_t arch;          /* effective arch (hw/compiled/env cap) */
    int env_forced;
    const char *env_value;
    int simd_level;             /* 0 / 2 / 512 from effective arch */
    int vbmi;
    int n_class;
    const char *n_class_name;
    kerna_mem_regime_t regime;
    const char *regime_name;
    kerna_lut_path_t path;
    const char *path_name;
    long long ws_bytes;
    long long work;
    const char *reason;
} kerna_dispatch_summary_t;

static inline const char *kerna_dispatch_regime_name(kerna_mem_regime_t r)
{
    switch (r) {
    case KERNA_REGIME_L1: return "L1";
    case KERNA_REGIME_L2: return "L2";
    default: return "DRAM";
    }
}

static inline const char *kerna_dispatch_path_name(kerna_lut_path_t p)
{
    switch (p) {
    case KERNA_LUT_PATH_REGLUT_ROW_SPLIT: return "reglut_row_split";
    case KERNA_LUT_PATH_LUTMM_TOKEN_SPLIT: return "lut_mm_token_split";
    default: return "single_thread_fast";
    }
}

static inline const char *kerna_dispatch_nclass_name(int n_class)
{
    switch (n_class) {
    case 0: return "single";
    case 1: return "small";
    default: return "large";
    }
}

/* Working-set estimate: packed 5-trit weights (1.600 b/w + 4 B row scale)
 * + int8 activations + int32 output. */
static long long kerna_dispatch_lut_ws_bytes(int M, int K, int N)
{
    if (M <= 0 || K <= 0 || N <= 0) return 0;
    const long long mk = (long long)M * (long long)K;
    const long long w = (mk + 4LL) / 5LL + 4LL * (long long)M;
    const long long x = (long long)N * (long long)K;
    const long long y = (long long)N * (long long)M * 4LL;
    return w + x + y;
}

/* Core selector: fills every rationale field in *out (never NULL-checked here). */
static int kerna_dispatch_select_ex(int M, int K, int N, int workers, int spin_mode,
                                    kerna_dispatch_summary_t *out)
{
    memset(out, 0, sizeof(*out));
    const kerna_arch_t arch = kerna_dispatch_arch();
    out->hw_arch = kerna_dispatch_hw_arch();
    out->arch = arch;
    kerna_arch_t cap = KERNA_ARCH_AVX512_VBMI;
    out->env_forced = kerna_dispatch_env_cap(&cap, &out->env_value);
    out->simd_level = kerna_dispatch_arch_simd_level(arch);
    out->vbmi = ((int)arch >= (int)KERNA_ARCH_AVX512_VBMI) ? 1 : 0;
    out->M = M; out->K = K; out->N = N;
    out->workers_in = workers;
    if (spin_mode == KERNA_SPIN_LOW_LATENCY) out->spin_mode = KERNA_SPIN_LOW_LATENCY;
    else if (spin_mode == KERNA_SPIN_ZERO) out->spin_mode = KERNA_SPIN_ZERO;
    else out->spin_mode = KERNA_SPIN_AUTO;
    out->work = ((long long)M > 0 && (long long)K > 0 && (long long)N > 0)
                ? (long long)M * (long long)K * (long long)N : 0;

    if (M <= 0 || K <= 0 || N <= 0 || workers <= 0) {
        out->valid = 0;
        out->workers_eff = 0;
        out->n_class = (N == 1) ? 0 : (N > 1 ? (N < (workers > 0 ? workers : 1) ? 1 : 2) : 0);
        out->n_class_name = kerna_dispatch_nclass_name(out->n_class);
        out->ws_bytes = kerna_dispatch_lut_ws_bytes(M, K, N);
        out->regime = KERNA_REGIME_L1;
        out->regime_name = kerna_dispatch_regime_name(out->regime);
        out->path = KERNA_LUT_PATH_SINGLE_THREAD_FAST;
        out->path_name = kerna_dispatch_path_name(out->path);
        out->spin_hint = 0;
        out->reason = "invalid input";
        return 0;
    }

    int w = workers;
    if (w > KERNA_MAX_THREADS) w = KERNA_MAX_THREADS;
    if (w < 1) w = 1;

    out->ws_bytes = kerna_dispatch_lut_ws_bytes(M, K, N);
    if (out->ws_bytes <= KERNA_DISPATCH_L1_BYTES) out->regime = KERNA_REGIME_L1;
    else if (out->ws_bytes <= KERNA_DISPATCH_L2_BYTES) out->regime = KERNA_REGIME_L2;
    else out->regime = KERNA_REGIME_DRAM;
    out->regime_name = kerna_dispatch_regime_name(out->regime);

    if (N == 1) out->n_class = 0;
    else if (N < w) out->n_class = 1;
    else out->n_class = 2;
    out->n_class_name = kerna_dispatch_nclass_name(out->n_class);

    if (w <= 1) {
        out->path = KERNA_LUT_PATH_SINGLE_THREAD_FAST;
        out->workers_eff = 1;
        out->reason = "single worker (workers <= 1)";
    } else if ((int)arch <= (int)KERNA_ARCH_NEON) {
        out->path = KERNA_LUT_PATH_SINGLE_THREAD_FAST;
        out->workers_eff = 1;
        out->reason = "scalar/NEON arch: single-thread fast path";
    } else if (out->work < KERNA_DISPATCH_MIN_WORK) {
        out->path = KERNA_LUT_PATH_SINGLE_THREAD_FAST;
        out->workers_eff = 1;
        out->reason = "work below pool threshold (KERNA_DISPATCH_MIN_WORK)";
    } else if (N < w) {
        out->path = KERNA_LUT_PATH_REGLUT_ROW_SPLIT;
        out->workers_eff = (M < w) ? M : w;
        out->reason = "N < workers: RegLUT output-row split pool (v1.43.0 world)";
    } else if (out->vbmi) {
        out->path = KERNA_LUT_PATH_LUTMM_TOKEN_SPLIT;
        out->workers_eff = (N < w) ? N : w;
        out->reason = "N >= workers + AVX-512 VBMI: lut_mm token split pool (v1.44.0 world)";
    } else {
        out->path = KERNA_LUT_PATH_REGLUT_ROW_SPLIT;
        out->workers_eff = (M < w) ? M : w;
        out->reason = "N >= workers without VBMI: RegLUT row split pool (AVX2 world)";
    }
    out->path_name = kerna_dispatch_path_name(out->path);

    if (out->spin_mode == KERNA_SPIN_ZERO) {
        out->spin_hint = 0;
    } else if (out->spin_mode == KERNA_SPIN_LOW_LATENCY) {
        out->spin_hint = (out->path == KERNA_LUT_PATH_SINGLE_THREAD_FAST)
                       ? 0 : KERNA_DISPATCH_SPIN_LOW_LATENCY;
    } else {
        /* AUTO: v1.44.0 measured ~10 ms/call loss at spin=200000 on the
         * oversubscribed VM; futex wake (0) is the safe adaptive default. */
        out->spin_hint = 0;
    }
    out->valid = 1;
    return 0;
}

static kerna_lut_regime_t kerna_select_lut_regime(int M, int K, int N, int workers, int spin_mode)
{
    kerna_dispatch_summary_t s;
    kerna_dispatch_select_ex(M, K, N, workers, spin_mode, &s);
    kerna_lut_regime_t r;
    r.regime = s.regime;
    r.path = s.path;
    r.spin_hint = s.spin_hint;
    r.workers = s.workers_eff;
    r.n_class = s.n_class;
    r.ws_bytes = s.ws_bytes;
    r.work = s.work;
    return r;
}

/* Diagnostic API: fills the full rationale (target ISA, regime, path, spin
 * hint, working set, reason string).  Returns 0 on success, -1 on NULL out. */
static int kerna_dispatch_summary(int M, int K, int N, int workers, int spin_mode,
                                  kerna_dispatch_summary_t *out)
{
    if (!out) return -1;
    kerna_dispatch_select_ex(M, K, N, workers, spin_mode, out);
    return 0;
}

#endif /* KERNA_DISPATCH_H */

/* ------------------------------------------------------------------------- */
/* Executor: run the selected world with the existing kernels                 */
/* ------------------------------------------------------------------------- */
/* Second section (v1.46.0): emitted on any inclusion pass where both this
 * header's target/regime layer (KERNA_DISPATCH_H, may be defined by an
 * earlier #include) and kerna_reglut.h / kerna_lut_mm.h are visible.  All
 * paths compute the exact integer Y[t][r] = sum_k trit[r][k] * X[t][k], so
 * the output is bit-identical whichever branch is selected (4T == 1T too). */
#if defined(KERNA_DISPATCH_H) && !defined(KERNA_DISPATCH_EXEC_H) \
    && defined(KERNA_REGLUT_H) && defined(KERNA_LUT_MM_H)
#define KERNA_DISPATCH_EXEC_H
static int kerna_lut_mm_dispatch_auto(KernaCtx *ctx, const lut_mat_t *W,
                                      const int8_t *X, int N, int32_t *Y,
                                      kerna_reglut_ws_t *rws,
                                      kerna_dispatch_summary_t *diag)
{
    if (!W || !X || !Y || N <= 0) return -1;
    if (kerna_reglut5_checks(W, X, N, Y) != 0) return -1;
    int workers = 1;
    if (ctx && ctx->pool && ctx->threads > 1) workers = ctx->threads;
    int spin_mode = KERNA_SPIN_AUTO;
    const char *se = getenv("KERNA_DISPATCH_SPIN");
    if (se && *se) {
        if (strcmp(se, "low") == 0 || strcmp(se, "lowlat") == 0 || strcmp(se, "1") == 0)
            spin_mode = KERNA_SPIN_LOW_LATENCY;
        else if (strcmp(se, "zero") == 0 || strcmp(se, "0") == 0)
            spin_mode = KERNA_SPIN_ZERO;
    }
    kerna_dispatch_summary_t s;
    kerna_dispatch_select_ex(W->M, W->K, N, workers, spin_mode, &s);
    if (diag) *diag = s;

    if (s.path == KERNA_LUT_PATH_SINGLE_THREAD_FAST) {
        /* One-thread fast path: reuse the existing v1.44 dispatcher with a
         * stack-local single-thread context (no pool wake-up at all). */
        KernaCtx one;
        memset(&one, 0, sizeof(one));
        one.threads = 1;
        one.pool = NULL;
        return kerna_lut_mm_dispatch_pool(&one, W, X, N, Y, rws);
    }
    if (s.path == KERNA_LUT_PATH_REGLUT_ROW_SPLIT) {
        return kerna_reglut_matmul5_pool(ctx, W, X, N, Y, rws);
    }
#if KERNA_REGLUT_HAS_VBMI
    if (s.path == KERNA_LUT_PATH_LUTMM_TOKEN_SPLIT) {
        kerna_lutd_tok_job_t jb = { W, X, N, Y };
        int nth = s.workers_eff;
        if (nth < 1) nth = 1;
        if (ctx && ctx->pool && nth > 1)
            kerna_pool_run_n(ctx->pool, kerna_lutd_tok_worker, &jb, nth);
        else
            kerna_lutd_tok_worker(&jb, 0, 1);
        return 0;
    }
#endif
    /* Fallback: exact RegLUT path. */
    return kerna_reglut_matmul5_pool(ctx, W, X, N, Y, rws);
}
#endif /* KERNA_DISPATCH_EXEC_H */
