/*
 * Kerna runtime (kerna.h) - pure C11, zero external dependencies.
 *
 * Provides:
 *   - deterministic bump-arena allocation (no malloc/free in hot loops)
 *   - a small persistent pthread work-sharing pool
 *   - f32 tensor kernels: matmul, elementwise, RMSNorm, GELU, softmax, losses
 *   - fused reverse-mode gradient kernels (called by compiler-generated code)
 *   - AdamW with optimizer state bound before the training loop
 *
 * Build flags used by kernac: -std=c11 -O3 -march=native -ffast-math -pthread -lm
 * The runtime builds without pthread as a single-threaded fallback if KERNA_NO_PTHREAD
 * is defined.
 */
#ifndef KERNA_H
#define KERNA_H

#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif

#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <math.h>
#include <time.h>

/* v1.32.0: non-inline helper linkage for outlined @grad code (keeps every
 * generated C function small so the C compiler's per-function memory stays
 * bounded even for large compile-time-unrolled @grad loops). */
#if defined(__GNUC__) || defined(__clang__)
#define KERNA_NOINLINE __attribute__((noinline))
#else
#define KERNA_NOINLINE
#endif

#ifndef KERNA_NO_PTHREAD
#include <pthread.h>
#include <unistd.h>
#endif

/* v0.3.0: optional AVX2+FMA microkernels (compiled in with -march=native on
 * AVX2 hosts, or explicitly with -mavx2 -mfma). Pure scalar fallback remains
 * available at runtime via KERNA_SIMD=0 / KERNA_SIMD=scalar and at compile
 * time via -DKERNA_NO_SIMD.
 *
 * v0.4.0: when the host compiler enables AVX-512 (F/BW/VL/DQ) we build the
 * packed-B cache-blocked f32 GEMM microkernels, and with AVX-512 VNNI
 * (__AVX512VNNI__, e.g. Zen4/Zen5, Ice Lake+) the INT8 W8A8 GEMM uses the
 * pre-packed VNNI weight layout + _mm512_dpbusd_epi32. Every path keeps an
 * AVX2 fallback and the exact scalar reference; KERNA_SIMD=scalar still
 * forces the v0.2.0 scalar kernels. */
#if !defined(KERNA_NO_SIMD) && defined(__AVX2__) && defined(__FMA__)
#define KERNA_HAS_AVX2 1
#include <immintrin.h>
#else
#define KERNA_HAS_AVX2 0
#endif
#if KERNA_HAS_AVX2 && defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__) && defined(__AVX512DQ__)
#define KERNA_HAS_AVX512 1
#else
#define KERNA_HAS_AVX512 0
#endif
#if KERNA_HAS_AVX512 && defined(__AVX512VNNI__)
#define KERNA_HAS_AVX512_VNNI 1
#else
#define KERNA_HAS_AVX512_VNNI 0
#endif
/* v1.6.0: F16C hardware f32 <-> f16 scalar conversion (compiled in with
 * -march=native on F16C hosts, or explicitly -mf16c). The software converter
 * stays as the fallback and KERNA_F16C=0|scalar|off forces it at runtime for
 * the same-binary A/B. Finite/Inf results are bit-identical to the software
 * round-to-nearest-even rule (verified over all 65,536 f16 bit patterns and
 * 2M random f32 values; only NaN payloads differ). */
#if !defined(KERNA_NO_SIMD) && defined(__F16C__)
#define KERNA_HAS_F16C 1
#include <immintrin.h>
#else
#define KERNA_HAS_F16C 0
#endif
/* v1.9.0: AVX512_BF16 hardware conversion + dot product (compiled in with
 * -march=native on BF16 hosts such as Zen4/Zen5 or Sapphire Rapids, or
 * explicitly -mavx512bf16). Supplies `_mm512_cvtne2ps_pbh` (round-to-nearest-
 * even f32 -> bf16, 32 at a time) and `_mm512_dpbf16_ps` (bf16 pairs dotted
 * into f32 lanes). The software bf16 rounder stays as the fallback and
 * KERNA_BF16=0|off|scalar|sw forces it at runtime for the same-binary A/B. */
#if KERNA_HAS_AVX512 && defined(__AVX512BF16__)
#define KERNA_HAS_AVX512_BF16 1
#else
#define KERNA_HAS_AVX512_BF16 0
#endif
/* v1.20.0: ternary-weight LUT matmul (lut_mm v0.3, clean-room port of
 * projects/kerna-lut-lab/): 1.600 b/w 5-trits-per-byte packed weights +
 * tiled mirror wt + radix-32 VPERMI2B AVX-512 VBMI kernel (VPERMI2W BW and
 * scalar fallbacks) + roofline auto-dispatch.  Every entry point in the
 * included header is static (single-TU runtime).  Included unconditionally:
 * the AVX-512 sections are gated on the compiler's __AVX512* macros inside. */
#include "kerna_lut_mm.h"

#define KERNA_MAX_THREADS 32
#define KERNA_RMS_EPS 1.0e-6f
#define KERNA_SQRT1_2 0.70710678118654752440f
#define KERNA_INV_SQRT_2PI 0.39894228040143267794f
#define KERNA_LN2 0.69314718055994530942

static void kerna_fatal(const char *msg) {
    fprintf(stderr, "kerna runtime error: %s\n", msg);
    exit(1);
}

/* ------------------------------------------------------------------------- */
/* Deterministic arena allocator                                             */
/* ------------------------------------------------------------------------- */

typedef struct {
    unsigned char *base;
    size_t cap;
    size_t off;
    size_t peak;
} KernaArena;

static void kerna_arena_init(KernaArena *a, size_t cap) {
    size_t rounded = (cap + 63u) & ~(size_t)63u;
    if (rounded == 0) rounded = 64u;
    /* aligned_alloc requires size to be a multiple of alignment. */
    a->base = (unsigned char *)aligned_alloc(64u, rounded);
    if (!a->base) kerna_fatal("could not allocate arena slab");
    a->cap = rounded;
    a->off = 0;
    a->peak = 0;
}

static void kerna_arena_free(KernaArena *a) {
    free(a->base);
    a->base = NULL;
    a->cap = a->off = a->peak = 0;
}

static inline size_t kerna_arena_save(const KernaArena *a) {
    return a->off;
}

static inline void kerna_arena_restore(KernaArena *a, size_t mark) {
    if (mark <= a->cap) a->off = mark;
}

static void *kerna_arena_alloc(KernaArena *a, size_t bytes) {
    size_t aligned = (bytes + 63u) & ~(size_t)63u;
    if (aligned < bytes || a->off + aligned > a->cap) {
        fprintf(stderr,
                "kerna runtime error: arena exhausted (requested %zu bytes, used %zu of %zu). "
                "Increase KERNA_ARENA_MB (or KERNA_ARENA_BYTES) or wrap loop bodies in an arena block.\n",
                bytes, a->off, a->cap);
        exit(1);
    }
    void *p = a->base + a->off;
    a->off += aligned;
    if (a->off > a->peak) a->peak = a->off;
    return p;
}

/* ------------------------------------------------------------------------- */
/* Persistent pthread work-sharing pool (OpenMP-style parallel-for)          */
/* ------------------------------------------------------------------------- */

typedef void (*KernaTaskFn)(void *arg, int tid, int nth);

typedef struct KernaPool KernaPool;

typedef struct {
    KernaPool *pool;
    int tid;
} KernaWorkerArg;

/* v0.5.0: spin-then-sleep work-sharing pool.
 *
 * v0.4.0 woke sleeping workers with pthread_cond_broadcast on every job; on
 * the 4-vCPU authoring host a no-op job round trip took ~20 us, which is as
 * large as the whole 256x256 INT8 GEMM. The pool now publishes each job with
 * an atomic release store of `seq`; idle workers spin with PAUSE for up to
 * KERNA_POOL_SPIN iterations before blocking on the condvar, and the main
 * thread spins briefly on the atomic `done` counter before sleeping. Sleeping
 * workers are only woken (through the mutex) when the `sleepers` count is
 * non-zero, so back-to-back jobs never touch a mutex or a condvar. */
#ifndef KERNA_POOL_SPIN
#define KERNA_POOL_SPIN 4000
#endif

static inline void kerna_cpu_pause(void) {
#if defined(__x86_64__) || defined(__i386__)
    __builtin_ia32_pause();
#elif defined(__aarch64__)
    __asm__ volatile("yield" ::: "memory");
#else
    __asm__ volatile("" ::: "memory");
#endif
}

struct KernaPool {
#ifndef KERNA_NO_PTHREAD
    pthread_t workers[KERNA_MAX_THREADS];
    KernaWorkerArg worker_args[KERNA_MAX_THREADS];
    pthread_mutex_t mu;
    pthread_cond_t cv_start;
    pthread_cond_t cv_done;
#endif
    int nthreads;
    unsigned long seq;
    int done;
    int shutdown;
    int sleepers;
    int spin_limit;
    KernaTaskFn fn;
    void *arg;
    int job_nthreads;
};

#ifndef KERNA_NO_PTHREAD
static int kerna_pool_spin_limit(void) {
    const char *env = getenv("KERNA_POOL_SPIN");
    int n = (env && *env) ? atoi(env) : KERNA_POOL_SPIN;
    if (n < 0) n = 0;
    return n;
}

static void *kerna_worker_main(void *opaque) {
    KernaWorkerArg *wa = (KernaWorkerArg *)opaque;
    KernaPool *pool = wa->pool;
    int tid = wa->tid;
    unsigned long seen = 0;
    for (;;) {
        /* Fast path: spin on the job sequence number (no locks, no syscalls). */
        unsigned long cur = __atomic_load_n(&pool->seq, __ATOMIC_ACQUIRE);
        int spins = 0;
        while (cur == seen && spins < pool->spin_limit &&
               !__atomic_load_n(&pool->shutdown, __ATOMIC_RELAXED)) {
            kerna_cpu_pause();
            ++spins;
            cur = __atomic_load_n(&pool->seq, __ATOMIC_ACQUIRE);
        }
        if (__atomic_load_n(&pool->shutdown, __ATOMIC_ACQUIRE)) break;
        if (cur == seen) {
            /* Slow path: block on the condvar until a job (or shutdown) arrives. */
            pthread_mutex_lock(&pool->mu);
            __atomic_fetch_add(&pool->sleepers, 1, __ATOMIC_SEQ_CST);
            while (!__atomic_load_n(&pool->shutdown, __ATOMIC_ACQUIRE) &&
                   __atomic_load_n(&pool->seq, __ATOMIC_ACQUIRE) == seen) {
                pthread_cond_wait(&pool->cv_start, &pool->mu);
            }
            int sd = __atomic_load_n(&pool->shutdown, __ATOMIC_ACQUIRE);
            cur = __atomic_load_n(&pool->seq, __ATOMIC_ACQUIRE);
            __atomic_fetch_sub(&pool->sleepers, 1, __ATOMIC_RELAXED);
            pthread_mutex_unlock(&pool->mu);
            if (sd) break;
        }
        seen = cur;
        KernaTaskFn fn = pool->fn;
        void *arg = pool->arg;
        int nth = pool->job_nthreads;
        if (tid < nth) fn(arg, tid, nth);
        if (__atomic_add_fetch(&pool->done, 1, __ATOMIC_ACQ_REL) == pool->nthreads - 1) {
            /* The last finisher wakes a sleeping main thread (the mutex closes
             * the check-then-wait window in kerna_pool_run's slow path). */
            pthread_mutex_lock(&pool->mu);
            pthread_cond_signal(&pool->cv_done);
            pthread_mutex_unlock(&pool->mu);
        }
    }
    return NULL;
}

static KernaPool *kerna_pool_create(int nthreads) {
    if (nthreads <= 1) return NULL;
    if (nthreads > KERNA_MAX_THREADS) nthreads = KERNA_MAX_THREADS;
    KernaPool *pool = (KernaPool *)calloc(1, sizeof(KernaPool));
    if (!pool) kerna_fatal("could not allocate thread pool");
    pool->nthreads = nthreads;
    pool->spin_limit = kerna_pool_spin_limit();
    pthread_mutex_init(&pool->mu, NULL);
    pthread_cond_init(&pool->cv_start, NULL);
    pthread_cond_init(&pool->cv_done, NULL);
    for (int i = 1; i < nthreads; ++i) {
        pool->worker_args[i].pool = pool;
        pool->worker_args[i].tid = i;
        if (pthread_create(&pool->workers[i], NULL, kerna_worker_main, &pool->worker_args[i]) != 0) {
            /* Fall back cleanly to the threads that did start. */
            pool->nthreads = i;
            break;
        }
    }
    if (pool->nthreads <= 1) {
        pthread_mutex_destroy(&pool->mu);
        pthread_cond_destroy(&pool->cv_start);
        pthread_cond_destroy(&pool->cv_done);
        free(pool);
        return NULL;
    }
    return pool;
}

static void kerna_pool_destroy(KernaPool *pool) {
    if (!pool) return;
    __atomic_store_n(&pool->shutdown, 1, __ATOMIC_RELEASE);
    pthread_mutex_lock(&pool->mu);
    __atomic_store_n(&pool->seq, pool->seq + 1, __ATOMIC_RELEASE);
    pthread_cond_broadcast(&pool->cv_start);
    pthread_cond_broadcast(&pool->cv_done);
    pthread_mutex_unlock(&pool->mu);
    for (int i = 1; i < pool->nthreads; ++i) {
        pthread_join(pool->workers[i], NULL);
    }
    pthread_mutex_destroy(&pool->mu);
    pthread_cond_destroy(&pool->cv_start);
    pthread_cond_destroy(&pool->cv_done);
    free(pool);
}

/* v1.10.0: run a job on the first `nth_use` threads of the pool (nth_use <= 1
 * runs inline on the calling thread with no wake-up).  Every pool worker is
 * still woken (they spin on seq) but workers with tid >= nth_use return
 * without touching the job; `done` counts all pool->nthreads workers. */
static void kerna_pool_run_n(KernaPool *pool, KernaTaskFn fn, void *arg, int nth_use) {
    if (!pool || pool->nthreads <= 1) {
        fn(arg, 0, 1);
        return;
    }
    if (nth_use < 1) nth_use = 1;
    if (nth_use > pool->nthreads) nth_use = pool->nthreads;
    if (nth_use == 1) {
        fn(arg, 0, 1);
        return;
    }
    int total = pool->nthreads;
    pool->fn = fn;
    pool->arg = arg;
    pool->job_nthreads = nth_use;
    __atomic_store_n(&pool->done, 0, __ATOMIC_RELAXED);
    __atomic_store_n(&pool->seq, pool->seq + 1, __ATOMIC_RELEASE);
    /* v0.8.0 StoreLoad fence: x86 may reorder the later sleepers load ahead
     * of the seq store becoming visible. A worker could then increment
     * sleepers and still read the OLD seq (StoreLoad), go to cond_wait, while
     * the main thread saw sleepers==0 and skipped the broadcast -> both sleep
     * forever. seq_cst fence + seq_cst sleepers increment close the Dekker
     * window (verified with a traced T=256 4-thread run that hung before). */
    __atomic_thread_fence(__ATOMIC_SEQ_CST);
    if (__atomic_load_n(&pool->sleepers, __ATOMIC_ACQUIRE) > 0) {
        pthread_mutex_lock(&pool->mu);
        pthread_cond_broadcast(&pool->cv_start);
        pthread_mutex_unlock(&pool->mu);
    }

    fn(arg, 0, nth_use);

    int spins = 0;
    while (__atomic_load_n(&pool->done, __ATOMIC_ACQUIRE) < total - 1) {
        if (spins < pool->spin_limit) {
            kerna_cpu_pause();
            ++spins;
            continue;
        }
        pthread_mutex_lock(&pool->mu);
        while (__atomic_load_n(&pool->done, __ATOMIC_ACQUIRE) < total - 1) {
            pthread_cond_wait(&pool->cv_done, &pool->mu);
        }
        pthread_mutex_unlock(&pool->mu);
        break;
    }
}

static void kerna_pool_run(KernaPool *pool, KernaTaskFn fn, void *arg) {
    kerna_pool_run_n(pool, fn, arg, pool ? pool->nthreads : 1);
}
#else
static void *kerna_pool_create(int nthreads) { (void)nthreads; return NULL; }
static void kerna_pool_destroy(void *pool) { (void)pool; }
static void kerna_pool_run(void *pool, KernaTaskFn fn, void *arg) {
    (void)pool;
    fn(arg, 0, 1);
}
static void kerna_pool_run_n(void *pool, KernaTaskFn fn, void *arg, int nth_use) {
    (void)pool; (void)nth_use;
    fn(arg, 0, 1);
}
#endif

static long long kerna_par_min_work(void) {
    static long long cached = -1;
    if (cached < 0) {
        const char *env = getenv("KERNA_PAR_MIN_WORK");
        cached = (env && *env) ? atoll(env) : 2000000LL;
        if (cached < 1) cached = 1;
    }
    return cached;
}

static inline void kerna_split_range(int total, int tid, int nth, int *start, int *end) {
    int base = total / nth;
    int rem = total % nth;
    int s = tid * base + (tid < rem ? tid : rem);
    int e = s + base + (tid < rem ? 1 : 0);
    *start = s;
    *end = e;
}

/* ------------------------------------------------------------------------- */
/* Context and tensor                                                        */
/* ------------------------------------------------------------------------- */

typedef struct {
    KernaArena arena;
    KernaPool *pool;
    int threads;
} KernaCtx;

static int kerna_default_threads(void) {
    const char *env = getenv("KERNA_THREADS");
    int n = 0;
    if (env && *env) {
        n = atoi(env);
    }
#ifndef KERNA_NO_PTHREAD
    if (n <= 0) {
        long c = sysconf(_SC_NPROCESSORS_ONLN);
        n = (c > 0) ? (int)c : 1;
    }
#else
    if (n <= 0) n = 1;
#endif
    if (n < 1) n = 1;
    if (n > KERNA_MAX_THREADS) n = KERNA_MAX_THREADS;
    return n;
}

static void kerna_ctx_init(KernaCtx *ctx, size_t arena_bytes) {
    const char *env = getenv("KERNA_ARENA_BYTES");
    if (env && *env) {
        unsigned long long v = strtoull(env, NULL, 10);
        if (v > arena_bytes) arena_bytes = (size_t)v;
    }
    /* v0.9.0: KERNA_ARENA_MB overrides the compiler-computed auto arena size
     * (raises or lowers it; a fractional value is allowed). */
    const char *envm = getenv("KERNA_ARENA_MB");
    if (envm && *envm) {
        double mb = atof(envm);
        if (mb > 0.0) arena_bytes = (size_t)(mb * 1048576.0);
    }
    memset(ctx, 0, sizeof(*ctx));
    kerna_arena_init(&ctx->arena, arena_bytes);
    ctx->threads = kerna_default_threads();
    ctx->pool = (KernaPool *)kerna_pool_create(ctx->threads);
    if (ctx->pool) ctx->threads = ctx->pool->nthreads;
    else ctx->threads = 1;
}

static void kerna_adamw_cleanup_all(void);
static void kerna_q8_cleanup_all(void);
static void kerna_gemm_cleanup_all(void);
static void kerna_v5_cleanup_all(void);
static void kerna_v6_cleanup_all(void);
static void kerna_v8_cleanup_all(void);
static void kerna_v9_cleanup_all(void);
static void kerna_v14_cleanup_all(void);
static void kerna_v17_cleanup_all(void);
static void kerna_v19_cleanup_all(void);
static void kerna_lut_cleanup_all(void);

static void kerna_ctx_free(KernaCtx *ctx) {
    kerna_pool_destroy(ctx->pool);
    ctx->pool = NULL;
    kerna_arena_free(&ctx->arena);
    kerna_adamw_cleanup_all();
    kerna_q8_cleanup_all();
    kerna_gemm_cleanup_all();
    kerna_v5_cleanup_all();
    kerna_v6_cleanup_all();
    kerna_v8_cleanup_all();
    kerna_v9_cleanup_all();
    kerna_v14_cleanup_all();
    kerna_v17_cleanup_all();
    kerna_v19_cleanup_all();
    kerna_lut_cleanup_all();
}

typedef struct {
    float *d;
    int rows;
    int cols;
    int size;
} KernaTensor;

static KernaTensor kerna_tensor_alloc(KernaCtx *ctx, int rows, int cols) {
    if (rows <= 0 || cols <= 0) kerna_fatal("tensor allocation has non-positive dimension");
    KernaTensor t;
    t.rows = rows;
    t.cols = cols;
    t.size = rows * cols;
    t.d = (float *)kerna_arena_alloc(&ctx->arena, (size_t)t.size * sizeof(float));
    return t;
}

static void kerna_tensor_zero(KernaTensor *t) {
    memset(t->d, 0, (size_t)t->size * sizeof(float));
}

static void kerna_tensor_fill(KernaTensor *t, float v) {
    for (int i = 0; i < t->size; ++i) t->d[i] = v;
}

static void kerna_tensor_copy(KernaTensor *dst, const KernaTensor *src) {
    memcpy(dst->d, src->d, (size_t)src->size * sizeof(float));
}

static void kerna_tensor_rand(KernaTensor *t, int32_t seed, float scale) {
    uint32_t s = (uint32_t)seed;
    if (s == 0) s = 0x9E3779B9u;
    for (int i = 0; i < t->size; ++i) {
        s ^= s << 13;
        s ^= s >> 17;
        s ^= s << 5;
        float u = (float)(s >> 8) * (1.0f / 16777216.0f);
        t->d[i] = (u * 2.0f - 1.0f) * scale;
    }
}

/* ------------------------------------------------------------------------- */
/* v1.32.0 (B3): real-data binary f32 I/O (plain C11 stdio, no header).      */
/*   kerna_load_f32(ctx, path, rows, cols, out_rows, out_cols)                */
/*     - file = rows*cols raw IEEE-754 binary32 values (little-endian host);  */
/*     - rows/cols must equal the annotated tensor shape (out_rows,out_cols); */
/*     - open failure, size mismatch or short read is kerna_fatal: never a   */
/*       silently truncated or partially-filled tensor.                      */
/*   kerna_save_f32(path, t) writes t->size raw f32 values (short write is    */
/*     kerna_fatal).                                                          */
/* ------------------------------------------------------------------------- */
static KernaTensor kerna_load_f32(KernaCtx *ctx, const char *path, int32_t rows, int32_t cols,
                                  int32_t out_rows, int32_t out_cols) {
    if (!path || !*path) kerna_fatal("load_f32: empty file path");
    if (rows <= 0 || cols <= 0) kerna_fatal("load_f32: non-positive shape");
    if (rows != out_rows || cols != out_cols)
        kerna_fatal("load_f32: shape arguments do not match the annotated tensor shape");
    long long want = (long long)rows * (long long)cols;
    if (want <= 0 || want > 2147483647LL) kerna_fatal("load_f32: tensor too large");
    FILE *f = fopen(path, "rb");
    if (!f) kerna_fatal("load_f32: cannot open file");
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); kerna_fatal("load_f32: seek failed"); }
    long sz = ftell(f);
    if (sz < 0) { fclose(f); kerna_fatal("load_f32: tell failed"); }
    if ((long long)sz != want * 4LL) {
        fclose(f);
        kerna_fatal("load_f32: file byte length mismatch (expected rows*cols*4 bytes)");
    }
    if (fseek(f, 0, SEEK_SET) != 0) { fclose(f); kerna_fatal("load_f32: rewind failed"); }
    KernaTensor t = kerna_tensor_alloc(ctx, (int)rows, (int)cols);
    size_t got = fread(t.d, sizeof(float), (size_t)t.size, f);
    fclose(f);
    if (got != (size_t)t.size) kerna_fatal("load_f32: short read");
    return t;
}

static void kerna_save_f32(const char *path, const KernaTensor *t) {
    if (!path || !*path) kerna_fatal("save_f32: empty file path");
    if (!t || !t->d || t->size <= 0) kerna_fatal("save_f32: invalid tensor");
    FILE *f = fopen(path, "wb");
    if (!f) kerna_fatal("save_f32: cannot open file");
    size_t wrote = fwrite(t->d, sizeof(float), (size_t)t->size, f);
    int closed = fclose(f);
    if (wrote != (size_t)t->size || closed != 0) kerna_fatal("save_f32: short write");
}

/* ------------------------------------------------------------------------- */
/* v0.3.0/v0.4.0 SIMD dispatch + scalar reference kernels                   */
/* ------------------------------------------------------------------------- */

/* 1 = use SIMD microkernels when compiled in; KERNA_SIMD=0|scalar|off forces
 * the v0.2.0 scalar kernels at runtime (used for honest A/B parity and
 * benchmark comparison in the same binary). */
static int g_kerna_simd_mode = -1;

static int kerna_simd_available(void) {
    return KERNA_HAS_AVX2 ? 1 : 0;
}

static int kerna_simd_enabled(void) {
#if KERNA_HAS_AVX2
    if (g_kerna_simd_mode < 0) {
        const char *env = getenv("KERNA_SIMD");
        int on = 1;
        if (env && *env) {
            if (strcmp(env, "0") == 0 || strcmp(env, "scalar") == 0 || strcmp(env, "off") == 0) on = 0;
        }
        g_kerna_simd_mode = on;
    }
    return g_kerna_simd_mode;
#else
    return 0;
#endif
}

/* Active kernel level (v0.4.0): 0 = scalar, 2 = AVX2+FMA, 512 = AVX-512
 * packed-B f32 GEMM (INT8 additionally uses AVX-512 VNNI when compiled in). */
static int kerna_simd_level(void) {
    if (!kerna_simd_enabled()) return 0;
#if KERNA_HAS_AVX512
    return 512;
#elif KERNA_HAS_AVX2
    return 2;
#else
    return 0;
#endif
}

/* ------------------------------------------------------------------------- */
/* Parallel row helper + GEMM (scalar reference = exact v0.2.0 kernel)       */
/* ------------------------------------------------------------------------- */

typedef struct {
    KernaTensor *out;
    const KernaTensor *a;
    const KernaTensor *b;
    void *packed_job;   /* v0.4.0: KernaGemm512Job* when the packed AVX-512 path is used */
} KernaMatmulJob;

static void kerna_matmul_rows_scalar(const float *restrict A, const float *restrict B,
                                     float *restrict C, int N, int K, int r0, int r1) {
    for (int i = r0; i < r1; ++i) {
        float *restrict crow = C + (size_t)i * N;
        const float *restrict arow = A + (size_t)i * K;
        for (int j = 0; j < N; ++j) crow[j] = 0.0f;
        for (int k = 0; k < K; ++k) {
            float aik = arow[k];
            const float *restrict brow = B + (size_t)k * N;
            for (int j = 0; j < N; ++j) {
                crow[j] += aik * brow[j];
            }
        }
    }
}

#if KERNA_HAS_AVX2
/* v0.3.0 small-matrix path: cache-blocked 8-row x 8-col AVX2+FMA register-tiled
 * f32 GEMM (no packing, low overhead for tiny shapes such as T=16, D=32).
 * C[i0..i0+7][0..N] += A[i0..i0+7][0..K] @ B[0..K][0..N]. */
#define KERNA_GEMM_MR 8
#define KERNA_GEMM_NR 8
#define KERNA_GEMM_KC 128

static void kerna_matmul_rows_avx2(const float *restrict A, const float *restrict B,
                                   float *restrict C, int N, int K, int r0, int r1) {
    int i = r0;
    for (; i + KERNA_GEMM_MR <= r1; i += KERNA_GEMM_MR) {
        float *c0 = C + (size_t)(i + 0) * N;
        float *c1 = C + (size_t)(i + 1) * N;
        float *c2 = C + (size_t)(i + 2) * N;
        float *c3 = C + (size_t)(i + 3) * N;
        float *c4 = C + (size_t)(i + 4) * N;
        float *c5 = C + (size_t)(i + 5) * N;
        float *c6 = C + (size_t)(i + 6) * N;
        float *c7 = C + (size_t)(i + 7) * N;
        for (int j = 0; j < N; ++j) {
            c0[j] = 0.0f; c1[j] = 0.0f; c2[j] = 0.0f; c3[j] = 0.0f;
            c4[j] = 0.0f; c5[j] = 0.0f; c6[j] = 0.0f; c7[j] = 0.0f;
        }
        float ap[KERNA_GEMM_KC][KERNA_GEMM_MR];
        for (int kb = 0; kb < K; kb += KERNA_GEMM_KC) {
            int kc = K - kb;
            if (kc > KERNA_GEMM_KC) kc = KERNA_GEMM_KC;
            for (int kk = 0; kk < kc; ++kk) {
                int k = kb + kk;
                ap[kk][0] = A[(size_t)(i + 0) * K + k];
                ap[kk][1] = A[(size_t)(i + 1) * K + k];
                ap[kk][2] = A[(size_t)(i + 2) * K + k];
                ap[kk][3] = A[(size_t)(i + 3) * K + k];
                ap[kk][4] = A[(size_t)(i + 4) * K + k];
                ap[kk][5] = A[(size_t)(i + 5) * K + k];
                ap[kk][6] = A[(size_t)(i + 6) * K + k];
                ap[kk][7] = A[(size_t)(i + 7) * K + k];
            }
            const float *bpanel = B + (size_t)kb * N;
            int j = 0;
            for (; j + KERNA_GEMM_NR <= N; j += KERNA_GEMM_NR) {
                __m256 x0 = _mm256_loadu_ps(c0 + j);
                __m256 x1 = _mm256_loadu_ps(c1 + j);
                __m256 x2 = _mm256_loadu_ps(c2 + j);
                __m256 x3 = _mm256_loadu_ps(c3 + j);
                __m256 x4 = _mm256_loadu_ps(c4 + j);
                __m256 x5 = _mm256_loadu_ps(c5 + j);
                __m256 x6 = _mm256_loadu_ps(c6 + j);
                __m256 x7 = _mm256_loadu_ps(c7 + j);
                const float *bp = bpanel + j;
                for (int kk = 0; kk < kc; ++kk) {
                    __m256 bv = _mm256_loadu_ps(bp + (size_t)kk * N);
                    if (kk + 8 < kc) _mm_prefetch((const char *)(bp + (size_t)(kk + 8) * N), _MM_HINT_T0);
                    const float *av = ap[kk];
                    x0 = _mm256_fmadd_ps(_mm256_broadcast_ss(av + 0), bv, x0);
                    x1 = _mm256_fmadd_ps(_mm256_broadcast_ss(av + 1), bv, x1);
                    x2 = _mm256_fmadd_ps(_mm256_broadcast_ss(av + 2), bv, x2);
                    x3 = _mm256_fmadd_ps(_mm256_broadcast_ss(av + 3), bv, x3);
                    x4 = _mm256_fmadd_ps(_mm256_broadcast_ss(av + 4), bv, x4);
                    x5 = _mm256_fmadd_ps(_mm256_broadcast_ss(av + 5), bv, x5);
                    x6 = _mm256_fmadd_ps(_mm256_broadcast_ss(av + 6), bv, x6);
                    x7 = _mm256_fmadd_ps(_mm256_broadcast_ss(av + 7), bv, x7);
                }
                _mm256_storeu_ps(c0 + j, x0);
                _mm256_storeu_ps(c1 + j, x1);
                _mm256_storeu_ps(c2 + j, x2);
                _mm256_storeu_ps(c3 + j, x3);
                _mm256_storeu_ps(c4 + j, x4);
                _mm256_storeu_ps(c5 + j, x5);
                _mm256_storeu_ps(c6 + j, x6);
                _mm256_storeu_ps(c7 + j, x7);
            }
            /* Column tail (N not a multiple of 8): scalar. */
            for (; j < N; ++j) {
                float s0 = c0[j], s1 = c1[j], s2 = c2[j], s3 = c3[j];
                float s4 = c4[j], s5 = c5[j], s6 = c6[j], s7 = c7[j];
                for (int kk = 0; kk < kc; ++kk) {
                    float bv = bpanel[(size_t)kk * N + j];
                    const float *av = ap[kk];
                    s0 += av[0] * bv; s1 += av[1] * bv; s2 += av[2] * bv; s3 += av[3] * bv;
                    s4 += av[4] * bv; s5 += av[5] * bv; s6 += av[6] * bv; s7 += av[7] * bv;
                }
                c0[j] = s0; c1[j] = s1; c2[j] = s2; c3[j] = s3;
                c4[j] = s4; c5[j] = s5; c6[j] = s6; c7[j] = s7;
            }
        }
    }
    /* Row tail (M not a multiple of 8): scalar. */
    if (i < r1) kerna_matmul_rows_scalar(A, B, C, N, K, i, r1);
}
#endif

/* ------------------------------------------------------------------------- */
/* v0.4.0 AVX-512 packed-B cache-blocked f32 GEMM                            */
/*                                                                           */
/*   C[M,N] = A[M,K] @ B[K,N]  (row-major).                                   */
/*   - B is packed once per call into NC x KC panels of NR=32-wide micro-     */
/*     panels: panel[jrb][kk][32]. Packing is done cooperatively by the pool  */
/*     threads (each thread packs whole NC x KC tiles), then a short          */
/*     release/acquire spin barrier lets every thread read the packed B.      */
/*   - Each thread owns a contiguous block of MC=64 rows, packs its own       */
/*     A[MC x KC] block into [MR=8][KC][8] micro-panels (L2-resident) and     */
/*     runs an 8x32 (2 zmm per row, 16 accumulators) FMA microkernel.        */
/*   - K is accumulated in KC=256 chunks into C (first chunk writes, later    */
/*     chunks load-add-store); accumulation order over k remains sequential   */
/*     so results match the scalar reference to within FMA rounding (ulp).    */
/*   - Shapes below KERNA_G5_MIN_WORK MACs use the AVX2 8x8 path (no pack).   */
/* ------------------------------------------------------------------------- */
#if KERNA_HAS_AVX512
#ifndef KERNA_G5_MR
#define KERNA_G5_MR 8
#endif
#ifndef KERNA_G5_NR
#define KERNA_G5_NR 32
#endif
#ifndef KERNA_G5_KC
#define KERNA_G5_KC 256
#endif
#ifndef KERNA_G5_NC
#define KERNA_G5_NC 128
#endif
#ifndef KERNA_G5_MC
#define KERNA_G5_MC 64
#endif
#ifndef KERNA_G5_MIN_WORK
#define KERNA_G5_MIN_WORK 65536LL
#endif

typedef struct {
    float *bpack;
    size_t bcap;
    float *apack;   /* nth * MC * KC floats */
    size_t acap;
} KernaGemmScratch;

static KernaGemmScratch g_kerna_gemm_scratch = { NULL, 0, NULL, 0 };

static void kerna_gemm_cleanup_all(void) {
    free(g_kerna_gemm_scratch.bpack);
    free(g_kerna_gemm_scratch.apack);
    g_kerna_gemm_scratch.bpack = NULL;
    g_kerna_gemm_scratch.apack = NULL;
    g_kerna_gemm_scratch.bcap = 0;
    g_kerna_gemm_scratch.acap = 0;
}

static float *kerna_gemm_scratch_floats(float **buf, size_t *cap, size_t need, const char *what) {
    if (need > *cap) {
        float *p = (float *)realloc(*buf, need * sizeof(float));
        if (!p) kerna_fatal(what);
        *buf = p;
        *cap = need;
    }
    return *buf;
}

typedef struct {
    KernaTensor *out;
    const KernaTensor *a;
    const KernaTensor *b;
    float *bpack;
    float *apack;
    int Np;        /* padded N = n_jb * NC */
    int n_jb;      /* ceil(N / NC) */
    int n_kb;      /* ceil(K / KC) */
    int nth;
    int pack_done; /* atomic arrival counter for the B-pack phase */
    int pack_ready; /* atomic release flag set by the last packer */
    int sleepers;  /* atomic count of threads blocked on the barrier condvar */
    int spin_limit;
} KernaGemm512Job;

#ifndef KERNA_NO_PTHREAD
/* Reusable blocking barrier (mutex + condvar) between the parallel B-pack
 * phase and the parallel compute phase. v0.5.0: the barrier now spins on an
 * atomic flag for up to `spin_limit` PAUSE iterations before blocking, the
 * same scheme as the work-sharing pool, because a pure condvar round trip
 * (~20 us) dominated the 256x256 / 512x512 GEMM calls. */
static pthread_mutex_t g_kerna_gemm_bmu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t g_kerna_gemm_bcv = PTHREAD_COND_INITIALIZER;
#endif

static void kerna_gemm512_barrier(KernaGemm512Job *j) {
    if (j->nth <= 1) return;
#ifndef KERNA_NO_PTHREAD
    int done = __atomic_add_fetch(&j->pack_done, 1, __ATOMIC_ACQ_REL);
    if (done >= j->nth) {
        __atomic_store_n(&j->pack_ready, 1, __ATOMIC_RELEASE);
        __atomic_thread_fence(__ATOMIC_SEQ_CST);   /* v0.8.0: StoreLoad (Dekker) fence */
        if (__atomic_load_n(&j->sleepers, __ATOMIC_ACQUIRE) > 0) {
            pthread_mutex_lock(&g_kerna_gemm_bmu);
            pthread_cond_broadcast(&g_kerna_gemm_bcv);
            pthread_mutex_unlock(&g_kerna_gemm_bmu);
        }
        return;
    }
    int spins = 0;
    while (!__atomic_load_n(&j->pack_ready, __ATOMIC_ACQUIRE)) {
        if (spins < j->spin_limit) {
            kerna_cpu_pause();
            ++spins;
            continue;
        }
        pthread_mutex_lock(&g_kerna_gemm_bmu);
        __atomic_fetch_add(&j->sleepers, 1, __ATOMIC_SEQ_CST);
        while (!__atomic_load_n(&j->pack_ready, __ATOMIC_ACQUIRE)) {
            pthread_cond_wait(&g_kerna_gemm_bcv, &g_kerna_gemm_bmu);
        }
        __atomic_fetch_sub(&j->sleepers, 1, __ATOMIC_RELAXED);
        pthread_mutex_unlock(&g_kerna_gemm_bmu);
        break;
    }
#endif
}

/* Pack the (jb, kb) tiles assigned to this thread: one tile is a full NC x KC
 * panel laid out as [NC/NR][KC][NR] = NC*KC floats. Out-of-range k / j are 0. */
static void kerna_gemm512_pack_b_slice(const KernaGemm512Job *j, int tid, int nth) {
    const float *B = j->b->d;
    const int K = j->a->cols;
    const int N = j->b->cols;
    const int total = j->n_jb * j->n_kb;
    const size_t panel_floats = (size_t)KERNA_G5_NC * KERNA_G5_KC;
    for (int tile = tid; tile < total; tile += nth) {
        int jb = tile / j->n_kb;
        int kb = tile % j->n_kb;
        float *panel = j->bpack + (size_t)tile * panel_floats;
        for (int jrb = 0; jrb < KERNA_G5_NC / KERNA_G5_NR; ++jrb) {
            int jcol = jb * KERNA_G5_NC + jrb * KERNA_G5_NR;
            float *dst = panel + (size_t)jrb * KERNA_G5_KC * KERNA_G5_NR;
            for (int kk = 0; kk < KERNA_G5_KC; ++kk) {
                int k = kb * KERNA_G5_KC + kk;
                float *row = dst + (size_t)kk * KERNA_G5_NR;
                if (k < K && jcol + KERNA_G5_NR <= N) {
                    memcpy(row, B + (size_t)k * N + jcol, KERNA_G5_NR * sizeof(float));
                } else if (k < K) {
                    for (int l = 0; l < KERNA_G5_NR; ++l) {
                        int jj = jcol + l;
                        row[l] = (jj < N) ? B[(size_t)k * N + jj] : 0.0f;
                    }
                } else {
                    memset(row, 0, KERNA_G5_NR * sizeof(float));
                }
            }
        }
    }
}

#define KERNA_UK_LOAD_ROW(r) do { \
    c##r##0 = _mm512_loadu_ps(cr + (size_t)(r) * ldc); \
    c##r##1 = _mm512_loadu_ps(cr + (size_t)(r) * ldc + 16); \
} while (0)
#define KERNA_UK_ZERO_ROW(r) do { c##r##0 = _mm512_setzero_ps(); c##r##1 = _mm512_setzero_ps(); } while (0)
#define KERNA_UK_FMA_ROW(r) do { \
    __m512 av = _mm512_set1_ps(a[r]); \
    c##r##0 = _mm512_fmadd_ps(av, b0, c##r##0); \
    c##r##1 = _mm512_fmadd_ps(av, b1, c##r##1); \
} while (0)
#define KERNA_UK_STORE_ROW(r) do { \
    _mm512_storeu_ps(cr + (size_t)(r) * ldc, c##r##0); \
    _mm512_storeu_ps(cr + (size_t)(r) * ldc + 16, c##r##1); \
} while (0)

/* 8x32 f32 microkernel: C[mr x ncol] (+)= Apack[kc][8] @ Bpack[kc][32].
 * Fast path for full tiles; masked edge path for mr<8 or ncol<32. */
static inline void kerna_f32_ukernel_avx512(const float *restrict ap, const float *restrict bp,
                                            float *restrict c, int ldc, int kc, int mr, int ncol, int accum) {
    __m512 c00, c01, c10, c11, c20, c21, c30, c31;
    __m512 c40, c41, c50, c51, c60, c61, c70, c71;
    float *restrict cr = c;
    if (mr == 8 && ncol == 32) {
        if (accum) {
            KERNA_UK_LOAD_ROW(0); KERNA_UK_LOAD_ROW(1); KERNA_UK_LOAD_ROW(2); KERNA_UK_LOAD_ROW(3);
            KERNA_UK_LOAD_ROW(4); KERNA_UK_LOAD_ROW(5); KERNA_UK_LOAD_ROW(6); KERNA_UK_LOAD_ROW(7);
        } else {
            KERNA_UK_ZERO_ROW(0); KERNA_UK_ZERO_ROW(1); KERNA_UK_ZERO_ROW(2); KERNA_UK_ZERO_ROW(3);
            KERNA_UK_ZERO_ROW(4); KERNA_UK_ZERO_ROW(5); KERNA_UK_ZERO_ROW(6); KERNA_UK_ZERO_ROW(7);
        }
        for (int kk = 0; kk < kc; ++kk) {
            __m512 b0 = _mm512_loadu_ps(bp + (size_t)kk * 32);
            __m512 b1 = _mm512_loadu_ps(bp + (size_t)kk * 32 + 16);
            const float *a = ap + (size_t)kk * 8;
            KERNA_UK_FMA_ROW(0); KERNA_UK_FMA_ROW(1); KERNA_UK_FMA_ROW(2); KERNA_UK_FMA_ROW(3);
            KERNA_UK_FMA_ROW(4); KERNA_UK_FMA_ROW(5); KERNA_UK_FMA_ROW(6); KERNA_UK_FMA_ROW(7);
        }
        KERNA_UK_STORE_ROW(0); KERNA_UK_STORE_ROW(1); KERNA_UK_STORE_ROW(2); KERNA_UK_STORE_ROW(3);
        KERNA_UK_STORE_ROW(4); KERNA_UK_STORE_ROW(5); KERNA_UK_STORE_ROW(6); KERNA_UK_STORE_ROW(7);
        return;
    }
    __mmask16 m0 = (ncol >= 16) ? (__mmask16)0xFFFF : (__mmask16)((1u << ncol) - 1u);
    __mmask16 m1 = (ncol > 16) ? (__mmask16)((1u << (ncol - 16)) - 1u) : (__mmask16)0;
    c00 = _mm512_setzero_ps(); c01 = _mm512_setzero_ps();
    c10 = _mm512_setzero_ps(); c11 = _mm512_setzero_ps();
    c20 = _mm512_setzero_ps(); c21 = _mm512_setzero_ps();
    c30 = _mm512_setzero_ps(); c31 = _mm512_setzero_ps();
    c40 = _mm512_setzero_ps(); c41 = _mm512_setzero_ps();
    c50 = _mm512_setzero_ps(); c51 = _mm512_setzero_ps();
    c60 = _mm512_setzero_ps(); c61 = _mm512_setzero_ps();
    c70 = _mm512_setzero_ps(); c71 = _mm512_setzero_ps();
    if (accum) {
        if (mr > 0) { c00 = _mm512_maskz_loadu_ps(m0, cr + 0 * (size_t)ldc); c01 = _mm512_maskz_loadu_ps(m1, cr + 0 * (size_t)ldc + 16); }
        if (mr > 1) { c10 = _mm512_maskz_loadu_ps(m0, cr + 1 * (size_t)ldc); c11 = _mm512_maskz_loadu_ps(m1, cr + 1 * (size_t)ldc + 16); }
        if (mr > 2) { c20 = _mm512_maskz_loadu_ps(m0, cr + 2 * (size_t)ldc); c21 = _mm512_maskz_loadu_ps(m1, cr + 2 * (size_t)ldc + 16); }
        if (mr > 3) { c30 = _mm512_maskz_loadu_ps(m0, cr + 3 * (size_t)ldc); c31 = _mm512_maskz_loadu_ps(m1, cr + 3 * (size_t)ldc + 16); }
        if (mr > 4) { c40 = _mm512_maskz_loadu_ps(m0, cr + 4 * (size_t)ldc); c41 = _mm512_maskz_loadu_ps(m1, cr + 4 * (size_t)ldc + 16); }
        if (mr > 5) { c50 = _mm512_maskz_loadu_ps(m0, cr + 5 * (size_t)ldc); c51 = _mm512_maskz_loadu_ps(m1, cr + 5 * (size_t)ldc + 16); }
        if (mr > 6) { c60 = _mm512_maskz_loadu_ps(m0, cr + 6 * (size_t)ldc); c61 = _mm512_maskz_loadu_ps(m1, cr + 6 * (size_t)ldc + 16); }
        if (mr > 7) { c70 = _mm512_maskz_loadu_ps(m0, cr + 7 * (size_t)ldc); c71 = _mm512_maskz_loadu_ps(m1, cr + 7 * (size_t)ldc + 16); }
    }
    for (int kk = 0; kk < kc; ++kk) {
        __m512 b0 = _mm512_loadu_ps(bp + (size_t)kk * 32);
        __m512 b1 = _mm512_loadu_ps(bp + (size_t)kk * 32 + 16);
        const float *a = ap + (size_t)kk * 8;
        KERNA_UK_FMA_ROW(0); KERNA_UK_FMA_ROW(1); KERNA_UK_FMA_ROW(2); KERNA_UK_FMA_ROW(3);
        KERNA_UK_FMA_ROW(4); KERNA_UK_FMA_ROW(5); KERNA_UK_FMA_ROW(6); KERNA_UK_FMA_ROW(7);
    }
    if (mr > 0) { _mm512_mask_storeu_ps(cr + 0 * (size_t)ldc, m0, c00); _mm512_mask_storeu_ps(cr + 0 * (size_t)ldc + 16, m1, c01); }
    if (mr > 1) { _mm512_mask_storeu_ps(cr + 1 * (size_t)ldc, m0, c10); _mm512_mask_storeu_ps(cr + 1 * (size_t)ldc + 16, m1, c11); }
    if (mr > 2) { _mm512_mask_storeu_ps(cr + 2 * (size_t)ldc, m0, c20); _mm512_mask_storeu_ps(cr + 2 * (size_t)ldc + 16, m1, c21); }
    if (mr > 3) { _mm512_mask_storeu_ps(cr + 3 * (size_t)ldc, m0, c30); _mm512_mask_storeu_ps(cr + 3 * (size_t)ldc + 16, m1, c31); }
    if (mr > 4) { _mm512_mask_storeu_ps(cr + 4 * (size_t)ldc, m0, c40); _mm512_mask_storeu_ps(cr + 4 * (size_t)ldc + 16, m1, c41); }
    if (mr > 5) { _mm512_mask_storeu_ps(cr + 5 * (size_t)ldc, m0, c50); _mm512_mask_storeu_ps(cr + 5 * (size_t)ldc + 16, m1, c51); }
    if (mr > 6) { _mm512_mask_storeu_ps(cr + 6 * (size_t)ldc, m0, c60); _mm512_mask_storeu_ps(cr + 6 * (size_t)ldc + 16, m1, c61); }
    if (mr > 7) { _mm512_mask_storeu_ps(cr + 7 * (size_t)ldc, m0, c70); _mm512_mask_storeu_ps(cr + 7 * (size_t)ldc + 16, m1, c71); }
}
#undef KERNA_UK_LOAD_ROW
#undef KERNA_UK_ZERO_ROW
#undef KERNA_UK_FMA_ROW
#undef KERNA_UK_STORE_ROW

static void kerna_matmul_worker_avx512(KernaGemm512Job *j, int tid, int nth) {
    /* 1) cooperative B pack, then blocking barrier */
    kerna_gemm512_pack_b_slice(j, tid, nth);
    kerna_gemm512_barrier(j);
    /* 2) this thread's MC-row blocks */
    const float *A = j->a->d;
    float *C = j->out->d;
    const int M = j->out->rows, N = j->out->cols, K = j->a->cols;
    int n_mb = (M + KERNA_G5_MC - 1) / KERNA_G5_MC;
    int b0, b1;
    kerna_split_range(n_mb, tid, nth, &b0, &b1);
    int r0 = b0 * KERNA_G5_MC;
    int r1 = b1 * KERNA_G5_MC;
    if (r0 > M) r0 = M;
    if (r1 > M) r1 = M;
    if (r0 >= r1) return;
    float *apack = j->apack + (size_t)tid * (KERNA_G5_MC * KERNA_G5_KC);
    const size_t panel_floats = (size_t)KERNA_G5_NC * KERNA_G5_KC;
    for (int ic = r0; ic < r1; ic += KERNA_G5_MC) {
        int mc = r1 - ic;
        if (mc > KERNA_G5_MC) mc = KERNA_G5_MC;
        int nmrb = (mc + KERNA_G5_MR - 1) / KERNA_G5_MR;
        for (int kb_idx = 0; kb_idx < j->n_kb; ++kb_idx) {
            int kb = kb_idx * KERNA_G5_KC;
            int kc = K - kb;
            if (kc > KERNA_G5_KC) kc = KERNA_G5_KC;
            /* pack A block [mc x kc] -> [nmrb][KC][MR] (zero-padded rows) */
            for (int mrb = 0; mrb < nmrb; ++mrb) {
                float *ap = apack + (size_t)mrb * (KERNA_G5_KC * KERNA_G5_MR);
                int row0 = ic + mrb * KERNA_G5_MR;
                int mrows = mc - mrb * KERNA_G5_MR;
                if (mrows > KERNA_G5_MR) mrows = KERNA_G5_MR;
                for (int kk = 0; kk < kc; ++kk) {
                    int k = kb + kk;
                    float *dstrow = ap + (size_t)kk * KERNA_G5_MR;
                    for (int rr = 0; rr < mrows; ++rr) dstrow[rr] = A[(size_t)(row0 + rr) * K + k];
                    for (int rr = mrows; rr < KERNA_G5_MR; ++rr) dstrow[rr] = 0.0f;
                }
            }
            int accum = (kb_idx > 0);
            for (int jb = 0; jb < j->n_jb; ++jb) {
                const float *panel = j->bpack + (size_t)(jb * j->n_kb + kb_idx) * panel_floats;
                int jbase = jb * KERNA_G5_NC;
                for (int jrb = 0; jrb < KERNA_G5_NC / KERNA_G5_NR; ++jrb) {
                    int j0 = jbase + jrb * KERNA_G5_NR;
                    if (j0 >= N) break;
                    int ncol = N - j0;
                    if (ncol > KERNA_G5_NR) ncol = KERNA_G5_NR;
                    const float *bp = panel + (size_t)jrb * KERNA_G5_KC * KERNA_G5_NR;
                    for (int mrb = 0; mrb < nmrb; ++mrb) {
                        int row0 = ic + mrb * KERNA_G5_MR;
                        int mrows = mc - mrb * KERNA_G5_MR;
                        if (mrows > KERNA_G5_MR) mrows = KERNA_G5_MR;
                        kerna_f32_ukernel_avx512(apack + (size_t)mrb * (KERNA_G5_KC * KERNA_G5_MR), bp,
                                                 C + (size_t)row0 * N + j0, N, kc, mrows, ncol, accum);
                    }
                }
            }
        }
    }
}
#endif /* KERNA_HAS_AVX512 */

#if !KERNA_HAS_AVX512
static void kerna_gemm_cleanup_all(void) {}
#endif

static void kerna_matmul_worker(void *argp, int tid, int nth) {
    KernaMatmulJob *job = (KernaMatmulJob *)argp;
    KernaTensor *C = job->out;
    const KernaTensor *A = job->a;
    const KernaTensor *B = job->b;
    int M = C->rows, N = C->cols, K = A->cols;
    if (kerna_simd_enabled()) {
#if KERNA_HAS_AVX512
        if (job->packed_job && (long long)M * N * K >= KERNA_G5_MIN_WORK) {
            kerna_matmul_worker_avx512((KernaGemm512Job *)job->packed_job, tid, nth);
            return;
        }
#endif
#if KERNA_HAS_AVX2
        int nb = (M + KERNA_GEMM_MR - 1) / KERNA_GEMM_MR;
        int b0, b1;
        kerna_split_range(nb, tid, nth, &b0, &b1);
        int r0 = b0 * KERNA_GEMM_MR;
        int r1 = b1 * KERNA_GEMM_MR;
        if (r0 > M) r0 = M;
        if (r1 > M) r1 = M;
        if (r0 < r1) kerna_matmul_rows_avx2(A->d, B->d, C->d, N, K, r0, r1);
        return;
#else
        return;
#endif
    }
    int r0, r1;
    kerna_split_range(M, tid, nth, &r0, &r1);
    kerna_matmul_rows_scalar(A->d, B->d, C->d, N, K, r0, r1);
}

static void kerna_matmul(KernaCtx *ctx, KernaTensor *out, const KernaTensor *A, const KernaTensor *B) {
    KernaMatmulJob job;
    job.out = out; job.a = A; job.b = B; job.packed_job = NULL;
    int M = out->rows, N = out->cols, K = A->cols;
    long long work = (long long)M * N * K;
    int use_pool = (ctx->pool && out->rows > 1 && work >= kerna_par_min_work());
#if KERNA_HAS_AVX512
    KernaGemm512Job j5;
    if (kerna_simd_enabled() && work >= KERNA_G5_MIN_WORK) {
        int nth = use_pool ? ctx->threads : 1;
        if (nth < 1) nth = 1;
        if (nth > KERNA_MAX_THREADS) nth = KERNA_MAX_THREADS;
        j5.out = out; j5.a = A; j5.b = B;
        j5.n_jb = (N + KERNA_G5_NC - 1) / KERNA_G5_NC;
        j5.n_kb = (K + KERNA_G5_KC - 1) / KERNA_G5_KC;
        j5.Np = j5.n_jb * KERNA_G5_NC;
        j5.nth = nth;
        j5.pack_done = 0;
        j5.pack_ready = 0;
        j5.sleepers = 0;
        j5.spin_limit = ctx->pool ? ctx->pool->spin_limit : 0;
        size_t need_b = (size_t)j5.n_jb * j5.n_kb * KERNA_G5_NC * KERNA_G5_KC;
        size_t need_a = (size_t)nth * KERNA_G5_MC * KERNA_G5_KC;
        j5.bpack = kerna_gemm_scratch_floats(&g_kerna_gemm_scratch.bpack, &g_kerna_gemm_scratch.bcap, need_b,
                                             "could not allocate GEMM B-pack scratch");
        j5.apack = kerna_gemm_scratch_floats(&g_kerna_gemm_scratch.apack, &g_kerna_gemm_scratch.acap, need_a,
                                             "could not allocate GEMM A-pack scratch");
        job.packed_job = &j5;
    }
#endif
    if (use_pool) {
        kerna_pool_run(ctx->pool, kerna_matmul_worker, &job);
    } else {
        kerna_matmul_worker(&job, 0, 1);
    }
}

/* ------------------------------------------------------------------------- */
/* Forward elementwise / unary kernels                                       */
/* ------------------------------------------------------------------------- */

typedef struct {
    KernaTensor *out;
    const KernaTensor *a;
    const KernaTensor *b;
    int op; /* 0 add, 1 sub, 2 mul */
} KernaBinJob;

static inline float kerna_bcast_at(const KernaTensor *t, int i, int j) {
    int ii = (t->rows == 1) ? 0 : i;
    int jj = (t->cols == 1) ? 0 : j;
    return t->d[(size_t)ii * t->cols + jj];
}

static void kerna_bin_worker(void *argp, int tid, int nth) {
    KernaBinJob *job = (KernaBinJob *)argp;
    KernaTensor *o = job->out;
    int r0, r1;
    kerna_split_range(o->rows, tid, nth, &r0, &r1);
    for (int i = r0; i < r1; ++i) {
        for (int j = 0; j < o->cols; ++j) {
            float av = kerna_bcast_at(job->a, i, j);
            float bv = kerna_bcast_at(job->b, i, j);
            float v = 0.0f;
            if (job->op == 0) v = av + bv;
            else if (job->op == 1) v = av - bv;
            else if (job->op == 2) v = av * bv;
            else v = av / bv; /* v1.31.0: div (broadcast like mul) */
            o->d[(size_t)i * o->cols + j] = v;
        }
    }
}

static void kerna_binop(KernaCtx *ctx, KernaTensor *out, const KernaTensor *a, const KernaTensor *b, int op) {
    KernaBinJob job;
    job.out = out; job.a = a; job.b = b; job.op = op;
    long long work = (long long)out->size * 4;
    if (ctx->pool && out->rows > 1 && work >= kerna_par_min_work()) {
        kerna_pool_run(ctx->pool, kerna_bin_worker, &job);
    } else {
        kerna_bin_worker(&job, 0, 1);
    }
}

static void kerna_add(KernaCtx *ctx, KernaTensor *out, const KernaTensor *a, const KernaTensor *b) {
    kerna_binop(ctx, out, a, b, 0);
}
static void kerna_sub(KernaCtx *ctx, KernaTensor *out, const KernaTensor *a, const KernaTensor *b) {
    kerna_binop(ctx, out, a, b, 1);
}
static void kerna_mul(KernaCtx *ctx, KernaTensor *out, const KernaTensor *a, const KernaTensor *b) {
    kerna_binop(ctx, out, a, b, 2);
}

/* v0.7.0: kerna_exp512 (introduced in v0.6.0 for softmax) now lives ahead of
 * the unary/SwiGLU/RMSNorm kernels so AVX-512 sigmoid, SiLU, SwiGLU and the
 * norms all share the same Cody-Waite polynomial exp. */
#if KERNA_HAS_AVX512
/* v0.6.0: AVX-512 expf approximation for softmax.
 * Cody-Waite range reduction x = n*ln2 + r (|r| <= ln2/2) using a hi/lo ln2
 * split, degree-6 Cephes polynomial on r, and vscalefps for 2^n scaling.
 * Validated max relative error < 1e-6 on [-80, 0] (see tests/test_v6_ops.krn
 * and README v0.6.0); inputs below -88 flush to 0, above 88 clamp to e^88.
 * v1.27.0: the range clamp is NaN-preserving.  VMAXPS/VMINPS return the
 * SECOND source when either operand is NaN, so the bound goes first and the
 * value second: max(lo, x) yields x (NaN) for a NaN input, min(hi, x) too.
 * Written as inline asm because clang lowers _mm512_max_ps/min_ps to the
 * symmetric llvm.maxnum/maxnum intrinsics under -ffast-math, which turned a
 * NaN x into the bound (max(NaN, -88) -> -88, finite exp) - measured. */
static inline __m512 kerna_clamp512_nan(__m512 x, __m512 lo, __m512 hi) {
    __asm__("vmaxps %1, %0, %0" : "+v"(lo) : "v"(x));
    __asm__("vminps %1, %0, %0" : "+v"(hi) : "v"(lo));
    return hi;
}

static inline __m512 kerna_exp512(__m512 x) {
    const __m512 log2e = _mm512_set1_ps(1.4426950408889634f);
    const __m512 ln2_hi = _mm512_set1_ps(0.693145751953125f);
    const __m512 ln2_lo = _mm512_set1_ps(1.42860677e-6f);
    const __mmask16 tiny = _mm512_cmp_ps_mask(x, _mm512_set1_ps(-88.0f), _CMP_LT_OQ);
    x = kerna_clamp512_nan(x, _mm512_set1_ps(-88.0f), _mm512_set1_ps(88.0f));
    __m512 n = _mm512_roundscale_ps(_mm512_mul_ps(x, log2e),
                                    _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m512 r = _mm512_fnmadd_ps(n, ln2_hi, x);
    r = _mm512_fnmadd_ps(n, ln2_lo, r);
    __m512 p = _mm512_set1_ps(1.9875691500e-4f);
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.3981999507e-3f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(8.3334519073e-3f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(4.1665795894e-2f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.6666665459e-1f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(5.0000001201e-1f));
    __m512 r2 = _mm512_mul_ps(r, r);
    p = _mm512_fmadd_ps(p, r2, _mm512_add_ps(r, _mm512_set1_ps(1.0f)));
    __m512 res = _mm512_scalef_ps(p, n);
    return _mm512_mask_blend_ps(tiny, res, _mm512_setzero_ps());
}

/* v0.7.0: AVX-512 sigmoid / SiLU built on kerna_exp512.
 * sigmoid(x) = 1 / (1 + exp(-x)): exp512 flushes exp(-x) to exact 0 for
 * x > 88 (sigmoid -> 1) and clamps for x < -88 (sigmoid -> ~6e-39). */
static inline __m512 kerna_sigmoid512(__m512 x) {
    const __m512 one = _mm512_set1_ps(1.0f);
    return _mm512_div_ps(one, _mm512_add_ps(one, kerna_exp512(_mm512_sub_ps(_mm512_setzero_ps(), x))));
}

static inline __m512 kerna_silu512(__m512 x) {
    return _mm512_mul_ps(x, kerna_sigmoid512(x));
}

/* v0.7.0: AVX-512 RMSNorm row: 16-wide float FMA sum of squares (one zmm
 * accumulator, reduce_add_ps) and a 16-wide scale. The inverse RMS comes from
 * vrsqrt14ps + one Newton-Raphson step (relative error ~3e-9, float-rounded).
 * The scalar fallback keeps the exact double accumulator + sqrt; the float
 * accumulation agrees to ~1e-7 relative (verified < 1e-5 across the
 * D=16..512 test fixtures). D < 16 or KERNA_SIMD=scalar keeps the scalar row. */
static inline void kerna_rmsnorm_row_avx512(const float *x, float *y, int D) {
    __m512 acc = _mm512_setzero_ps();
    int j = 0;
    for (; j + 16 <= D; j += 16) {
        __m512 v = _mm512_loadu_ps(x + j);
        acc = _mm512_fmadd_ps(v, v, acc);
    }
    float sum = _mm512_reduce_add_ps(acc);
    for (int t = j; t < D; ++t) sum += x[t] * x[t];
    __m512 vmean = _mm512_set1_ps(sum / (float)D + KERNA_RMS_EPS);
    __m512 vr = _mm512_rsqrt14_ps(vmean);
    __m512 vhalfx = _mm512_mul_ps(_mm512_set1_ps(0.5f), vmean);
    vr = _mm512_mul_ps(vr, _mm512_fnmadd_ps(vhalfx, _mm512_mul_ps(vr, vr), _mm512_set1_ps(1.5f)));
    float inv = _mm512_cvtss_f32(vr);
    __m512 vinv = _mm512_set1_ps(inv);
    j = 0;
    for (; j + 16 <= D; j += 16)
        _mm512_storeu_ps(y + j, _mm512_mul_ps(_mm512_loadu_ps(x + j), vinv));
    for (int t = j; t < D; ++t) y[t] = x[t] * inv;
}
#endif

/* v1.27.0: NaN-preserving scalar min/max clamps.  Written as SSE maxss/minss
 * with the BOUND in the destination and the value in the source: MAXSS keeps
 * dst when dst > src else returns src, so a NaN value comes back unchanged.
 * -ffast-math cannot rewrite these into an ordered clamp that swallows NaN
 * (the plain ternary/min-max form did: sigmoidf(NaN) returned 6.05e-39).
 * Non-NaN results are bit-identical to the plain clamp. */
static inline float kerna_fmax_nan(float x, float lo) {
#if defined(__x86_64__) || defined(__i386__)
    __asm__("maxss %1, %0" : "+x"(lo) : "x"(x));
    return lo;
#else
    return x < lo ? lo : x;
#endif
}

static inline float kerna_clamp_f_nan(float x, float lo, float hi) {
#if defined(__x86_64__) || defined(__i386__)
    __asm__("maxss %1, %0" : "+x"(lo) : "x"(x));
    __asm__("minss %1, %0" : "+x"(hi) : "x"(lo));
    return hi;
#else
    if (x < lo) x = lo;
    if (x > hi) x = hi;
    return x;
#endif
}

static inline float kerna_sigmoidf(float x) {
    /* v0.7.0: clamp exp(-x) input to [-88, 88] so an overflowing expf() can
     * never produce inf/NaN under -ffast-math auto-vectorization; this mirrors
     * kerna_sigmoid512 (x < -88 -> 1/(1+e^88) ~ 6.05e-39, x > 88 -> 1).
     * v1.27.0: the clamp is NaN-preserving (a NaN logit stays NaN). */
    float t = kerna_clamp_f_nan(-x, -88.0f, 88.0f);
    return 1.0f / (1.0f + expf(t));
}

/* Exact IEEE single division: with -ffast-math clang may lower `a / b` to a
 * reciprocal estimate (context dependent), so both the scalar fallback and
 * the vector path use one divss helper where the two must agree bit for bit. */
static inline float kerna_rb_fdiv(float a, float b) {
    __asm__("divss %1, %0" : "+x"(a) : "x"(b));
    return a;
}

/* v1.27.0: exact IEEE sqrtss.  -ffast-math may lower sqrtf() to an
 * rsqrt + Newton-Raphson estimate in one context and vsqrtss in another, so
 * bit-exact kernel pairs (gdn_scan dh=16 vs the dh=16 tree step) pin sqrtss. */
static inline float kerna_fsqrt_nan(float x) {
#if defined(__x86_64__) || defined(__i386__)
    float y;
    __asm__("sqrtss %1, %0" : "=x"(y) : "x"(x));
    return y;
#else
    return sqrtf(x);
#endif
}


typedef struct {
    KernaTensor *out;
    const KernaTensor *a;
    int op; /* 0 relu, 1 gelu, 2 sigmoid, 3 silu */
} KernaUnaryJob;

static void kerna_unary_worker(void *argp, int tid, int nth) {
    KernaUnaryJob *job = (KernaUnaryJob *)argp;
    KernaTensor *o = job->out;
    const KernaTensor *a = job->a;
    int r0, r1;
    kerna_split_range(o->rows, tid, nth, &r0, &r1);
    int start = r0 * o->cols;
    int end = r1 * o->cols;
    if (job->op == 0) {
        for (int i = start; i < end; ++i) {
            float x = a->d[i];
            o->d[i] = x > 0.0f ? x : 0.0f;
        }
    } else if (job->op == 1) {
        for (int i = start; i < end; ++i) {
            float x = a->d[i];
            float cdf = 0.5f * (1.0f + erff(x * KERNA_SQRT1_2));
            o->d[i] = x * cdf;
        }
    } else {
        int i = start;
#if KERNA_HAS_AVX512
        if (kerna_simd_enabled()) {
            if (job->op == 2) {
                for (; i + 16 <= end; i += 16)
                    _mm512_storeu_ps(o->d + i, kerna_sigmoid512(_mm512_loadu_ps(a->d + i)));
            } else {
                for (; i + 16 <= end; i += 16)
                    _mm512_storeu_ps(o->d + i, kerna_silu512(_mm512_loadu_ps(a->d + i)));
            }
        }
#endif
        if (job->op == 2) {
            for (; i < end; ++i) o->d[i] = kerna_sigmoidf(a->d[i]);
        } else {
            for (; i < end; ++i) {
                float x = a->d[i];
                o->d[i] = x * kerna_sigmoidf(x);
            }
        }
    }
}

static void kerna_unary(KernaCtx *ctx, KernaTensor *out, const KernaTensor *a, int op) {
    KernaUnaryJob job;
    job.out = out; job.a = a; job.op = op;
    if (ctx->pool && out->rows > 1 && (long long)out->size * 8 >= kerna_par_min_work()) {
        kerna_pool_run(ctx->pool, kerna_unary_worker, &job);
    } else {
        kerna_unary_worker(&job, 0, 1);
    }
}

static void kerna_relu(KernaCtx *ctx, KernaTensor *out, const KernaTensor *a) {
    kerna_unary(ctx, out, a, 0);
}
static void kerna_gelu(KernaCtx *ctx, KernaTensor *out, const KernaTensor *a) {
    kerna_unary(ctx, out, a, 1);
}
/* v0.7.0 builtins: elementwise sigmoid(x) and silu(x) = x*sigmoid(x). */
static void kerna_sigmoid(KernaCtx *ctx, KernaTensor *out, const KernaTensor *a) {
    kerna_unary(ctx, out, a, 2);
}
static void kerna_silu(KernaCtx *ctx, KernaTensor *out, const KernaTensor *a) {
    kerna_unary(ctx, out, a, 3);
}

typedef struct {
    KernaTensor *out;
    const KernaTensor *a;
} KernaRmsNormJob;

static void kerna_rmsnorm_worker(void *argp, int tid, int nth) {
    KernaRmsNormJob *job = (KernaRmsNormJob *)argp;
    KernaTensor *out = job->out;
    const KernaTensor *a = job->a;
    int D = a->cols;
    int r0, r1;
    kerna_split_range(a->rows, tid, nth, &r0, &r1);
#if KERNA_HAS_AVX512
    int use_avx = (D >= 16 && kerna_simd_enabled());
#endif
    for (int i = r0; i < r1; ++i) {
        const float *x = a->d + (size_t)i * D;
        float *y = out->d + (size_t)i * D;
#if KERNA_HAS_AVX512
        if (use_avx) { kerna_rmsnorm_row_avx512(x, y, D); continue; }
#endif
        double sum = 0.0;
        for (int j = 0; j < D; ++j) sum += (double)x[j] * (double)x[j];
        float inv = (float)(1.0 / sqrt(sum / (double)D + (double)KERNA_RMS_EPS));
        for (int j = 0; j < D; ++j) y[j] = x[j] * inv;
    }
}

static void kerna_rmsnorm(KernaCtx *ctx, KernaTensor *out, const KernaTensor *a) {
    KernaRmsNormJob job;
    job.out = out; job.a = a;
    /* v0.7.0: AVX-512 rows for D >= 16 (double-precision sum), row-parallel
     * only for large tensors (same work guard as kerna_unary). */
    if (ctx->pool && a->rows > 1 && (long long)out->size * 8 >= kerna_par_min_work()) {
        kerna_pool_run(ctx->pool, kerna_rmsnorm_worker, &job);
    } else {
        kerna_rmsnorm_worker(&job, 0, 1);
    }
}

#if KERNA_HAS_AVX512

/* v0.6.0: AVX-512 softmax row (vector exp + double-precision sum). Handles
 * any D >= 16: full 16-wide blocks plus a scalar tail. */
static void kerna_softmax_row_avx512(const float *x, float *p, int D) {
    int j = 0;
    __m512 vmax = _mm512_set1_ps(-3.402823466e38f);
    for (; j + 16 <= D; j += 16)
        vmax = _mm512_max_ps(vmax, _mm512_loadu_ps(x + j));
    float mx = _mm512_reduce_max_ps(vmax);
    for (int t = j; t < D; ++t) if (x[t] > mx) mx = x[t];
    __m512 vmx = _mm512_set1_ps(mx);
    __m512d dsum0 = _mm512_setzero_pd();
    __m512d dsum1 = _mm512_setzero_pd();
    j = 0;
    for (; j + 16 <= D; j += 16) {
        __m512 e = kerna_exp512(_mm512_sub_ps(_mm512_loadu_ps(x + j), vmx));
        _mm512_storeu_ps(p + j, e);
        dsum0 = _mm512_add_pd(dsum0, _mm512_cvtps_pd(_mm512_castps512_ps256(e)));
        dsum1 = _mm512_add_pd(dsum1, _mm512_cvtps_pd(_mm512_extractf32x8_ps(e, 1)));
    }
    double sum = _mm512_reduce_add_pd(_mm512_add_pd(dsum0, dsum1));
    for (int t = j; t < D; ++t) {
        float e = expf(x[t] - mx);
        p[t] = e;
        sum += (double)e;
    }
    __m512 vinv = _mm512_set1_ps((float)(1.0 / sum));
    j = 0;
    for (; j + 16 <= D; j += 16)
        _mm512_storeu_ps(p + j, _mm512_mul_ps(_mm512_loadu_ps(p + j), vinv));
    float inv = (float)(1.0 / sum);
    for (int t = j; t < D; ++t) p[t] *= inv;
}
#endif

static void kerna_softmax_worker_scalar(const float *x, float *y, int D) {
    float mx = x[0];
    for (int j = 1; j < D; ++j) if (x[j] > mx) mx = x[j];
    double sum = 0.0;
    for (int j = 0; j < D; ++j) {
        float e = expf(x[j] - mx);
        y[j] = e;
        sum += (double)e;
    }
    float inv = (float)(1.0 / sum);
    for (int j = 0; j < D; ++j) y[j] *= inv;
}

/* v1.6.0: multi-block parallel softmax for a single long row (vLLM PR #76942
 * block-split pattern: long rows are split across the pool threads instead of
 * only parallelising over rows).  The row is cut into `nth` contiguous column
 * blocks; each thread scans its block for a local max (AVX-512 16-wide max or
 * scalar), an internal spin-then-sleep barrier reduces the global max, each
 * thread computes exp(x - max) + a local double sum, a second barrier reduces
 * the sum, and each thread normalizes its own block.  Only rows with
 * D >= kerna_softmax_long_min_d() (measured crossover, env override
 * KERNA_SOFTMAX_LONG_MIN_D; default 16384 columns with AVX-512, 4096 with the
 * scalar expf path) and a pool with nth > 1 take this path; smaller rows and
 * KERNA_THREADS=1 keep the single-thread row kernel below. */
static long long kerna_softmax_long_min_d(void) {
    static long long cached = -2;
    if (cached < 0) {
        const char *env = getenv("KERNA_SOFTMAX_LONG_MIN_D");
        cached = (env && *env) ? atoll(env) : 0;
        if (cached < 1) cached = 0;
    }
    return cached;
}

typedef struct {
    const float *x;
    float *out;
    int D;
    int nth;
    int spin_limit;
    int use_avx;
    float *tmax;     /* [nth] per-thread block max */
    double *tsum;    /* [nth] per-thread block sum */
    int arrive1, ready1, sleepers1;
    int arrive2, ready2, sleepers2;
} KernaSoftmaxLongJob;

#ifndef KERNA_NO_PTHREAD
static pthread_mutex_t g_kerna_sml_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t g_kerna_sml_cv = PTHREAD_COND_INITIALIZER;

/* One-shot spin-then-sleep barrier (same scheme as kerna_swiglu_grad_barrier). */
static void kerna_sml_barrier(int *arrive, int *ready, int *sleepers, int nth, int spin_limit) {
    int done = __atomic_add_fetch(arrive, 1, __ATOMIC_ACQ_REL);
    if (done >= nth) {
        __atomic_store_n(ready, 1, __ATOMIC_RELEASE);
        __atomic_thread_fence(__ATOMIC_SEQ_CST);
        if (__atomic_load_n(sleepers, __ATOMIC_ACQUIRE) > 0) {
            pthread_mutex_lock(&g_kerna_sml_mu);
            pthread_cond_broadcast(&g_kerna_sml_cv);
            pthread_mutex_unlock(&g_kerna_sml_mu);
        }
        return;
    }
    int spins = 0;
    while (!__atomic_load_n(ready, __ATOMIC_ACQUIRE)) {
        if (spins < spin_limit) {
            kerna_cpu_pause();
            ++spins;
            continue;
        }
        pthread_mutex_lock(&g_kerna_sml_mu);
        __atomic_fetch_add(sleepers, 1, __ATOMIC_SEQ_CST);
        while (!__atomic_load_n(ready, __ATOMIC_ACQUIRE)) {
            pthread_cond_wait(&g_kerna_sml_cv, &g_kerna_sml_mu);
        }
        __atomic_fetch_sub(sleepers, 1, __ATOMIC_RELAXED);
        pthread_mutex_unlock(&g_kerna_sml_mu);
        break;
    }
}
#endif

static void kerna_softmax_long_worker(void *argp, int tid, int nth) {
    KernaSoftmaxLongJob *j = (KernaSoftmaxLongJob *)argp;
    const int D = j->D;
    const float *x = j->x;
    float *y = j->out;
    int c0, c1;
    kerna_split_range(D, tid, nth, &c0, &c1);
    /* pass 1: block max */
    float lmax = -3.402823466e38f;
    int t = c0;
#if KERNA_HAS_AVX512
    if (j->use_avx) {
        __m512 vmax = _mm512_set1_ps(-3.402823466e38f);
        for (; t + 16 <= c1; t += 16)
            vmax = _mm512_max_ps(vmax, _mm512_loadu_ps(x + t));
        float m = _mm512_reduce_max_ps(vmax);
        if (m > lmax) lmax = m;
    }
#endif
    for (; t < c1; ++t) if (x[t] > lmax) lmax = x[t];
    j->tmax[tid] = lmax;
#ifndef KERNA_NO_PTHREAD
    if (nth > 1) kerna_sml_barrier(&j->arrive1, &j->ready1, &j->sleepers1, nth, j->spin_limit);
#endif
    float mx = j->tmax[0];
    for (int i = 1; i < nth; ++i) if (j->tmax[i] > mx) mx = j->tmax[i];
    /* pass 2: exp(x - max) into out + block double sum */
    double lsum = 0.0;
    t = c0;
#if KERNA_HAS_AVX512
    if (j->use_avx) {
        __m512 vmx = _mm512_set1_ps(mx);
        __m512d dsum0 = _mm512_setzero_pd();
        __m512d dsum1 = _mm512_setzero_pd();
        for (; t + 16 <= c1; t += 16) {
            __m512 e = kerna_exp512(_mm512_sub_ps(_mm512_loadu_ps(x + t), vmx));
            _mm512_storeu_ps(y + t, e);
            dsum0 = _mm512_add_pd(dsum0, _mm512_cvtps_pd(_mm512_castps512_ps256(e)));
            dsum1 = _mm512_add_pd(dsum1, _mm512_cvtps_pd(_mm512_extractf32x8_ps(e, 1)));
        }
        lsum = _mm512_reduce_add_pd(_mm512_add_pd(dsum0, dsum1));
    }
#endif
    for (; t < c1; ++t) {
        float e = expf(x[t] - mx);
        y[t] = e;
        lsum += (double)e;
    }
    j->tsum[tid] = lsum;
#ifndef KERNA_NO_PTHREAD
    if (nth > 1) kerna_sml_barrier(&j->arrive2, &j->ready2, &j->sleepers2, nth, j->spin_limit);
#endif
    double sum = 0.0;
    for (int i = 0; i < nth; ++i) sum += j->tsum[i];
    float inv = (float)(1.0 / sum);
    /* pass 3: normalize the block */
    t = c0;
#if KERNA_HAS_AVX512
    if (j->use_avx) {
        __m512 vinv = _mm512_set1_ps(inv);
        for (; t + 16 <= c1; t += 16)
            _mm512_storeu_ps(y + t, _mm512_mul_ps(_mm512_loadu_ps(y + t), vinv));
    }
#endif
    for (; t < c1; ++t) y[t] *= inv;
}

typedef struct {
    KernaTensor *out;
    const KernaTensor *a;
} KernaSoftmaxJob;

static void kerna_softmax_worker(void *argp, int tid, int nth) {
    KernaSoftmaxJob *job = (KernaSoftmaxJob *)argp;
    KernaTensor *out = job->out;
    const KernaTensor *a = job->a;
    int D = a->cols;
    int r0, r1;
    kerna_split_range(a->rows, tid, nth, &r0, &r1);
#if KERNA_HAS_AVX512
    int use_avx = (D >= 16 && kerna_simd_enabled());
#endif
    for (int i = r0; i < r1; ++i) {
        const float *x = a->d + (size_t)i * D;
        float *y = out->d + (size_t)i * D;
#if KERNA_HAS_AVX512
        if (use_avx) { kerna_softmax_row_avx512(x, y, D); continue; }
#endif
        kerna_softmax_worker_scalar(x, y, D);
    }
}

static void kerna_softmax(KernaCtx *ctx, KernaTensor *out, const KernaTensor *a) {
    KernaSoftmaxJob job;
    job.out = out; job.a = a;
#ifndef KERNA_NO_PTHREAD
    /* v1.6.0: single long row (or fewer rows than threads) -> split the row
     * into blocks across the pool.  Small rows keep the single-thread kernel. */
    if (ctx->pool && ctx->pool->nthreads > 1 && a->rows < ctx->pool->nthreads) {
        int use_avx = KERNA_HAS_AVX512 && kerna_simd_enabled() && a->cols >= 16;
        long long min_d = kerna_softmax_long_min_d();
        if (min_d == 0) min_d = use_avx ? 16384 : 4096;   /* measured crossover */
        if ((long long)a->cols >= min_d) {
            float tmax[KERNA_MAX_THREADS];
            double tsum[KERNA_MAX_THREADS];
            for (int r = 0; r < a->rows; ++r) {
                KernaSoftmaxLongJob lj;
                memset(&lj, 0, sizeof(lj));
                lj.x = a->d + (size_t)r * a->cols;
                lj.out = out->d + (size_t)r * a->cols;
                lj.D = a->cols;
                lj.nth = ctx->pool->nthreads;
                lj.spin_limit = ctx->pool->spin_limit;
                lj.use_avx = use_avx;
                lj.tmax = tmax;
                lj.tsum = tsum;
                kerna_pool_run(ctx->pool, kerna_softmax_long_worker, &lj);
            }
            return;
        }
    }
#endif
    /* v0.5.0: row-parallel softmax (was serial: 415 us for [512,512]). */
    if (ctx->pool && out->rows > 1 && (long long)out->size >= 16384LL) {
        kerna_pool_run(ctx->pool, kerna_softmax_worker, &job);
    } else {
        kerna_softmax_worker(&job, 0, 1);
    }
}

typedef struct {
    KernaTensor *out;
    const KernaTensor *a;
} KernaTransposeJob;

static void kerna_transpose_worker(void *argp, int tid, int nth) {
    KernaTransposeJob *job = (KernaTransposeJob *)argp;
    KernaTensor *out = job->out;
    const KernaTensor *a = job->a;
    int R = a->rows, C = a->cols;
    /* v0.5.0: 32x32 tiled (cache-friendly) transpose, parallel over row tiles. */
    int ntiles = (R + 31) / 32;
    int t0, t1;
    kerna_split_range(ntiles, tid, nth, &t0, &t1);
    for (int tile = t0; tile < t1; ++tile) {
        int i0 = tile * 32, i1 = i0 + 32;
        if (i1 > R) i1 = R;
        for (int j0 = 0; j0 < C; j0 += 32) {
            int j1 = j0 + 32;
            if (j1 > C) j1 = C;
            for (int i = i0; i < i1; ++i) {
                const float *src = a->d + (size_t)i * C;
                for (int j = j0; j < j1; ++j) out->d[(size_t)j * R + i] = src[j];
            }
        }
    }
}

static void kerna_transpose(KernaCtx *ctx, KernaTensor *out, const KernaTensor *a) {
    KernaTransposeJob job;
    job.out = out; job.a = a;
    if (ctx->pool && out->rows > 1 && (long long)out->size >= 16384LL) {
        kerna_pool_run(ctx->pool, kerna_transpose_worker, &job);
    } else {
        kerna_transpose_worker(&job, 0, 1);
    }
}

typedef struct {
    KernaTensor *out;
    const KernaTensor *a;
    float alpha;
} KernaScaleJob;

static void kerna_scale_worker(void *argp, int tid, int nth) {
    KernaScaleJob *job = (KernaScaleJob *)argp;
    int n = job->a->size;
    int r0, r1;
    kerna_split_range(n, tid, nth, &r0, &r1);
    for (int i = r0; i < r1; ++i) job->out->d[i] = job->a->d[i] * job->alpha;
}

static void kerna_scale(KernaCtx *ctx, KernaTensor *out, const KernaTensor *a, float alpha) {
    KernaScaleJob job;
    job.out = out; job.a = a; job.alpha = alpha;
    if (ctx->pool && a->size > 1 && (long long)a->size >= 16384LL) {
        kerna_pool_run(ctx->pool, kerna_scale_worker, &job);
    } else {
        kerna_scale_worker(&job, 0, 1);
    }
}

/* ------------------------------------------------------------------------- */
/* v1.30.0: rank-2 row / col extraction + reshape (materialized results)     */
/* ------------------------------------------------------------------------- */
/* tensor_row(x, i): [M, N] -> [1, N]  (row i, contiguous copy)
 * tensor_col(x, j): [M, N] -> [M, 1]  (column j, gathered copy)
 * reshape(x):       [M, N] -> [M', N'] with M*N == M'*N' (flat copy into the
 *                   caller's slab: the result never aliases its source, so a
 *                   later `mut` assignment can not write through the view).
 * The kernels re-check the static shapes the compiler already proved and
 * kerna_fatal() on a dynamic index outside 0..limit-1. */
static void kerna_tensor_row(KernaCtx *ctx, KernaTensor *out, const KernaTensor *a, int32_t i) {
    (void)ctx;
    if (a->rows <= 0 || a->cols <= 0) kerna_fatal("tensor_row on an empty tensor");
    if (i < 0 || i >= a->rows) kerna_fatal("tensor_row index out of range");
    if (out->rows != 1 || out->cols != a->cols) kerna_fatal("tensor_row output shape mismatch");
    memcpy(out->d, a->d + (size_t)i * (size_t)a->cols, (size_t)a->cols * sizeof(float));
}

static void kerna_tensor_col(KernaCtx *ctx, KernaTensor *out, const KernaTensor *a, int32_t j) {
    (void)ctx;
    if (a->rows <= 0 || a->cols <= 0) kerna_fatal("tensor_col on an empty tensor");
    if (j < 0 || j >= a->cols) kerna_fatal("tensor_col index out of range");
    if (out->rows != a->rows || out->cols != 1) kerna_fatal("tensor_col output shape mismatch");
    for (int i = 0; i < a->rows; ++i) out->d[i] = a->d[(size_t)i * (size_t)a->cols + (size_t)j];
}

static void kerna_reshape(KernaCtx *ctx, KernaTensor *out, const KernaTensor *a) {
    (void)ctx;
    if (out->size != a->size) kerna_fatal("reshape element-count mismatch");
    memcpy(out->d, a->d, (size_t)a->size * sizeof(float));
}

/* ------------------------------------------------------------------------- */
/* v1.31.0: general rank-2 slice + P3 tensor math (materialized results)    */
/* ------------------------------------------------------------------------- */
/* tensor_slice(x, r0, r1, c0, c1): [M, N] -> [r1-r0, c1-c0], half-open box.
 * Literal bounds were checked by the compiler at `kernac check`; runtime
 * bounds (loop variables, scalar lets, scalar i32 params) are checked here,
 * together with the statically typed result shape.  A slice owns a fresh
 * slab (never aliases its source). */
static void kerna_tensor_slice(KernaCtx *ctx, KernaTensor *out, const KernaTensor *a,
                               int32_t r0, int32_t r1, int32_t c0, int32_t c1) {
    (void)ctx;
    if (a->rows <= 0 || a->cols <= 0) kerna_fatal("tensor_slice on an empty tensor");
    if (r0 < 0 || c0 < 0 || r1 > a->rows || c1 > a->cols || r0 >= r1 || c0 >= c1)
        kerna_fatal("tensor_slice range out of bounds");
    if (out->rows != r1 - r0 || out->cols != c1 - c0) kerna_fatal("tensor_slice output shape mismatch");
    for (int i = 0; i < out->rows; ++i)
        memcpy(out->d + (size_t)i * (size_t)out->cols,
               a->d + (size_t)(r0 + i) * (size_t)a->cols + (size_t)c0,
               (size_t)out->cols * sizeof(float));
}

/* Elementwise tensor exp / log (same shape).  exp is NaN/Inf propagating as
 * libm does; log matches libm on non-positive inputs. */
static void kerna_exp(KernaCtx *ctx, KernaTensor *out, const KernaTensor *a) {
    (void)ctx;
    int n = a->size;
    for (int i = 0; i < n; ++i) out->d[i] = expf(a->d[i]);
}

static void kerna_log(KernaCtx *ctx, KernaTensor *out, const KernaTensor *a) {
    (void)ctx;
    int n = a->size;
    for (int i = 0; i < n; ++i) out->d[i] = logf(a->d[i]);
}

/* div(a, b): elementwise a / b with the same [1,N]/[M,1] broadcast as mul. */
static void kerna_div(KernaCtx *ctx, KernaTensor *out, const KernaTensor *a, const KernaTensor *b) {
    kerna_binop(ctx, out, a, b, 3);
}

/* row_mean(x): [M, N] -> [M, 1] (mean of each row, double accumulator).
 * col_mean(x): [M, N] -> [1, N] (mean of each column, strided walk). */
static void kerna_row_mean(KernaCtx *ctx, KernaTensor *out, const KernaTensor *a) {
    (void)ctx;
    if (a->rows <= 0 || a->cols <= 0) kerna_fatal("row_mean on an empty tensor");
    if (out->rows != a->rows || out->cols != 1) kerna_fatal("row_mean output shape mismatch");
    int D = a->cols;
    for (int i = 0; i < a->rows; ++i) {
        const float *x = a->d + (size_t)i * (size_t)D;
        double s = 0.0;
        for (int j = 0; j < D; ++j) s += (double)x[j];
        out->d[i] = (float)(s / (double)D);
    }
}

static void kerna_col_mean(KernaCtx *ctx, KernaTensor *out, const KernaTensor *a) {
    (void)ctx;
    if (a->rows <= 0 || a->cols <= 0) kerna_fatal("col_mean on an empty tensor");
    if (out->rows != 1 || out->cols != a->cols) kerna_fatal("col_mean output shape mismatch");
    int R = a->rows, C = a->cols;
    for (int j = 0; j < C; ++j) {
        double s = 0.0;
        for (int i = 0; i < R; ++i) s += (double)a->d[(size_t)i * (size_t)C + (size_t)j];
        out->d[j] = (float)(s / (double)R);
    }
}

/* layernorm(x, eps): per-row (x - mean) / sqrt(var + eps) (population variance,
 * no affine; apply gamma/beta with mul/add outside).  Double accumulators. */
static void kerna_layernorm(KernaCtx *ctx, KernaTensor *out, const KernaTensor *a, float eps) {
    (void)ctx;
    if (a->rows <= 0 || a->cols <= 0) kerna_fatal("layernorm on an empty tensor");
    if (out->rows != a->rows || out->cols != a->cols) kerna_fatal("layernorm output shape mismatch");
    int D = a->cols;
    for (int i = 0; i < a->rows; ++i) {
        const float *x = a->d + (size_t)i * (size_t)D;
        float *y = out->d + (size_t)i * (size_t)D;
        double mean = 0.0;
        for (int j = 0; j < D; ++j) mean += (double)x[j];
        mean /= (double)D;
        double var = 0.0;
        for (int j = 0; j < D; ++j) {
            double d = (double)x[j] - mean;
            var += d * d;
        }
        var /= (double)D;
        double inv = 1.0 / sqrt(var + (double)eps);
        for (int j = 0; j < D; ++j) y[j] = (float)(((double)x[j] - mean) * inv);
    }
}

/* ------------------------------------------------------------------------- */
/* Losses                                                                    */
/* ------------------------------------------------------------------------- */

static void kerna_mse_loss(KernaCtx *ctx, KernaTensor *out, const KernaTensor *a, const KernaTensor *b) {
    (void)ctx;
    double sum = 0.0;
    for (int i = 0; i < a->size; ++i) {
        double diff = (double)a->d[i] - (double)b->d[i];
        sum += diff * diff;
    }
    out->d[0] = (float)(sum / (double)a->size);
}

static void kerna_softmax_row(const float *x, float *p, int D) {
#if KERNA_HAS_AVX512
    if (D >= 16 && kerna_simd_enabled()) {
        kerna_softmax_row_avx512(x, p, D);
        return;
    }
#endif
    kerna_softmax_worker_scalar(x, p, D);
}

static void kerna_cross_entropy(KernaCtx *ctx, KernaTensor *out, const KernaTensor *logits, const KernaTensor *target) {
    int M = logits->rows, C = logits->cols;
    float stack_probs[4096];
    float *probs = (C <= 4096) ? stack_probs
                  : (float *)kerna_arena_alloc(&ctx->arena, (size_t)C * sizeof(float));
    double total = 0.0;
    for (int i = 0; i < M; ++i) {
        const float *x = logits->d + (size_t)i * C;
        const float *t = target->d + (size_t)i * C;
        kerna_softmax_row(x, probs, C);
        double row = 0.0;
        for (int j = 0; j < C; ++j) {
            if (t[j] != 0.0f) row -= (double)t[j] * log((double)probs[j] + 1.0e-30);
        }
        total += row;
    }
    out->d[0] = (float)(total / (double)M);
}

/* ------------------------------------------------------------------------- */
/* Backward kernels (fused static-autodiff primitives)                       */
/* ------------------------------------------------------------------------- */

typedef struct {
    KernaTensor *dA;
    const KernaTensor *dY;
    const KernaTensor *B;
} KernaGradMatAJob;

static void kerna_grad_matmul_a_worker(void *argp, int tid, int nth) {
    KernaGradMatAJob *job = (KernaGradMatAJob *)argp;
    KernaTensor *dA = job->dA;
    const KernaTensor *dY = job->dY;
    const KernaTensor *B = job->B;
    int M = dA->rows, K = dA->cols, N = dY->cols;
    int r0, r1;
    kerna_split_range(M, tid, nth, &r0, &r1);
    for (int i = r0; i < r1; ++i) {
        const float *restrict dy = dY->d + (size_t)i * N;
        float *restrict da = dA->d + (size_t)i * K;
        for (int k = 0; k < K; ++k) {
            const float *restrict br = B->d + (size_t)k * N;
            float acc = 0.0f;
            for (int n = 0; n < N; ++n) acc += dy[n] * br[n];
            da[k] += acc;
        }
    }
}

static void kerna_grad_matmul_a(KernaCtx *ctx, KernaTensor *dA, const KernaTensor *dY, const KernaTensor *B) {
    KernaGradMatAJob job;
    job.dA = dA; job.dY = dY; job.B = B;
    long long work = (long long)dA->rows * dA->cols * dY->cols;
    if (ctx->pool && dA->rows > 1 && work >= kerna_par_min_work()) {
        kerna_pool_run(ctx->pool, kerna_grad_matmul_a_worker, &job);
    } else {
        kerna_grad_matmul_a_worker(&job, 0, 1);
    }
}

typedef struct {
    KernaTensor *dB;
    const KernaTensor *A;
    const KernaTensor *dY;
} KernaGradMatBJob;

static void kerna_grad_matmul_b_worker(void *argp, int tid, int nth) {
    KernaGradMatBJob *job = (KernaGradMatBJob *)argp;
    KernaTensor *dB = job->dB;
    const KernaTensor *A = job->A;
    const KernaTensor *dY = job->dY;
    int K = dB->rows, N = dB->cols, M = A->rows;
    int r0, r1;
    kerna_split_range(K, tid, nth, &r0, &r1);
    for (int k = r0; k < r1; ++k) {
        float *restrict dbr = dB->d + (size_t)k * N;
        for (int i = 0; i < M; ++i) {
            float a = A->d[(size_t)i * K + k];
            const float *restrict dyr = dY->d + (size_t)i * N;
            for (int n = 0; n < N; ++n) dbr[n] += a * dyr[n];
        }
    }
}

static void kerna_grad_matmul_b(KernaCtx *ctx, KernaTensor *dB, const KernaTensor *A, const KernaTensor *dY) {
    KernaGradMatBJob job;
    job.dB = dB; job.A = A; job.dY = dY;
    long long work = (long long)dB->rows * dB->cols * A->rows;
    if (ctx->pool && dB->rows > 1 && work >= kerna_par_min_work()) {
        kerna_pool_run(ctx->pool, kerna_grad_matmul_b_worker, &job);
    } else {
        kerna_grad_matmul_b_worker(&job, 0, 1);
    }
}

/* dA += dY; dB += sign * dY, reducing broadcast dimensions. */
static void kerna_grad_broadcast_both(KernaTensor *dA, KernaTensor *dB,
                                      const KernaTensor *dY,
                                      const KernaTensor *A, const KernaTensor *B,
                                      float sign_b) {
    int R = dY->rows, C = dY->cols;
    for (int i = 0; i < R; ++i) {
        for (int j = 0; j < C; ++j) {
            float y = dY->d[(size_t)i * C + j];
            if (dA) {
                int ai = (A->rows == 1) ? 0 : i;
                int aj = (A->cols == 1) ? 0 : j;
                dA->d[(size_t)ai * A->cols + aj] += y;
            }
            if (dB) {
                int bi = (B->rows == 1) ? 0 : i;
                int bj = (B->cols == 1) ? 0 : j;
                dB->d[(size_t)bi * B->cols + bj] += sign_b * y;
            }
        }
    }
}

static void kerna_grad_add(KernaCtx *ctx, KernaTensor *dA, KernaTensor *dB,
                           const KernaTensor *dY, const KernaTensor *A, const KernaTensor *B) {
    (void)ctx;
    kerna_grad_broadcast_both(dA, dB, dY, A, B, 1.0f);
}

static void kerna_grad_sub(KernaCtx *ctx, KernaTensor *dA, KernaTensor *dB,
                           const KernaTensor *dY, const KernaTensor *A, const KernaTensor *B) {
    (void)ctx;
    kerna_grad_broadcast_both(dA, dB, dY, A, B, -1.0f);
}

static void kerna_grad_mul(KernaCtx *ctx, KernaTensor *dA, KernaTensor *dB,
                           const KernaTensor *dY, const KernaTensor *A, const KernaTensor *B) {
    (void)ctx;
    int R = dY->rows, C = dY->cols;
    for (int i = 0; i < R; ++i) {
        for (int j = 0; j < C; ++j) {
            float y = dY->d[(size_t)i * C + j];
            if (dA) {
                int ai = (A->rows == 1) ? 0 : i;
                int aj = (A->cols == 1) ? 0 : j;
                dA->d[(size_t)ai * A->cols + aj] += y * kerna_bcast_at(B, i, j);
            }
            if (dB) {
                int bi = (B->rows == 1) ? 0 : i;
                int bj = (B->cols == 1) ? 0 : j;
                dB->d[(size_t)bi * B->cols + bj] += y * kerna_bcast_at(A, i, j);
            }
        }
    }
}

static void kerna_grad_relu(KernaTensor *dx, const KernaTensor *dy, const KernaTensor *x) {
    for (int i = 0; i < x->size; ++i) {
        if (x->d[i] > 0.0f) dx->d[i] += dy->d[i];
    }
}

static void kerna_grad_gelu(KernaTensor *dx, const KernaTensor *dy, const KernaTensor *x) {
    for (int i = 0; i < x->size; ++i) {
        float v = x->d[i];
        float cdf = 0.5f * (1.0f + erff(v * KERNA_SQRT1_2));
        float pdf = expf(-0.5f * v * v) * KERNA_INV_SQRT_2PI;
        dx->d[i] += dy->d[i] * (cdf + v * pdf);
    }
}

/* v0.7.0: AVX-512 RMSNorm backward. ms = sum x^2 and dot = sum dy*x are
 * accumulated 16-wide in float FMAs (reduce_add_ps); the scalar fallback keeps
 * the double accumulators (parity < 1e-5). dx += dy*inv - x*coeff runs 16-wide
 * in float. KERNA_SIMD=scalar or D < 16 uses the scalar loop. */
static void kerna_grad_rmsnorm(KernaTensor *dx, const KernaTensor *dy, const KernaTensor *x) {
    int D = x->cols;
#if KERNA_HAS_AVX512
    int use_avx = (D >= 16 && kerna_simd_enabled());
#endif
    for (int i = 0; i < x->rows; ++i) {
        const float *xr = x->d + (size_t)i * D;
        const float *dyr = dy->d + (size_t)i * D;
        float *dxr = dx->d + (size_t)i * D;
        double ms = 0.0, dot = 0.0;
#if KERNA_HAS_AVX512
        if (use_avx) {
            __m512 macc = _mm512_setzero_ps();
            __m512 dacc = _mm512_setzero_ps();
            int j = 0;
            for (; j + 16 <= D; j += 16) {
                __m512 xv = _mm512_loadu_ps(xr + j);
                __m512 dyv = _mm512_loadu_ps(dyr + j);
                macc = _mm512_fmadd_ps(xv, xv, macc);
                dacc = _mm512_fmadd_ps(dyv, xv, dacc);
            }
            ms = (double)_mm512_reduce_add_ps(macc);
            dot = (double)_mm512_reduce_add_ps(dacc);
            for (int t = j; t < D; ++t) {
                ms += (double)xr[t] * (double)xr[t];
                dot += (double)dyr[t] * (double)xr[t];
            }
            __m512 vmean = _mm512_set1_ps((float)ms / (float)D + KERNA_RMS_EPS);
            __m512 vr = _mm512_rsqrt14_ps(vmean);
            __m512 vhalfx = _mm512_mul_ps(_mm512_set1_ps(0.5f), vmean);
            vr = _mm512_mul_ps(vr, _mm512_fnmadd_ps(vhalfx, _mm512_mul_ps(vr, vr), _mm512_set1_ps(1.5f)));
            float invf = _mm512_cvtss_f32(vr);
            float inv2f = invf * invf;
            float coefff = (float)(dot * (double)inv2f * (double)invf / (double)D);
            __m512 vinv = _mm512_set1_ps(invf);
            __m512 vc = _mm512_set1_ps(coefff);
            j = 0;
            for (; j + 16 <= D; j += 16) {
                __m512 xv = _mm512_loadu_ps(xr + j);
                __m512 dyv = _mm512_loadu_ps(dyr + j);
                __m512 dxv = _mm512_loadu_ps(dxr + j);
                __m512 t = _mm512_fmsub_ps(dyv, vinv, _mm512_mul_ps(xv, vc));
                _mm512_storeu_ps(dxr + j, _mm512_add_ps(dxv, t));
            }
            for (int t = j; t < D; ++t) {
                dxr[t] += (float)((double)dyr[t] * (double)invf - (double)xr[t] * (double)coefff);
            }
            continue;
        }
#endif
        for (int j = 0; j < D; ++j) {
            ms += (double)xr[j] * (double)xr[j];
            dot += (double)dyr[j] * (double)xr[j];
        }
        double inv2 = 1.0 / (ms / (double)D + (double)KERNA_RMS_EPS);
        double inv = sqrt(inv2);
        double coeff = dot * inv2 * inv / (double)D;
        for (int j = 0; j < D; ++j) {
            dxr[j] += (float)((double)dyr[j] * inv - (double)xr[j] * coeff);
        }
    }
}

static void kerna_grad_softmax(KernaTensor *dx, const KernaTensor *dy, const KernaTensor *y) {
    int D = y->cols;
    for (int i = 0; i < y->rows; ++i) {
        const float *yr = y->d + (size_t)i * D;
        const float *dyr = dy->d + (size_t)i * D;
        float *dxr = dx->d + (size_t)i * D;
        double dot = 0.0;
        for (int j = 0; j < D; ++j) dot += (double)dyr[j] * (double)yr[j];
        for (int j = 0; j < D; ++j) {
            dxr[j] += (float)((double)yr[j] * ((double)dyr[j] - dot));
        }
    }
}

static void kerna_grad_transpose(KernaTensor *dx, const KernaTensor *dy) {
    int R = dx->rows, C = dx->cols;
    for (int i = 0; i < R; ++i) {
        for (int j = 0; j < C; ++j) {
            dx->d[(size_t)i * C + j] += dy->d[(size_t)j * R + i];
        }
    }
}

static void kerna_grad_scale(KernaTensor *dx, const KernaTensor *dy, float alpha) {
    for (int i = 0; i < dx->size; ++i) dx->d[i] += dy->d[i] * alpha;
}

/* v1.30.0: row / col / reshape reverse rules.  Every update is a scatter-ADD:
 * a tensor read through several views (e.g. the Boundary-Sum gate
 * W1[0,:] + W2[:,-1] tied to the full W1 / W2 matmuls) accumulates every path
 * into the one adjoint slab - automatic weight tying, no manual scatter. */
static void kerna_grad_tensor_row(KernaTensor *dx, const KernaTensor *dy, int32_t i) {
    if (i < 0 || i >= dx->rows) kerna_fatal("tensor_row grad index out of range");
    float *row = dx->d + (size_t)i * (size_t)dx->cols;
    for (int j = 0; j < dx->cols; ++j) row[j] += dy->d[j];
}

static void kerna_grad_tensor_col(KernaTensor *dx, const KernaTensor *dy, int32_t j) {
    if (j < 0 || j >= dx->cols) kerna_fatal("tensor_col grad index out of range");
    for (int i = 0; i < dx->rows; ++i) dx->d[(size_t)i * (size_t)dx->cols + (size_t)j] += dy->d[i];
}

static void kerna_grad_reshape(KernaTensor *dx, const KernaTensor *dy) {
    for (int k = 0; k < dx->size; ++k) dx->d[k] += dy->d[k];
}

/* v1.31.0: slice + P3 tensor math reverse rules.  Every rule accumulates
 * (`+=`) into the source adjoint, so a weight stack read through several
 * per-layer slices collects all layer gradients in its one adjoint slab. */
static void kerna_grad_tensor_slice(KernaTensor *dx, const KernaTensor *dy,
                                    int32_t r0, int32_t r1, int32_t c0, int32_t c1) {
    if (r0 < 0 || c0 < 0 || r1 > dx->rows || c1 > dx->cols || r0 >= r1 || c0 >= c1)
        kerna_fatal("tensor_slice grad range out of bounds");
    if (dy->rows != r1 - r0 || dy->cols != c1 - c0) kerna_fatal("tensor_slice grad shape mismatch");
    for (int i = 0; i < dy->rows; ++i) {
        float *dst = dx->d + (size_t)(r0 + i) * (size_t)dx->cols + (size_t)c0;
        const float *src = dy->d + (size_t)i * (size_t)dy->cols;
        for (int j = 0; j < dy->cols; ++j) dst[j] += src[j];
    }
}

/* d exp(x) / dx = exp(x) = y (the forward result slab). */
static void kerna_grad_exp(KernaTensor *dx, const KernaTensor *dy, const KernaTensor *y) {
    for (int i = 0; i < dx->size; ++i) dx->d[i] += dy->d[i] * y->d[i];
}

/* d log(x) / dx = 1 / x. */
static void kerna_grad_log(KernaTensor *dx, const KernaTensor *dy, const KernaTensor *x) {
    for (int i = 0; i < dx->size; ++i) dx->d[i] += dy->d[i] / x->d[i];
}

/* d(A/B): dA += dY / B, dB -= dY * A / B^2, with broadcast reduction. */
static void kerna_grad_div(KernaCtx *ctx, KernaTensor *dA, KernaTensor *dB,
                           const KernaTensor *dY, const KernaTensor *A, const KernaTensor *B) {
    (void)ctx;
    int R = dY->rows, C = dY->cols;
    for (int i = 0; i < R; ++i) {
        for (int j = 0; j < C; ++j) {
            float y = dY->d[(size_t)i * C + j];
            float av = kerna_bcast_at(A, i, j);
            float bv = kerna_bcast_at(B, i, j);
            if (dA) {
                int ai = (A->rows == 1) ? 0 : i;
                int aj = (A->cols == 1) ? 0 : j;
                dA->d[(size_t)ai * A->cols + aj] += y / bv;
            }
            if (dB) {
                int bi = (B->rows == 1) ? 0 : i;
                int bj = (B->cols == 1) ? 0 : j;
                dB->d[(size_t)bi * B->cols + bj] -= y * av / (bv * bv);
            }
        }
    }
}

/* row_mean reverse: every column of row i receives dy[i] / N. */
static void kerna_grad_row_mean(KernaTensor *dx, const KernaTensor *dy) {
    int D = dx->cols;
    for (int i = 0; i < dx->rows; ++i) {
        float g = dy->d[i] / (float)D;
        float *row = dx->d + (size_t)i * (size_t)D;
        for (int j = 0; j < D; ++j) row[j] += g;
    }
}

/* col_mean reverse: every row of column j receives dy[j] / M. */
static void kerna_grad_col_mean(KernaTensor *dx, const KernaTensor *dy) {
    int R = dx->rows, C = dx->cols;
    for (int j = 0; j < C; ++j) {
        float g = dy->d[j] / (float)R;
        for (int i = 0; i < R; ++i) dx->d[(size_t)i * (size_t)C + (size_t)j] += g;
    }
}

/* layernorm reverse (no affine): with inv = 1/sqrt(var+eps), xhat = x - mean,
 * dx_k += inv*dy_k - inv*sum(dy)/N - inv^3 * xhat_k * sum(dy*xhat)/N. */
static void kerna_grad_layernorm(KernaTensor *dx, const KernaTensor *dy, const KernaTensor *x, float eps) {
    int D = x->cols;
    for (int i = 0; i < x->rows; ++i) {
        const float *xr = x->d + (size_t)i * (size_t)D;
        const float *dyr = dy->d + (size_t)i * (size_t)D;
        float *dxr = dx->d + (size_t)i * (size_t)D;
        double mean = 0.0;
        for (int j = 0; j < D; ++j) mean += (double)xr[j];
        mean /= (double)D;
        double var = 0.0;
        for (int j = 0; j < D; ++j) {
            double d = (double)xr[j] - mean;
            var += d * d;
        }
        var /= (double)D;
        double inv = 1.0 / sqrt(var + (double)eps);
        double sum_dy = 0.0, sum_dy_x = 0.0;
        for (int j = 0; j < D; ++j) {
            double xhat = (double)xr[j] - mean;
            sum_dy += (double)dyr[j];
            sum_dy_x += (double)dyr[j] * xhat;
        }
        double c1 = inv * sum_dy / (double)D;
        double c2 = inv * inv * inv * sum_dy_x / (double)D;
        for (int j = 0; j < D; ++j) {
            double xhat = (double)xr[j] - mean;
            dxr[j] += (float)((double)dyr[j] * inv - c1 - xhat * c2);
        }
    }
}

static void kerna_grad_mse(KernaTensor *da, KernaTensor *db,
                           const KernaTensor *dy, const KernaTensor *a, const KernaTensor *b) {
    float g = dy->d[0] * (2.0f / (float)a->size);
    for (int i = 0; i < a->size; ++i) {
        float diff = (a->d[i] - b->d[i]) * g;
        if (da) da->d[i] += diff;
        if (db) db->d[i] -= diff;
    }
}

static void kerna_grad_cross_entropy(KernaCtx *ctx, KernaTensor *dlogits, KernaTensor *dtarget,
                                     const KernaTensor *dy,
                                     const KernaTensor *logits, const KernaTensor *target) {
    int M = logits->rows, C = logits->cols;
    float stack_probs[4096];
    float *probs = (C <= 4096) ? stack_probs
                  : (float *)kerna_arena_alloc(&ctx->arena, (size_t)C * sizeof(float));
    float dl = dy->d[0] / (float)M;
    for (int i = 0; i < M; ++i) {
        const float *x = logits->d + (size_t)i * C;
        const float *t = target->d + (size_t)i * C;
        kerna_softmax_row(x, probs, C);
        float mx = x[0];
        for (int j = 1; j < C; ++j) if (x[j] > mx) mx = x[j];
        double sum_exp = 0.0, sum_t = 0.0;
        for (int j = 0; j < C; ++j) {
            sum_exp += (double)expf(x[j] - mx);
            sum_t += (double)t[j];
        }
        float logsum = mx + logf((float)sum_exp);
        for (int j = 0; j < C; ++j) {
            if (dlogits) dlogits->d[(size_t)i * C + j] += dl * ((float)sum_t * probs[j] - t[j]);
            if (dtarget) dtarget->d[(size_t)i * C + j] += dl * (logsum - x[j]);
        }
    }
}

/* ------------------------------------------------------------------------- */
/* Optimizers                                                                */
/* ------------------------------------------------------------------------- */

typedef struct {
    const float *param;
    float *m;
    float *v;
    int size;
} KernaAdamSlot;

typedef struct {
    KernaAdamSlot slots[512];
    int count;
} KernaAdamRegistry;

static KernaAdamRegistry g_kerna_adam = { { {0, 0, 0, 0} }, 0 };

static int kerna_adamw_bind_impl(const KernaTensor *t) {
    if (!t || !t->d) return -1;
    for (int i = 0; i < g_kerna_adam.count; ++i) {
        if (g_kerna_adam.slots[i].param == t->d) return i;
    }
    if (g_kerna_adam.count >= 512) kerna_fatal("too many AdamW parameter tensors (max 512)");
    int idx = g_kerna_adam.count++;
    KernaAdamSlot *s = &g_kerna_adam.slots[idx];
    s->param = t->d;
    s->size = t->size;
    s->m = (float *)calloc((size_t)t->size, sizeof(float));
    s->v = (float *)calloc((size_t)t->size, sizeof(float));
    if (!s->m || !s->v) kerna_fatal("could not allocate AdamW state");
    return idx;
}

static void kerna_adamw_cleanup_all(void) {
    for (int i = 0; i < g_kerna_adam.count; ++i) {
        free(g_kerna_adam.slots[i].m);
        free(g_kerna_adam.slots[i].v);
        g_kerna_adam.slots[i].m = NULL;
        g_kerna_adam.slots[i].v = NULL;
    }
    g_kerna_adam.count = 0;
}

static void kerna_adamw_bind(KernaCtx *ctx, const KernaTensor *t) {
    (void)ctx;
    (void)kerna_adamw_bind_impl(t);
}

static void kerna_adamw(KernaCtx *ctx, KernaTensor *w, const KernaTensor *g,
                        float lr, float beta1, float beta2, float eps,
                        float wd, int32_t step) {
    (void)ctx;
    int idx = kerna_adamw_bind_impl(w);
    if (idx < 0) kerna_fatal("invalid AdamW parameter");
    KernaAdamSlot *s = &g_kerna_adam.slots[idx];
    if (s->size != w->size) kerna_fatal("AdamW parameter size changed");
    float bc1 = 1.0f - powf(beta1, (float)step);
    float bc2 = 1.0f - powf(beta2, (float)step);
    float inv_bc1 = 1.0f / bc1;
    float inv_bc2 = 1.0f / bc2;
    float one_m_b1 = 1.0f - beta1;
    float one_m_b2 = 1.0f - beta2;
    float decay = 1.0f - lr * wd;
    int n = w->size;
    float *restrict p = w->d;
    const float *restrict gr = g->d;
    float *restrict m = s->m;
    float *restrict v = s->v;
    for (int i = 0; i < n; ++i) {
        float gi = gr[i];
        float mi = beta1 * m[i] + one_m_b1 * gi;
        float vi = beta2 * v[i] + one_m_b2 * gi * gi;
        m[i] = mi;
        v[i] = vi;
        float mhat = mi * inv_bc1;
        float vhat = vi * inv_bc2;
        p[i] = p[i] * decay - lr * mhat / (sqrtf(vhat) + eps);
    }
}

static void kerna_sgd(KernaCtx *ctx, KernaTensor *w, const KernaTensor *g, float lr) {
    (void)ctx;
    for (int i = 0; i < w->size; ++i) w->d[i] -= lr * g->d[i];
}

/* ------------------------------------------------------------------------- */
/* v0.2 primitives: SwiGLU, RoPE, Engram n-gram memory, INT8 PTQ evaluation    */
/* ------------------------------------------------------------------------- */

/* Bit-level finiteness test: immune to -ffast-math NaN/Inf assumption folds. */
static inline bool kerna_float_bits_finite(float v) {
    uint32_t b;
    memcpy(&b, &v, sizeof(b));
    return ((b >> 23) & 0xFFu) != 0xFFu;
}

static bool kerna_isfinite(double v) {
    float f = (float)v;
    return kerna_float_bits_finite(f);
}

static float kerna_tensor_max_abs(const KernaTensor *t) {
    float m = 0.0f;
    for (int i = 0; i < t->size; ++i) {
        float v = t->d[i];
        uint32_t b;
        memcpy(&b, &v, sizeof(b));
        b &= 0x7FFFFFFFu;
        float a;
        memcpy(&a, &b, sizeof(a));
        if (a > m) m = a;
    }
    return m;
}

static bool kerna_tensor_finite(const KernaTensor *t) {
    for (int i = 0; i < t->size; ++i) {
        if (!kerna_float_bits_finite(t->d[i])) return false;
    }
    return true;
}

static void kerna_tensor_set(KernaTensor *t, int32_t idx, float v) {
    if (idx < 0 || idx >= t->size) kerna_fatal("tensor_set index out of bounds");
    t->d[idx] = v;
}

/* v0.7.0 builtins: sigmoid / SiLU backward (accumulating into dx). */
static void kerna_grad_sigmoid(KernaTensor *dx, const KernaTensor *dy, const KernaTensor *x) {
    int n = x->size;
    int i = 0;
#if KERNA_HAS_AVX512
    if (kerna_simd_enabled()) {
        const __m512 one = _mm512_set1_ps(1.0f);
        for (; i + 16 <= n; i += 16) {
            __m512 xv = _mm512_loadu_ps(x->d + i);
            __m512 s = kerna_sigmoid512(xv);
            __m512 g = _mm512_mul_ps(s, _mm512_sub_ps(one, s));
            _mm512_storeu_ps(dx->d + i,
                _mm512_fmadd_ps(_mm512_loadu_ps(dy->d + i), g, _mm512_loadu_ps(dx->d + i)));
        }
    }
#endif
    for (; i < n; ++i) {
        float s = kerna_sigmoidf(x->d[i]);
        dx->d[i] += dy->d[i] * (s * (1.0f - s));
    }
}

static void kerna_grad_silu(KernaTensor *dx, const KernaTensor *dy, const KernaTensor *x) {
    int n = x->size;
    int i = 0;
#if KERNA_HAS_AVX512
    if (kerna_simd_enabled()) {
        const __m512 one = _mm512_set1_ps(1.0f);
        for (; i + 16 <= n; i += 16) {
            __m512 xv = _mm512_loadu_ps(x->d + i);
            __m512 s = kerna_sigmoid512(xv);
            __m512 silu = _mm512_mul_ps(xv, s);
            __m512 ds = _mm512_fmadd_ps(silu, _mm512_sub_ps(one, s), s);
            _mm512_storeu_ps(dx->d + i,
                _mm512_fmadd_ps(_mm512_loadu_ps(dy->d + i), ds, _mm512_loadu_ps(dx->d + i)));
        }
    }
#endif
    for (; i < n; ++i) {
        float xv = x->d[i];
        float s = kerna_sigmoidf(xv);
        float silu = xv * s;
        dx->d[i] += dy->d[i] * (s + silu * (1.0f - s));
    }
}

/* SwiGLU forward (grad-plan form): gate = x@wg, up = x@wu, out = silu(gate)*up.
 * v0.7.0: the elementwise silu(gate)*up runs 16-wide with kerna_silu512. */
static void kerna_swiglu_fwd(KernaCtx *ctx, KernaTensor *out, KernaTensor *gate, KernaTensor *up,
                             const KernaTensor *x, const KernaTensor *wg, const KernaTensor *wu) {
    kerna_matmul(ctx, gate, x, wg);
    kerna_matmul(ctx, up, x, wu);
    int n = out->size;
    const float *restrict g = gate->d;
    const float *restrict u = up->d;
    float *restrict o = out->d;
    int i = 0;
#if KERNA_HAS_AVX512
    if (kerna_simd_enabled()) {
        for (; i + 16 <= n; i += 16) {
            __m512 gv = _mm512_loadu_ps(g + i);
            __m512 uv = _mm512_loadu_ps(u + i);
            _mm512_storeu_ps(o + i, _mm512_mul_ps(kerna_silu512(gv), uv));
        }
    }
#endif
    for (; i < n; ++i) {
        float gv = g[i];
        o[i] = (gv * kerna_sigmoidf(gv)) * u[i];
    }
}

/* SwiGLU forward-only (no workspace): fused gate/up dot products per output.
 * v0.7.0: when SIMD is on, each row computes 16 output columns at a time:
 * two zmm accumulators sweep k (row-major WG/WU loads are contiguous in j)
 * and silu512(ag)*au closes the block; scalar tail for N % 16 != 0. */
typedef struct {
    KernaTensor *out;
    const KernaTensor *x;
    const KernaTensor *wg;
    const KernaTensor *wu;
} KernaSwiGLUJob;

static void kerna_swiglu_worker(void *argp, int tid, int nth) {
    KernaSwiGLUJob *job = (KernaSwiGLUJob *)argp;
    KernaTensor *O = job->out;
    const KernaTensor *X = job->x;
    const KernaTensor *WG = job->wg;
    const KernaTensor *WU = job->wu;
    int M = O->rows, N = O->cols, K = X->cols;
    int r0, r1;
    kerna_split_range(M, tid, nth, &r0, &r1);
    for (int i = r0; i < r1; ++i) {
        const float *restrict xr = X->d + (size_t)i * K;
        float *restrict orow = O->d + (size_t)i * N;
        int j = 0;
#if KERNA_HAS_AVX512
        if (kerna_simd_enabled()) {
            for (; j + 16 <= N; j += 16) {
                __m512 ag = _mm512_setzero_ps();
                __m512 au = _mm512_setzero_ps();
                for (int k = 0; k < K; ++k) {
                    __m512 xv = _mm512_set1_ps(xr[k]);
                    ag = _mm512_fmadd_ps(xv, _mm512_loadu_ps(WG->d + (size_t)k * N + j), ag);
                    au = _mm512_fmadd_ps(xv, _mm512_loadu_ps(WU->d + (size_t)k * N + j), au);
                }
                _mm512_storeu_ps(orow + j, _mm512_mul_ps(kerna_silu512(ag), au));
            }
        }
#endif
        for (; j < N; ++j) {
            float ag = 0.0f, au = 0.0f;
            for (int k = 0; k < K; ++k) {
                float xv = xr[k];
                ag += xv * WG->d[(size_t)k * N + j];
                au += xv * WU->d[(size_t)k * N + j];
            }
            orow[j] = (ag * kerna_sigmoidf(ag)) * au;
        }
    }
}

static void kerna_swiglu(KernaCtx *ctx, KernaTensor *out, const KernaTensor *x,
                         const KernaTensor *wg, const KernaTensor *wu) {
    KernaSwiGLUJob job;
    job.out = out; job.x = x; job.wg = wg; job.wu = wu;
    long long work = (long long)out->rows * out->cols * x->cols;
    if (ctx->pool && out->rows > 1 && work >= kerna_par_min_work()) {
        kerna_pool_run(ctx->pool, kerna_swiglu_worker, &job);
    } else {
        kerna_swiglu_worker(&job, 0, 1);
    }
}

/* SwiGLU backward (accumulating into dx, dWg, dWu).
 * out = silu(g)*u, g = x@Wg, u = x@Wu
 *   dg = dout * u * silu'(g),  du = dout * silu(g)
 *   dx += dg @ Wg^T + du @ Wu^T
 *   dWg += x^T @ dg,  dWu += x^T @ du
 * v0.7.0: AVX-512 dg/du elementwise (kerna_sigmoid512), 16-wide dx dots and
 * 16-wide dWg/dWu rank-1 updates (scalar tail for N % 16 != 0).
 *
 * v0.8.0: row-blocked parallel backward + AVX-512.
 *   - The M rows are split across the pool threads ([r0,r1) per thread);
 *     every dx row is written only by its owning thread.
 *   - Each thread walks its rows in groups of `rg` rows (8 for the usual
 *     D=64 -> FF=128 shape; rg shrinks so rg*N <= 4096): dg/du for the
 *     whole group live in a thread-private [rg,N] scratch pair, so each
 *     Wg/Wu row and each thread-private dWg/dWu partial panel is streamed
 *     once per `rg` rows instead of once per row.
 *   - dWg/dWu partials accumulate into per-thread [K,N] panels (disjoint
 *     writers -> zero race conditions). After a spin-then-sleep barrier the
 *     panels are reduced in parallel over disjoint slices straight into the
 *     caller's dWg/dWu (which are accumulated into, never reset).
 *   - nth == 1 (no pool, small shapes, KERNA_NO_PTHREAD) accumulates
 *     directly into dWg/dWu with the same rg blocking.
 *   - KERNA_SIMD=scalar runs the same blocking with scalar loops; every
 *     AVX-512 path keeps the scalar tail for N % 16 != 0. Each thread
 *     accumulates in row order, so the only difference vs the v0.7.0
 *     serial kernel is the association of the final partial-sum reduction
 *     (~1 ulp; parity checked < 1e-5 in tests/test_v8_ops.krn). */

#ifndef KERNA_V8_RG
#define KERNA_V8_RG 8
#endif
#ifndef KERNA_V8_GROUP_MAX_FLOATS
#define KERNA_V8_GROUP_MAX_FLOATS 4096
#endif

typedef struct {
    KernaTensor *dx, *dWg, *dWu;
    const KernaTensor *dout, *x, *wg, *wu, *gate, *up;
    float *scratch;   /* [nth] * stride floats (thread-private group + dW panels) */
    size_t stride;    /* 2*rg*N + (nth>1 ? 2*K*N : 0) floats per thread */
    int M, K, N, rg, nth, spin_limit;
    int arrive, ready, sleepers;   /* one-shot barrier state */
} KernaSwiGLUGradJob;

static float *g_kerna_v8_grad_scratch = NULL;
static size_t g_kerna_v8_grad_scratch_cap = 0;

static void kerna_v8_cleanup_all(void) {
    free(g_kerna_v8_grad_scratch);
    g_kerna_v8_grad_scratch = NULL;
    g_kerna_v8_grad_scratch_cap = 0;
}

static long long kerna_v8_grad_min_work(void) {
    static long long cached = -1;
    if (cached < 0) {
        const char *env = getenv("KERNA_V8_GRAD_MIN_WORK");
        cached = (env && *env) ? atoll(env) : 200000LL;
        if (cached < 1) cached = 1;
    }
    return cached;
}

#ifndef KERNA_NO_PTHREAD
static pthread_mutex_t g_kerna_v8_bmu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t g_kerna_v8_bcv = PTHREAD_COND_INITIALIZER;
#endif

/* One-shot barrier for the dW reduce phase (spin then sleep, same scheme as
 * kerna_gemm512_barrier). Only reached when nth > 1 (i.e. with a pool). */
static void kerna_swiglu_grad_barrier(KernaSwiGLUGradJob *j) {
    if (j->nth <= 1) return;
#ifndef KERNA_NO_PTHREAD
    int done = __atomic_add_fetch(&j->arrive, 1, __ATOMIC_ACQ_REL);
    if (done >= j->nth) {
        __atomic_store_n(&j->ready, 1, __ATOMIC_RELEASE);
        __atomic_thread_fence(__ATOMIC_SEQ_CST);   /* v0.8.0: StoreLoad (Dekker) fence */
        if (__atomic_load_n(&j->sleepers, __ATOMIC_ACQUIRE) > 0) {
            pthread_mutex_lock(&g_kerna_v8_bmu);
            pthread_cond_broadcast(&g_kerna_v8_bcv);
            pthread_mutex_unlock(&g_kerna_v8_bmu);
        }
        return;
    }
    int spins = 0;
    while (!__atomic_load_n(&j->ready, __ATOMIC_ACQUIRE)) {
        if (spins < j->spin_limit) {
            kerna_cpu_pause();
            ++spins;
            continue;
        }
        pthread_mutex_lock(&g_kerna_v8_bmu);
        __atomic_fetch_add(&j->sleepers, 1, __ATOMIC_SEQ_CST);
        while (!__atomic_load_n(&j->ready, __ATOMIC_ACQUIRE)) {
            pthread_cond_wait(&g_kerna_v8_bcv, &g_kerna_v8_bmu);
        }
        __atomic_fetch_sub(&j->sleepers, 1, __ATOMIC_RELAXED);
        pthread_mutex_unlock(&g_kerna_v8_bmu);
        break;
    }
#endif
}

static void kerna_grad_swiglu_worker(void *argp, int tid, int nth) {
    KernaSwiGLUGradJob *j = (KernaSwiGLUGradJob *)argp;
    const int M = j->M, K = j->K, N = j->N, rg = j->rg;
    const int parallel = (nth > 1);
    int r0, r1;
    kerna_split_range(M, tid, nth, &r0, &r1);
    float *base = parallel ? (j->scratch + (size_t)tid * j->stride) : j->scratch;
    float *dg = base;                                   /* [rg][N] private */
    float *du = base + (size_t)rg * N;                  /* [rg][N] private */
    float *pwg = parallel ? (base + (size_t)2 * rg * N) : j->dWg->d;
    float *pwu = parallel ? (pwg + (size_t)K * N) : j->dWu->d;
#if KERNA_HAS_AVX512
    const int use_avx = (N >= 16 && kerna_simd_enabled());
#endif
    if (r0 >= r1) {
        if (parallel) memset(pwg, 0, (size_t)2 * K * N * sizeof(float));
    }
    int first_group = 1;
    for (int i0 = r0; i0 < r1; i0 += rg) {
        int nr = r1 - i0;
        if (nr > rg) nr = rg;
        /* stage A: dg/du for the whole row group (private scratch) */
        for (int rr = 0; rr < nr; ++rr) {
            int i = i0 + rr;
            const float *gr = j->gate->d + (size_t)i * N;
            const float *ur = j->up->d + (size_t)i * N;
            const float *dr = j->dout->d + (size_t)i * N;
            float *dgr = dg + (size_t)rr * N;
            float *dur = du + (size_t)rr * N;
            int jj = 0;
#if KERNA_HAS_AVX512
            if (use_avx) {
                const __m512 one = _mm512_set1_ps(1.0f);
                for (; jj + 16 <= N; jj += 16) {
                    __m512 g = _mm512_loadu_ps(gr + jj);
                    __m512 u = _mm512_loadu_ps(ur + jj);
                    __m512 d = _mm512_loadu_ps(dr + jj);
                    __m512 sg = kerna_sigmoid512(g);
                    __m512 silu = _mm512_mul_ps(g, sg);
                    __m512 dsilu = _mm512_fmadd_ps(silu, _mm512_sub_ps(one, sg), sg);
                    _mm512_storeu_ps(dgr + jj, _mm512_mul_ps(_mm512_mul_ps(d, u), dsilu));
                    _mm512_storeu_ps(dur + jj, _mm512_mul_ps(d, silu));
                }
            }
#endif
            for (; jj < N; ++jj) {
                float g = gr[jj];
                float sg = kerna_sigmoidf(g);
                float silu = g * sg;
                float dsilu = sg + silu * (1.0f - sg);
                dgr[jj] = dr[jj] * ur[jj] * dsilu;
                dur[jj] = dr[jj] * silu;
            }
        }
        /* stage B: dx rows. jj-block outer, row-group inner: each 16-wide
         * Wg/Wu block is loaded once and FMA'd against all nr rows. */
#if KERNA_HAS_AVX512
        if (use_avx) {
            /* nr <= KERNA_V8_RG (default 8): fixed register accumulators so
             * the 16-wide Wg/Wu block is loaded once per row group. */
            for (int k = 0; k < K; ++k) {
                const float *wgr = j->wg->d + (size_t)k * N;
                const float *wur = j->wu->d + (size_t)k * N;
                __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps();
                __m512 a2 = _mm512_setzero_ps(), a3 = _mm512_setzero_ps();
                __m512 a4 = _mm512_setzero_ps(), a5 = _mm512_setzero_ps();
                __m512 a6 = _mm512_setzero_ps(), a7 = _mm512_setzero_ps();
                int jj = 0;
                for (; jj + 16 <= N; jj += 16) {
                    __m512 wvg = _mm512_loadu_ps(wgr + jj);
                    __m512 wvu = _mm512_loadu_ps(wur + jj);
#define KERNA_V8_DX_ACC(r_) do { if (nr > (r_)) { \
                    a##r_ = _mm512_fmadd_ps(_mm512_loadu_ps(dg + (size_t)(r_) * N + jj), wvg, a##r_); \
                    a##r_ = _mm512_fmadd_ps(_mm512_loadu_ps(du + (size_t)(r_) * N + jj), wvu, a##r_); \
                } } while (0)
                    KERNA_V8_DX_ACC(0); KERNA_V8_DX_ACC(1); KERNA_V8_DX_ACC(2); KERNA_V8_DX_ACC(3);
                    KERNA_V8_DX_ACC(4); KERNA_V8_DX_ACC(5); KERNA_V8_DX_ACC(6); KERNA_V8_DX_ACC(7);
#undef KERNA_V8_DX_ACC
                }
#define KERNA_V8_DX_REDUCE(r_) do { if (nr > (r_)) { \
                    float accf = _mm512_reduce_add_ps(a##r_); \
                    for (int jt = jj; jt < N; ++jt) \
                        accf += dg[(size_t)(r_) * N + jt] * wgr[jt] + du[(size_t)(r_) * N + jt] * wur[jt]; \
                    j->dx->d[(size_t)(i0 + (r_)) * K + k] += accf; \
                } } while (0)
                KERNA_V8_DX_REDUCE(0); KERNA_V8_DX_REDUCE(1); KERNA_V8_DX_REDUCE(2); KERNA_V8_DX_REDUCE(3);
                KERNA_V8_DX_REDUCE(4); KERNA_V8_DX_REDUCE(5); KERNA_V8_DX_REDUCE(6); KERNA_V8_DX_REDUCE(7);
#undef KERNA_V8_DX_REDUCE
            }
        } else
#endif
        {
            for (int k = 0; k < K; ++k) {
                const float *wgr = j->wg->d + (size_t)k * N;
                const float *wur = j->wu->d + (size_t)k * N;
                for (int rr = 0; rr < nr; ++rr) {
                    const float *dgr = dg + (size_t)rr * N;
                    const float *dur = du + (size_t)rr * N;
                    float accf = 0.0f;
                    for (int jj = 0; jj < N; ++jj) accf += dgr[jj] * wgr[jj] + dur[jj] * wur[jj];
                    j->dx->d[(size_t)(i0 + rr) * K + k] += accf;
                }
            }
        }
        /* stage C: thread-private dWg/dWu partials. jj-block outer, row-group
         * inner: each partial panel block is loaded/stored once per group.
         * The first row of the first group (parallel mode) initializes the
         * partial with a store instead of adding. */
        int init_row = (first_group && parallel) ? 1 : 0;
#if KERNA_HAS_AVX512
        if (use_avx) {
            for (int k = 0; k < K; ++k) {
                float *pwgr = pwg + (size_t)k * N;
                float *pwur = pwu + (size_t)k * N;
                int jj = 0;
                for (; jj + 16 <= N; jj += 16) {
                    __m512 gacc, uacc;
                    int rr = 0;
                    if (init_row) {
                        __m512 xv = _mm512_set1_ps(j->x->d[(size_t)i0 * K + k]);
                        gacc = _mm512_mul_ps(xv, _mm512_loadu_ps(dg + jj));
                        uacc = _mm512_mul_ps(xv, _mm512_loadu_ps(du + jj));
                        rr = 1;
                    } else {
                        gacc = _mm512_loadu_ps(pwgr + jj);
                        uacc = _mm512_loadu_ps(pwur + jj);
                    }
                    for (; rr < nr; ++rr) {
                        __m512 xv = _mm512_set1_ps(j->x->d[(size_t)(i0 + rr) * K + k]);
                        gacc = _mm512_fmadd_ps(xv, _mm512_loadu_ps(dg + (size_t)rr * N + jj), gacc);
                        uacc = _mm512_fmadd_ps(xv, _mm512_loadu_ps(du + (size_t)rr * N + jj), uacc);
                    }
                    _mm512_storeu_ps(pwgr + jj, gacc);
                    _mm512_storeu_ps(pwur + jj, uacc);
                }
                for (; jj < N; ++jj) {
                    float gacc, uacc;
                    int rr = 0;
                    if (init_row) {
                        float xv = j->x->d[(size_t)i0 * K + k];
                        gacc = xv * dg[jj];
                        uacc = xv * du[jj];
                        rr = 1;
                    } else {
                        gacc = pwgr[jj];
                        uacc = pwur[jj];
                    }
                    for (; rr < nr; ++rr) {
                        float xv = j->x->d[(size_t)(i0 + rr) * K + k];
                        gacc += xv * dg[(size_t)rr * N + jj];
                        uacc += xv * du[(size_t)rr * N + jj];
                    }
                    pwgr[jj] = gacc;
                    pwur[jj] = uacc;
                }
            }
        } else
#endif
        {
            for (int k = 0; k < K; ++k) {
                float *pwgr = pwg + (size_t)k * N;
                float *pwur = pwu + (size_t)k * N;
                int rr = 0;
                if (init_row) {
                    float xv = j->x->d[(size_t)i0 * K + k];
                    for (int jj = 0; jj < N; ++jj) {
                        pwgr[jj] = xv * dg[jj];
                        pwur[jj] = xv * du[jj];
                    }
                    rr = 1;
                }
                for (; rr < nr; ++rr) {
                    float xv = j->x->d[(size_t)(i0 + rr) * K + k];
                    const float *dgr = dg + (size_t)rr * N;
                    const float *dur = du + (size_t)rr * N;
                    for (int jj = 0; jj < N; ++jj) {
                        pwgr[jj] += xv * dgr[jj];
                        pwur[jj] += xv * dur[jj];
                    }
                }
            }
        }
        first_group = 0;
    }
    if (parallel) {
        kerna_swiglu_grad_barrier(j);
        /* parallel reduce of the nth partial panels into dWg/dWu: disjoint
         * flat slices, scalar tail for K*N % 16 != 0. */
        size_t total = (size_t)K * (size_t)N;
        for (int arr = 0; arr < 2; ++arr) {
            float *dst = (arr == 0) ? j->dWg->d : j->dWu->d;
            size_t off = (arr == 0) ? 0 : total;
            int s, e;
            kerna_split_range((int)total, tid, nth, &s, &e);
            size_t idx = (size_t)s, idxe = (size_t)e;
#if KERNA_HAS_AVX512
            if (kerna_simd_enabled()) {
                for (; idx + 16 <= idxe; idx += 16) {
                    __m512 acc = _mm512_loadu_ps(dst + idx);
                    for (int t = 0; t < nth; ++t) {
                        const float *p = j->scratch + (size_t)t * j->stride +
                                         (size_t)2 * rg * N + off + idx;
                        acc = _mm512_add_ps(acc, _mm512_loadu_ps(p));
                    }
                    _mm512_storeu_ps(dst + idx, acc);
                }
            }
#endif
            for (; idx < idxe; ++idx) {
                float acc = dst[idx];
                for (int t = 0; t < nth; ++t) {
                    acc += j->scratch[(size_t)t * j->stride + (size_t)2 * rg * N + off + idx];
                }
                dst[idx] = acc;
            }
        }
    }
}

static void kerna_grad_swiglu(KernaCtx *ctx, KernaTensor *dx, KernaTensor *dWg, KernaTensor *dWu,
                              const KernaTensor *dout, const KernaTensor *x,
                              const KernaTensor *wg, const KernaTensor *wu,
                              const KernaTensor *gate, const KernaTensor *up) {
    int M = x->rows, K = x->cols, N = gate->cols;
    if (N > 4096) kerna_fatal("swiglu gradient: hidden dim > 4096 unsupported");
    int rg = KERNA_V8_RG;
    if (rg > 8) rg = 8;   /* fixed 8-accumulator AVX-512 row-group path */
    if (rg * N > KERNA_V8_GROUP_MAX_FLOATS) rg = KERNA_V8_GROUP_MAX_FLOATS / N;
    if (rg < 1) rg = 1;
    int nth = 1;
    long long work = (long long)M * (long long)K * (long long)N;
    if (ctx && ctx->pool && M > 1 && work >= kerna_v8_grad_min_work()) {
        nth = ctx->threads;
        if (nth > KERNA_MAX_THREADS) nth = KERNA_MAX_THREADS;
        if (nth > M) nth = M;
        if (nth < 1) nth = 1;
    }
    KernaSwiGLUGradJob job;
    job.dx = dx; job.dWg = dWg; job.dWu = dWu;
    job.dout = dout; job.x = x; job.wg = wg; job.wu = wu; job.gate = gate; job.up = up;
    job.M = M; job.K = K; job.N = N; job.rg = rg; job.nth = nth;
    job.arrive = 0; job.ready = 0; job.sleepers = 0;
#ifndef KERNA_NO_PTHREAD
    job.spin_limit = kerna_pool_spin_limit();
#else
    job.spin_limit = 0;
#endif
    size_t per_thread = (size_t)2 * (size_t)rg * (size_t)N +
                        (nth > 1 ? (size_t)2 * (size_t)K * (size_t)N : 0);
    size_t need = (size_t)nth * per_thread;
    if (need > g_kerna_v8_grad_scratch_cap) {
        float *p = (float *)realloc(g_kerna_v8_grad_scratch, need * sizeof(float));
        if (!p) kerna_fatal("could not allocate SwiGLU gradient scratch");
        g_kerna_v8_grad_scratch = p;
        g_kerna_v8_grad_scratch_cap = need;
    }
    job.scratch = g_kerna_v8_grad_scratch;
    job.stride = per_thread;
    if (nth > 1) kerna_pool_run(ctx->pool, kerna_grad_swiglu_worker, &job);
    else kerna_grad_swiglu_worker(&job, 0, 1);
}

/* RoPE (interleaved pairs) over rank-2 [rows, dim]; positions = row % period.
 * v0.5.0: row-parallel (each row is independent; the per-row double-precision
 * rotation math is unchanged, so results are bit-identical to v0.4.0).
 * v0.6.0: precomputed cos/sin cache keyed by (period, D) -- zero sin/cos
 * calls in the hot loop -- plus an AVX-512 vectorized rotation (8 pairs per
 * zmm: 2 permutes + 1 FMA from precomputed fc/fs tables). The scalar fallback
 * uses the same cached tables.
 * v1.1.0: 4-slot (period, D) table cache so a model can mix full-width rope()
 * with per-head flash attention (head dim dh < D) without rebuilding tables
 * on every call. */
typedef struct {
    int period, D;
    size_t cap;      /* floats per table */
    float *fc;       /* forward: [c, s] per pair */
    float *fs;       /* forward: [-s, c] per pair */
    float *bc;       /* backward: [c, -s] per pair */
    float *bs;       /* backward: [s, c] per pair */
} KernaRopeCache;

#define KERNA_ROPE_SLOTS 4
static KernaRopeCache g_kerna_rope_cache[KERNA_ROPE_SLOTS];
static int g_kerna_rope_next = 0;

static void kerna_v6_cleanup_all(void) {
    for (int i = 0; i < KERNA_ROPE_SLOTS; ++i) {
        free(g_kerna_rope_cache[i].fc);
        free(g_kerna_rope_cache[i].fs);
        free(g_kerna_rope_cache[i].bc);
        free(g_kerna_rope_cache[i].bs);
        memset(&g_kerna_rope_cache[i], 0, sizeof(g_kerna_rope_cache[i]));
    }
    g_kerna_rope_next = 0;
}

static KernaRopeCache *kerna_rope_get_table(int period, int D) {
    KernaRopeCache *c = NULL;
    for (int i = 0; i < KERNA_ROPE_SLOTS; ++i) {
        KernaRopeCache *s = &g_kerna_rope_cache[i];
        if (s->cap && s->period == period && s->D == D) return s;
    }
    for (int i = 0; i < KERNA_ROPE_SLOTS; ++i) {
        KernaRopeCache *s = &g_kerna_rope_cache[i];
        if (!s->cap) { c = s; break; }
    }
    if (!c) {
        c = &g_kerna_rope_cache[g_kerna_rope_next % KERNA_ROPE_SLOTS];
        g_kerna_rope_next++;
    }
    size_t need = (size_t)period * (size_t)D;
    if (need > c->cap) {
        float *fcn = (float *)realloc(c->fc, need * sizeof(float));
        if (!fcn) kerna_fatal("could not allocate RoPE cos/sin cache");
        c->fc = fcn;
        float *fsn = (float *)realloc(c->fs, need * sizeof(float));
        if (!fsn) kerna_fatal("could not allocate RoPE cos/sin cache");
        c->fs = fsn;
        float *bcn = (float *)realloc(c->bc, need * sizeof(float));
        if (!bcn) kerna_fatal("could not allocate RoPE cos/sin cache");
        c->bc = bcn;
        float *bsn = (float *)realloc(c->bs, need * sizeof(float));
        if (!bsn) kerna_fatal("could not allocate RoPE cos/sin cache");
        c->bs = bsn;
        c->cap = need;
        c->period = 0;
        c->D = 0;
    }
    double factor = exp(-2.0 * log(10000.0) / (double)D);
    int half = D / 2;
    for (int pos = 0; pos < period; ++pos) {
        double invf = 1.0;
        float *fcp = c->fc + (size_t)pos * D;
        float *fsp = c->fs + (size_t)pos * D;
        float *bcp = c->bc + (size_t)pos * D;
        float *bsp = c->bs + (size_t)pos * D;
        for (int p = 0; p < half; ++p) {
            double theta = (double)pos * invf;
            float cv = (float)cos(theta), sv = (float)sin(theta);
            fcp[2 * p] = cv;      fcp[2 * p + 1] = sv;
            fsp[2 * p] = -sv;     fsp[2 * p + 1] = cv;
            bcp[2 * p] = cv;      bcp[2 * p + 1] = -sv;
            bsp[2 * p] = sv;      bsp[2 * p + 1] = cv;
            invf *= factor;
        }
    }
    c->period = period;
    c->D = D;
    return c;
}

typedef struct {
    KernaTensor *out;
    const KernaTensor *x;
    int period;
    const float *fc;
    const float *fs;
} KernaRopeJob;

#if KERNA_HAS_AVX512
static const int32_t g_kerna_rope_even[16] = { 0, 0, 2, 2, 4, 4, 6, 6, 8, 8, 10, 10, 12, 12, 14, 14 };
static const int32_t g_kerna_rope_odd[16]  = { 1, 1, 3, 3, 5, 5, 7, 7, 9, 9, 11, 11, 13, 13, 15, 15 };
#endif

static void kerna_rope_worker(void *argp, int tid, int nth) {
    KernaRopeJob *job = (KernaRopeJob *)argp;
    int T = job->x->rows, D = job->x->cols;
    int period = job->period;
    int r0, r1;
    kerna_split_range(T, tid, nth, &r0, &r1);
    const float *fc = job->fc;
    const float *fs = job->fs;
#if KERNA_HAS_AVX512
    int use_avx = (D % 16 == 0 && kerna_simd_enabled());
    __m512i ieve = _mm512_loadu_si512((const void *)g_kerna_rope_even);
    __m512i iodd = _mm512_loadu_si512((const void *)g_kerna_rope_odd);
#else
    (void)fc; (void)fs;
#endif
    for (int i = r0; i < r1; ++i) {
        int pos = i % period;
        const float *xr = job->x->d + (size_t)i * D;
        float *yr = job->out->d + (size_t)i * D;
        const float *cf = fc + (size_t)pos * D;
        const float *sf = fs + (size_t)pos * D;
#if KERNA_HAS_AVX512
        if (use_avx) {
            for (int k = 0; k < D; k += 16) {
                __m512 xv = _mm512_loadu_ps(xr + k);
                __m512 xe = _mm512_permutexvar_ps(ieve, xv);
                __m512 xo = _mm512_permutexvar_ps(iodd, xv);
                __m512 yv = _mm512_fmadd_ps(xe, _mm512_loadu_ps(cf + k),
                                            _mm512_mul_ps(xo, _mm512_loadu_ps(sf + k)));
                _mm512_storeu_ps(yr + k, yv);
            }
            continue;
        }
#endif
        for (int k = 0; k < D; k += 2) {
            float x0 = xr[k], x1 = xr[k + 1];
            yr[k] = x0 * cf[k] + x1 * sf[k];
            yr[k + 1] = x0 * cf[k + 1] + x1 * sf[k + 1];
        }
    }
}

static void kerna_rope(KernaCtx *ctx, KernaTensor *out, const KernaTensor *x, int32_t period) {
    int T = x->rows, D = x->cols;
    if (period <= 0) period = T;
    KernaRopeCache *tab = kerna_rope_get_table(period, D);
    KernaRopeJob job;
    job.out = out; job.x = x; job.period = period;
    job.fc = tab->fc; job.fs = tab->fs;
    if (ctx->pool && T > 1 && (long long)x->size >= 16384LL) {
        kerna_pool_run(ctx->pool, kerna_rope_worker, &job);
    } else {
        kerna_rope_worker(&job, 0, 1);
    }
}

static void kerna_grad_rope(KernaTensor *dx, const KernaTensor *dy, int32_t period) {
    int T = dy->rows, D = dy->cols;
    if (period <= 0) period = T;
    KernaRopeCache *tab = kerna_rope_get_table(period, D);
    const float *bc = tab->bc;
    const float *bs = tab->bs;
#if KERNA_HAS_AVX512
    int use_avx = (D % 16 == 0 && kerna_simd_enabled());
    __m512i ieve = _mm512_loadu_si512((const void *)g_kerna_rope_even);
    __m512i iodd = _mm512_loadu_si512((const void *)g_kerna_rope_odd);
#else
    (void)bc; (void)bs;
#endif
    for (int i = 0; i < T; ++i) {
        int pos = i % period;
        const float *dr = dy->d + (size_t)i * D;
        float *dxr = dx->d + (size_t)i * D;
        const float *cb = bc + (size_t)pos * D;
        const float *sb = bs + (size_t)pos * D;
#if KERNA_HAS_AVX512
        if (use_avx) {
            for (int k = 0; k < D; k += 16) {
                __m512 dv = _mm512_loadu_ps(dr + k);
                __m512 de = _mm512_permutexvar_ps(ieve, dv);
                __m512 do_ = _mm512_permutexvar_ps(iodd, dv);
                __m512 g = _mm512_fmadd_ps(de, _mm512_loadu_ps(cb + k),
                                           _mm512_mul_ps(do_, _mm512_loadu_ps(sb + k)));
                _mm512_storeu_ps(dxr + k, _mm512_add_ps(_mm512_loadu_ps(dxr + k), g));
            }
            continue;
        }
#endif
        for (int k = 0; k < D; k += 2) {
            float d0 = dr[k], d1 = dr[k + 1];
            dxr[k] += d0 * cb[k] + d1 * sb[k];
            dxr[k + 1] += d0 * cb[k + 1] + d1 * sb[k + 1];
        }
    }
}

/* v1.1.0: per-head RoPE on a [T, H*dh] tensor (row stride = H*dh). Same
 * interleaved-pair rotation as kerna_rope, with the (period, dh) table applied
 * independently to each contiguous dh-wide head slice. Used by the multi-head /
 * GQA flash attention kernel and its backward. */
static void kerna_fa_rope_heads(float *dst, const float *src, int T, int H, int dh, int period) {
    KernaRopeCache *tab = kerna_rope_get_table(period, dh);
    const float *fc = tab->fc;
    const float *fs = tab->fs;
    int D = H * dh;
#if KERNA_HAS_AVX512
    int use_avx = ((dh & 15) == 0 && kerna_simd_enabled());
    __m512i ieve = _mm512_loadu_si512((const void *)g_kerna_rope_even);
    __m512i iodd = _mm512_loadu_si512((const void *)g_kerna_rope_odd);
#endif
    for (int i = 0; i < T; ++i) {
        int pos = i % period;
        const float *cf = fc + (size_t)pos * dh;
        const float *sf = fs + (size_t)pos * dh;
        for (int h = 0; h < H; ++h) {
            const float *xr = src + (size_t)i * D + (size_t)h * dh;
            float *yr = dst + (size_t)i * D + (size_t)h * dh;
#if KERNA_HAS_AVX512
            if (use_avx) {
                for (int k = 0; k < dh; k += 16) {
                    __m512 xv = _mm512_loadu_ps(xr + k);
                    __m512 xe = _mm512_permutexvar_ps(ieve, xv);
                    __m512 xo = _mm512_permutexvar_ps(iodd, xv);
                    __m512 yv = _mm512_fmadd_ps(xe, _mm512_loadu_ps(cf + k),
                                                _mm512_mul_ps(xo, _mm512_loadu_ps(sf + k)));
                    _mm512_storeu_ps(yr + k, yv);
                }
                continue;
            }
#endif
            for (int k = 0; k < dh; k += 2) {
                float x0 = xr[k], x1 = xr[k + 1];
                yr[k] = x0 * cf[k] + x1 * sf[k];
                yr[k + 1] = x0 * cf[k + 1] + x1 * sf[k + 1];
            }
        }
    }
}

static void kerna_fa_grad_rope_heads(float *dx, const float *dy, int T, int H, int dh, int period) {
    KernaRopeCache *tab = kerna_rope_get_table(period, dh);
    const float *bc = tab->bc;
    const float *bs = tab->bs;
    int D = H * dh;
#if KERNA_HAS_AVX512
    int use_avx = ((dh & 15) == 0 && kerna_simd_enabled());
    __m512i ieve = _mm512_loadu_si512((const void *)g_kerna_rope_even);
    __m512i iodd = _mm512_loadu_si512((const void *)g_kerna_rope_odd);
#endif
    for (int i = 0; i < T; ++i) {
        int pos = i % period;
        const float *cb = bc + (size_t)pos * dh;
        const float *sb = bs + (size_t)pos * dh;
        for (int h = 0; h < H; ++h) {
            const float *dr = dy + (size_t)i * D + (size_t)h * dh;
            float *dxr = dx + (size_t)i * D + (size_t)h * dh;
#if KERNA_HAS_AVX512
            if (use_avx) {
                for (int k = 0; k < dh; k += 16) {
                    __m512 dv = _mm512_loadu_ps(dr + k);
                    __m512 de = _mm512_permutexvar_ps(ieve, dv);
                    __m512 do_ = _mm512_permutexvar_ps(iodd, dv);
                    __m512 g = _mm512_fmadd_ps(de, _mm512_loadu_ps(cb + k),
                                               _mm512_mul_ps(do_, _mm512_loadu_ps(sb + k)));
                    _mm512_storeu_ps(dxr + k, _mm512_add_ps(_mm512_loadu_ps(dxr + k), g));
                }
                continue;
            }
#endif
            for (int k = 0; k < dh; k += 2) {
                float d0 = dr[k], d1 = dr[k + 1];
                dxr[k] += d0 * cb[k] + d1 * sb[k];
                dxr[k + 1] += d0 * cb[k + 1] + d1 * sb[k + 1];
            }
        }
    }
}

/* ========================================================================= */
/* v1.1.0: causal + GQA tiled online-softmax flash attention + RoPE          */
/* ========================================================================= */
/*
 * flash_attn_rope(q, k, v [, period [, scale [, causal [, hq]]]]) computes
 *
 *   out = Attn( rope(q, period), rope(k, period), v ; scale, causal )
 *
 *   q : [T, HQ*dh]   k, v : [T, HKV*dh]   out : [T, HQ*dh]
 *   dh = q.cols / HQ ; HKV = k.cols / dh ; HQ % HKV == 0 (group size
 *   G = HQ / HKV: query head h reads KV head h / G, standard contiguous GQA).
 *   Legacy single-head calls omit hq (HQ = HKV = 1, q/k/v identical [T, D]
 *   shapes, dh = D). causal != 0 applies the lower-triangular mask (query i
 *   attends keys j <= i; diagonal included). RoPE uses the cached (period, dh)
 *   cos/sin table applied independently inside each dh-wide head slice;
 *   default period = T, default scale = 1/sqrt(dh).
 *
 * The v0.9.0 block tiling (Br = 32 query rows, Bc = 64 keys) and online
 * softmax stay: the [T, T] score / probability matrices are NEVER
 * materialized. Work items are (query head, query block); the pool splits
 * them across threads. Forward keeps per-row (m, l, O) for one (head, block)
 * tile, double-precision m/l, exp512 + scalar expf fallback, and writes each
 * head slice into out[i, hq*dh ..]. Causal blocks past the diagonal are
 * skipped; the diagonal-crossing block masks S[ii, jj] = NEG_INF for
 * j0 + jj > i0 + ii before the softmax stats update.
 *
 * Backward is the same two-pass recompute per (head, query block): pass A
 * row max/sum, pass B dP = dO V^T, dR = scale * P * (dP - delta), then dQ,
 * dK, dV. dK / dV accumulate into per-thread [T, HKV*dh] partials (so GQA
 * query heads sharing a KV head sum naturally) and are reduced in fixed tid
 * order (deterministic across thread counts). Inverse RoPE is per head via
 * kerna_fa_grad_rope_heads.
 *
 * Scratch: cached heap (kerna_v9_reserve, O(T*DQ + T*DKV) + per-thread tiles)
 * freed in kerna_ctx_free; the arena only receives the [T, DQ] output slab.
 * Parallel when T >= 64 and T*T*dh*HQ >= 2,000,000 (identical to v0.9.0 for
 * HQ = 1).
 */
#define KERNA_FA_BR 32
#define KERNA_FA_BC 64
#define KERNA_FA_NEG_INF (-1.0e30f)
#define KERNA_FA_MIN_WORK 2000000LL

static float *g_kerna_v9_scratch = NULL;
static size_t g_kerna_v9_scap = 0;

static void kerna_v9_cleanup_all(void) {
    free(g_kerna_v9_scratch);
    g_kerna_v9_scratch = NULL;
    g_kerna_v9_scap = 0;
}

static float *kerna_v9_reserve(size_t need, const char *what) {
    if (need > g_kerna_v9_scap) {
        size_t cap = need + need / 4 + 1024;
        float *p = (float *)realloc(g_kerna_v9_scratch, cap * sizeof(float));
        if (!p) kerna_fatal(what);
        g_kerna_v9_scratch = p;
        g_kerna_v9_scap = cap;
    }
    return g_kerna_v9_scratch;
}

#define KERNA_FA_ALIGN16(n_) ((((size_t)(n_)) + 15u) & ~(size_t)15u)
/* v1.2.0: query heads batched into one work item per KV head (GQA group). */
#define KERNA_FA_MAX_G 8

static size_t kerna_fa_gg(int G) {
    return (size_t)(G < KERNA_FA_MAX_G ? G : KERNA_FA_MAX_G);
}

static size_t kerna_fa_fwd_stride(int dh, int G) {
    return KERNA_FA_ALIGN16((size_t)dh * KERNA_FA_BC)
         + KERNA_FA_ALIGN16((size_t)KERNA_FA_BR * KERNA_FA_BC)
         + kerna_fa_gg(G) * KERNA_FA_ALIGN16((size_t)KERNA_FA_BR * (size_t)dh);
}

static size_t kerna_fa_bwd_stride(int T, int dkv, int dh, int G) {
    return 2 * KERNA_FA_ALIGN16((size_t)dh * KERNA_FA_BC)
         + 3 * KERNA_FA_ALIGN16((size_t)KERNA_FA_BR * KERNA_FA_BC)
         + kerna_fa_gg(G) * KERNA_FA_ALIGN16((size_t)KERNA_FA_BR * (size_t)dh)
         + 2 * KERNA_FA_ALIGN16((size_t)T * (size_t)dkv);
}

/* Transpose key/value block rows [row0, row0+nc) of a [T, lds] matrix, head
 * column offset coff, dh-wide slice, into Bt[d * BC + jj] (zero-padded).
 * v1.2.0: row-major source reads (dh contiguous floats per row) — the block
 * is transposed ONCE per KV head and reused by every query head in the GQA
 * group (see the batched workers below). */
static void kerna_fa_transpose_block(const float *src, int row0, int nc, int dh,
                                     int lds, int coff, float *dst) {
    for (int jj = 0; jj < nc; ++jj) {
        const float *sr = src + (size_t)(row0 + jj) * lds + coff;
        for (int d = 0; d < dh; ++d) dst[(size_t)d * KERNA_FA_BC + jj] = sr[d];
    }
    if (nc < KERNA_FA_BC) {
        for (int d = 0; d < dh; ++d) {
            float *dr = dst + (size_t)d * KERNA_FA_BC;
            for (int jj = nc; jj < KERNA_FA_BC; ++jj) dr[jj] = 0.0f;
        }
    }
}

/* Block scores S[ii, jj] = (rows i0+ii of A, stride lda) . (Bt column jj) * scale.
 * Columns jj >= nc are set to maskval (NEG_INF for score blocks, 0 for dP). */
static void kerna_fa_scores_scalar(const float *A, int i0, int nr, int lda, const float *Bt,
                                   int D, int nc, float scale, float maskval, float *S) {
    for (int ii = 0; ii < nr; ++ii) {
        const float *ar = A + (size_t)(i0 + ii) * lda;
        float *sr = S + (size_t)ii * KERNA_FA_BC;
        for (int jj = 0; jj < nc; ++jj) {
            float acc = 0.0f;
            for (int d = 0; d < D; ++d) acc += ar[d] * Bt[(size_t)d * KERNA_FA_BC + jj];
            sr[jj] = acc * scale;
        }
        for (int jj = nc; jj < KERNA_FA_BC; ++jj) sr[jj] = maskval;
    }
}

#if KERNA_HAS_AVX512
static void kerna_fa_scores_avx512(const float *A, int i0, int nr, int lda, const float *Bt,
                                   int D, int nc, float scale, float maskval, float *S) {
    __m512 vscale = _mm512_set1_ps(scale);
    int ii = 0;
    for (; ii + 4 <= nr; ii += 4) {
        __m512 acc[4][4];
        for (int r = 0; r < 4; ++r)
            for (int c = 0; c < 4; ++c) acc[r][c] = _mm512_setzero_ps();
        for (int d = 0; d < D; ++d) {
            const float *bp = Bt + (size_t)d * KERNA_FA_BC;
            __m512 b0 = _mm512_loadu_ps(bp + 0);
            __m512 b1 = _mm512_loadu_ps(bp + 16);
            __m512 b2 = _mm512_loadu_ps(bp + 32);
            __m512 b3 = _mm512_loadu_ps(bp + 48);
            for (int r = 0; r < 4; ++r) {
                __m512 qv = _mm512_set1_ps(A[(size_t)(i0 + ii + r) * lda + d]);
                acc[r][0] = _mm512_fmadd_ps(qv, b0, acc[r][0]);
                acc[r][1] = _mm512_fmadd_ps(qv, b1, acc[r][1]);
                acc[r][2] = _mm512_fmadd_ps(qv, b2, acc[r][2]);
                acc[r][3] = _mm512_fmadd_ps(qv, b3, acc[r][3]);
            }
        }
        for (int r = 0; r < 4; ++r) {
            float *sr = S + (size_t)(ii + r) * KERNA_FA_BC;
            _mm512_storeu_ps(sr + 0, _mm512_mul_ps(acc[r][0], vscale));
            _mm512_storeu_ps(sr + 16, _mm512_mul_ps(acc[r][1], vscale));
            _mm512_storeu_ps(sr + 32, _mm512_mul_ps(acc[r][2], vscale));
            _mm512_storeu_ps(sr + 48, _mm512_mul_ps(acc[r][3], vscale));
        }
    }
    for (; ii < nr; ++ii) {
        __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps();
        __m512 a2 = _mm512_setzero_ps(), a3 = _mm512_setzero_ps();
        for (int d = 0; d < D; ++d) {
            const float *bp = Bt + (size_t)d * KERNA_FA_BC;
            __m512 qv = _mm512_set1_ps(A[(size_t)(i0 + ii) * lda + d]);
            a0 = _mm512_fmadd_ps(qv, _mm512_loadu_ps(bp + 0), a0);
            a1 = _mm512_fmadd_ps(qv, _mm512_loadu_ps(bp + 16), a1);
            a2 = _mm512_fmadd_ps(qv, _mm512_loadu_ps(bp + 32), a2);
            a3 = _mm512_fmadd_ps(qv, _mm512_loadu_ps(bp + 48), a3);
        }
        float *sr = S + (size_t)ii * KERNA_FA_BC;
        _mm512_storeu_ps(sr + 0, _mm512_mul_ps(a0, vscale));
        _mm512_storeu_ps(sr + 16, _mm512_mul_ps(a1, vscale));
        _mm512_storeu_ps(sr + 32, _mm512_mul_ps(a2, vscale));
        _mm512_storeu_ps(sr + 48, _mm512_mul_ps(a3, vscale));
    }
    if (nc < KERNA_FA_BC) {
        for (int r = 0; r < nr; ++r) {
            float *sr = S + (size_t)r * KERNA_FA_BC;
            for (int jj = nc; jj < KERNA_FA_BC; ++jj) sr[jj] = maskval;
        }
    }
}

static inline __m512d kerna_fa_sum16(__m512 e) {
    return _mm512_add_pd(_mm512_cvtps_pd(_mm512_castps512_ps256(e)),
                         _mm512_cvtps_pd(_mm512_extractf32x8_ps(e, 1)));
}

/* Online-softmax statistics for one query block: block max, running max m,
 * running double sum l, rescale factor corr = exp(m_old - m_new); S is
 * overwritten in place with P = exp(S - m_new). */
static void kerna_fa_stats_update_avx512(float *S, int nr, double *m, double *l, float *corr) {
    for (int ii = 0; ii < nr; ++ii) {
        float *sr = S + (size_t)ii * KERNA_FA_BC;
        __m512 v0 = _mm512_loadu_ps(sr + 0);
        __m512 v1 = _mm512_loadu_ps(sr + 16);
        __m512 v2 = _mm512_loadu_ps(sr + 32);
        __m512 v3 = _mm512_loadu_ps(sr + 48);
        __m512 mx = _mm512_max_ps(_mm512_max_ps(v0, v1), _mm512_max_ps(v2, v3));
        float bmax = _mm512_reduce_max_ps(mx);
        double mold = m[ii];
        double mnew = ((double)bmax > mold) ? (double)bmax : mold;
        __m512 vm = _mm512_set1_ps((float)mnew);
        __m512 e0 = kerna_exp512(_mm512_sub_ps(v0, vm));
        __m512 e1 = kerna_exp512(_mm512_sub_ps(v1, vm));
        __m512 e2 = kerna_exp512(_mm512_sub_ps(v2, vm));
        __m512 e3 = kerna_exp512(_mm512_sub_ps(v3, vm));
        _mm512_storeu_ps(sr + 0, e0);
        _mm512_storeu_ps(sr + 16, e1);
        _mm512_storeu_ps(sr + 32, e2);
        _mm512_storeu_ps(sr + 48, e3);
        __m512d s0 = kerna_fa_sum16(e0);
        __m512d s1 = kerna_fa_sum16(e1);
        __m512d s2 = kerna_fa_sum16(e2);
        __m512d s3 = kerna_fa_sum16(e3);
        double rowsum = _mm512_reduce_add_pd(_mm512_add_pd(_mm512_add_pd(s0, s1),
                                                           _mm512_add_pd(s2, s3)));
        double c = (mold > -1.0e29) ? exp(mold - mnew) : 0.0;
        corr[ii] = (float)c;
        l[ii] = l[ii] * c + rowsum;
        m[ii] = mnew;
    }
}

/* P = exp(S - m) * inv_l (inv_l applied only when use_inv != 0); in-place ok. */
static void kerna_fa_pnorm_avx512(const float *S, int nr, const double *m, const double *l,
                                  int use_inv, float *P) {
    for (int ii = 0; ii < nr; ++ii) {
        const float *sr = S + (size_t)ii * KERNA_FA_BC;
        float *pr = P + (size_t)ii * KERNA_FA_BC;
        __m512 vm = _mm512_set1_ps((float)m[ii]);
        __m512 vinv = _mm512_set1_ps(use_inv ? (float)(1.0 / l[ii]) : 1.0f);
        for (int c = 0; c < KERNA_FA_BC; c += 16) {
            __m512 e = kerna_exp512(_mm512_sub_ps(_mm512_loadu_ps(sr + c), vm));
            if (use_inv) e = _mm512_mul_ps(e, vinv);
            _mm512_storeu_ps(pr + c, e);
        }
    }
}

static void kerna_fa_dr_avx512(const float *P, const float *dP, int nr, const float *delta,
                               float scale, float *dR) {
    __m512 vs = _mm512_set1_ps(scale);
    for (int ii = 0; ii < nr; ++ii) {
        const float *pr = P + (size_t)ii * KERNA_FA_BC;
        const float *dpr = dP + (size_t)ii * KERNA_FA_BC;
        float *dr = dR + (size_t)ii * KERNA_FA_BC;
        __m512 vd = _mm512_set1_ps(delta[ii]);
        for (int c = 0; c < KERNA_FA_BC; c += 16) {
            __m512 pv = _mm512_loadu_ps(pr + c);
            __m512 dv = _mm512_loadu_ps(dpr + c);
            _mm512_storeu_ps(dr + c,
                             _mm512_mul_ps(_mm512_mul_ps(vs, pv), _mm512_sub_ps(dv, vd)));
        }
    }
}
#endif /* KERNA_HAS_AVX512 */

static void kerna_fa_stats_update_scalar(float *S, int nr, double *m, double *l, float *corr) {
    for (int ii = 0; ii < nr; ++ii) {
        float *sr = S + (size_t)ii * KERNA_FA_BC;
        float bmax = sr[0];
        for (int jj = 1; jj < KERNA_FA_BC; ++jj) if (sr[jj] > bmax) bmax = sr[jj];
        double mold = m[ii];
        double mnew = ((double)bmax > mold) ? (double)bmax : mold;
        float mf = (float)mnew;
        double rowsum = 0.0;
        for (int jj = 0; jj < KERNA_FA_BC; ++jj) {
            float x = sr[jj] - mf;
            float e = (x < -88.0f) ? 0.0f : expf(x);
            sr[jj] = e;
            rowsum += (double)e;
        }
        double c = (mold > -1.0e29) ? exp(mold - mnew) : 0.0;
        corr[ii] = (float)c;
        l[ii] = l[ii] * c + rowsum;
        m[ii] = mnew;
    }
}

static void kerna_fa_pnorm_scalar(const float *S, int nr, const double *m, const double *l,
                                  int use_inv, float *P) {
    for (int ii = 0; ii < nr; ++ii) {
        const float *sr = S + (size_t)ii * KERNA_FA_BC;
        float *pr = P + (size_t)ii * KERNA_FA_BC;
        float mf = (float)m[ii];
        float inv = use_inv ? (float)(1.0 / l[ii]) : 1.0f;
        for (int jj = 0; jj < KERNA_FA_BC; ++jj) {
            float x = sr[jj] - mf;
            float e = (x < -88.0f) ? 0.0f : expf(x);
            pr[jj] = use_inv ? e * inv : e;
        }
    }
}

static void kerna_fa_dr_scalar(const float *P, const float *dP, int nr, const float *delta,
                               float scale, float *dR) {
    for (int ii = 0; ii < nr; ++ii) {
        const float *pr = P + (size_t)ii * KERNA_FA_BC;
        const float *dpr = dP + (size_t)ii * KERNA_FA_BC;
        float *dr = dR + (size_t)ii * KERNA_FA_BC;
        float d = delta[ii];
        for (int jj = 0; jj < KERNA_FA_BC; ++jj)
            dr[jj] = scale * pr[jj] * (dpr[jj] - d);
    }
}

static void kerna_fa_scale_rows_scalar(float *O, int nr, int D, const float *corr) {
    for (int ii = 0; ii < nr; ++ii) {
        float c = corr[ii];
        float *orow = O + (size_t)ii * D;
        for (int d = 0; d < D; ++d) orow[d] *= c;
    }
}

/* out[ii, d] += sum_{jj < nc} A[ii, jj] * B[jj, d]  (A stride BC, out row stride ldo,
 * B row stride ldb). */
static void kerna_fa_gemm_acc_scalar(float *out, int ldo, int nr, const float *A, const float *B,
                                     int ldb, int nc, int D) {
    for (int ii = 0; ii < nr; ++ii) {
        float *orow = out + (size_t)ii * ldo;
        const float *arow = A + (size_t)ii * KERNA_FA_BC;
        for (int jj = 0; jj < nc; ++jj) {
            float p = arow[jj];
            if (p == 0.0f) continue;
            const float *brow = B + (size_t)jj * ldb;
            for (int d = 0; d < D; ++d) orow[d] += p * brow[d];
        }
    }
}

/* out[jj, d] += sum_{ii < nr} A[ii, jj] * B[ii, d]  (A stride BC, out row stride ldo,
 * B row stride ldb). */
static void kerna_fa_gemm_t_acc_scalar(float *out, int ldo, int nc, const float *A, const float *B,
                                       int ldb, int nr, int D) {
    for (int jj = 0; jj < nc; ++jj) {
        float *orow = out + (size_t)jj * ldo;
        for (int ii = 0; ii < nr; ++ii) {
            float p = A[(size_t)ii * KERNA_FA_BC + jj];
            if (p == 0.0f) continue;
            const float *brow = B + (size_t)ii * ldb;
            for (int d = 0; d < D; ++d) orow[d] += p * brow[d];
        }
    }
}

static float kerna_fa_row_dot_scalar(const float *a, const float *b, int D) {
    float s = 0.0f;
    for (int j = 0; j < D; ++j) s += a[j] * b[j];
    return s;
}

#if KERNA_HAS_AVX512
static void kerna_fa_scale_rows_avx512(float *O, int nr, int D, const float *corr) {
    if (D == 8) {
        /* v1.2.0: dh=8 — two 8-float rows per zmm (full 16-lane utilization). */
        int ii = 0;
        for (; ii + 2 <= nr; ii += 2) {
            float *r0 = O + (size_t)ii * 8;
            __m512 v = _mm512_insertf32x8(_mm512_castps256_ps512(_mm256_loadu_ps(r0)),
                                          _mm256_loadu_ps(r0 + 8), 1);
            __m512 c = _mm512_mask_blend_ps((__mmask16)0x00FFu, _mm512_set1_ps(corr[ii + 1]),
                                          _mm512_set1_ps(corr[ii]));
            v = _mm512_mul_ps(v, c);
            _mm256_storeu_ps(r0, _mm512_castps512_ps256(v));
            _mm256_storeu_ps(r0 + 8, _mm512_extractf32x8_ps(v, 1));
        }
        if (ii < nr) {
            const __mmask16 m8 = (__mmask16)0xFFu;
            float *r = O + (size_t)ii * 8;
            __m512 v = _mm512_maskz_loadu_ps(m8, r);
            v = _mm512_mul_ps(v, _mm512_set1_ps(corr[ii]));
            _mm512_mask_storeu_ps(r, m8, v);
        }
        return;
    }
    if ((D & 15) != 0) { kerna_fa_scale_rows_scalar(O, nr, D, corr); return; }
    for (int ii = 0; ii < nr; ++ii) {
        __m512 c = _mm512_set1_ps(corr[ii]);
        float *orow = O + (size_t)ii * D;
        for (int d = 0; d < D; d += 16)
            _mm512_storeu_ps(orow + d, _mm512_mul_ps(_mm512_loadu_ps(orow + d), c));
    }
}

static void kerna_fa_gemm_acc_avx512(float *out, int ldo, int nr, const float *A, const float *B,
                                     int ldb, int nc, int D) {
    if (D == 8) {
        /* v1.2.0: dh=8 — pack two output rows per zmm (lanes 0-7 = row ii,
         * lanes 8-15 = row ii+1): full 16-lane FMA instead of an 8-lane masked
         * half-width loop, and the broadcast V row is loaded once per pair. */
        int ii = 0;
        for (; ii + 2 <= nr; ii += 2) {
            float *r0 = out + (size_t)ii * ldo;
            float *r1 = out + (size_t)(ii + 1) * ldo;
            __m512 acc = _mm512_insertf32x8(_mm512_castps256_ps512(_mm256_loadu_ps(r0)),
                                            _mm256_loadu_ps(r1), 1);
            const float *a0 = A + (size_t)ii * KERNA_FA_BC;
            const float *a1 = A + (size_t)(ii + 1) * KERNA_FA_BC;
            for (int jj = 0; jj < nc; ++jj) {
                __m512 bv = _mm512_broadcast_f32x8(_mm256_loadu_ps(B + (size_t)jj * ldb));
                __m512 pv = _mm512_mask_blend_ps((__mmask16)0x00FFu, _mm512_set1_ps(a1[jj]),
                                                _mm512_set1_ps(a0[jj]));
                acc = _mm512_fmadd_ps(pv, bv, acc);
            }
            _mm256_storeu_ps(r0, _mm512_castps512_ps256(acc));
            _mm256_storeu_ps(r1, _mm512_extractf32x8_ps(acc, 1));
        }
        if (ii < nr) {
            const __mmask16 m8 = (__mmask16)0xFFu;
            float *r = out + (size_t)ii * ldo;
            const float *a0 = A + (size_t)ii * KERNA_FA_BC;
            __m512 acc = _mm512_maskz_loadu_ps(m8, r);
            for (int jj = 0; jj < nc; ++jj)
                acc = _mm512_fmadd_ps(_mm512_set1_ps(a0[jj]),
                                      _mm512_maskz_loadu_ps(m8, B + (size_t)jj * ldb), acc);
            _mm512_mask_storeu_ps(r, m8, acc);
        }
        return;
    }
    if ((D & 15) != 0) { kerna_fa_gemm_acc_scalar(out, ldo, nr, A, B, ldb, nc, D); return; }
    if (D == 16) {
        /* v1.2.0: dh=16 — 4-row register-blocked microkernel: one B row load
         * feeds 4 FMA (4x fewer B loads than the 1-row loop). */
        int ii = 0;
        for (; ii + 4 <= nr; ii += 4) {
            float *r0 = out + (size_t)(ii + 0) * ldo;
            float *r1 = out + (size_t)(ii + 1) * ldo;
            float *r2 = out + (size_t)(ii + 2) * ldo;
            float *r3 = out + (size_t)(ii + 3) * ldo;
            __m512 a0 = _mm512_loadu_ps(r0), a1 = _mm512_loadu_ps(r1);
            __m512 a2 = _mm512_loadu_ps(r2), a3 = _mm512_loadu_ps(r3);
            const float *p0 = A + (size_t)(ii + 0) * KERNA_FA_BC;
            const float *p1 = A + (size_t)(ii + 1) * KERNA_FA_BC;
            const float *p2 = A + (size_t)(ii + 2) * KERNA_FA_BC;
            const float *p3 = A + (size_t)(ii + 3) * KERNA_FA_BC;
            for (int jj = 0; jj < nc; ++jj) {
                __m512 bv = _mm512_loadu_ps(B + (size_t)jj * ldb);
                a0 = _mm512_fmadd_ps(_mm512_set1_ps(p0[jj]), bv, a0);
                a1 = _mm512_fmadd_ps(_mm512_set1_ps(p1[jj]), bv, a1);
                a2 = _mm512_fmadd_ps(_mm512_set1_ps(p2[jj]), bv, a2);
                a3 = _mm512_fmadd_ps(_mm512_set1_ps(p3[jj]), bv, a3);
            }
            _mm512_storeu_ps(r0, a0); _mm512_storeu_ps(r1, a1);
            _mm512_storeu_ps(r2, a2); _mm512_storeu_ps(r3, a3);
        }
        for (; ii < nr; ++ii) {
            float *orow = out + (size_t)ii * ldo;
            const float *arow = A + (size_t)ii * KERNA_FA_BC;
            __m512 acc = _mm512_loadu_ps(orow);
            for (int jj = 0; jj < nc; ++jj)
                acc = _mm512_fmadd_ps(_mm512_set1_ps(arow[jj]),
                                      _mm512_loadu_ps(B + (size_t)jj * ldb), acc);
            _mm512_storeu_ps(orow, acc);
        }
        return;
    }
    if (D == 64) {
        for (int ii = 0; ii < nr; ++ii) {
            float *orow = out + (size_t)ii * ldo;
            const float *arow = A + (size_t)ii * KERNA_FA_BC;
            __m512 a0 = _mm512_loadu_ps(orow + 0);
            __m512 a1 = _mm512_loadu_ps(orow + 16);
            __m512 a2 = _mm512_loadu_ps(orow + 32);
            __m512 a3 = _mm512_loadu_ps(orow + 48);
            for (int jj = 0; jj < nc; ++jj) {
                __m512 pv = _mm512_set1_ps(arow[jj]);
                const float *brow = B + (size_t)jj * ldb;
                a0 = _mm512_fmadd_ps(pv, _mm512_loadu_ps(brow + 0), a0);
                a1 = _mm512_fmadd_ps(pv, _mm512_loadu_ps(brow + 16), a1);
                a2 = _mm512_fmadd_ps(pv, _mm512_loadu_ps(brow + 32), a2);
                a3 = _mm512_fmadd_ps(pv, _mm512_loadu_ps(brow + 48), a3);
            }
            _mm512_storeu_ps(orow + 0, a0);
            _mm512_storeu_ps(orow + 16, a1);
            _mm512_storeu_ps(orow + 32, a2);
            _mm512_storeu_ps(orow + 48, a3);
        }
        return;
    }
    for (int ii = 0; ii < nr; ++ii) {
        float *orow = out + (size_t)ii * ldo;
        const float *arow = A + (size_t)ii * KERNA_FA_BC;
        for (int dc = 0; dc < D; dc += 16) {
            __m512 acc = _mm512_loadu_ps(orow + dc);
            for (int jj = 0; jj < nc; ++jj) {
                __m512 pv = _mm512_set1_ps(arow[jj]);
                acc = _mm512_fmadd_ps(pv, _mm512_loadu_ps(B + (size_t)jj * ldb + dc), acc);
            }
            _mm512_storeu_ps(orow + dc, acc);
        }
    }
}

static void kerna_fa_gemm_t_acc_avx512(float *out, int ldo, int nc, const float *A, const float *B,
                                       int ldb, int nr, int D) {
    if (D == 8) {
        /* v1.2.0: dh=8 — two output rows (jj, jj+1) per zmm; the shared B row
         * is broadcast once per pair. */
        int jj = 0;
        for (; jj + 2 <= nc; jj += 2) {
            float *r0 = out + (size_t)jj * ldo;
            float *r1 = out + (size_t)(jj + 1) * ldo;
            __m512 acc = _mm512_insertf32x8(_mm512_castps256_ps512(_mm256_loadu_ps(r0)),
                                            _mm256_loadu_ps(r1), 1);
            for (int ii = 0; ii < nr; ++ii) {
                __m512 bv = _mm512_broadcast_f32x8(_mm256_loadu_ps(B + (size_t)ii * ldb));
                __m512 pv = _mm512_mask_blend_ps((__mmask16)0x00FFu,
                                                _mm512_set1_ps(A[(size_t)ii * KERNA_FA_BC + jj + 1]),
                                                _mm512_set1_ps(A[(size_t)ii * KERNA_FA_BC + jj]));
                acc = _mm512_fmadd_ps(pv, bv, acc);
            }
            _mm256_storeu_ps(r0, _mm512_castps512_ps256(acc));
            _mm256_storeu_ps(r1, _mm512_extractf32x8_ps(acc, 1));
        }
        for (; jj < nc; ++jj) {
            const __mmask16 m8 = (__mmask16)0xFFu;
            float *r = out + (size_t)jj * ldo;
            __m512 acc = _mm512_maskz_loadu_ps(m8, r);
            for (int ii = 0; ii < nr; ++ii)
                acc = _mm512_fmadd_ps(_mm512_set1_ps(A[(size_t)ii * KERNA_FA_BC + jj]),
                                      _mm512_maskz_loadu_ps(m8, B + (size_t)ii * ldb), acc);
            _mm512_mask_storeu_ps(r, m8, acc);
        }
        return;
    }
    if ((D & 15) != 0) { kerna_fa_gemm_t_acc_scalar(out, ldo, nc, A, B, ldb, nr, D); return; }
    if (D == 16) {
        /* v1.2.0: dh=16 — 4 output rows share one B row load. */
        int jj = 0;
        for (; jj + 4 <= nc; jj += 4) {
            float *r0 = out + (size_t)(jj + 0) * ldo;
            float *r1 = out + (size_t)(jj + 1) * ldo;
            float *r2 = out + (size_t)(jj + 2) * ldo;
            float *r3 = out + (size_t)(jj + 3) * ldo;
            __m512 a0 = _mm512_loadu_ps(r0), a1 = _mm512_loadu_ps(r1);
            __m512 a2 = _mm512_loadu_ps(r2), a3 = _mm512_loadu_ps(r3);
            for (int ii = 0; ii < nr; ++ii) {
                __m512 bv = _mm512_loadu_ps(B + (size_t)ii * ldb);
                const float *ar = A + (size_t)ii * KERNA_FA_BC;
                a0 = _mm512_fmadd_ps(_mm512_set1_ps(ar[jj + 0]), bv, a0);
                a1 = _mm512_fmadd_ps(_mm512_set1_ps(ar[jj + 1]), bv, a1);
                a2 = _mm512_fmadd_ps(_mm512_set1_ps(ar[jj + 2]), bv, a2);
                a3 = _mm512_fmadd_ps(_mm512_set1_ps(ar[jj + 3]), bv, a3);
            }
            _mm512_storeu_ps(r0, a0); _mm512_storeu_ps(r1, a1);
            _mm512_storeu_ps(r2, a2); _mm512_storeu_ps(r3, a3);
        }
        for (; jj < nc; ++jj) {
            float *orow = out + (size_t)jj * ldo;
            __m512 acc = _mm512_loadu_ps(orow);
            for (int ii = 0; ii < nr; ++ii)
                acc = _mm512_fmadd_ps(_mm512_set1_ps(A[(size_t)ii * KERNA_FA_BC + jj]),
                                      _mm512_loadu_ps(B + (size_t)ii * ldb), acc);
            _mm512_storeu_ps(orow, acc);
        }
        return;
    }
    if (D == 64) {
        for (int jj = 0; jj < nc; ++jj) {
            float *orow = out + (size_t)jj * ldo;
            __m512 a0 = _mm512_loadu_ps(orow + 0);
            __m512 a1 = _mm512_loadu_ps(orow + 16);
            __m512 a2 = _mm512_loadu_ps(orow + 32);
            __m512 a3 = _mm512_loadu_ps(orow + 48);
            for (int ii = 0; ii < nr; ++ii) {
                __m512 pv = _mm512_set1_ps(A[(size_t)ii * KERNA_FA_BC + jj]);
                const float *brow = B + (size_t)ii * ldb;
                a0 = _mm512_fmadd_ps(pv, _mm512_loadu_ps(brow + 0), a0);
                a1 = _mm512_fmadd_ps(pv, _mm512_loadu_ps(brow + 16), a1);
                a2 = _mm512_fmadd_ps(pv, _mm512_loadu_ps(brow + 32), a2);
                a3 = _mm512_fmadd_ps(pv, _mm512_loadu_ps(brow + 48), a3);
            }
            _mm512_storeu_ps(orow + 0, a0);
            _mm512_storeu_ps(orow + 16, a1);
            _mm512_storeu_ps(orow + 32, a2);
            _mm512_storeu_ps(orow + 48, a3);
        }
        return;
    }
    for (int jj = 0; jj < nc; ++jj) {
        float *orow = out + (size_t)jj * ldo;
        for (int dc = 0; dc < D; dc += 16) {
            __m512 acc = _mm512_loadu_ps(orow + dc);
            for (int ii = 0; ii < nr; ++ii) {
                __m512 pv = _mm512_set1_ps(A[(size_t)ii * KERNA_FA_BC + jj]);
                acc = _mm512_fmadd_ps(pv, _mm512_loadu_ps(B + (size_t)ii * ldb + dc), acc);
            }
            _mm512_storeu_ps(orow + dc, acc);
        }
    }
}

static float kerna_fa_row_dot_avx512(const float *a, const float *b, int D) {
    __m512 acc = _mm512_setzero_ps();
    int j = 0;
    for (; j + 16 <= D; j += 16)
        acc = _mm512_fmadd_ps(_mm512_loadu_ps(a + j), _mm512_loadu_ps(b + j), acc);
    float s = _mm512_reduce_add_ps(acc);
    for (; j < D; ++j) s += a[j] * b[j];
    return s;
}
#endif /* KERNA_HAS_AVX512 */

/* Causal mask on one block score tile: S[ii, jj] = NEG_INF for j0+jj > i0+ii. */
static void kerna_fa_causal_mask(float *S, int nr, int i0, int j0, int nc) {
    for (int ii = 0; ii < nr; ++ii) {
        int last = (i0 + ii) - j0;
        float *sr = S + (size_t)ii * KERNA_FA_BC;
        if (last < 0) {
            for (int jj = 0; jj < nc; ++jj) sr[jj] = KERNA_FA_NEG_INF;
        } else if (last + 1 < nc) {
            for (int jj = last + 1; jj < nc; ++jj) sr[jj] = KERNA_FA_NEG_INF;
        }
    }
}

/* v1.2.0: GQA-batched flash forward.
 * Work item = (KV head hk, query block qb): the G = HQ/HKV query heads that
 * read KV head hk are computed in ONE pass over the key blocks, so the K-block
 * transpose (and its V reads) is shared by the whole group instead of being
 * repeated per query head — the CPU analogue of llama.cpp #35989 replacing
 * many tiny per-matrix GEMM calls with one batched GEMM. Work items are
 * walked in descending query-block order round-robin over the thread pool so
 * the causal-triangle cost is balanced (cost grows with qb). */
typedef struct {
    KernaTensor *out;
    const float *qrot;
    const float *krot;
    const float *v;
    float *scratch;
    size_t stride;
    float scale;
    int T, DH, HQ, HKV, G, DQ, DKV, nq, causal, use_avx;
    int next_w;   /* v1.2.0: dynamic work-stealing cursor (atomic) */
} KernaFlashFwdJob;

static void kerna_flash_fwd_worker(void *argp, int tid, int nth) {
    KernaFlashFwdJob *job = (KernaFlashFwdJob *)argp;
    int T = job->T, DH = job->DH, G = job->G;
    int nwork = job->HKV * job->nq;
    float *base = job->scratch + (size_t)tid * job->stride;
    float *kt = base;
    float *S = kt + KERNA_FA_ALIGN16((size_t)DH * KERNA_FA_BC);
    float *O0 = S + KERNA_FA_ALIGN16((size_t)KERNA_FA_BR * KERNA_FA_BC);
    size_t ostep = KERNA_FA_ALIGN16((size_t)KERNA_FA_BR * (size_t)DH);
    double md[KERNA_FA_MAX_G][KERNA_FA_BR], ld[KERNA_FA_MAX_G][KERNA_FA_BR];
    float corr[KERNA_FA_BR];
    int use_avx = job->use_avx;
    (void)tid; (void)nth;
    for (;;) {
        /* v1.2.0: dynamic work stealing — a preempted/slow thread only delays
         * its current (KV head, query block) item instead of a statically
         * assigned share, so parallel scaling survives shared-host jitter. */
        int w = __atomic_fetch_add(&job->next_w, 1, __ATOMIC_RELAXED);
        if (w >= nwork) break;
        int qb = job->nq - 1 - (w / job->HKV);
        int hk = w % job->HKV;
        int coffk = hk * DH;
        int i0 = qb * KERNA_FA_BR;
        int nr = T - i0 < KERNA_FA_BR ? T - i0 : KERNA_FA_BR;
        int jlim = job->causal ? (i0 + nr < T ? i0 + nr : T) : T;
        for (int g0 = 0; g0 < G; g0 += KERNA_FA_MAX_G) {
            int GG = G - g0 < KERNA_FA_MAX_G ? G - g0 : KERNA_FA_MAX_G;
            for (int g = 0; g < GG; ++g) {
                for (int i = 0; i < nr; ++i) { md[g][i] = -1.0e30; ld[g][i] = 0.0; }
                memset(O0 + (size_t)g * ostep, 0, (size_t)nr * DH * sizeof(float));
            }
            for (int j0 = 0; j0 < jlim; j0 += KERNA_FA_BC) {
                int nc = T - j0 < KERNA_FA_BC ? T - j0 : KERNA_FA_BC;
                if (job->causal && jlim - j0 < nc) nc = jlim - j0;
                int need_mask = job->causal && (j0 + nc - 1 > i0);
                kerna_fa_transpose_block(job->krot, j0, nc, DH, job->DKV, coffk, kt);
                for (int g = 0; g < GG; ++g) {
                    int hq = hk * G + g0 + g;
                    const float *q_head = job->qrot + (size_t)hq * DH;
                    float *Og = O0 + (size_t)g * ostep;
#if KERNA_HAS_AVX512
                    if (use_avx) {
                        kerna_fa_scores_avx512(q_head, i0, nr, job->DQ, kt, DH, nc, job->scale,
                                               KERNA_FA_NEG_INF, S);
                        if (need_mask) kerna_fa_causal_mask(S, nr, i0, j0, nc);
                        kerna_fa_stats_update_avx512(S, nr, md[g], ld[g], corr);
                        kerna_fa_scale_rows_avx512(Og, nr, DH, corr);
                        kerna_fa_gemm_acc_avx512(Og, DH, nr, S,
                                                 job->v + coffk + (size_t)j0 * job->DKV,
                                                 job->DKV, nc, DH);
                    } else
#endif
                    {
                        kerna_fa_scores_scalar(q_head, i0, nr, job->DQ, kt, DH, nc, job->scale,
                                               KERNA_FA_NEG_INF, S);
                        if (need_mask) kerna_fa_causal_mask(S, nr, i0, j0, nc);
                        kerna_fa_stats_update_scalar(S, nr, md[g], ld[g], corr);
                        kerna_fa_scale_rows_scalar(Og, nr, DH, corr);
                        kerna_fa_gemm_acc_scalar(Og, DH, nr, S,
                                                 job->v + coffk + (size_t)j0 * job->DKV,
                                                 job->DKV, nc, DH);
                    }
                }
            }
            for (int g = 0; g < GG; ++g) {
                int hq = hk * G + g0 + g;
                const float *Og = O0 + (size_t)g * ostep;
                for (int ii = 0; ii < nr; ++ii) {
                    float inv = (float)(1.0 / ld[g][ii]);
                    const float *orow = Og + (size_t)ii * DH;
                    float *dst = job->out->d + (size_t)(i0 + ii) * job->DQ + (size_t)hq * DH;
                    for (int d = 0; d < DH; ++d) dst[d] = orow[d] * inv;
                }
            }
        }
    }
}

static void kerna_flash_attn_rope(KernaCtx *ctx, KernaTensor *out, const KernaTensor *q,
                                  const KernaTensor *k, const KernaTensor *v,
                                  int32_t period, float scale, int32_t causal, int32_t hq) {
    int T = q->rows, DQ = q->cols;
    int HQ = hq > 0 ? (int)hq : 1;
    if (HQ < 1 || DQ % HQ != 0 || (DQ & 1) != 0)
        kerna_fatal("flash_attn_rope: invalid query shape / head count");
    int DH = DQ / HQ;
    int DKV = k->cols;
    if (k->rows != T || v->rows != T || v->cols != DKV || (DH & 1) != 0 || DKV % DH != 0)
        kerna_fatal("flash_attn_rope: invalid k/v shapes for query head layout");
    int HKV = DKV / DH;
    if (HKV < 1 || HQ % HKV != 0)
        kerna_fatal("flash_attn_rope: query head count must be a multiple of kv head count");
    int G = HQ / HKV;
    if (period <= 0) period = T;
    if (!(scale > 0.0f)) scale = 1.0f / sqrtf((float)DH);
    causal = causal ? 1 : 0;
    int nth = 1;
    long long work = (long long)T * (long long)T * (long long)DH * (long long)HQ;
    if (ctx->pool && T >= 64 && work >= KERNA_FA_MIN_WORK) nth = ctx->threads;
    size_t TDq = KERNA_FA_ALIGN16((size_t)T * (size_t)DQ);
    size_t TDkv = KERNA_FA_ALIGN16((size_t)T * (size_t)DKV);
    size_t stride = kerna_fa_fwd_stride(DH, G);
    float *scr = kerna_v9_reserve(TDq + TDkv + (size_t)nth * stride,
                                  "could not allocate flash-attention scratch");
    float *qrot_d = scr;
    float *krot_d = scr + TDq;
    kerna_fa_rope_heads(qrot_d, q->d, T, HQ, DH, period);
    kerna_fa_rope_heads(krot_d, k->d, T, HKV, DH, period);
    KernaFlashFwdJob job;
    job.out = out;
    job.qrot = qrot_d;
    job.krot = krot_d;
    job.v = v->d;
    job.scratch = scr + TDq + TDkv;
    job.stride = stride;
    job.scale = scale;
    job.T = T;
    job.DH = DH;
    job.HQ = HQ;
    job.HKV = HKV;
    job.G = G;
    job.DQ = DQ;
    job.DKV = DKV;
    job.nq = (T + KERNA_FA_BR - 1) / KERNA_FA_BR;
    job.causal = causal;
    job.use_avx = KERNA_HAS_AVX512 && kerna_simd_enabled();
    job.next_w = 0;
    if (nth > 1) kerna_pool_run(ctx->pool, kerna_flash_fwd_worker, &job);
    else kerna_flash_fwd_worker(&job, 0, 1);
}

typedef struct {
    const float *qrot;
    const float *krot;
    const float *v;
    const float *dout;
    const float *o;
    float *dqrot;
    float *scratch;
    size_t stride;
    float scale;
    int T, DH, HQ, HKV, G, DQ, DKV, nq, causal, use_avx;
    int next_w;   /* v1.2.0: dynamic work-stealing cursor (atomic) */
} KernaFlashBwdJob;

/* v1.2.0: GQA-batched flash backward — same (KV head, query block) work
 * items as the forward worker: K (and V) block transposes are shared across
 * the G query heads of a KV head in both pass A and pass B; dK/dV accumulate
 * into the per-thread [T, HKV*dh] partials (identical layout to v1.1.0, so
 * the reduce worker is unchanged). */
static void kerna_flash_bwd_worker(void *argp, int tid, int nth) {
    KernaFlashBwdJob *job = (KernaFlashBwdJob *)argp;
    int T = job->T, DH = job->DH, G = job->G;
    int nwork = job->HKV * job->nq;
    size_t ngg = kerna_fa_gg(G);
    float *base = job->scratch + (size_t)tid * job->stride;
    size_t o1 = KERNA_FA_ALIGN16((size_t)DH * KERNA_FA_BC);
    size_t o2 = KERNA_FA_ALIGN16((size_t)KERNA_FA_BR * KERNA_FA_BC);
    size_t o3 = KERNA_FA_ALIGN16((size_t)KERNA_FA_BR * (size_t)DH);
    size_t o4 = KERNA_FA_ALIGN16((size_t)T * (size_t)job->DKV);
    float *kt = base;
    float *vt = kt + o1;
    float *S = vt + o1;
    float *dP = S + o2;
    float *dR = dP + o2;
    float *dqblk = dR + o2;
    float *dkp = dqblk + ngg * o3;
    float *dvp = dkp + o4;
    memset(dkp, 0, o4 * sizeof(float));
    memset(dvp, 0, o4 * sizeof(float));
    double md[KERNA_FA_MAX_G][KERNA_FA_BR], ld[KERNA_FA_MAX_G][KERNA_FA_BR];
    float corr[KERNA_FA_BR], delta[KERNA_FA_MAX_G][KERNA_FA_BR];
    int use_avx = job->use_avx;
    (void)tid; (void)nth;
    for (;;) {
        int w = __atomic_fetch_add(&job->next_w, 1, __ATOMIC_RELAXED);
        if (w >= nwork) break;
        int qb = job->nq - 1 - (w / job->HKV);
        int hk = w % job->HKV;
        int coffk = hk * DH;
        int i0 = qb * KERNA_FA_BR;
        int nr = T - i0 < KERNA_FA_BR ? T - i0 : KERNA_FA_BR;
        int jlim = job->causal ? (i0 + nr < T ? i0 + nr : T) : T;
        for (int g0 = 0; g0 < G; g0 += KERNA_FA_MAX_G) {
            int GG = G - g0 < KERNA_FA_MAX_G ? G - g0 : KERNA_FA_MAX_G;
            for (int g = 0; g < GG; ++g) {
                int coffq = (hk * G + g0 + g) * DH;
                for (int i = 0; i < nr; ++i) {
                    const float *dro = job->dout + (size_t)(i0 + i) * job->DQ + coffq;
                    const float *oro = job->o + (size_t)(i0 + i) * job->DQ + coffq;
#if KERNA_HAS_AVX512
                    delta[g][i] = use_avx ? kerna_fa_row_dot_avx512(dro, oro, DH)
                                          : kerna_fa_row_dot_scalar(dro, oro, DH);
#else
                    delta[g][i] = kerna_fa_row_dot_scalar(dro, oro, DH);
#endif
                    md[g][i] = -1.0e30; ld[g][i] = 0.0;
                }
            }
            /* pass A: row max / sum over all key blocks (K block shared by the group) */
            for (int j0 = 0; j0 < jlim; j0 += KERNA_FA_BC) {
                int nc = T - j0 < KERNA_FA_BC ? T - j0 : KERNA_FA_BC;
                if (job->causal && jlim - j0 < nc) nc = jlim - j0;
                int need_mask = job->causal && (j0 + nc - 1 > i0);
                kerna_fa_transpose_block(job->krot, j0, nc, DH, job->DKV, coffk, kt);
                for (int g = 0; g < GG; ++g) {
                    const float *q_head = job->qrot + (size_t)(hk * G + g0 + g) * DH;
#if KERNA_HAS_AVX512
                    if (use_avx) {
                        kerna_fa_scores_avx512(q_head, i0, nr, job->DQ, kt, DH, nc, job->scale,
                                               KERNA_FA_NEG_INF, S);
                        if (need_mask) kerna_fa_causal_mask(S, nr, i0, j0, nc);
                        kerna_fa_stats_update_avx512(S, nr, md[g], ld[g], corr);
                    } else
#endif
                    {
                        kerna_fa_scores_scalar(q_head, i0, nr, job->DQ, kt, DH, nc, job->scale,
                                               KERNA_FA_NEG_INF, S);
                        if (need_mask) kerna_fa_causal_mask(S, nr, i0, j0, nc);
                        kerna_fa_stats_update_scalar(S, nr, md[g], ld[g], corr);
                    }
                }
            }
            /* pass B: recompute P and accumulate dQ / dK / dV (K and V blocks shared) */
            memset(dqblk, 0, ngg * o3 * sizeof(float));
            for (int j0 = 0; j0 < jlim; j0 += KERNA_FA_BC) {
                int nc = T - j0 < KERNA_FA_BC ? T - j0 : KERNA_FA_BC;
                if (job->causal && jlim - j0 < nc) nc = jlim - j0;
                int need_mask = job->causal && (j0 + nc - 1 > i0);
                kerna_fa_transpose_block(job->krot, j0, nc, DH, job->DKV, coffk, kt);
                kerna_fa_transpose_block(job->v, j0, nc, DH, job->DKV, coffk, vt);
                for (int g = 0; g < GG; ++g) {
                    int coffq = (hk * G + g0 + g) * DH;
                    const float *q_head = job->qrot + coffq;
                    float *dqg = dqblk + (size_t)g * o3;
#if KERNA_HAS_AVX512
                    if (use_avx) {
                        kerna_fa_scores_avx512(q_head, i0, nr, job->DQ, kt, DH, nc, job->scale,
                                               KERNA_FA_NEG_INF, S);
                        if (need_mask) kerna_fa_causal_mask(S, nr, i0, j0, nc);
                        kerna_fa_pnorm_avx512(S, nr, md[g], ld[g], 1, S);
                        kerna_fa_scores_avx512(job->dout + coffq, i0, nr, job->DQ, vt, DH, nc,
                                               1.0f, 0.0f, dP);
                        kerna_fa_dr_avx512(S, dP, nr, delta[g], job->scale, dR);
                        kerna_fa_gemm_acc_avx512(dqg, DH, nr, dR,
                                                 job->krot + coffk + (size_t)j0 * job->DKV,
                                                 job->DKV, nc, DH);
                        kerna_fa_gemm_t_acc_avx512(dkp + (size_t)j0 * job->DKV + coffk, job->DKV, nc,
                                                   dR, q_head + (size_t)i0 * job->DQ, job->DQ, nr, DH);
                        kerna_fa_gemm_t_acc_avx512(dvp + (size_t)j0 * job->DKV + coffk, job->DKV, nc,
                                                   S, job->dout + coffq + (size_t)i0 * job->DQ,
                                                   job->DQ, nr, DH);
                    } else
#endif
                    {
                        kerna_fa_scores_scalar(q_head, i0, nr, job->DQ, kt, DH, nc, job->scale,
                                               KERNA_FA_NEG_INF, S);
                        if (need_mask) kerna_fa_causal_mask(S, nr, i0, j0, nc);
                        kerna_fa_pnorm_scalar(S, nr, md[g], ld[g], 1, S);
                        kerna_fa_scores_scalar(job->dout + coffq, i0, nr, job->DQ, vt, DH, nc,
                                               1.0f, 0.0f, dP);
                        kerna_fa_dr_scalar(S, dP, nr, delta[g], job->scale, dR);
                        kerna_fa_gemm_acc_scalar(dqg, DH, nr, dR,
                                                 job->krot + coffk + (size_t)j0 * job->DKV,
                                                 job->DKV, nc, DH);
                        kerna_fa_gemm_t_acc_scalar(dkp + (size_t)j0 * job->DKV + coffk, job->DKV, nc,
                                                   dR, q_head + (size_t)i0 * job->DQ, job->DQ, nr, DH);
                        kerna_fa_gemm_t_acc_scalar(dvp + (size_t)j0 * job->DKV + coffk, job->DKV, nc,
                                                   S, job->dout + coffq + (size_t)i0 * job->DQ,
                                                   job->DQ, nr, DH);
                    }
                }
            }
            for (int g = 0; g < GG; ++g) {
                int hq = hk * G + g0 + g;
                const float *dqg = dqblk + (size_t)g * o3;
                for (int ii = 0; ii < nr; ++ii)
                    memcpy(job->dqrot + (size_t)(i0 + ii) * job->DQ + (size_t)hq * DH,
                           dqg + (size_t)ii * DH, (size_t)DH * sizeof(float));
            }
        }
    }
}

typedef struct {
    float *scratch;
    size_t stride;
    size_t dk_off;
    size_t dv_off;
    float *dkrot;
    float *dvadd;
    int T, DKV, nth;
} KernaFlashReduceJob;

static void kerna_flash_reduce_worker(void *argp, int tid, int nth_job) {
    KernaFlashReduceJob *job = (KernaFlashReduceJob *)argp;
    int r0, r1;
    kerna_split_range(job->T, tid, nth_job, &r0, &r1);
    int DKV = job->DKV;
    int n = job->nth;
    for (int i = r0; i < r1; ++i) {
        float *dkr = job->dkrot + (size_t)i * DKV;
        float *dvr = job->dvadd + (size_t)i * DKV;
        for (int d = 0; d < DKV; ++d) {
            float sk = 0.0f, sv = 0.0f;
            for (int t = 0; t < n; ++t) {
                sk += job->scratch[(size_t)t * job->stride + job->dk_off + (size_t)i * DKV + d];
                sv += job->scratch[(size_t)t * job->stride + job->dv_off + (size_t)i * DKV + d];
            }
            dkr[d] = sk;
            dvr[d] = sv;
        }
    }
}

static void kerna_grad_flash_attn_rope(KernaCtx *ctx, KernaTensor *dq, KernaTensor *dk,
                                       KernaTensor *dv, const KernaTensor *dout,
                                       const KernaTensor *q, const KernaTensor *k,
                                       const KernaTensor *v, const KernaTensor *out,
                                       int32_t period, float scale, int32_t causal, int32_t hq) {
    int T = q->rows, DQ = q->cols;
    int HQ = hq > 0 ? (int)hq : 1;
    if (HQ < 1 || DQ % HQ != 0 || (DQ & 1) != 0)
        kerna_fatal("grad_flash_attn_rope: invalid query shape / head count");
    int DH = DQ / HQ;
    int DKV = k->cols;
    if (k->rows != T || v->rows != T || v->cols != DKV || (DH & 1) != 0 || DKV % DH != 0)
        kerna_fatal("grad_flash_attn_rope: invalid k/v shapes for query head layout");
    int HKV = DKV / DH;
    if (HKV < 1 || HQ % HKV != 0)
        kerna_fatal("grad_flash_attn_rope: query head count must be a multiple of kv head count");
    int G = HQ / HKV;
    if (period <= 0) period = T;
    if (!(scale > 0.0f)) scale = 1.0f / sqrtf((float)DH);
    causal = causal ? 1 : 0;
    int nth = 1;
    long long work = (long long)T * (long long)T * (long long)DH * (long long)HQ;
    if (ctx->pool && T >= 64 && work >= KERNA_FA_MIN_WORK) nth = ctx->threads;
    size_t TDq = KERNA_FA_ALIGN16((size_t)T * (size_t)DQ);
    size_t TDkv = KERNA_FA_ALIGN16((size_t)T * (size_t)DKV);
    size_t stride = kerna_fa_bwd_stride(T, DKV, DH, G);
    float *scr = kerna_v9_reserve(2 * TDq + 3 * TDkv + (size_t)nth * stride,
                                  "could not allocate flash-attention backward scratch");
    float *qrot_d = scr;
    float *krot_d = scr + TDq;
    float *dqrot_d = scr + TDq + TDkv;
    float *dkrot_d = scr + 2 * TDq + TDkv;
    float *dvadd_d = scr + 2 * TDq + 2 * TDkv;
    kerna_fa_rope_heads(qrot_d, q->d, T, HQ, DH, period);
    kerna_fa_rope_heads(krot_d, k->d, T, HKV, DH, period);
    KernaFlashBwdJob job;
    job.qrot = qrot_d;
    job.krot = krot_d;
    job.v = v->d;
    job.dout = dout->d;
    job.o = out->d;
    job.dqrot = dqrot_d;
    job.scratch = scr + 2 * TDq + 3 * TDkv;
    job.stride = stride;
    job.scale = scale;
    job.T = T;
    job.DH = DH;
    job.HQ = HQ;
    job.HKV = HKV;
    job.G = G;
    job.DQ = DQ;
    job.DKV = DKV;
    job.nq = (T + KERNA_FA_BR - 1) / KERNA_FA_BR;
    job.causal = causal;
    job.use_avx = KERNA_HAS_AVX512 && kerna_simd_enabled();
    job.next_w = 0;
    if (nth > 1) kerna_pool_run(ctx->pool, kerna_flash_bwd_worker, &job);
    else kerna_flash_bwd_worker(&job, 0, 1);
    /* reduce per-thread dK / dV partials (fixed tid order) */
    size_t dk_off = 2 * KERNA_FA_ALIGN16((size_t)DH * KERNA_FA_BC)
                  + 3 * KERNA_FA_ALIGN16((size_t)KERNA_FA_BR * KERNA_FA_BC)
                  + kerna_fa_gg(G) * KERNA_FA_ALIGN16((size_t)KERNA_FA_BR * (size_t)DH);
    KernaFlashReduceJob rjob;
    rjob.scratch = scr + 2 * TDq + 3 * TDkv;
    rjob.stride = stride;
    rjob.dk_off = dk_off;
    rjob.dv_off = dk_off + KERNA_FA_ALIGN16((size_t)T * (size_t)DKV);
    rjob.dkrot = dkrot_d;
    rjob.dvadd = dvadd_d;
    rjob.T = T;
    rjob.DKV = DKV;
    rjob.nth = nth;
    if (nth > 1) kerna_pool_run(ctx->pool, kerna_flash_reduce_worker, &rjob);
    else kerna_flash_reduce_worker(&rjob, 0, 1);
    /* accumulate gradients into caller adjoint slabs */
    for (size_t i = 0; i < (size_t)T * (size_t)DKV; ++i) dv->d[i] += dvadd_d[i];
    kerna_fa_grad_rope_heads(dq->d, dqrot_d, T, HQ, DH, period);
    kerna_fa_grad_rope_heads(dk->d, dkrot_d, T, HKV, DH, period);
}

/* v1.1.0: single-token streaming KV decode for autoregressive generation.
 *
 * flash_attn_decode(q_t, k_t, v_t, kcache, vcache, pos [, period [, scale [, hq]]])
 *   q_t      : [1, HQ*dh]    query for the token at absolute position `pos`
 *   k_t, v_t : [1, HKV*dh]   key / value for that token
 *   kcache   : [CAP, HKV*dh] (in/out) post-RoPE keys for positions 0..pos
 *   vcache   : [CAP, HKV*dh] (in/out) raw values for positions 0..pos
 *   pos      : i32 absolute position of the new token (0 <= pos < CAP)
 *   period   : i32 RoPE period (<= 0 -> CAP)
 *   scale    : f32 (<= 0 -> 1/sqrt(dh))
 *   hq       : i32 query head count (HQ % HKV == 0, GQA group G = HQ/HKV)
 *
 * One call: rotate q_t / k_t at position `pos`, append (krot, v_t) to the
 * caches, then compute the causal attention of this single query over cache
 * rows 0..pos (softmax over pos+1 keys per query head). Cost is O(pos*HQ*dh)
 * per token - the [T, T] score matrix is never recomputed. KV cache footprint
 * = 2 * CAP * HKV * dh * 4 bytes (f32), independent of HQ (GQA vs MHA).
 */
static void kerna_flash_attn_decode(KernaCtx *ctx, KernaTensor *out,
                                    const KernaTensor *q, const KernaTensor *k,
                                    const KernaTensor *v,
                                    KernaTensor *kcache, KernaTensor *vcache,
                                    int32_t pos, int32_t period, float scale, int32_t hq) {
    (void)ctx;
    int DQ = q->cols;
    int HQ = hq > 0 ? (int)hq : 1;
    if (HQ < 1 || DQ % HQ != 0 || (DQ & 1) != 0)
        kerna_fatal("flash_attn_decode: invalid query shape / head count");
    int DH = DQ / HQ;
    int DKV = k->cols;
    int CAP = kcache->rows;
    if (q->rows != 1 || k->rows != 1 || v->rows != 1 || v->cols != DKV ||
        vcache->rows != CAP || vcache->cols != DKV || kcache->cols != DKV ||
        (DH & 1) != 0 || DKV % DH != 0)
        kerna_fatal("flash_attn_decode: invalid shapes");
    int HKV = DKV / DH;
    if (HKV < 1 || HQ % HKV != 0)
        kerna_fatal("flash_attn_decode: query head count must be a multiple of kv head count");
    int G = HQ / HKV;
    if (pos < 0 || pos >= CAP) kerna_fatal("flash_attn_decode: pos out of cache range");
    if (period <= 0) period = CAP;
    if (!(scale > 0.0f)) scale = 1.0f / sqrtf((float)DH);
    int L = (int)pos + 1;
    size_t off = KERNA_FA_ALIGN16((size_t)L);
    float *scr = kerna_v9_reserve(off + (size_t)HQ * DH + (size_t)HKV * DH,
                                  "could not allocate flash decode scratch");
    float *scores = scr;
    float *qrot = scr + off;
    float *krot = qrot + HQ * DH;
    KernaRopeCache *tab = kerna_rope_get_table(period, DH);
    int ppos = (int)pos % period;
    const float *cf = tab->fc + (size_t)ppos * DH;
    const float *sf = tab->fs + (size_t)ppos * DH;
    for (int h = 0; h < HQ; ++h) {
        const float *xr = q->d + (size_t)h * DH;
        float *yr = qrot + (size_t)h * DH;
        for (int kk = 0; kk < DH; kk += 2) {
            float x0 = xr[kk], x1 = xr[kk + 1];
            yr[kk] = x0 * cf[kk] + x1 * sf[kk];
            yr[kk + 1] = x0 * cf[kk + 1] + x1 * sf[kk + 1];
        }
    }
    for (int h = 0; h < HKV; ++h) {
        const float *xr = k->d + (size_t)h * DH;
        float *yr = krot + (size_t)h * DH;
        for (int kk = 0; kk < DH; kk += 2) {
            float x0 = xr[kk], x1 = xr[kk + 1];
            yr[kk] = x0 * cf[kk] + x1 * sf[kk];
            yr[kk + 1] = x0 * cf[kk + 1] + x1 * sf[kk + 1];
        }
    }
    memcpy(kcache->d + (size_t)pos * DKV, krot, (size_t)DKV * sizeof(float));
    memcpy(vcache->d + (size_t)pos * DKV, v->d, (size_t)DKV * sizeof(float));
    for (int h = 0; h < HQ; ++h) {
        int hk = h / G;
        const float *qh = qrot + (size_t)h * DH;
        const float *kc = kcache->d + (size_t)hk * DH;
        const float *vc = vcache->d + (size_t)hk * DH;
        float m = -1.0e30f;
        for (int j = 0; j < L; ++j) {
            const float *kj = kc + (size_t)j * DKV;
            float s = 0.0f;
            for (int d = 0; d < DH; ++d) s += qh[d] * kj[d];
            s *= scale;
            scores[j] = s;
            if (s > m) m = s;
        }
        double sum = 0.0;
        float *orow = out->d + (size_t)h * DH;
        for (int d = 0; d < DH; ++d) orow[d] = 0.0f;
        for (int j = 0; j < L; ++j) {
            float x = scores[j] - m;
            float e = (x < -88.0f) ? 0.0f : expf(x);
            sum += (double)e;
            const float *vj = vc + (size_t)j * DKV;
            for (int d = 0; d < DH; ++d) orow[d] += e * vj[d];
        }
        float inv = (float)(1.0 / sum);
        for (int d = 0; d < DH; ++d) orow[d] *= inv;
    }
}

/* ========================================================================= */
/* v1.2.0: INT8 quantized streaming KV decode (flash_attn_decode_i8)         */
/* ========================================================================= */
/*
 * flash_attn_decode_i8(q_t, k_t, v_t, kcache, vcache, pos [, period [, scale [, hq]]])
 *
 * Same contract as flash_attn_decode, but the KV cache is stored as signed
 * INT8 codes with one f32 dequant scale per (row, kv head):
 *
 *   kcache, vcache : [CAP, DKV/4 + HKV] f32 tensors (in/out).
 *     For row j, bytes [0, DKV) of the row hold DKV signed int8 codes (four
 *     codes per f32 word, little-endian: byte b = component b of the row);
 *     the HKV floats at word offset DKV/4 are the per-head scales.
 *
 * Quantization per (row, head): scale = amax / 127, code = clamp(round(
 * x / scale), -127, 127) (round half away from zero through kerna_q8_round,
 * the same rule as the v0.4.0 W8A8 weight quantizer). One code costs 8 bits
 * plus 32/dh scale bits, so the cache is ~2.67x (dh=8) / ~3.2x (dh=16)
 * smaller than the f32 GQA cache and ~10.7x smaller than MHA f32.
 *
 * K/V are dequantized on the fly in registers (no f32 cache copy exists).
 * Inference-only; accuracy vs f32 decode is measured in tests/test_v12_*.
 */
static int8_t kerna_q8_round(float v);

#if KERNA_HAS_AVX512
static inline float kerna_i8_dot_avx512(const uint8_t *codes, const float *q, int dh) {
    __m512 acc = _mm512_setzero_ps();
    int d = 0;
    for (; d + 16 <= dh; d += 16) {
        __m128i b = _mm_loadu_si128((const __m128i *)(const void *)(codes + d));
        acc = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(b)),
                              _mm512_loadu_ps(q + d), acc);
    }
    int rem = dh - d;
    if (rem > 0) {
        __mmask16 m = (__mmask16)((1u << rem) - 1u);
        __m128i b = _mm_maskz_loadu_epi8(m, (const void *)(codes + d));
        acc = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(b)),
                              _mm512_maskz_loadu_ps(m, q + d), acc);
    }
    return _mm512_reduce_add_ps(acc);
}

static inline void kerna_i8_vacc_avx512(float *orow, const uint8_t *codes, int dh, float w) {
    __m512 vw = _mm512_set1_ps(w);
    int d = 0;
    for (; d + 16 <= dh; d += 16) {
        __m128i b = _mm_loadu_si128((const __m128i *)(const void *)(codes + d));
        _mm512_storeu_ps(orow + d, _mm512_fmadd_ps(vw, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(b)),
                                                   _mm512_loadu_ps(orow + d)));
    }
    int rem = dh - d;
    if (rem > 0) {
        __mmask16 m = (__mmask16)((1u << rem) - 1u);
        __m128i b = _mm_maskz_loadu_epi8(m, (const void *)(codes + d));
        _mm512_mask_storeu_ps(orow + d, m,
            _mm512_fmadd_ps(vw, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(b)),
                            _mm512_maskz_loadu_ps(m, orow + d)));
    }
}
#endif

static inline float kerna_i8_dot_scalar(const uint8_t *codes, const float *q, int dh) {
    float s = 0.0f;
    for (int d = 0; d < dh; ++d) s += q[d] * (float)(int8_t)codes[d];
    return s;
}

static void kerna_i8_vacc_scalar(float *orow, const uint8_t *codes, int dh, float w) {
    for (int d = 0; d < dh; ++d) orow[d] += w * (float)(int8_t)codes[d];
}

/* per-head symmetric INT8 quantization: scale = amax/127 -> codes + scale */
static float kerna_kv_quant_head(const float *src, int dh, uint8_t *codes) {
    float amax = 0.0f;
    for (int d = 0; d < dh; ++d) {
        float a = src[d] < 0.0f ? -src[d] : src[d];
        if (a > amax) amax = a;
    }
    float sc = amax / 127.0f;
    float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    for (int d = 0; d < dh; ++d) codes[d] = (uint8_t)(int8_t)kerna_q8_round(src[d] * inv);
    return sc;
}

static void kerna_flash_attn_decode_i8(KernaCtx *ctx, KernaTensor *out,
                                       const KernaTensor *q, const KernaTensor *k,
                                       const KernaTensor *v,
                                       KernaTensor *kcache, KernaTensor *vcache,
                                       int32_t pos, int32_t period, float scale, int32_t hq) {
    (void)ctx;
    int DQ = q->cols;
    int HQ = hq > 0 ? (int)hq : 1;
    if (HQ < 1 || DQ % HQ != 0 || (DQ & 1) != 0)
        kerna_fatal("flash_attn_decode_i8: invalid query shape / head count");
    int DH = DQ / HQ;
    int DKV = k->cols;
    int CAP = kcache->rows;
    if (q->rows != 1 || k->rows != 1 || v->rows != 1 || v->cols != DKV ||
        vcache->rows != CAP || vcache->cols != kcache->cols ||
        (DH & 1) != 0 || DKV % DH != 0)
        kerna_fatal("flash_attn_decode_i8: invalid shapes");
    int HKV = DKV / DH;
    if (HKV < 1 || HQ % HKV != 0)
        kerna_fatal("flash_attn_decode_i8: query head count must be a multiple of kv head count");
    int rowWords = DKV / 4 + HKV;
    if ((DKV & 3) != 0 || kcache->cols != rowWords)
        kerna_fatal("flash_attn_decode_i8: cache width must be DKV/4 + HKV (packed int8 + per-head f32 scale)");
    int G = HQ / HKV;
    if (pos < 0 || pos >= CAP) kerna_fatal("flash_attn_decode_i8: pos out of cache range");
    if (period <= 0) period = CAP;
    if (!(scale > 0.0f)) scale = 1.0f / sqrtf((float)DH);
    int L = (int)pos + 1;
    size_t off = KERNA_FA_ALIGN16((size_t)L);
    float *scr = kerna_v9_reserve(off + (size_t)HQ * DH + (size_t)HKV * DH,
                                  "could not allocate flash decode scratch");
    float *scores = scr;
    float *qrot = scr + off;
    float *krot = qrot + HQ * DH;
    KernaRopeCache *tab = kerna_rope_get_table(period, DH);
    int ppos = (int)pos % period;
    const float *cf = tab->fc + (size_t)ppos * DH;
    const float *sf = tab->fs + (size_t)ppos * DH;
    for (int h = 0; h < HQ; ++h) {
        const float *xr = q->d + (size_t)h * DH;
        float *yr = qrot + (size_t)h * DH;
        for (int kk = 0; kk < DH; kk += 2) {
            float x0 = xr[kk], x1 = xr[kk + 1];
            yr[kk] = x0 * cf[kk] + x1 * sf[kk];
            yr[kk + 1] = x0 * cf[kk + 1] + x1 * sf[kk + 1];
        }
    }
    for (int h = 0; h < HKV; ++h) {
        const float *xr = k->d + (size_t)h * DH;
        float *yr = krot + (size_t)h * DH;
        for (int kk = 0; kk < DH; kk += 2) {
            float x0 = xr[kk], x1 = xr[kk + 1];
            yr[kk] = x0 * cf[kk] + x1 * sf[kk];
            yr[kk + 1] = x0 * cf[kk + 1] + x1 * sf[kk + 1];
        }
    }
    /* append quantized K (post-RoPE) and V at row `pos` */
    {
        uint8_t *krow = (uint8_t *)(kcache->d + (size_t)pos * rowWords);
        uint8_t *vrow = (uint8_t *)(vcache->d + (size_t)pos * rowWords);
        float *ksc = kcache->d + (size_t)pos * rowWords + DKV / 4;
        float *vsc = vcache->d + (size_t)pos * rowWords + DKV / 4;
        for (int h = 0; h < HKV; ++h) {
            ksc[h] = kerna_kv_quant_head(krot + (size_t)h * DH, DH, krow + (size_t)h * DH);
            vsc[h] = kerna_kv_quant_head(v->d + (size_t)h * DH, DH, vrow + (size_t)h * DH);
        }
    }
    int use_avx = KERNA_HAS_AVX512 && kerna_simd_enabled();
    for (int h = 0; h < HQ; ++h) {
        int hk = h / G;
        const float *qh = qrot + (size_t)h * DH;
        float m = -1.0e30f;
#if KERNA_HAS_AVX512
        if (use_avx && DH == 16) {
            /* dh=16: one 16-wide product per key row, in-register V accumulator */
            __m512 qv = _mm512_loadu_ps(qh);
            for (int j = 0; j < L; ++j) {
                const uint8_t *kb = (const uint8_t *)(kcache->d + (size_t)j * rowWords) + (size_t)hk * 16;
                __m128i b = _mm_loadu_si128((const __m128i *)(const void *)kb);
                __m512 p = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(b)), qv);
                float s = _mm512_reduce_add_ps(p) * kcache->d[(size_t)j * rowWords + DKV / 4 + hk] * scale;
                scores[j] = s;
                if (s > m) m = s;
            }
        } else if (use_avx && DH == 8) {
            /* dh=8: 8-wide product per key row (256-bit), scalar-free hsum */
            __m256 qv = _mm256_loadu_ps(qh);
            for (int j = 0; j < L; ++j) {
                const uint8_t *kb = (const uint8_t *)(kcache->d + (size_t)j * rowWords) + (size_t)hk * 8;
                __m128i b = _mm_loadl_epi64((const __m128i *)(const void *)kb);
                __m256 p = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(b)), qv);
                __m128 s4 = _mm_add_ps(_mm256_castps256_ps128(p), _mm256_extractf128_ps(p, 1));
                s4 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
                s4 = _mm_add_ss(s4, _mm_shuffle_ps(s4, s4, 1));
                float s = _mm_cvtss_f32(s4) * kcache->d[(size_t)j * rowWords + DKV / 4 + hk] * scale;
                scores[j] = s;
                if (s > m) m = s;
            }
        } else
#endif
        {
            for (int j = 0; j < L; ++j) {
                const uint8_t *kb = (const uint8_t *)(kcache->d + (size_t)j * rowWords) + (size_t)hk * DH;
                float ksc = kcache->d[(size_t)j * rowWords + DKV / 4 + hk];
#if KERNA_HAS_AVX512
                float ak = use_avx ? kerna_i8_dot_avx512(kb, qh, DH) : kerna_i8_dot_scalar(kb, qh, DH);
#else
                float ak = kerna_i8_dot_scalar(kb, qh, DH);
#endif
                float s = ak * ksc * scale;
                scores[j] = s;
                if (s > m) m = s;
            }
        }
        double sum = 0.0;
        float *orow = out->d + (size_t)h * DH;
        for (int d = 0; d < DH; ++d) orow[d] = 0.0f;
#if KERNA_HAS_AVX512
        if (use_avx && (DH == 16 || DH == 8)) {
            if (DH == 16) {
                __m512 acc = _mm512_setzero_ps();
                for (int j = 0; j < L; ++j) {
                    float x = scores[j] - m;
                    float e = (x < -88.0f) ? 0.0f : expf(x);
                    sum += (double)e;
                    const uint8_t *vb = (const uint8_t *)(vcache->d + (size_t)j * rowWords) + (size_t)hk * 16;
                    float w = e * vcache->d[(size_t)j * rowWords + DKV / 4 + hk];
                    __m128i b = _mm_loadu_si128((const __m128i *)(const void *)vb);
                    acc = _mm512_fmadd_ps(_mm512_set1_ps(w),
                                          _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(b)), acc);
                }
                _mm512_storeu_ps(orow, acc);
            } else {
                __m256 acc = _mm256_setzero_ps();
                for (int j = 0; j < L; ++j) {
                    float x = scores[j] - m;
                    float e = (x < -88.0f) ? 0.0f : expf(x);
                    sum += (double)e;
                    const uint8_t *vb = (const uint8_t *)(vcache->d + (size_t)j * rowWords) + (size_t)hk * 8;
                    float w = e * vcache->d[(size_t)j * rowWords + DKV / 4 + hk];
                    __m128i b = _mm_loadl_epi64((const __m128i *)(const void *)vb);
                    acc = _mm256_fmadd_ps(_mm256_set1_ps(w),
                                          _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(b)), acc);
                }
                _mm256_storeu_ps(orow, acc);
            }
        } else
#endif
        {
            for (int j = 0; j < L; ++j) {
                float x = scores[j] - m;
                float e = (x < -88.0f) ? 0.0f : expf(x);
                sum += (double)e;
                const uint8_t *vb = (const uint8_t *)(vcache->d + (size_t)j * rowWords) + (size_t)hk * DH;
                float vscv = vcache->d[(size_t)j * rowWords + DKV / 4 + hk];
                float w = e * vscv;
#if KERNA_HAS_AVX512
                if (use_avx) kerna_i8_vacc_avx512(orow, vb, DH, w);
                else kerna_i8_vacc_scalar(orow, vb, DH, w);
#else
                kerna_i8_vacc_scalar(orow, vb, DH, w);
#endif
            }
        }
        float inv = (float)(1.0 / sum);
        for (int d = 0; d < DH; ++d) orow[d] *= inv;
    }
}


/* ========================================================================= */
/* v1.3.0: mixed-precision GALA-style KV decode (base INT8 + stage INT4)     */
/* ========================================================================= */
/*
 * flash_attn_decode_gala_i84(q_t, k_t, v_t, kcache, vcache, pos
 *                            [, period [, scale [, hq [, pos_dims [, scale_f16]]]]])
 *
 * Same argument contract as flash_attn_decode_i8, but every quantized cache
 * row stores a per-(row, kv-head) symmetric INT8 "base" plus a symmetric
 * INT4 "stage" residual on the content channels (GALA-8 style base 8-bit +
 * stage 4-bit, Track B KV-compression result).
 *
 *   kcache : [CAP, ROW_WK] f32, vcache : [CAP, ROW_WV] f32 (in/out).
 *   scale_f16 = 0 (default, v1.3.0 f32-scale layout):
 *     ROW_WK = DKV/4 + ceil(HKV*(dh - pos_dims)/8) + HKV + (HKV if HKV*(dh-pos_dims) > 0)
 *     ROW_WV = DKV/4 + ceil(HKV*dh/8)             + HKV + HKV
 *     scales: base scale per (row, kv head) f32, then stage scale per head f32.
 *   scale_f16 = 1 (v1.5.0 packed IEEE binary16 scales):
 *     ROW_WK = DKV/4 + ceil(HKV*(dh - pos_dims)/8) + HKV
 *     ROW_WV = DKV/4 + ceil(HKV*dh/8)             + HKV
 *     scales: ONE f32 word per (row, kv head): low 16 bits = base scale
 *     (IEEE fp16), high 16 bits = stage scale (IEEE fp16, 0 if no stage).
 *     The scale is round-tripped through binary16 before quantizing, so the
 *     stored f16 scale is the exact scale both encoder and decoder use.
 *   Row layout (f32 words):
 *       [0, DKV/4)                    base INT8 codes, 4 per f32 word
 *                                     (little-endian: byte b = component b,
 *                                     head-major: head h, dim d -> h*DH + d)
 *       [DKV/4, DKV/4 + SW)           stage INT4 residual nibbles, 8 per f32
 *                                     word: nibble n -> byte n/2, low nibble
 *                                     if n is even else high nibble; 4-bit
 *                                     two's complement value in [-7, 7]
 *       [DKV/4 + SW, + HKV)           base scale per (row, kv head), f32
 *       [DKV/4 + SW + HKV, + HKV)     stage scale per (row, kv head), f32
 *                                     (f32-scale layout only)
 *
 *   Positional (RoPE) channels exist in the KEY only: per head, K dims
 *   [0, NC) with NC = DH - POS_D are the "content" dims (base + stage); the
 *   LAST POS_D dims of every head are the slowest-rotating RoPE channels and
 *   stay at base INT8 only (no stage nibble) -> the positional key component
 *   is never below 8 bits (Track B TALA finding: low-precision positional
 *   keys collapse long-range lookup).  V has no positional component, so all
 *   DH dims of V are stage-refined (NCV = DH).
 *
 *   Head dims (v1.5.0 measured): dh=8 (256-bit), dh=16/32/48/64..256
 *   multiples of 16 (AVX-512 16-dim chunk kernels - dh=16 is one chunk,
 *   dh=32 two, dh=64 four), everything else scalar fallback.
 *
 * Quantization per (row, kv head), round half away from zero (kerna_q8_round
 * rule for the base, the same rule clamped to +-7 for the stage):
 *   s8 = amax(x)/127;  c = clamp(round(x/s8), -127, 127);  base = c * s8
 *   r  = x - base on the content dims [0, NC)
 *   s4 = amax(r)/7;    w = clamp(round(r/s4), -7, 7);      stage = w * s4
 *   recon[d] = base[d] + (d < NC ? stage[d] : 0)       (s8=0 -> c=0, s4=0 -> w=0)
 *
 * K/V are reconstructed on the fly in registers (code * s8 + stage code * s4);
 * no f32 cache copy exists.  Inference-only.
 */
static inline int kerna_i4_round(float v) {
    if (v >= 7.0f) return 7;
    if (v <= -7.0f) return -7;
    return (int)(v >= 0.0f ? (int)(v + 0.5f) : (int)(v - 0.5f));
}

static inline int kerna_i4_get(const uint8_t *stage, int slot) {
    uint8_t b = stage[slot >> 1];
    int v = (slot & 1) ? (int)(b >> 4) : (int)(b & 0x0F);
    return (v & 8) ? v - 16 : v;
}

/* v1.6.0: runtime switch for the F16C conversion path (default on when
 * compiled in; KERNA_F16C=0|scalar|off keeps the v1.5.0 software converter). */
static int g_kerna_f16c_mode = -1;
static int kerna_f16c_init(void) {
#if KERNA_HAS_F16C
    const char *env = getenv("KERNA_F16C");
    int on = 1;
    if (env && *env) {
        if (strcmp(env, "0") == 0 || strcmp(env, "scalar") == 0 || strcmp(env, "off") == 0) on = 0;
    }
    g_kerna_f16c_mode = on;
#endif
    return g_kerna_f16c_mode < 0 ? 0 : g_kerna_f16c_mode;
}
static inline int kerna_f16c_enabled(void) {
#if KERNA_HAS_F16C
    /* hot path: one global load + predicted branch (init once on first call) */
    return (g_kerna_f16c_mode >= 0) ? g_kerna_f16c_mode : kerna_f16c_init();
#else
    return 0;
#endif
}

/* v1.5.0: IEEE 754 binary32 <-> binary16 conversion (round to nearest, ties to
 * even; subnormals, Inf and NaN handled).  v1.6.0: when compiled with F16C and
 * KERNA_F16C is not turned off, one hardware instruction (_cvtss_sh /
 * _cvtsh_ss) does the conversion; results are bit-identical to the software
 * integer bit-operation fallback below for every finite and infinite value,
 * and both paths can be verified against torch.float16 bit-for-bit. */
static inline uint16_t kerna_f32_to_f16_bits_hw(float f, int hw) {
#if KERNA_HAS_F16C
    if (hw)
        return (uint16_t)_cvtss_sh(f, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
#else
    (void)hw;
#endif
    uint32_t x;
    memcpy(&x, &f, sizeof(x));
    uint16_t sign = (uint16_t)((x >> 16) & 0x8000u);
    uint32_t ax = x & 0x7FFFFFFFu;
    if (ax > 0x7F800000u) return (uint16_t)(sign | 0x7E00u);   /* NaN -> quiet NaN */
    if (ax >= 0x7F800000u) return (uint16_t)(sign | 0x7C00u);  /* Inf */
    if (ax >= 0x477FF000u) return (uint16_t)(sign | 0x7C00u);  /* >= 65520 rounds to Inf */
    int e = (int)(ax >> 23) - 127;
    uint32_t m = ax & 0x007FFFFFu;
    uint32_t h;
    if (e > -15) {
        /* normal binary16: 10-bit mantissa, round the 13 dropped bits to even */
        int he = e + 15;
        uint32_t hm = m >> 13;
        uint32_t rem = m & 0x1FFFu;
        if (rem > 0x1000u || (rem == 0x1000u && (hm & 1u))) {
            hm++;
            if (hm == 0x400u) { hm = 0; he++; }
        }
        if (he >= 31) return (uint16_t)(sign | 0x7C00u);
        h = ((uint32_t)he << 10) | hm;
    } else {
        /* subnormal (or rounds to zero): m2 is the 24-bit significand */
        uint32_t m2 = m | 0x00800000u;
        int sh = (-14 - e) + 13;
        if (sh > 24) {
            h = 0;
        } else {
            uint32_t hm = m2 >> sh;
            uint32_t remmask = (1u << sh) - 1u;
            uint32_t rem = m2 & remmask;
            uint32_t half = 1u << (sh - 1);
            if (rem > half || (rem == half && (hm & 1u))) hm++;
            h = hm;   /* a carry out of 1023 becomes the smallest normal */
        }
    }
    return (uint16_t)(sign | (uint16_t)h);
}

static inline uint16_t kerna_f32_to_f16_bits(float f) {
    return kerna_f32_to_f16_bits_hw(f, kerna_f16c_enabled());
}
static inline float kerna_f16_bits_to_f32_hw(uint16_t h, int hw) {
#if KERNA_HAS_F16C
    if (hw) return _cvtsh_ss(h);
#else
    (void)hw;
#endif
    uint32_t sign = ((uint32_t)h & 0x8000u) << 16;
    uint32_t e = ((uint32_t)h >> 10) & 0x1Fu;
    uint32_t m = (uint32_t)h & 0x3FFu;
    uint32_t x;
    if (e >= 1u && e <= 30u) {
        x = sign | ((e + 112u) << 23) | (m << 13);   /* normal: fast path */
    } else if (e == 0) {
        if (m == 0) {
            x = sign;
        } else {
            int sh = 0;
            while (!(m & 0x400u)) { m <<= 1; sh++; }
            m &= 0x3FFu;
            x = sign | ((uint32_t)(113 - sh) << 23) | (m << 13);
        }
    } else {
        x = sign | 0x7F800000u | (m << 13);
    }
    float f;
    memcpy(&f, &x, sizeof(f));
    return f;
}

#if KERNA_HAS_AVX512
/* 8 bytes (16 nibbles) -> 16 sign-extended int8 lanes (lane n = nibble n). */
static inline __m128i kerna_i4_unpack16(const uint8_t *p) {
    __m128i x = _mm_loadl_epi64((const __m128i *)(const void *)p);
    __m128i lo = _mm_and_si128(x, _mm_set1_epi8(0x0F));
    __m128i hi = _mm_and_si128(_mm_srli_epi16(x, 4), _mm_set1_epi8(0x0F));
    __m128i nib = _mm_unpacklo_epi8(lo, hi);
    __m128i neg = _mm_and_si128(
        _mm_cmpeq_epi8(_mm_and_si128(nib, _mm_set1_epi8(8)), _mm_set1_epi8(8)),
        _mm_set1_epi8((char)0xF8));
    return _mm_or_si128(nib, neg);
}
#endif

/* Quantize one DKV-wide row (HKV heads) of `src` into the GALA i8+4 layout
 * (f32 scales). `NC` is the per-head content width (dims [0, NC) get the stage
 * residual); NC must be even; NC == 0 stores the base INT8 field only. */
static void kerna_gala_quant_row(const float *src, int DH, int HKV, int NC,
                                 uint8_t *base_codes, uint8_t *stage_bytes,
                                 float *base_scale, float *stage_scale) {
    for (int h = 0; h < HKV; ++h) {
        const float *x = src + (size_t)h * DH;
        float amax = 0.0f;
        for (int d = 0; d < DH; ++d) {
            float a = x[d] < 0.0f ? -x[d] : x[d];
            if (a > amax) amax = a;
        }
        float s8 = amax / 127.0f;
        float inv8 = (s8 > 0.0f) ? (1.0f / s8) : 0.0f;
        uint8_t *codes = base_codes + (size_t)h * DH;
        for (int d = 0; d < DH; ++d)
            codes[d] = (uint8_t)(int8_t)kerna_q8_round(x[d] * inv8);
        float s4 = 0.0f;
        if (NC > 0) {
            float amax_r = 0.0f;
            for (int d = 0; d < NC; ++d) {
                float r = x[d] - (float)(int8_t)codes[d] * s8;
                float a = r < 0.0f ? -r : r;
                if (a > amax_r) amax_r = a;
            }
            s4 = amax_r / 7.0f;
            float inv4 = (s4 > 0.0f) ? (1.0f / s4) : 0.0f;
            uint8_t *st = stage_bytes + (size_t)h * (NC / 2);
            for (int d = 0; d < NC; d += 2) {
                int w0 = 0, w1 = 0;
                if (s4 > 0.0f) {
                    w0 = kerna_i4_round((x[d] - (float)(int8_t)codes[d] * s8) * inv4);
                    w1 = kerna_i4_round((x[d + 1] - (float)(int8_t)codes[d + 1] * s8) * inv4);
                }
                st[d >> 1] = (uint8_t)((w0 & 0x0F) | ((w1 & 0x0F) << 4));
            }
        }
        base_scale[h] = s8;
        if (stage_scale) stage_scale[h] = s4;
    }
}

/* v1.5.0: quantize one DKV-wide row into the GALA i8+4 layout with packed
 * f16 scales: per (row, kv head) ONE f32 word holds two IEEE binary16 values
 * (low 16 bits = base scale s8, high 16 bits = stage scale s4, 0 if no stage).
 * The scale is round-tripped through binary16 BEFORE quantizing, so the codes
 * and the residual are computed against the exact scale the decoder reads. */
static void kerna_gala_quant_row_f16(const float *src, int DH, int HKV, int NC,
                                     uint8_t *base_codes, uint8_t *stage_bytes,
                                     float *scale_words) {
    int has_stage = NC > 0;
    int hw = kerna_f16c_enabled();
    for (int h = 0; h < HKV; ++h) {
        const float *x = src + (size_t)h * DH;
        float amax = 0.0f;
        for (int d = 0; d < DH; ++d) {
            float a = x[d] < 0.0f ? -x[d] : x[d];
            if (a > amax) amax = a;
        }
        float s8 = kerna_f16_bits_to_f32_hw(kerna_f32_to_f16_bits_hw(amax / 127.0f, hw), hw);
        if (!(s8 < 6.6e4f)) s8 = 65504.0f;   /* binary16 overflow -> saturate to max finite */
        float inv8 = (s8 > 0.0f) ? (1.0f / s8) : 0.0f;
        uint8_t *codes = base_codes + (size_t)h * DH;
        for (int d = 0; d < DH; ++d) {
            int c = (int)kerna_q8_round(x[d] * inv8);
            if (c > 127) c = 127;
            if (c < -127) c = -127;
            codes[d] = (uint8_t)(int8_t)c;
        }
        float s4 = 0.0f;
        if (has_stage) {
            float amax_r = 0.0f;
            for (int d = 0; d < NC; ++d) {
                float r = x[d] - (float)(int8_t)codes[d] * s8;
                float a = r < 0.0f ? -r : r;
                if (a > amax_r) amax_r = a;
            }
            s4 = kerna_f16_bits_to_f32_hw(kerna_f32_to_f16_bits_hw(amax_r / 7.0f, hw), hw);
            if (!(s4 < 6.6e4f)) s4 = 65504.0f;
            float inv4 = (s4 > 0.0f) ? (1.0f / s4) : 0.0f;
            uint8_t *st = stage_bytes + (size_t)h * (NC / 2);
            for (int d = 0; d < NC; d += 2) {
                int w0 = 0, w1 = 0;
                if (s4 > 0.0f) {
                    w0 = kerna_i4_round((x[d] - (float)(int8_t)codes[d] * s8) * inv4);
                    w1 = kerna_i4_round((x[d + 1] - (float)(int8_t)codes[d + 1] * s8) * inv4);
                }
                st[d >> 1] = (uint8_t)((w0 & 0x0F) | ((w1 & 0x0F) << 4));
            }
        }
        uint16_t h8 = kerna_f32_to_f16_bits_hw(s8, hw);
        uint16_t h4 = has_stage ? kerna_f32_to_f16_bits_hw(s4, hw) : (uint16_t)0u;
        uint32_t w = (uint32_t)h8 | ((uint32_t)h4 << 16);
        memcpy(&scale_words[h], &w, sizeof(w));
    }
}

/* v1.6.0: 8-bit E8M0 exponent-only scale (OCP MX style: value = 2^(e-127),
 * e in [0, 254] -> range 2^-127 .. 2^+127; e=255 is reserved/NaN and never
 * stored).  The encoder picks the CEILING power of two: the minimal e with
 * 2^(e-127) >= amax/127, so every code stays inside +-127 (base) / +-7
 * (stage) with no clipping, and the scale can never underflow the way the
 * v1.5.0 binary16 scale did (amax/127 < 2^-25 -> f16 0 -> accuracy collapse):
 * E8M0 keeps a non-zero scale down to 2^-127.  One byte per scale (base
 * bytes [0, HKV), stage bytes [HKV, HKV + (has_stage ? HKV : 0)), little-
 * endian inside f32 words). */
static inline uint8_t kerna_e8m0_ceil_exp(float a) {
    if (!(a > 0.0f)) return 0;              /* zero (or NaN) -> e=0, 2^-127, codes 0 */
    uint32_t x;
    memcpy(&x, &a, sizeof(x));
    uint32_t E = (x >> 23) & 0xFFu;
    uint32_t m = x & 0x7FFFFFu;
    if (E == 0) return 0;                   /* f32 subnormal -> below 2^-126, clamp to e=0 */
    int e = (int)E + (m ? 1 : 0);           /* exact power of two -> E, else E+1 (ceiling) */
    if (e > 254) e = 254;
    return (uint8_t)e;
}
static inline float kerna_e8m0_to_f32(uint8_t e) {
    /* e >= 1: biased exponent = e, mantissa 0 -> 2^(e-127); e == 0: 2^-127
     * (f32 subnormal 0x00400000). */
    uint32_t bits = e ? ((uint32_t)e << 23) : 0x00400000u;
    float f;
    memcpy(&f, &bits, sizeof(f));
    return f;
}
static inline float kerna_e8m0_inv_f32(uint8_t e) {
    /* exact reciprocal 2^(127-e): biased exponent 254-e (e=254 -> 2^-127). */
    uint32_t bits = (e == 254) ? 0x00400000u : ((uint32_t)(254u - e) << 23);
    float f;
    memcpy(&f, &bits, sizeof(f));
    return f;
}

/* v1.6.0: quantize one DKV-wide row into the GALA i8+4 layout with one-byte
 * E8M0 scales.  `scale_bytes` points at the first scale byte of the row
 * (HKV base bytes then HKV stage bytes, stage byte 0 when NC == 0). */
static void kerna_gala_quant_row_e8m0(const float *src, int DH, int HKV, int NC,
                                      uint8_t *base_codes, uint8_t *stage_bytes,
                                      uint8_t *scale_bytes) {
    int has_stage = NC > 0;
    for (int h = 0; h < HKV; ++h) {
        const float *x = src + (size_t)h * DH;
        float amax = 0.0f;
        for (int d = 0; d < DH; ++d) {
            float a = x[d] < 0.0f ? -x[d] : x[d];
            if (a > amax) amax = a;
        }
        uint8_t e8 = kerna_e8m0_ceil_exp(amax / 127.0f);
        float s8 = kerna_e8m0_to_f32(e8);
        float inv8 = kerna_e8m0_inv_f32(e8);
        uint8_t *codes = base_codes + (size_t)h * DH;
        for (int d = 0; d < DH; ++d) {
            int c = (int)kerna_q8_round(x[d] * inv8);
            if (c > 127) c = 127;
            if (c < -127) c = -127;
            codes[d] = (uint8_t)(int8_t)c;
        }
        uint8_t e4 = 0;
        if (has_stage) {
            float amax_r = 0.0f;
            for (int d = 0; d < NC; ++d) {
                float r = x[d] - (float)(int8_t)codes[d] * s8;
                float a = r < 0.0f ? -r : r;
                if (a > amax_r) amax_r = a;
            }
            e4 = kerna_e8m0_ceil_exp(amax_r / 7.0f);
            float s4 = kerna_e8m0_to_f32(e4);
            float inv4 = kerna_e8m0_inv_f32(e4);
            uint8_t *st = stage_bytes + (size_t)h * (NC / 2);
            for (int d = 0; d < NC; d += 2) {
                int w0 = 0, w1 = 0;
                if (amax_r > 0.0f) {
                    w0 = kerna_i4_round((x[d] - (float)(int8_t)codes[d] * s8) * inv4);
                    w1 = kerna_i4_round((x[d + 1] - (float)(int8_t)codes[d + 1] * s8) * inv4);
                }
                st[d >> 1] = (uint8_t)((w0 & 0x0F) | ((w1 & 0x0F) << 4));
            }
        }
        scale_bytes[h] = e8;
        if (has_stage) scale_bytes[HKV + h] = e4;
    }
}

/* Read base (s8) / stage (s4) scale of (row, kv head hk).
 * fmt 0 (f32 layout): base at row[DKVW+SW+hk], stage at row[DKVW+SW+HKV+hk]
 *   (absent when !has_stage).
 * fmt 1 (f16 layout): one word at row[DKVW+SW+hk] = base | stage<<16.
 * fmt 2 (v1.6.0 E8M0 layout): bytes at row[DKVW+SW..]: base byte hk, stage
 *   byte HKV + hk. */
static inline float kerna_gala_scale_s8(const float *row, int dkv_w, int sw, int hk,
                                        int fmt, int hw) {
    if (fmt == 1) {
        uint32_t w;
        memcpy(&w, &row[dkv_w + sw + hk], sizeof(w));
        return kerna_f16_bits_to_f32_hw((uint16_t)(w & 0xFFFFu), hw);
    }
    if (fmt == 2) {
        const uint8_t *sb = (const uint8_t *)(row + dkv_w + sw);
        return kerna_e8m0_to_f32(sb[hk]);
    }
    return row[dkv_w + sw + hk];
}

static inline float kerna_gala_scale_s4(const float *row, int dkv_w, int sw, int hkv, int hk,
                                        int fmt, int has_stage, int hw) {
    if (!has_stage) return 0.0f;
    if (fmt == 1) {
        uint32_t w;
        memcpy(&w, &row[dkv_w + sw + hk], sizeof(w));
        return kerna_f16_bits_to_f32_hw((uint16_t)(w >> 16), hw);
    }
    if (fmt == 2) {
        const uint8_t *sb = (const uint8_t *)(row + dkv_w + sw);
        return kerna_e8m0_to_f32(sb[hkv + hk]);
    }
    return row[dkv_w + sw + hkv + hk];
}

static void kerna_flash_attn_decode_gala_i84(KernaCtx *ctx, KernaTensor *out,
                                             const KernaTensor *q, const KernaTensor *k,
                                             const KernaTensor *v,
                                             KernaTensor *kcache, KernaTensor *vcache,
                                             int32_t pos, int32_t period, float scale,
                                             int32_t hq, int32_t pos_dims, int32_t scale_f16) {
    (void)ctx;
    int DQ = q->cols;
    int HQ = hq > 0 ? (int)hq : 1;
    if (HQ < 1 || DQ % HQ != 0 || (DQ & 1) != 0)
        kerna_fatal("flash_attn_decode_gala_i84: invalid query shape / head count");
    int DH = DQ / HQ;
    int DKV = k->cols;
    int CAP = kcache->rows;
    if (q->rows != 1 || k->rows != 1 || v->rows != 1 || v->cols != DKV ||
        vcache->rows != CAP || (DH & 1) != 0 || DKV % DH != 0)
        kerna_fatal("flash_attn_decode_gala_i84: invalid shapes");
    int HKV = DKV / DH;
    if (HKV < 1 || HQ % HKV != 0)
        kerna_fatal("flash_attn_decode_gala_i84: query head count must be a multiple of kv head count");
    int PD = (int)pos_dims;
    if (PD < 0 || PD > DH || (PD & 1) != 0)
        kerna_fatal("flash_attn_decode_gala_i84: pos_dims must be an even integer in [0, dh]");
    int FMT = (int)scale_f16;         /* 0 = f32, 1 = packed f16, 2 = packed E8M0 */
    if (FMT < 0 || FMT > 2)
        kerna_fatal("flash_attn_decode_gala_i84: scale_f16 must be 0 (f32), 1 (packed f16) or 2 (packed E8M0)");
    int NC = DH - PD;                 /* key content dims per head (stage-quantized) */
    int NCV = DH;                     /* value: all dims (no RoPE positional part) */
    int ncontK = HKV * NC, ncontV = HKV * NCV;
    int SWK = (ncontK + 7) / 8, SWV = (ncontV + 7) / 8;
    int SSK = ncontK > 0 ? HKV : 0;
    int DKVW = DKV / 4;
    int nscaleK = (FMT == 2) ? ((HKV + SSK + 3) / 4)
                : (FMT == 1) ? HKV : (HKV + SSK);   /* scale words per key row */
    int nscaleV = (FMT == 2) ? ((2 * HKV + 3) / 4)
                : (FMT == 1) ? HKV : (2 * HKV);     /* scale words per value row */
    int rowWordsK = DKVW + SWK + nscaleK;
    int rowWordsV = DKVW + SWV + nscaleV;
    if ((DKV & 3) != 0 || kcache->cols != rowWordsK || vcache->cols != rowWordsV)
        kerna_fatal("flash_attn_decode_gala_i84: cache width must match the row layout "
                    "(f32 scales: ROW_WK=Dkv/4+ceil(HKV*(dh-pos_dims)/8)+HKV(+HKV), ROW_WV=Dkv/4+ceil(HKV*dh/8)+2*HKV; "
                    "scale_f16=1: one packed base+stage f16 scale word per head, ROW_WK=...+HKV, ROW_WV=...+HKV; "
                    "scale_f16=2: one-byte E8M0 scales, ROW_WK/DKVW+SW+ceil((HKV + stage_heads)/4), ROW_WV=...+ceil(2*HKV/4))");
    int G = HQ / HKV;
    int HW = kerna_f16c_enabled();
    if (pos < 0 || pos >= CAP) kerna_fatal("flash_attn_decode_gala_i84: pos out of cache range");
    if (period <= 0) period = CAP;
    if (!(scale > 0.0f)) scale = 1.0f / sqrtf((float)DH);
    int L = (int)pos + 1;
    size_t off = KERNA_FA_ALIGN16((size_t)L);
    float *scr = kerna_v9_reserve(off + (size_t)HQ * DH + (size_t)HKV * DH,
                                  "could not allocate flash decode scratch");
    float *scores = scr;
    float *qrot = scr + off;
    float *krot = qrot + HQ * DH;
    KernaRopeCache *tab = kerna_rope_get_table(period, DH);
    int ppos = (int)pos % period;
    const float *cf = tab->fc + (size_t)ppos * DH;
    const float *sf = tab->fs + (size_t)ppos * DH;
    for (int h = 0; h < HQ; ++h) {
        const float *xr = q->d + (size_t)h * DH;
        float *yr = qrot + (size_t)h * DH;
        for (int kk = 0; kk < DH; kk += 2) {
            float x0 = xr[kk], x1 = xr[kk + 1];
            yr[kk] = x0 * cf[kk] + x1 * sf[kk];
            yr[kk + 1] = x0 * cf[kk + 1] + x1 * sf[kk + 1];
        }
    }
    for (int h = 0; h < HKV; ++h) {
        const float *xr = k->d + (size_t)h * DH;
        float *yr = krot + (size_t)h * DH;
        for (int kk = 0; kk < DH; kk += 2) {
            float x0 = xr[kk], x1 = xr[kk + 1];
            yr[kk] = x0 * cf[kk] + x1 * sf[kk];
            yr[kk + 1] = x0 * cf[kk + 1] + x1 * sf[kk + 1];
        }
    }
    int sscaleK = DKVW + SWK, sscaleV = DKVW + SWV;
    /* append mixed-precision K (post-RoPE, last pos_dims dims base-only) and V (all dims) */
    {
        float *krow = kcache->d + (size_t)pos * rowWordsK;
        float *vrow = vcache->d + (size_t)pos * rowWordsV;
        if (FMT == 1) {
            kerna_gala_quant_row_f16(krot, DH, HKV, NC,
                                     (uint8_t *)krow, (uint8_t *)krow + DKV, krow + sscaleK);
            kerna_gala_quant_row_f16(v->d, DH, HKV, NCV,
                                     (uint8_t *)vrow, (uint8_t *)vrow + DKV, vrow + sscaleV);
        } else if (FMT == 2) {
            kerna_gala_quant_row_e8m0(krot, DH, HKV, NC,
                                      (uint8_t *)krow, (uint8_t *)krow + DKV,
                                      (uint8_t *)(krow + sscaleK));
            kerna_gala_quant_row_e8m0(v->d, DH, HKV, NCV,
                                      (uint8_t *)vrow, (uint8_t *)vrow + DKV,
                                      (uint8_t *)(vrow + sscaleV));
        } else {
            kerna_gala_quant_row(krot, DH, HKV, NC,
                                 (uint8_t *)krow, (uint8_t *)krow + DKV,
                                 krow + sscaleK, SSK ? krow + sscaleK + HKV : NULL);
            kerna_gala_quant_row(v->d, DH, HKV, NCV,
                                 (uint8_t *)vrow, (uint8_t *)vrow + DKV,
                                 vrow + sscaleV, vrow + sscaleV + HKV);
        }
    }
    int use_avx = KERNA_HAS_AVX512 && kerna_simd_enabled();
    /* AVX-512 chunked path for dh = 16, 32, 48, 64, ... (multiples of 16 up to
     * 256): each head is processed in 16-dim AVX-512 chunks, so dh=32/64 are
     * real vector paths, not the scalar fallback.  dh=8 keeps its 256-bit path;
     * every other head dim (e.g. 2, 4, 6, 10, 12, 24) uses the scalar loops. */
    int avx_chunks = (DH >= 16 && (DH % 16) == 0 && DH <= 256);
    for (int h = 0; h < HQ; ++h) {
        int hk = h / G;
        const float *qh = qrot + (size_t)h * DH;
        int slotK = hk * NC;
        int slotV = hk * NCV;
        float m = -1.0e30f;
#if KERNA_HAS_AVX512
        if (use_avx && avx_chunks) {
            int nch = DH / 16;
            __mmask16 cmask[16];
            size_t stoff[16];
            for (int c = 0; c < nch; ++c) {
                int d = c * 16;
                if (d < NC) {
                    int cnt = NC - d;
                    if (cnt > 16) cnt = 16;
                    cmask[c] = (cnt >= 16) ? (__mmask16)0xFFFFu
                                           : (__mmask16)((1u << cnt) - 1u);
                    stoff[c] = (size_t)(slotK + d) >> 1;
                } else {
                    cmask[c] = 0;
                    stoff[c] = 0;
                }
            }
            for (int j = 0; j < L; ++j) {
                const float *row = kcache->d + (size_t)j * rowWordsK;
                float s8 = kerna_gala_scale_s8(row, DKVW, SWK, hk, FMT, HW);
                float s4 = kerna_gala_scale_s4(row, DKVW, SWK, HKV, hk, FMT, NC > 0, HW);
                const uint8_t *codes = (const uint8_t *)row + (size_t)hk * DH;
                const uint8_t *stage = (const uint8_t *)row + DKV;
                __m512 accv = _mm512_setzero_ps();
                for (int c = 0; c < nch; ++c) {
                    __m128i b = _mm_loadu_si128((const __m128i *)(const void *)(codes + c * 16));
                    __m512 kvv = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(b)),
                                               _mm512_set1_ps(s8));
                    if (cmask[c]) {
                        __m128i sn = kerna_i4_unpack16(stage + stoff[c]);
                        __m512 sv = _mm512_maskz_mov_ps(cmask[c],
                                       _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(sn)));
                        kvv = _mm512_fmadd_ps(sv, _mm512_set1_ps(s4), kvv);
                    }
                    accv = _mm512_fmadd_ps(kvv, _mm512_loadu_ps(qh + c * 16), accv);
                }
                float s = _mm512_reduce_add_ps(accv) * scale;
                scores[j] = s;
                if (s > m) m = s;
            }
        } else if (use_avx && DH == 8) {
            /* dh=8 fast path: 256-bit base + masked stage */
            __m256 qv = _mm256_loadu_ps(qh);
            __mmask8 cm = (NC >= 8) ? (__mmask8)0xFFu : (__mmask8)(NC ? ((1u << NC) - 1u) : 0u);
            for (int j = 0; j < L; ++j) {
                const float *row = kcache->d + (size_t)j * rowWordsK;
                float s8 = kerna_gala_scale_s8(row, DKVW, SWK, hk, FMT, HW);
                float s4 = kerna_gala_scale_s4(row, DKVW, SWK, HKV, hk, FMT, NC > 0, HW);
                const uint8_t *codes = (const uint8_t *)row + (size_t)hk * DH;
                __m128i b = _mm_loadl_epi64((const __m128i *)(const void *)codes);
                __m256 kvv = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(b)),
                                           _mm256_set1_ps(s8));
                if (NC > 0) {
                    __m128i sn = kerna_i4_unpack16((const uint8_t *)row + DKV + (size_t)(slotK >> 1));
                    __m256 sv = _mm256_maskz_mov_ps(cm, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(sn)));
                    kvv = _mm256_fmadd_ps(sv, _mm256_set1_ps(s4), kvv);
                }
                __m256 p = _mm256_mul_ps(kvv, qv);
                __m128 s4v = _mm_add_ps(_mm256_castps256_ps128(p), _mm256_extractf128_ps(p, 1));
                s4v = _mm_add_ps(s4v, _mm_movehl_ps(s4v, s4v));
                s4v = _mm_add_ss(s4v, _mm_shuffle_ps(s4v, s4v, 1));
                float s = _mm_cvtss_f32(s4v) * scale;
                scores[j] = s;
                if (s > m) m = s;
            }
        } else
#endif
        {
            for (int j = 0; j < L; ++j) {
                const float *row = kcache->d + (size_t)j * rowWordsK;
                const uint8_t *codes = (const uint8_t *)row + (size_t)hk * DH;
                float s8 = kerna_gala_scale_s8(row, DKVW, SWK, hk, FMT, HW);
                float dot = 0.0f;
                for (int d = 0; d < DH; ++d) dot += qh[d] * (float)(int8_t)codes[d];
                float ak = dot * s8;
                if (NC > 0) {
                    float s4 = kerna_gala_scale_s4(row, DKVW, SWK, HKV, hk, FMT, 1, HW);
                    const uint8_t *st = (const uint8_t *)row + DKV + (size_t)(slotK >> 1);
                    float dot4 = 0.0f;
                    for (int d = 0; d < NC; ++d) dot4 += qh[d] * (float)kerna_i4_get(st, d);
                    ak += dot4 * s4;
                }
                float s = ak * scale;
                scores[j] = s;
                if (s > m) m = s;
            }
        }
        double sum = 0.0;
        float *orow = out->d + (size_t)h * DH;
        for (int d = 0; d < DH; ++d) orow[d] = 0.0f;
#if KERNA_HAS_AVX512
        if (use_avx && avx_chunks) {
            int nch = DH / 16;
            __m512 acc[16];
            for (int c = 0; c < nch; ++c) acc[c] = _mm512_setzero_ps();
            for (int j = 0; j < L; ++j) {
                float x = scores[j] - m;
                float e = (x < -88.0f) ? 0.0f : expf(x);
                sum += (double)e;
                const float *row = vcache->d + (size_t)j * rowWordsV;
                float s8 = kerna_gala_scale_s8(row, DKVW, SWV, hk, FMT, HW);
                float s4 = kerna_gala_scale_s4(row, DKVW, SWV, HKV, hk, FMT, 1, HW);
                const uint8_t *codes = (const uint8_t *)row + (size_t)hk * DH;
                const uint8_t *stage = (const uint8_t *)row + DKV + (size_t)((hk * DH) >> 1);
                for (int c = 0; c < nch; ++c) {
                    __m128i b = _mm_loadu_si128((const __m128i *)(const void *)(codes + c * 16));
                    __m512 vf = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(b)),
                                              _mm512_set1_ps(s8));
                    __m128i sn = kerna_i4_unpack16(stage + (size_t)c * 8);
                    __m512 sv = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(sn));
                    vf = _mm512_fmadd_ps(sv, _mm512_set1_ps(s4), vf);
                    acc[c] = _mm512_fmadd_ps(_mm512_set1_ps(e), vf, acc[c]);
                }
            }
            for (int c = 0; c < nch; ++c) _mm512_storeu_ps(orow + c * 16, acc[c]);
        } else if (use_avx && DH == 8) {
            __m256 acc = _mm256_setzero_ps();
            for (int j = 0; j < L; ++j) {
                float x = scores[j] - m;
                float e = (x < -88.0f) ? 0.0f : expf(x);
                sum += (double)e;
                const float *row = vcache->d + (size_t)j * rowWordsV;
                const uint8_t *codes = (const uint8_t *)row + (size_t)hk * DH;
                __m128i b = _mm_loadl_epi64((const __m128i *)(const void *)codes);
                __m256 vf = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(b)),
                                          _mm256_set1_ps(kerna_gala_scale_s8(row, DKVW, SWV, hk, FMT, HW)));
                __m128i sn = kerna_i4_unpack16((const uint8_t *)row + DKV + (size_t)(slotV >> 1));
                __m256 sv = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(sn));
                vf = _mm256_fmadd_ps(sv, _mm256_set1_ps(
                                         kerna_gala_scale_s4(row, DKVW, SWV, HKV, hk, FMT, 1, HW)), vf);
                acc = _mm256_fmadd_ps(_mm256_set1_ps(e), vf, acc);
            }
            _mm256_storeu_ps(orow, acc);
        } else
#endif
        {
            for (int j = 0; j < L; ++j) {
                float x = scores[j] - m;
                float e = (x < -88.0f) ? 0.0f : expf(x);
                sum += (double)e;
                const float *row = vcache->d + (size_t)j * rowWordsV;
                const uint8_t *codes = (const uint8_t *)row + (size_t)hk * DH;
                float w8 = e * kerna_gala_scale_s8(row, DKVW, SWV, hk, FMT, HW);
                for (int d = 0; d < DH; ++d) orow[d] += w8 * (float)(int8_t)codes[d];
                const uint8_t *st = (const uint8_t *)row + DKV + (size_t)(slotV >> 1);
                float w4 = e * kerna_gala_scale_s4(row, DKVW, SWV, HKV, hk, FMT, 1, HW);
                for (int d = 0; d < NCV; ++d) orow[d] += w4 * (float)kerna_i4_get(st, d);
            }
        }
        float inv = (float)(1.0 / sum);
        for (int d = 0; d < DH; ++d) orow[d] *= inv;
    }
}

/* ========================================================================= */
/* v1.2.0/v1.4.0: fused top-k / argmax + sampling chain (logits stage)      */
/* ========================================================================= */
/*
 * top_k_idx(x, k) -> [rows, k] f32 token indices (per row, descending logit
 * order; ties keep the smaller index first — stable). k is a literal
 * (1 <= k <= 128, k <= x.cols).
 *
 * v1.4.0 parallel block-max tournament: when the row length V is at least
 * the measured threshold (KERNA_V14_TOPK_PAR_MIN_V) and a pool with nth > 1
 * exists, each thread scans a contiguous chunk with the same 64-wide AVX-512
 * block-max skip / scalar insertion scan and keeps its local top-k; the k
 * candidates of every thread are then merged by the strict total order
 * (logit desc, index asc). The union of per-chunk top-k lists contains the
 * global top-k, so the result is bit-identical to the v1.2 single-thread scan
 * for every thread count (small V keeps the single-thread path — no pool
 * overhead). NaN entries never enter the candidate set on the scan path.
 *
 * argmax(x) -> i32: flattened row-major index of the first maximum value
 * (NaN skipped; -1 if every entry is NaN). v1.4.0 likewise splits a large
 * flat range into per-thread block-max tournaments (two-pass AVX-512 max then
 * first-equal index per chunk, scalar fallback) and reduces the per-thread
 * (value, first index) pairs deterministically (higher value wins, ties pick
 * the smaller index).
 *
 * sample_topk_topp(x, k, top_p, temp, seed) -> [rows] f32 token ids.
 * Inference-only deterministic sampling chain: stable top-k selection (the
 * same tournament path as above) -> temperature softmax over the k candidates
 * -> nucleus (top-p) prefix -> inverse-CDF draw from a splitmix64 stream
 * seeded by (seed, row) -> token id. See the function below for the exact
 * rule.
 */
#define KERNA_TOPK_MAX 128

/* v1.4.0 parallel block-max tournament thresholds (measured on the 4-vCPU
 * shared authoring host; see README v1.4.0). Below V the pthread pool
 * dispatch + merge overhead exceeds the scan saving, so the v1.2
 * single-thread AVX-512 block-skip path stays. Measured in two loadavg
 * 3.8-4.0 windows (bench_v140 stage topk, best of 3 interleaved trials):
 *   <=200K : 4T not a reliable win (200K argmax 8.1 us 1T vs 5.0-20.5 us 4T;
 *            top_k 10.5 vs 11.4-54 us); single-thread AVX-512 is already 0.6-10 us
 *   1M     : mixed (4T 65-397 us vs 1T 45-93 us)
 *   4M     : 4T wins both windows (top_k 222/515 -> 58/235 us = 2-4x;
 *            argmax 247/540 -> 72/73 us = 3-7x) -> compiled threshold 2^22
 *   16.7M  : top_k 1560 -> 360 us (4.3x), argmax 5048 -> 389 us (13x)
 * Host-load caveat: a loadavg 4.7 window measured the 4T pool no-op dispatch
 * at ~390 us (3T ~59 us, 2T ~0.7 us hot), making the tournament slower below
 * 16M there. Set KERNA_V14_TOPK_PAR_MIN_V / KERNA_V14_ARGMAX_PAR_MIN_V to
 * override (1 forces the tournament at every V: unit test + bench). */
#define KERNA_V14_TOPK_PAR_MIN_V 4194304
#define KERNA_V14_ARGMAX_PAR_MIN_V 4194304

/* v1.4.0 shared heap scratch (top-k tournament partials + GDN tree stack);
 * grown once and freed in kerna_ctx_free, outside the arena. */
static float *g_kerna_v14_fscratch = NULL;
static size_t g_kerna_v14_fcap = 0;
static int *g_kerna_v14_iscratch = NULL;
static size_t g_kerna_v14_icap = 0;

static void kerna_v14_cleanup_all(void) {
    free(g_kerna_v14_fscratch); g_kerna_v14_fscratch = NULL; g_kerna_v14_fcap = 0;
    free(g_kerna_v14_iscratch); g_kerna_v14_iscratch = NULL; g_kerna_v14_icap = 0;
}

static float *kerna_v14_scratch_f(size_t need) {
    if (need > g_kerna_v14_fcap) {
        size_t cap = g_kerna_v14_fcap ? g_kerna_v14_fcap : 1024;
        while (cap < need) cap *= 2;
        float *p = (float *)realloc(g_kerna_v14_fscratch, cap * sizeof(float));
        if (!p) kerna_fatal("v1.4 scratch: out of memory");
        g_kerna_v14_fscratch = p; g_kerna_v14_fcap = cap;
    }
    return g_kerna_v14_fscratch;
}

static int *kerna_v14_scratch_i(size_t need) {
    if (need > g_kerna_v14_icap) {
        size_t cap = g_kerna_v14_icap ? g_kerna_v14_icap : 1024;
        while (cap < need) cap *= 2;
        int *p = (int *)realloc(g_kerna_v14_iscratch, cap * sizeof(int));
        if (!p) kerna_fatal("v1.4 scratch: out of memory");
        g_kerna_v14_iscratch = p; g_kerna_v14_icap = cap;
    }
    return g_kerna_v14_iscratch;
}

static int kerna_v14_par_min_v(int which) {
    static int cached[2] = {-1, -1};
    if (cached[which] < 0) {
        const char *env = getenv(which == 0 ? "KERNA_V14_TOPK_PAR_MIN_V"
                                            : "KERNA_V14_ARGMAX_PAR_MIN_V");
        int def = which == 0 ? KERNA_V14_TOPK_PAR_MIN_V : KERNA_V14_ARGMAX_PAR_MIN_V;
        int n = (env && *env) ? atoi(env) : def;
        if (n < 0) n = 0;
        cached[which] = n;
    }
    return cached[which];
}

static void kerna_topk_insert(float *vals, int *ids, int n, int id, float v) {
    int j = n;
    while (j > 0 && vals[j - 1] < v) {
        vals[j] = vals[j - 1];
        ids[j] = ids[j - 1];
        --j;
    }
    vals[j] = v;
    ids[j] = id;
}

/* v1.2.0 scalar/AVX-512 block-skip top-k over row[start..end). Identical to
 * the v1.2.0 row scan when called with start=0, end=V. */
static void kerna_topk_range(const float *row, int start, int end, int k,
                             float *vals, int *ids, int use_fast) {
    int len = end - start;
    int cnt = k < len ? k : len;
    for (int c = 0; c < cnt; ++c)
        kerna_topk_insert(vals, ids, c, start + c, row[start + c]);
    for (int c = cnt; c < k; ++c) { vals[c] = -INFINITY; ids[c] = 0x7fffffff; }
    float thr = vals[k - 1];
    int i = start + cnt;
#if KERNA_HAS_AVX512
    if (use_fast) {
        for (; i + 64 <= end; i += 64) {
            const float *p = row + i;
            __m512 r0 = _mm512_loadu_ps(p + 0);
            __m512 r1 = _mm512_loadu_ps(p + 16);
            __m512 r2 = _mm512_loadu_ps(p + 32);
            __m512 r3 = _mm512_loadu_ps(p + 48);
            __m512 mx = _mm512_max_ps(_mm512_max_ps(r0, r1), _mm512_max_ps(r2, r3));
            float bmax = _mm512_reduce_max_ps(mx);
            if (bmax <= thr) continue;   /* block can hold no new candidate */
            for (int j = i; j < i + 64; ++j) {
                float v = row[j];
                if (v > thr) {
                    kerna_topk_insert(vals, ids, k - 1, j, v);
                    thr = vals[k - 1];
                }
            }
        }
    }
#else
    (void)use_fast;
#endif
    for (; i < end; ++i) {
        float v = row[i];
        if (v > thr) {
            kerna_topk_insert(vals, ids, k - 1, i, v);
            thr = vals[k - 1];
        }
    }
}

typedef struct {
    const float *row;
    int V, k, use_fast;
    float *tvals;   /* nth * k */
    int *tids;      /* nth * k */
} KernaTopkParJob;

static void kerna_topk_par_worker(void *argp, int tid, int nth) {
    KernaTopkParJob *j = (KernaTopkParJob *)argp;
    int s, e;
    kerna_split_range(j->V, tid, nth, &s, &e);
    kerna_topk_range(j->row, s, e, j->k, j->tvals + (size_t)tid * j->k,
                     j->tids + (size_t)tid * j->k, j->use_fast);
}

/* Merge per-chunk top-k lists under the strict total order
 * (logit desc, index asc) — independent of the order candidates arrive. */
static void kerna_topk_merge(float *vals, int *ids, int k,
                             const float *tv, const int *ti, int count) {
    for (int c = 0; c < k; ++c) { vals[c] = -INFINITY; ids[c] = 0x7fffffff; }
    for (int c = 0; c < count; ++c) {
        float v = tv[c];
        int id = ti[c];
        if (id == 0x7fffffff || v != v) continue;
        if (v > vals[k - 1] || (v == vals[k - 1] && id < ids[k - 1])) {
            int j = k - 1;
            while (j > 0 && (vals[j - 1] < v || (vals[j - 1] == v && ids[j - 1] > id))) {
                vals[j] = vals[j - 1];
                ids[j] = ids[j - 1];
                --j;
            }
            vals[j] = v;
            ids[j] = id;
        }
    }
}

static void kerna_row_topk(KernaCtx *ctx, const float *row, int V, int k,
                           float *vals, int *ids) {
    int use_fast = KERNA_HAS_AVX512 && kerna_simd_enabled();
    int min_v = kerna_v14_par_min_v(0);
    if (ctx && ctx->pool && min_v > 0 && V >= min_v) {
        int nth = ctx->pool->nthreads;
        if (nth > 1 && V >= nth * k) {
            float *tv = kerna_v14_scratch_f((size_t)nth * k);
            int *ti = kerna_v14_scratch_i((size_t)nth * k);
            KernaTopkParJob job;
            job.row = row; job.V = V; job.k = k; job.use_fast = use_fast;
            job.tvals = tv; job.tids = ti;
            kerna_pool_run(ctx->pool, kerna_topk_par_worker, &job);
            kerna_topk_merge(vals, ids, k, tv, ti, nth * k);
            return;
        }
    }
    kerna_topk_range(row, 0, V, k, vals, ids, use_fast);
}

static void kerna_top_k_idx(KernaCtx *ctx, KernaTensor *out, const KernaTensor *x, int32_t k) {
    int R = x->rows, V = x->cols;
    if (k < 1 || k > KERNA_TOPK_MAX || k > V) kerna_fatal("top_k_idx: k out of range");
    for (int r = 0; r < R; ++r) {
        const float *row = x->d + (size_t)r * V;
        float *orow = out->d + (size_t)r * k;
        float vals[KERNA_TOPK_MAX];
        int ids[KERNA_TOPK_MAX];
        kerna_row_topk(ctx, row, V, k, vals, ids);
        for (int j = 0; j < k; ++j) orow[j] = (float)ids[j];
    }
}

static int32_t kerna_argmax_scalar(const float *x, int n) {
    float best = 0.0f;
    int32_t bi = -1;
    for (int i = 0; i < n; ++i) {
        float v = x[i];
        if (v != v) continue;           /* skip NaN */
        if (bi < 0 || v > best) { best = v; bi = i; }
    }
    return bi;
}

/* First maximum (smallest index) inside p[start..end); NaN skipped. */
static void kerna_argmax_range(const float *p, int start, int end, int use_fast,
                               float *outv, int32_t *outi) {
    int len = end - start;
    if (len <= 0) { *outv = -INFINITY; *outi = -1; return; }
#if KERNA_HAS_AVX512
    if (use_fast && len >= 16) {
        const float *q = p + start;
        __m512 vmax = _mm512_set1_ps(-INFINITY);
        int i = 0;
        for (; i + 16 <= len; i += 16) {
            __m512 v = _mm512_loadu_ps(q + i);
            __mmask16 nanm = _mm512_cmp_ps_mask(v, v, _CMP_UNORD_Q);
            if (nanm) v = _mm512_mask_blend_ps(nanm, v, _mm512_set1_ps(-INFINITY));
            vmax = _mm512_max_ps(vmax, v);
        }
        float best = _mm512_reduce_max_ps(vmax);
        for (; i < len; ++i) {
            float v = q[i];
            if (v == v && v > best) best = v;
        }
        if (best != -INFINITY) {
            __m512 vb = _mm512_set1_ps(best);
            for (int b = 0; b < len; b += 16) {
                int rem = len - b < 16 ? len - b : 16;
                __mmask16 m = rem == 16 ? (__mmask16)0xFFFFu : (__mmask16)((1u << rem) - 1u);
                __m512 v = _mm512_maskz_loadu_ps(m, q + b);
                __mmask16 eq = _mm512_mask_cmp_ps_mask(m, v, vb, _CMP_EQ_OQ);
                if (eq) {
                    *outv = best;
                    *outi = (int32_t)(start + b + __builtin_ctz((unsigned)eq));
                    return;
                }
            }
        }
    }
#else
    (void)use_fast;
#endif
    int32_t li = kerna_argmax_scalar(p + start, len);
    if (li < 0) { *outv = -INFINITY; *outi = -1; return; }
    *outv = p[start + li];
    *outi = (int32_t)(start + li);
}

typedef struct {
    const float *x;
    int n, use_fast;
    float *tval;
    int32_t *tidx;
} KernaArgmaxParJob;

static void kerna_argmax_par_worker(void *argp, int tid, int nth) {
    KernaArgmaxParJob *j = (KernaArgmaxParJob *)argp;
    int s, e;
    kerna_split_range(j->n, tid, nth, &s, &e);
    kerna_argmax_range(j->x, s, e, j->use_fast, &j->tval[tid], &j->tidx[tid]);
}

static int32_t kerna_argmax(KernaCtx *ctx, const KernaTensor *x) {
    int n = x->size;
    int use_fast = KERNA_HAS_AVX512 && kerna_simd_enabled();
    int min_v = kerna_v14_par_min_v(1);
    if (ctx && ctx->pool && min_v > 0 && n >= min_v) {
        int nth = ctx->pool->nthreads;
        if (nth > 1) {
            float *tv = kerna_v14_scratch_f((size_t)nth);
            int *ti = kerna_v14_scratch_i((size_t)nth);
            KernaArgmaxParJob job;
            job.x = x->d; job.n = n; job.use_fast = use_fast;
            job.tval = tv; job.tidx = (int32_t *)ti;
            kerna_pool_run(ctx->pool, kerna_argmax_par_worker, &job);
            float bv = -INFINITY;
            int32_t bi = -1;
            for (int t = 0; t < nth; ++t) {
                int32_t idx = job.tidx[t];
                if (idx < 0) continue;
                float v = job.tval[t];
                if (bi < 0 || v > bv || (v == bv && idx < bi)) { bv = v; bi = idx; }
            }
            return bi;
        }
    }
    float bv;
    int32_t bi;
    kerna_argmax_range(x->d, 0, n, use_fast, &bv, &bi);
    return bi;
}

/* ---- v1.4.0 deterministic top-k / top-p sampling chain ------------------- */
/*
 * sample_topk_topp(x, k, top_p, temp, seed) -> [rows] f32 token ids
 *   x      : [rows, V] logits
 *   k      : literal top-k cutoff (1..128, <= V)
 *   top_p  : nucleus threshold in (0, 1]
 *   temp   : temperature > 0
 *   seed   : i32 RNG seed
 *
 * Per row: (1) stable top-k candidates (same tournament as top_k_idx:
 * logit desc, ties smaller index first); (2) softmax over those k candidates
 * at temperature temp, max-subtracted: w_i = expf((logit_i - logit_0)/temp);
 * (3) nucleus prefix = smallest m with sum_{i<m} w_i >= top_p * sum_all w
 * (at least 1, at most k); (4) inverse-CDF draw over the kept prefix using
 * u = (splitmix64(seed ^ row*gamma) next >> 11) / 2^53: threshold = u *
 * sum_{i<m} w_i, pick the first i with cumsum > threshold (else the last
 * kept candidate). The result is a token id as f32 (Kerna has no int tensor).
 * Inference-only; deterministic for a given (row logits, k, top_p, temp,
 * seed) and independent of thread count/V.
 */
static inline uint64_t kerna_v14_rng_seed(int32_t seed, int row) {
    return (uint64_t)(uint32_t)seed ^ ((uint64_t)(uint32_t)row * 0x9E3779B97F4A7C15ULL);
}

static inline uint64_t kerna_v14_rng_next(uint64_t *st) {
    *st += 0x9E3779B97F4A7C15ULL;
    uint64_t z = *st;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static void kerna_sample_topk_topp(KernaCtx *ctx, KernaTensor *out, const KernaTensor *x,
                                   int32_t k, float top_p, float temp, int32_t seed) {
    int R = x->rows, V = x->cols;
    if (k < 1 || k > KERNA_TOPK_MAX || k > V) kerna_fatal("sample_topk_topp: k out of range");
    if (!(temp > 0.0f) || !isfinite(temp)) kerna_fatal("sample_topk_topp: temperature must be > 0");
    if (!(top_p > 0.0f) || top_p > 1.0f) kerna_fatal("sample_topk_topp: top_p must be in (0, 1]");
    for (int r = 0; r < R; ++r) {
        const float *row = x->d + (size_t)r * V;
        float vals[KERNA_TOPK_MAX];
        int ids[KERNA_TOPK_MAX];
        kerna_row_topk(ctx, row, V, k, vals, ids);
        /* first usable candidate sets the max (logits are finite in practice) */
        int i0 = 0;
        while (i0 < k && (ids[i0] == 0x7fffffff || vals[i0] != vals[i0])) ++i0;
        if (i0 >= k) { out->d[r] = 0.0f; continue; }
        float maxlogit = vals[i0];
        double w[KERNA_TOPK_MAX];
        double sum = 0.0;
        for (int i = 0; i < k; ++i) {
            float lg = vals[i];
            if (ids[i] == 0x7fffffff || lg != lg) { w[i] = 0.0; continue; }
            double e = (double)expf((lg - maxlogit) / temp);
            w[i] = e;
            sum += e;
        }
        if (!(sum > 0.0)) { out->d[r] = (float)ids[i0]; continue; }
        double target = (double)top_p * sum;
        double acc = 0.0;
        int m = k;
        for (int i = 0; i < k; ++i) {
            acc += w[i];
            if (acc >= target) { m = i + 1; break; }
        }
        double kept = 0.0;
        for (int i = 0; i < m; ++i) kept += w[i];
        uint64_t st = kerna_v14_rng_seed(seed, r);
        uint64_t z = kerna_v14_rng_next(&st);
        double u = (double)(z >> 11) * (1.0 / 9007199254740992.0);
        double thr = u * kept;
        double c = 0.0;
        int pick = m - 1;
        for (int i = 0; i < m; ++i) {
            c += w[i];
            if (c > thr) { pick = i; break; }
        }
        out->d[r] = (float)ids[pick];
    }
}

/* Engram: deterministic multi-head n-gram hash conditional memory.
 * ids is a rank-1 tensor of token ids stored as f32 (their raw 32-bit pattern
 * is hashed). Heads 0..H-1 use 1..H-token contexts ending at t (default H=4,
 * overridable at runtime with KERNA_ENGRAM_HEADS=1..8; v0.3.0 RSI mutation
 * knob). out[t,:] = sigmoid(gate[:]) * mean_h table[hash(t,h) % rows, :]
 */
#define KERNA_ENGRAM_HEADS 4
#define KERNA_ENGRAM_MAX_HEADS 8

static int kerna_engram_heads(void) {
    static int cached = -1;
    if (cached < 0) {
        const char *env = getenv("KERNA_ENGRAM_HEADS");
        int h = (env && *env) ? atoi(env) : KERNA_ENGRAM_HEADS;
        if (h < 1) h = 1;
        if (h > KERNA_ENGRAM_MAX_HEADS) h = KERNA_ENGRAM_MAX_HEADS;
        cached = h;
    }
    return cached;
}

static inline uint64_t kerna_splitmix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

static inline uint64_t kerna_float_pattern(float v) {
    uint32_t b;
    memcpy(&b, &v, sizeof(b));
    return (uint64_t)b;
}

static inline int kerna_engram_row(const KernaTensor *ids, int t, int h, int rows) {
    uint64_t x = 0xCBF29CE484222325ULL ^ ((uint64_t)(h + 1) * 0x9E3779B97F4A7C15ULL);
    for (int d = 0; d <= h; ++d) {
        int pos = t - d;
        uint64_t bits = (pos >= 0) ? kerna_float_pattern(ids->d[pos]) : 0x7FC00000ULL;
        x = kerna_splitmix64(x ^ (bits + 0x9E3779B97F4A7C15ULL + ((uint64_t)d << 32)));
    }
    return (int)(x % (uint64_t)rows);
}

static void kerna_engram_lookup(KernaCtx *ctx, KernaTensor *out, const KernaTensor *ids,
                                const KernaTensor *table, const KernaTensor *gate) {
    (void)ctx;
    int T = ids->size, R = table->rows, De = table->cols;
    int Hn = kerna_engram_heads();
    float inv_h = 1.0f / (float)Hn;
    for (int t = 0; t < T; ++t) {
        int rows[KERNA_ENGRAM_MAX_HEADS];
        for (int h = 0; h < Hn; ++h) rows[h] = kerna_engram_row(ids, t, h, R);
        float *orow = out->d + (size_t)t * De;
        for (int j = 0; j < De; ++j) {
            float acc = 0.0f;
            for (int h = 0; h < Hn; ++h) acc += table->d[(size_t)rows[h] * De + j];
            float g = gate->d[j];
            orow[j] = kerna_sigmoidf(g) * (acc * inv_h);
        }
    }
}

static void kerna_grad_engram(KernaCtx *ctx, KernaTensor *dtable, KernaTensor *dgate,
                              const KernaTensor *dout, const KernaTensor *ids,
                              const KernaTensor *table, const KernaTensor *gate) {
    (void)ctx;
    int T = ids->size, R = table->rows, De = table->cols;
    int Hn = kerna_engram_heads();
    float inv_h = 1.0f / (float)Hn;
    for (int t = 0; t < T; ++t) {
        int rows[KERNA_ENGRAM_MAX_HEADS];
        for (int h = 0; h < Hn; ++h) rows[h] = kerna_engram_row(ids, t, h, R);
        const float *dr = dout->d + (size_t)t * De;
        for (int j = 0; j < De; ++j) {
            float g = gate->d[j];
            float sg = kerna_sigmoidf(g);
            float embed = 0.0f;
            for (int h = 0; h < Hn; ++h) embed += table->d[(size_t)rows[h] * De + j];
            embed *= inv_h;
            float dj = dr[j];
            dgate->d[j] += dj * embed * sg * (1.0f - sg);
            float contrib = dj * sg * inv_h;
            for (int h = 0; h < Hn; ++h) {
                dtable->d[(size_t)rows[h] * De + j] += contrib;
            }
        }
    }
}

/* ------------------------------------------------------------------------- */
/* INT8 post-training symmetric per-channel weight quantization (W8A8)        */
/* ------------------------------------------------------------------------- */

typedef struct {
    const float *src;
    int rows, cols;       /* weight shape [K, N] = [rows, cols] */
    int8_t *qt;           /* transposed [N][K], row j contiguous over K */
    float *scale;         /* per output channel j: amax_j / 127 */
    size_t bytes;         /* packed weight bytes = K*N + 4*N */
    /* v0.4.0: AVX-512 VNNI packed weight layout, built lazily once per weight
     * matrix and cached for the lifetime of the Q8 registry slot. */
    uint8_t *vpack;       /* [ceil(N/32)][Kp/4][128 B: 32 cols x 4 k, VNNI order] */
    int32_t *vbias;       /* [ceil(N/32)*32] : -128 * sum_k w[j][k] (u8 bias correction) */
    int Kp;               /* K padded up to a multiple of 4 */
    int vpack_ready;
    uint64_t fp;          /* v1.20.0: sampled content fingerprint (stale-slot guard) */
} KernaQ8Slot;

typedef struct {
    KernaQ8Slot slots[256];
    int count;
} KernaQ8Registry;

static KernaQ8Registry g_kerna_q8 = { { { 0 } }, 0 };

/* v0.4.0 INT8 scratch: per-call activation quant buffer (M*Kp uint8) and per-row
 * scales (M floats). Reused across calls; freed in kerna_q8_cleanup_all. */
typedef struct {
    uint8_t *qx;
    size_t qcap;
    float *sx;
    size_t scap;
} KernaQ8Scratch;

static KernaQ8Scratch g_kerna_q8_scratch = { NULL, 0, NULL, 0 };

static void kerna_q8_cleanup_all(void) {
    for (int i = 0; i < g_kerna_q8.count; ++i) {
        free(g_kerna_q8.slots[i].qt);
        free(g_kerna_q8.slots[i].scale);
        free(g_kerna_q8.slots[i].vpack);
        free(g_kerna_q8.slots[i].vbias);
        g_kerna_q8.slots[i].qt = NULL;
        g_kerna_q8.slots[i].scale = NULL;
        g_kerna_q8.slots[i].vpack = NULL;
        g_kerna_q8.slots[i].vbias = NULL;
    }
    g_kerna_q8.count = 0;
    free(g_kerna_q8_scratch.qx);
    free(g_kerna_q8_scratch.sx);
    g_kerna_q8_scratch.qx = NULL;
    g_kerna_q8_scratch.sx = NULL;
    g_kerna_q8_scratch.qcap = 0;
    g_kerna_q8_scratch.scap = 0;
}

static int8_t kerna_q8_round(float v) {
    if (v >= 127.0f) return 127;
    if (v <= -127.0f) return -127;
    return (int8_t)(v >= 0.0f ? (int)(v + 0.5f) : (int)(v - 0.5f));
}

static inline uint32_t kerna_load_u32(const uint8_t *p) {
    uint32_t v;
    memcpy(&v, p, 4);
    return v;
}

/* v1.20.0: sampled content fingerprint of a weight tensor: (K, N, 4 float bit
 * patterns).  The INT8 / LUT slot registries are keyed by w->d; a Kerna
 * `arena { }` block restores the bump pointer, so a later tensor can reuse the
 * same address (or a tensor can be filled after its declaration-time bind).
 * The fingerprint detects that stale-slot case and forces a rebuild in place
 * (O(1) per lookup). */
static uint64_t kerna_weight_fp(const KernaTensor *w) {
    uint64_t h = 0xCBF29CE484222325ULL;
    h = (h ^ (uint64_t)(uint32_t)w->rows) * 0x100000001B3ULL;
    h = (h ^ (uint64_t)(uint32_t)w->cols) * 0x100000001B3ULL;
    const int sz = w->size;
    const int idx[4] = { 0, sz / 3, sz / 2, sz - 1 };
    for (int i = 0; i < 4; ++i) {
        uint32_t b;
        memcpy(&b, &w->d[idx[i]], 4);
        h = (h ^ (uint64_t)b) * 0x100000001B3ULL;
    }
    return h;
}

static KernaQ8Slot *kerna_q8_build_slot(KernaQ8Slot *s, const KernaTensor *w, uint64_t fp) {
    int K = w->rows, N = w->cols;
    s->src = w->d;
    s->rows = K;
    s->cols = N;
    s->fp = fp;
    s->qt = (int8_t *)malloc((size_t)K * (size_t)N);
    s->scale = (float *)malloc((size_t)N * sizeof(float));
    if (!s->qt || !s->scale) kerna_fatal("could not allocate INT8 weight buffer");
    s->bytes = (size_t)K * (size_t)N + (size_t)N * 4u;
    s->vpack = NULL;
    s->vbias = NULL;
    s->Kp = 0;
    s->vpack_ready = 0;
    for (int j = 0; j < N; ++j) {
        float amax = 0.0f;
        for (int i = 0; i < K; ++i) {
            float a = w->d[(size_t)i * N + j];
            uint32_t b;
            memcpy(&b, &a, 4); b &= 0x7FFFFFFFu;
            memcpy(&a, &b, 4);
            if (a > amax) amax = a;
        }
        float sc = amax / 127.0f;
        s->scale[j] = sc;
        float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
        for (int i = 0; i < K; ++i) {
            float v = w->d[(size_t)i * N + j] * inv;
            s->qt[(size_t)j * K + i] = kerna_q8_round(v);
        }
    }
    return s;
}

static KernaQ8Slot *kerna_q8_get(const KernaTensor *w) {
    const uint64_t fp = kerna_weight_fp(w);
    for (int i = 0; i < g_kerna_q8.count; ++i) {
        if (g_kerna_q8.slots[i].src == w->d) {
            if (g_kerna_q8.slots[i].fp == fp) return &g_kerna_q8.slots[i];
            /* stale (arena address reuse / weight changed after bind): rebuild */
            KernaQ8Slot *s = &g_kerna_q8.slots[i];
            free(s->qt); free(s->scale); free(s->vpack); free(s->vbias);
            memset(s, 0, sizeof(*s));
            return kerna_q8_build_slot(s, w, fp);
        }
    }
    if (g_kerna_q8.count >= 256) kerna_fatal("too many INT8-quantized tensors (max 256)");
    KernaQ8Slot *s = &g_kerna_q8.slots[g_kerna_q8.count++];
    memset(s, 0, sizeof(*s));
    return kerna_q8_build_slot(s, w, fp);
}

static void kerna_q8_bind(KernaCtx *ctx, const KernaTensor *w) {
    (void)ctx;
    (void)kerna_q8_get(w);
}

static void kerna_int8_dequant(KernaCtx *ctx, KernaTensor *out, const KernaTensor *w) {
    (void)ctx;
    KernaQ8Slot *s = kerna_q8_get(w);
    int K = s->rows, N = s->cols;
    for (int i = 0; i < K; ++i) {
        float *orow = out->d + (size_t)i * N;
        for (int j = 0; j < N; ++j) {
            orow[j] = (float)s->qt[(size_t)j * K + i] * s->scale[j];
        }
    }
}

typedef struct {
    KernaTensor *out;
    const KernaTensor *x;
    const KernaQ8Slot *w;
    uint8_t *qx;    /* v0.4.0 VNNI path: [M][Kp] unsigned activations (s8 + 128) */
    float *sx;      /* v0.4.0 VNNI path: [M] per-row activation scales */
    int Kp;         /* ceil(K/4)*4 */
    int raw;        /* 1 = int8_gemm_raw: inputs already quantized ints, no amax pass, sx = 1 */
} KernaInt8Job;

/* v0.2.0 scalar INT8 dot row (exact reference). */
static void kerna_int8_row_scalar(const int8_t *restrict qx, const KernaQ8Slot *restrict W,
                                  float *restrict orow, int K, int N, float sx) {
    for (int j = 0; j < N; ++j) {
        const int8_t *wrow = W->qt + (size_t)j * K;
        int32_t acc = 0;
        for (int k = 0; k < K; ++k) acc += (int32_t)qx[k] * (int32_t)wrow[k];
        orow[j] = (float)acc * sx * W->scale[j];
    }
}

#if KERNA_HAS_AVX2
/* Horizontal sum of 8 int32 lanes. */
static inline int32_t kerna_hsum_epi32(__m256i v) {
    __m128i lo = _mm256_castsi256_si128(v);
    __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i s = _mm_add_epi32(lo, hi);
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(s);
}

/* Signed int8 x signed int8 -> int32 widening block accumulation (W8A8).
 * 8 output columns share one converted x vector; each weight row (transposed
 * [N][K]) is sign-extended to 16-bit and pairwise multiply-added with
 * _mm256_madd_epi16 into 8 int32 lanes, then reduced once per column. The
 * int32 sums are bit-exact with the scalar path (only the accumulation order
 * differs), so INT8 AVX2 output matches scalar output exactly. */
static void kerna_int8_row_avx2(const int8_t *restrict qx, const KernaQ8Slot *restrict W,
                                float *restrict orow, int K, int N, float sx) {
    int j = 0;
    for (; j + 8 <= N; j += 8) {
        const int8_t *w0 = W->qt + (size_t)(j + 0) * K;
        const int8_t *w1 = W->qt + (size_t)(j + 1) * K;
        const int8_t *w2 = W->qt + (size_t)(j + 2) * K;
        const int8_t *w3 = W->qt + (size_t)(j + 3) * K;
        const int8_t *w4 = W->qt + (size_t)(j + 4) * K;
        const int8_t *w5 = W->qt + (size_t)(j + 5) * K;
        const int8_t *w6 = W->qt + (size_t)(j + 6) * K;
        const int8_t *w7 = W->qt + (size_t)(j + 7) * K;
        __m256i a0 = _mm256_setzero_si256();
        __m256i a1 = _mm256_setzero_si256();
        __m256i a2 = _mm256_setzero_si256();
        __m256i a3 = _mm256_setzero_si256();
        __m256i a4 = _mm256_setzero_si256();
        __m256i a5 = _mm256_setzero_si256();
        __m256i a6 = _mm256_setzero_si256();
        __m256i a7 = _mm256_setzero_si256();
        int k = 0;
        for (; k + 16 <= K; k += 16) {
            __m256i x16 = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(qx + k)));
            a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(x16, _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(w0 + k)))));
            a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(x16, _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(w1 + k)))));
            a2 = _mm256_add_epi32(a2, _mm256_madd_epi16(x16, _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(w2 + k)))));
            a3 = _mm256_add_epi32(a3, _mm256_madd_epi16(x16, _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(w3 + k)))));
            a4 = _mm256_add_epi32(a4, _mm256_madd_epi16(x16, _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(w4 + k)))));
            a5 = _mm256_add_epi32(a5, _mm256_madd_epi16(x16, _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(w5 + k)))));
            a6 = _mm256_add_epi32(a6, _mm256_madd_epi16(x16, _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(w6 + k)))));
            a7 = _mm256_add_epi32(a7, _mm256_madd_epi16(x16, _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(w7 + k)))));
        }
        int32_t s0 = kerna_hsum_epi32(a0);
        int32_t s1 = kerna_hsum_epi32(a1);
        int32_t s2 = kerna_hsum_epi32(a2);
        int32_t s3 = kerna_hsum_epi32(a3);
        int32_t s4 = kerna_hsum_epi32(a4);
        int32_t s5 = kerna_hsum_epi32(a5);
        int32_t s6 = kerna_hsum_epi32(a6);
        int32_t s7 = kerna_hsum_epi32(a7);
        for (; k < K; ++k) {
            int32_t xv = (int32_t)qx[k];
            s0 += xv * (int32_t)w0[k]; s1 += xv * (int32_t)w1[k];
            s2 += xv * (int32_t)w2[k]; s3 += xv * (int32_t)w3[k];
            s4 += xv * (int32_t)w4[k]; s5 += xv * (int32_t)w5[k];
            s6 += xv * (int32_t)w6[k]; s7 += xv * (int32_t)w7[k];
        }
        orow[j + 0] = (float)s0 * sx * W->scale[j + 0];
        orow[j + 1] = (float)s1 * sx * W->scale[j + 1];
        orow[j + 2] = (float)s2 * sx * W->scale[j + 2];
        orow[j + 3] = (float)s3 * sx * W->scale[j + 3];
        orow[j + 4] = (float)s4 * sx * W->scale[j + 4];
        orow[j + 5] = (float)s5 * sx * W->scale[j + 5];
        orow[j + 6] = (float)s6 * sx * W->scale[j + 6];
        orow[j + 7] = (float)s7 * sx * W->scale[j + 7];
    }
    for (; j < N; ++j) {
        const int8_t *wrow = W->qt + (size_t)j * K;
        int32_t acc = 0;
        for (int k = 0; k < K; ++k) acc += (int32_t)qx[k] * (int32_t)wrow[k];
        orow[j] = (float)acc * sx * W->scale[j];
    }
}
#endif

#if KERNA_HAS_AVX512_VNNI
/* ------------------------------------------------------------------------- */
/* v0.4.0 INT8 W8A8 GEMM: packed VNNI weights + _mm512_dpbusd_epi32          */
/*                                                                           */
/*  Weight layout (built once in kerna_q8_pack_vnni, cached in the slot):    */
/*    for each jb in 0..ceil(N/32): for each k4 in 0..Kp/4:                  */
/*      128 bytes: [16 cols x 4 k bytes][16 cols x 4 k bytes]                */
/*    lane d (0..15) of the first zmm holds w[jb*32+d][4k4 .. 4k4+3].        */
/*  Activations are quantized with zero point 128 (unsigned u8 = s8 + 128):  */
/*    sum_k (s8+128)*w = sum_k s8*w + 128*sum_k w                            */
/*  so the int32 accumulator starts at vbias[j] = -128*sum_k w[j], making the  */
/*  int32 sums bit-exact with the scalar signed-int8 reference path.         */
/* ------------------------------------------------------------------------- */

/* Build the packed VNNI weight layout + bias correction once per weight. */
static void kerna_q8_pack_vnni(KernaQ8Slot *s) {
    int K = s->rows, N = s->cols;
    int Kp = (K + 3) & ~3;
    int Np = (N + 31) & ~31;
    s->Kp = Kp;
    s->vpack = (uint8_t *)calloc((size_t)Kp * (size_t)Np, 1);
    s->vbias = (int32_t *)malloc((size_t)Np * sizeof(int32_t));
    if (!s->vpack || !s->vbias) kerna_fatal("could not allocate VNNI packed weight buffer");
    int n_jb = Np / 32;
    int n_k4 = Kp / 4;
    /* Row-sequential scatter: read each quantized weight row once (contiguous)
     * and write its 4-byte VNNI groups into the 32-column block (which fits
     * L1/L2), avoiding strided reads across 32 rows per k4. */
    for (int jb = 0; jb < n_jb; ++jb) {
        uint8_t *blk0 = s->vpack + (size_t)jb * (size_t)n_k4 * 128;
        for (int c = 0; c < 32; ++c) {
            int j = jb * 32 + c;
            if (j >= N) continue;
            const int8_t *wrow = s->qt + (size_t)j * K;
            uint8_t *dst = blk0 + c * 4;
            int k4 = 0;
            for (; k4 * 4 + 4 <= K; k4 += 1) {
                const int8_t *w = wrow + k4 * 4;
                uint8_t *d = dst + (size_t)k4 * 128;
                d[0] = (uint8_t)w[0]; d[1] = (uint8_t)w[1]; d[2] = (uint8_t)w[2]; d[3] = (uint8_t)w[3];
            }
            for (int l = 0; l < 4; ++l) {
                int k = k4 * 4 + l;
                if (k < K) dst[(size_t)k4 * 128 + l] = (uint8_t)wrow[k];
            }
        }
    }
    for (int j = 0; j < Np; ++j) {
        int32_t sum = 0;
        if (j < N) {
            const int8_t *wrow = s->qt + (size_t)j * K;
            for (int k = 0; k < K; ++k) sum += (int32_t)wrow[k];
        }
        s->vbias[j] = -128 * sum;
    }
    s->vpack_ready = 1;
}

#define KERNA_Q8_MR 8

/* Quantize rows [r0, r1) of X into unsigned u8 activations (s8 + 128) with
 * per-row symmetric scale sx = amax/127, exactly matching the scalar reference
 * kerna_q8_round(x*inv) = trunc(x*inv + copysign(0.5, x*inv)) clamped to +-127.
 * raw == 1 skips the amax pass (sx = 1, inv = 1): inputs are already ints. */
/* Helper: round/shift 16 scaled floats -> 16 unsigned bytes (s8 + 128). */
static inline __m128i kerna_q8_pack16(__m512 v, __m512 vsig, __m512 vhalf, __m512i vlo, __m512i vhi, __m512i vzp) {
    __m512 h = _mm512_or_ps(_mm512_and_ps(v, vsig), vhalf);
    __m512i q = _mm512_cvttps_epi32(_mm512_add_ps(v, h));
    q = _mm512_max_epi32(_mm512_min_epi32(q, vhi), vlo);
    q = _mm512_add_epi32(q, vzp);
    return _mm512_cvtepi32_epi8(q);
}

/* v0.5.0: 4x unrolled 64-element activation quantization blocks (pack 64 bytes
 * into two 32-byte stores) plus a dedicated raw-INT8 integer path that skips
 * the amax pass, the reciprocal multiply and the round-half-away sequence
 * (raw inputs are already integers in [-127, 127], so cvttps + 128 is exact). */
static void kerna_int8_quantize_rows_vnni(const KernaInt8Job *j, int r0, int r1) {
    const float *X = j->x->d;
    int K = j->x->cols, Kp = j->Kp;
    const __m512i vlo = _mm512_set1_epi32(-127);
    const __m512i vhi = _mm512_set1_epi32(127);
    const __m512i vzp = _mm512_set1_epi32(128);
    if (j->raw) {
        for (int i = r0; i < r1; ++i) {
            const float *restrict xr = X + (size_t)i * K;
            uint8_t *restrict qr = j->qx + (size_t)i * Kp;
            j->sx[i] = 1.0f;
            int k = 0;
            for (; k + 64 <= K; k += 64) {
                __m512i q0 = _mm512_cvttps_epi32(_mm512_loadu_ps(xr + k));
                __m512i q1 = _mm512_cvttps_epi32(_mm512_loadu_ps(xr + k + 16));
                __m512i q2 = _mm512_cvttps_epi32(_mm512_loadu_ps(xr + k + 32));
                __m512i q3 = _mm512_cvttps_epi32(_mm512_loadu_ps(xr + k + 48));
                q0 = _mm512_add_epi32(_mm512_max_epi32(_mm512_min_epi32(q0, vhi), vlo), vzp);
                q1 = _mm512_add_epi32(_mm512_max_epi32(_mm512_min_epi32(q1, vhi), vlo), vzp);
                q2 = _mm512_add_epi32(_mm512_max_epi32(_mm512_min_epi32(q2, vhi), vlo), vzp);
                q3 = _mm512_add_epi32(_mm512_max_epi32(_mm512_min_epi32(q3, vhi), vlo), vzp);
                _mm256_storeu_si256((__m256i *)(qr + k), _mm256_set_m128i(_mm512_cvtepi32_epi8(q1), _mm512_cvtepi32_epi8(q0)));
                _mm256_storeu_si256((__m256i *)(qr + k + 32), _mm256_set_m128i(_mm512_cvtepi32_epi8(q3), _mm512_cvtepi32_epi8(q2)));
            }
            for (; k + 16 <= K; k += 16) {
                __m512i q0 = _mm512_cvttps_epi32(_mm512_loadu_ps(xr + k));
                q0 = _mm512_add_epi32(_mm512_max_epi32(_mm512_min_epi32(q0, vhi), vlo), vzp);
                _mm_storeu_si128((__m128i *)(qr + k), _mm512_cvtepi32_epi8(q0));
            }
            for (; k < K; ++k) {
                int8_t s = kerna_q8_round(xr[k]);
                qr[k] = (uint8_t)((int)s + 128);
            }
            for (; k < Kp; ++k) qr[k] = 0;
        }
        return;
    }
    for (int i = r0; i < r1; ++i) {
        const float *restrict xr = X + (size_t)i * K;
        uint8_t *restrict qr = j->qx + (size_t)i * Kp;
        float amax = 0.0f;
        __m512 vmax = _mm512_setzero_ps();
        const __m512 vsign = _mm512_set1_ps(-0.0f);
        int k = 0;
        for (; k + 16 <= K; k += 16) {
            __m512 v = _mm512_loadu_ps(xr + k);
            vmax = _mm512_max_ps(vmax, _mm512_andnot_ps(vsign, v));
        }
        amax = _mm512_reduce_max_ps(vmax);
        for (; k < K; ++k) { float a = fabsf(xr[k]); if (a > amax) amax = a; }
        float sx = amax / 127.0f;
        float inv = (sx > 0.0f) ? (1.0f / sx) : 0.0f;
        j->sx[i] = sx;
        const __m512 vsig = _mm512_set1_ps(-0.0f);
        const __m512 vhalf = _mm512_set1_ps(0.5f);
        const __m512 vinv = _mm512_set1_ps(inv);
        k = 0;
        for (; k + 64 <= K; k += 64) {
            __m128i b0 = kerna_q8_pack16(_mm512_mul_ps(_mm512_loadu_ps(xr + k), vinv), vsig, vhalf, vlo, vhi, vzp);
            __m128i b1 = kerna_q8_pack16(_mm512_mul_ps(_mm512_loadu_ps(xr + k + 16), vinv), vsig, vhalf, vlo, vhi, vzp);
            __m128i b2 = kerna_q8_pack16(_mm512_mul_ps(_mm512_loadu_ps(xr + k + 32), vinv), vsig, vhalf, vlo, vhi, vzp);
            __m128i b3 = kerna_q8_pack16(_mm512_mul_ps(_mm512_loadu_ps(xr + k + 48), vinv), vsig, vhalf, vlo, vhi, vzp);
            _mm256_storeu_si256((__m256i *)(qr + k), _mm256_set_m128i(b1, b0));
            _mm256_storeu_si256((__m256i *)(qr + k + 32), _mm256_set_m128i(b3, b2));
        }
        for (; k + 16 <= K; k += 16) {
            __m128i b0 = kerna_q8_pack16(_mm512_mul_ps(_mm512_loadu_ps(xr + k), vinv), vsig, vhalf, vlo, vhi, vzp);
            _mm_storeu_si128((__m128i *)(qr + k), b0);
        }
        for (; k < K; ++k) {
            int8_t s = kerna_q8_round(xr[k] * inv);
            qr[k] = (uint8_t)((int)s + 128);
        }
        for (; k < Kp; ++k) qr[k] = 0;
    }
}

#define KERNA_IV_LOAD_ROW(r) do { \
    a##r##0 = vb0; a##r##1 = vb1; \
} while (0)
#define KERNA_IV_DP_ROW(r) do { \
    __m512i xa = _mm512_set1_epi32((int)kerna_load_u32(qxr + (size_t)(r) * Kp + k4 * 4)); \
    a##r##0 = _mm512_dpbusd_epi32(a##r##0, xa, w0); \
    a##r##1 = _mm512_dpbusd_epi32(a##r##1, xa, w1); \
} while (0)
#define KERNA_IV_STORE_ROW(r) do { \
    __m512 f0 = kerna_q8_scale2(_mm512_cvtepi32_ps(a##r##0), sxv, sc0); \
    __m512 f1 = kerna_q8_scale2(_mm512_cvtepi32_ps(a##r##1), sxv, sc1); \
    _mm512_storeu_ps(cr + (size_t)(r) * ldc, f0); \
    _mm512_storeu_ps(cr + (size_t)(r) * ldc + 16, f1); \
} while (0)

/* 8 x 32 INT8 microkernel: C[mr x ncol] = dequant(A_q[mr x Kp] @ Wpack[jb]) */
#if defined(__clang__)
#pragma clang fp reassociate(off)
#endif
/* Strict two-step scaling (v * sx) * scale: an empty asm barrier on the
 * intermediate keeps -ffast-math from reassociating to v * (sx * scale), so
 * the dequant rounding is bit-identical to the scalar reference expression. */
static inline __m512 kerna_q8_scale2(__m512 v, __m512 sxv, __m512 sc) {
    __m512 t = _mm512_mul_ps(v, sxv);
#if defined(__clang__) || defined(__GNUC__)
    __asm__ volatile("" : "+v"(t));
#endif
    return _mm512_mul_ps(t, sc);
}
static inline void kerna_int8_ukernel_vnni(const uint8_t *restrict qx, int Kp,
                                           const uint8_t *restrict wp, const int32_t *restrict bias,
                                           const float *restrict scale, const float *restrict sx_rows,
                                           float *restrict c, int ldc, int mr, int ncol) {
    const int n_k4 = Kp >> 2;
    __m512i a00, a01, a10, a11, a20, a21, a30, a31;
    __m512i a40, a41, a50, a51, a60, a61, a70, a71;
    float *restrict cr = c;
    if (mr == 8 && ncol == 32) {
        __m512i vb0 = _mm512_loadu_si512((const void *)bias);
        __m512i vb1 = _mm512_loadu_si512((const void *)(bias + 16));
        const uint8_t *qxr = qx;
        KERNA_IV_LOAD_ROW(0); KERNA_IV_LOAD_ROW(1); KERNA_IV_LOAD_ROW(2); KERNA_IV_LOAD_ROW(3);
        KERNA_IV_LOAD_ROW(4); KERNA_IV_LOAD_ROW(5); KERNA_IV_LOAD_ROW(6); KERNA_IV_LOAD_ROW(7);
        for (int k4 = 0; k4 < n_k4; ++k4) {
            __m512i w0 = _mm512_loadu_si512((const void *)(wp + (size_t)k4 * 128));
            __m512i w1 = _mm512_loadu_si512((const void *)(wp + (size_t)k4 * 128 + 64));
            KERNA_IV_DP_ROW(0); KERNA_IV_DP_ROW(1); KERNA_IV_DP_ROW(2); KERNA_IV_DP_ROW(3);
            KERNA_IV_DP_ROW(4); KERNA_IV_DP_ROW(5); KERNA_IV_DP_ROW(6); KERNA_IV_DP_ROW(7);
        }
        __m512 sc0 = _mm512_loadu_ps(scale);
        __m512 sc1 = _mm512_loadu_ps(scale + 16);
        __m512 sxv = _mm512_set1_ps(sx_rows[0]);
        KERNA_IV_STORE_ROW(0);
        sxv = _mm512_set1_ps(sx_rows[1]); KERNA_IV_STORE_ROW(1);
        sxv = _mm512_set1_ps(sx_rows[2]); KERNA_IV_STORE_ROW(2);
        sxv = _mm512_set1_ps(sx_rows[3]); KERNA_IV_STORE_ROW(3);
        sxv = _mm512_set1_ps(sx_rows[4]); KERNA_IV_STORE_ROW(4);
        sxv = _mm512_set1_ps(sx_rows[5]); KERNA_IV_STORE_ROW(5);
        sxv = _mm512_set1_ps(sx_rows[6]); KERNA_IV_STORE_ROW(6);
        sxv = _mm512_set1_ps(sx_rows[7]); KERNA_IV_STORE_ROW(7);
        return;
    }
    /* edge tile: masked columns, one row at a time */
    __m512i vb0 = _mm512_loadu_si512((const void *)bias);
    __m512i vb1 = _mm512_loadu_si512((const void *)(bias + 16));
    for (int r = 0; r < mr; ++r) {
        __m512i s0 = vb0, s1 = vb1;
        const uint8_t *qxr = qx + (size_t)r * Kp;
        for (int k4 = 0; k4 < n_k4; ++k4) {
            __m512i w0 = _mm512_loadu_si512((const void *)(wp + (size_t)k4 * 128));
            __m512i w1 = _mm512_loadu_si512((const void *)(wp + (size_t)k4 * 128 + 64));
            __m512i xa = _mm512_set1_epi32((int)kerna_load_u32(qxr + (size_t)k4 * 4));
            s0 = _mm512_dpbusd_epi32(s0, xa, w0);
            s1 = _mm512_dpbusd_epi32(s1, xa, w1);
        }
        /* edge columns: dequant with the exact scalar expression so the result
         * is bit-identical to kerna_int8_row_scalar */
        int32_t tmp[32];
        _mm512_storeu_si512((void *)tmp, s0);
        _mm512_storeu_si512((void *)(tmp + 16), s1);
        float sxr = sx_rows[r];
        float *orow = c + (size_t)r * ldc;
        for (int cc = 0; cc < ncol; ++cc) orow[cc] = (float)tmp[cc] * sxr * scale[cc];
    }
}
#undef KERNA_IV_LOAD_ROW
#undef KERNA_IV_DP_ROW
#undef KERNA_IV_STORE_ROW
#if defined(__clang__)
#pragma clang fp reassociate(on)
#endif

static void kerna_int8_worker_vnni(const KernaInt8Job *j, int tid, int nth) {
    int M = j->out->rows, N = j->out->cols, Kp = j->Kp;
    const KernaQ8Slot *W = j->w;
    int n_rb = (M + KERNA_Q8_MR - 1) / KERNA_Q8_MR;
    int b0, b1;
    kerna_split_range(n_rb, tid, nth, &b0, &b1);
    int r0 = b0 * KERNA_Q8_MR; if (r0 > M) r0 = M;
    int r1 = b1 * KERNA_Q8_MR; if (r1 > M) r1 = M;
    if (r0 >= r1) return;
    kerna_int8_quantize_rows_vnni(j, r0, r1);
    int n_jb = (N + 31) / 32;
    int n_k4 = Kp / 4;
    float *C = j->out->d;
    for (int jb = 0; jb < n_jb; ++jb) {
        int j0 = jb * 32;
        int ncol = N - j0;
        if (ncol > 32) ncol = 32;
        const uint8_t *wp = W->vpack + (size_t)jb * n_k4 * 128;
        const int32_t *bp = W->vbias + j0;
        const float *sc = W->scale + j0;
        for (int i = r0; i < r1; i += KERNA_Q8_MR) {
            int mr = r1 - i;
            if (mr > KERNA_Q8_MR) mr = KERNA_Q8_MR;
            kerna_int8_ukernel_vnni(j->qx + (size_t)i * Kp, Kp, wp, bp, sc, j->sx + i,
                                    C + (size_t)i * N + j0, N, mr, ncol);
        }
    }
}
#endif /* KERNA_HAS_AVX512_VNNI */

static void kerna_int8_matmul_worker(void *argp, int tid, int nth) {
    KernaInt8Job *job = (KernaInt8Job *)argp;
#if KERNA_HAS_AVX512_VNNI
    if (kerna_simd_enabled()) {
        kerna_int8_worker_vnni(job, tid, nth);
        return;
    }
#endif
    KernaTensor *O = job->out;
    const KernaTensor *X = job->x;
    const KernaQ8Slot *W = job->w;
    int M = O->rows, N = O->cols, K = X->cols;
    int r0, r1;
    kerna_split_range(M, tid, nth, &r0, &r1);
    int8_t qx_stack[4096];
    int8_t *qx = qx_stack;
    if (K > 4096) kerna_fatal("int8 matmul: inner dim > 4096 unsupported");
    for (int i = r0; i < r1; ++i) {
        const float *xr = X->d + (size_t)i * K;
        float sx = 1.0f;
        float inv = 1.0f;
        if (!job->raw) {
            float amax = 0.0f;
            for (int k = 0; k < K; ++k) {
                float a = xr[k];
                uint32_t b;
                memcpy(&b, &a, 4); b &= 0x7FFFFFFFu;
                memcpy(&a, &b, 4);
                if (a > amax) amax = a;
            }
            sx = amax / 127.0f;
            inv = (sx > 0.0f) ? (1.0f / sx) : 0.0f;
        }
        for (int k = 0; k < K; ++k) qx[k] = kerna_q8_round(xr[k] * inv);
        float *orow = O->d + (size_t)i * N;
#if KERNA_HAS_AVX2
        if (kerna_simd_enabled()) {
            kerna_int8_row_avx2(qx, W, orow, K, N, sx);
            continue;
        }
#endif
        kerna_int8_row_scalar(qx, W, orow, K, N, sx);
    }
}

static void kerna_int8_matmul_impl(KernaCtx *ctx, KernaTensor *out, const KernaTensor *x, const KernaTensor *w, int raw) {
    KernaQ8Slot *s = kerna_q8_get(w);
    KernaInt8Job job;
    job.out = out; job.x = x; job.w = s;
    job.qx = NULL; job.sx = NULL;
    job.Kp = (x->cols + 3) & ~3;
    job.raw = raw;
#if KERNA_HAS_AVX512_VNNI
    if (kerna_simd_enabled()) {
        if (!s->vpack_ready) kerna_q8_pack_vnni(s);
        size_t need_q = (size_t)out->rows * (size_t)job.Kp;
        if (need_q > g_kerna_q8_scratch.qcap) {
            uint8_t *p = (uint8_t *)realloc(g_kerna_q8_scratch.qx, need_q);
            if (!p) kerna_fatal("could not allocate INT8 activation scratch");
            g_kerna_q8_scratch.qx = p;
            g_kerna_q8_scratch.qcap = need_q;
        }
        size_t need_s = (size_t)out->rows;
        if (need_s > g_kerna_q8_scratch.scap) {
            float *p = (float *)realloc(g_kerna_q8_scratch.sx, need_s * sizeof(float));
            if (!p) kerna_fatal("could not allocate INT8 scale scratch");
            g_kerna_q8_scratch.sx = p;
            g_kerna_q8_scratch.scap = need_s;
        }
        job.qx = g_kerna_q8_scratch.qx;
        job.sx = g_kerna_q8_scratch.sx;
    }
#endif
    long long work = (long long)out->rows * out->cols * x->cols;
    if (ctx->pool && out->rows > 1 && work >= kerna_par_min_work()) {
        kerna_pool_run(ctx->pool, kerna_int8_matmul_worker, &job);
    } else {
        kerna_int8_matmul_worker(&job, 0, 1);
    }
}

static void kerna_int8_matmul(KernaCtx *ctx, KernaTensor *out, const KernaTensor *x, const KernaTensor *w) {
    kerna_int8_matmul_impl(ctx, out, x, w, 0);
}

/* v0.4.0: raw pre-quantized INT8 GEMM. x is interpreted as already-quantized
 * signed int8 integers stored in f32 (-127..127): no activation amax pass and
 * sx = 1; the int32 GEMM + per-channel dequant (out = (float)acc * scale[j])
 * are identical to int8_quant_eval, giving an apples-to-apples raw INT8 GEMM
 * against torch._int_mm. */
static void kerna_int8_matmul_raw(KernaCtx *ctx, KernaTensor *out, const KernaTensor *x, const KernaTensor *w) {
    kerna_int8_matmul_impl(ctx, out, x, w, 1);
}

/* ------------------------------------------------------------------------- */
/* v1.20.0: ternary-weight LUT matmul — lut_mm v0.3 (VPERMI2B, 1.600 b/w)     */
/* ------------------------------------------------------------------------- */
/* out[M, N] = x[M, K] · w[K, N]      with w ternary {-1,0,+1} (× per-column scale)
 *   y[t][j] = (float)(sum_k trit[j][k] * q_t[k]) * sx_t * wscale[j]
 * q_t, sx_t = per-token absmax int8 quantization (== kerna_q8_round convention).
 *
 * The weight container (5 trits / byte = 1.600 b/w, v1.22.0 tiled-only
 * single layout: the packed buffer itself is stored in the row-tile order
 * the VBMI kernel streams linearly, no mirror copy) is malloc'd outside the
 * arena (same pattern as KernaQ8Slot.qt/vpack) and cached per weight tensor,
 * keyed by w->d; it is freed in kerna_ctx_free via kerna_lut_cleanup_all().
 *
 * Falls back to the existing kerna_int8_matmul (W8A8) when:
 *   - the weight is not ternary (per-column |w - trit*scale| > 1e-4*scale),
 *   - the shape is small (lut_mm_auto_pick(N, K) == LUT_MM_PATH_DENSE:
 *     the per-block LUT table build dominates; the roofline picks dense for
 *     e.g. 1x4096 / 64x4096 and LUT from 256x256 up),
 *   - the call is above the measured token gate (v1.21.0 default: T <= 7 on
 *     1 thread, T <= 4*nth when the pool splits the call across nth threads
 *     -> 2T: 8, 4T: 16): the W8A8 VNNI int8 kernel blocks 8 rows per weight
 *     pass (~950-990 Gop/s) while the LUT kernel is single-token (~560-680
 *     Gop/s) and scales with the token split; the int8 edge tile (T%8 rows)
 *     is one row at a time, so T=7 and small multi-thread T still favour LUT,
 *     and when fewer 8-row blocks than threads exist a ragged last block
 *     (T%8 >= 5) on its own thread also goes LUT (kerna_lut_use);
 *     KERNA_LUT_MAX_T=N forces a fixed limit for every thread count (0 lifts
 *     the gate) and suppresses the ragged clause; the gate is not applied
 *     without AVX-512 VNNI compiled in,
 *   - KERNA_SIMD=scalar (the lamp must bypass every SIMD kernel),
 *   - KERNA_LUT_MM=0 / off (same-binary A/B lamp),
 *   - the compiler/host has no AVX-512 F+BW (the scalar LUT path is never the
 *     default; KERNA_LUT_MM=1 does not override the hardware/compiler gate).
 *
 * v1.22.0: the tiled-only layout replaced the v1.21.0 `KERNA_LUT_COMPACT`
 * switch (the mirror `wt` no longer exists; the env var is ignored).  The
 * container is always nb*Mpad bytes (4096^2: 3,358,720 B + 16,384 B scales
 * = 3,375,104 B = 1.6016 b/w, 4.98x smaller than dense int8).
 *
 * Threading: the LUT kernel itself is single-threaded; kerna_lut_worker splits
 * the M token rows across the pool, each thread owning its own lut_mm_ws_t
 * (g_kerna_lut_ws[tid]: Tbuf 8 KiB + acc Mpad*4 + qx T*Kpad + sx T). */

#define KERNA_LUT_MM_MAX_SLOTS 256

typedef struct {
    const float *src;      /* w->d key (same registry pattern as KernaQ8Slot)     */
    int K, N;              /* weight [K, N]: K inner dim, N output cols            */
    int ready;             /* 1 = L built, 0 = fallback to int8 path               */
    uint64_t fp;           /* sampled content fingerprint (stale-slot guard)       */
    lut_mat_t L;           /* M = N rows (trits of output channel j at row j)      */
    float *wscale;         /* [N] per-output-channel fp32 scale (NULL = 1.0f; NULL in fp16 mode) */
    uint16_t *wscale_f16;  /* v1.39.0: [N] IEEE binary16 per-column scales (opt-in mode;
                            * NULL in the default fp32 mode) */
    int wscale_mode;       /* v1.39.0: 0 = fp32 column scales (default),
                            *          1 = fp16 column scales (KERNA_LUT_WSCALE_F16=1 or
                            *          kerna_lut_set_wscale_f16(1)) */
    size_t packed_bytes;   /* L.nblocks * L.Mpad (single tiled container, 1.600 b/w) */
    int mode;              /* v1.37.0: 0 = exact-ternary (ternary_matmul),
                            *          1 = 0-bit G-search (ternary_matmul_gsearch)
                            * v1.38.0: 2 = 0-bit G-search I+Δ (lut_mm_gsearch_idelta:
                            *          implicit block-identity base, Δ = W − B packed) */
} KernaLutSlot;

static KernaLutSlot g_kerna_lut[KERNA_LUT_MM_MAX_SLOTS];
static int g_kerna_lut_count = 0;
static lut_mm_ws_t g_kerna_lut_ws[KERNA_MAX_THREADS];   /* per-thread scratch */
static int g_kerna_lut_ws_ready = 0;
static int g_kerna_lut_env = -1;
static int g_kerna_lut_wsf16 = -1;   /* v1.39.0: -1 = unset (read env), 0 = fp32, 1 = fp16 */

/* v1.39.0: opt-in fp16 column-scale lamp.  Default 0 (fp32 column scales,
 * every existing test/behaviour unchanged).  KERNA_LUT_WSCALE_F16=1|fp16|on
 * switches the G-search / I+Δ / exact-ternary slot builders and the worker
 * dequant to IEEE binary16 column scales: rule_bank [256,64] = 3,328 B
 * payload + 512 B scales = 3,840 B (R43 lab figure; fp32 scales: 4,352 B). */
static int kerna_lut_wscale_f16_enabled(void) {
    if (g_kerna_lut_wsf16 < 0) {
        const char *e = getenv("KERNA_LUT_WSCALE_F16");
        int on = 0;
        if (e && *e && strcmp(e, "0") != 0 && strcmp(e, "off") != 0 && strcmp(e, "fp32") != 0) on = 1;
        g_kerna_lut_wsf16 = on;
    }
    return g_kerna_lut_wsf16;
}

/* v1.39.0: explicit override for C callers / tests: mode = 1 fp16 column
 * scales, 0 fp32 (default), <0 re-read KERNA_LUT_WSCALE_F16 on the next build. */
static void kerna_lut_set_wscale_f16(int mode) {
    if (mode < 0) g_kerna_lut_wsf16 = -1;
    else g_kerna_lut_wsf16 = mode ? 1 : 0;
}

/* v1.39.0: byte accounting of a slot: packed 1.600 b/w payload + column
 * scales (2*N in fp16 mode, 4*N in fp32 mode).  rule_bank [256,64] mode 2:
 * 3,328 + 512 = 3,840 B fp16, 3,328 + 1,024 = 4,352 B fp32. */
static size_t kerna_lut_slot_scale_bytes(const KernaLutSlot *s) {
    if (!s) return 0;
    return s->wscale_f16 ? (size_t)s->N * 2u : (s->wscale ? (size_t)s->N * 4u : 0u);
}
static size_t kerna_lut_slot_total_bytes(const KernaLutSlot *s) {
    return s ? s->packed_bytes + kerna_lut_slot_scale_bytes(s) : 0u;
}

static int kerna_lut_enabled(void) {
    if (g_kerna_lut_env < 0) {
        const char *e = getenv("KERNA_LUT_MM");
        int on = 1;
        if (e && (*e == '0' || strcmp(e, "off") == 0)) on = 0;
        g_kerna_lut_env = on;
    }
    if (!g_kerna_lut_env) return 0;
    if (!kerna_simd_enabled()) return 0;   /* KERNA_SIMD=scalar -> int8 path */
#if KERNA_HAS_AVX512
    return lut_mm_have_avx512bw();
#else
    return 0;
#endif
}

/* 1 = this call shape (M tokens x K x N) goes through the LUT kernel.
 * nth = pool threads that run this call (kerna_lut_matmul passes ctx->threads
 * when the pool splits the call, 1 otherwise) -> thread-aware token gate.
 *
 * Default gate (measured, README v1.21.0 boundary tables):
 *   - LUT if M <= max(7, 4*nth)   (1T 7, 2T 8, 4T 16)
 *   - plus the ragged int8 edge tile: the W8A8 VNNI kernel handles the M%8
 *     rows of its last 8-row block one row at a time.  When there are fewer
 *     8-row blocks than threads, that edge tile runs on its own thread and is
 *     NOT hidden behind a full block -> LUT wins for M%8 >= 5
 *     (4T measured T=21: 1.05x, T=22: 1.31x, T=23: 1.53x over int8).
 * KERNA_LUT_MAX_T=N overrides with a fixed token limit for every thread count
 * (0 = no limit) and suppresses the ragged clause.  Only applied when the
 * AVX-512 VNNI int8 path is the alternative. */
static int kerna_lut_use(int M, int N, int K, int nth) {
    if (!kerna_lut_enabled()) return 0;
    lut_mm_path_t p = lut_mm_auto_pick(N, K);
    if (p == LUT_MM_PATH_DENSE || p == LUT_MM_PATH_SCALAR) return 0;
#if KERNA_HAS_AVX512_VNNI
    if (nth < 1) nth = 1;
    const char *e = getenv("KERNA_LUT_MAX_T");
    if (e && *e) {
        int mt = atoi(e);
        if (mt < 0) mt = 0;
        if (mt > 0 && M > mt) return 0;
    } else {
        const int mt = (4 * nth > 7) ? 4 * nth : 7;
        if (M > mt) {
            const int nrb = (M + KERNA_Q8_MR - 1) / KERNA_Q8_MR;
            const int rem = M % KERNA_Q8_MR;
            if (!(rem >= 5 && nrb < nth)) return 0;
        }
    }
#else
    (void)nth;
#endif
    (void)M;
    return 1;
}

static void kerna_lut_cleanup_all(void) {
    for (int i = 0; i < g_kerna_lut_count; ++i) {
        lut_mat_free(&g_kerna_lut[i].L);
        free(g_kerna_lut[i].wscale);
        g_kerna_lut[i].wscale = NULL;
        free(g_kerna_lut[i].wscale_f16);
        g_kerna_lut[i].wscale_f16 = NULL;
        g_kerna_lut[i].wscale_mode = 0;
        g_kerna_lut[i].ready = 0;
        g_kerna_lut[i].src = NULL;
        g_kerna_lut[i].fp = 0;
        g_kerna_lut[i].mode = 0;
    }
    g_kerna_lut_count = 0;
    if (g_kerna_lut_ws_ready) {
        for (int t = 0; t < KERNA_MAX_THREADS; ++t) lut_mm_ws_free(&g_kerna_lut_ws[t]);
        g_kerna_lut_ws_ready = 0;
    }
}

/* ternary rounding of a value in [-1, 1]: half away from zero -> -1/0/+1 */
static int8_t kerna_lut_q8_round_haz_unit(float v) {
    if (v >= 0.5f) return 1;
    if (v <= -0.5f) return -1;
    return 0;
}

/* Sampled content fingerprint (v1.20.0 kerna_weight_fp): the LUT registry is
 * also keyed by w->d, so the same stale-slot guard applies. */
static uint64_t kerna_lut_fp(const KernaTensor *w) { return kerna_weight_fp(w); }

/* Build the packed ternary container into an (empty or freed) slot.
 * w is K×N row-major f32. Column j is ternary up to scale  s_j = max_k |w[k][j]|:
 *   trit[j][k] = clamp(round_half_away(w[k][j] / s_j), -1, 1)
 * and the column is accepted only if every |w[k][j] / s_j| rounds into {-1,0,1}
 * *and* reconstructs: |w[k][j] - trit*s_j| <= 1e-4*s_j   (exact for BitNet-1.58
 * checkpoints; anything else -> slot->ready = 0 -> existing int8 path).      */
static KernaLutSlot *kerna_lut_build_slot(KernaLutSlot *s, const KernaTensor *w, uint64_t fp, int ws16) {
    const int K = w->rows, N = w->cols;
    s->src = w->d; s->K = K; s->N = N; s->ready = 0; s->fp = fp; s->packed_bytes = 0; s->mode = 0;
    s->wscale = NULL; s->wscale_f16 = NULL; s->wscale_mode = ws16 ? 1 : 0;
    int8_t *trits = (int8_t *)malloc((size_t)N * (size_t)K);
    if (ws16) s->wscale_f16 = (uint16_t *)malloc(sizeof(uint16_t) * (size_t)N);
    else      s->wscale = (float *)malloc(sizeof(float) * (size_t)N);
    if (!trits || (ws16 ? !s->wscale_f16 : !s->wscale)) kerna_fatal("could not allocate LUT matmul weight buffer");
    int ok = 1;
    for (int j = 0; j < N && ok; ++j) {
        float amax = 0.0f;
        for (int k = 0; k < K; ++k) {
            float a = w->d[(size_t)k * (size_t)N + j];
            uint32_t b; memcpy(&b, &a, 4); b &= 0x7FFFFFFFu; memcpy(&a, &b, 4);
            if (a > amax) amax = a;
        }
        const float sc_f32 = (amax > 0.0f) ? amax : 1.0f;   /* all-zero column: scale 1 */
        float sc;
        if (ws16) {
            /* v1.39.0: the stored column scale IS the fp16-rounded scale; the
             * single trit scale used for rounding and the exactness check is
             * its effective value max(f16->f32, 1e-12) (same clamps as the
             * G-search fp16 mode). */
            s->wscale_f16[j] = lut_f16_from_f32(sc_f32);
            sc = lut_f16_scale_eff(s->wscale_f16[j]);
        } else {
            s->wscale[j] = sc_f32;
            sc = sc_f32;
        }
        const float inv = (amax > 0.0f) ? (1.0f / sc) : 0.0f;
        for (int k = 0; k < K; ++k) {
            const float v = w->d[(size_t)k * (size_t)N + j] * inv;   /* in [-1, 1] */
            const int8_t t = kerna_lut_q8_round_haz_unit(v);         /* -1 / 0 / +1 */
            trits[(size_t)j * (size_t)K + k] = t;
            const float rec = (float)t * sc;
            const float err = w->d[(size_t)k * (size_t)N + j] - rec;
            if (err > 1e-4f * sc || err < -1e-4f * sc) { ok = 0; break; }
        }
    }
    if (ok && lut_mat_build_tiled(&s->L, trits, N, K) == 0) {
        s->ready = 1;
        s->packed_bytes = (size_t)s->L.nblocks * (size_t)s->L.Mpad;
    }
    free(trits);
    return s;
}

/* v1.37.0: build a G-search-packed slot from ANY f32 weight tensor w [K, N].
 * Each output column j (length K) is quantized independently by the R40
 * 5-trit G-search quantizer (kerna_quant_5trit_gsearch) - arbitrary f32
 * weights are accepted (no exact-ternary acceptance check): the chosen
 * per-column scale fills the SAME fp32 wscale slot as maxabs RTN, so the
 * container stays 5 trits/byte (ceil(K/5)*Mpad bytes) + 4*N scale bytes
 * = 0 extra storage bits, and the runtime key is w->d / fp with mode = 1. */
static KernaLutSlot *kerna_lut_build_gsearch_slot(KernaLutSlot *s, const KernaTensor *w, uint64_t fp, int ws16) {
    const int K = w->rows, N = w->cols;
    s->src = w->d; s->K = K; s->N = N; s->ready = 0; s->fp = fp; s->packed_bytes = 0; s->mode = 1;
    s->wscale = NULL; s->wscale_f16 = NULL; s->wscale_mode = ws16 ? 1 : 0;
    int8_t *trits = (int8_t *)malloc((size_t)N * (size_t)K);
    if (ws16) s->wscale_f16 = (uint16_t *)malloc(sizeof(uint16_t) * (size_t)N);
    else      s->wscale = (float *)malloc(sizeof(float) * (size_t)N);
    float *col = (float *)malloc(sizeof(float) * (size_t)K);
    if (!trits || !col || (ws16 ? !s->wscale_f16 : !s->wscale))
        kerna_fatal("could not allocate G-search LUT weight buffer");
    for (int j = 0; j < N; ++j) {
        for (int k = 0; k < K; ++k) col[k] = w->d[(size_t)k * (size_t)N + j];
        if (ws16)
            (void)kerna_quant_5trit_gsearch_f16(col, K, trits + (size_t)j * (size_t)K,
                                                &s->wscale_f16[j]);
        else
            s->wscale[j] = kerna_quant_5trit_gsearch(col, K, trits + (size_t)j * (size_t)K);
    }
    free(col);
    if (lut_mat_build_tiled(&s->L, trits, N, K) == 0) {
        s->ready = 1;
        s->packed_bytes = (size_t)s->L.nblocks * (size_t)s->L.Mpad;
    }
    free(trits);
    return s;
}

/* v1.38.0: build an I+Δ G-search slot from an ANY f32 weight w [K, N] with
 * N % K == 0.  The implicit block-identity base B[k][j] = 1 iff k == (j % K)
 * costs 0 stored bits; only Δ = w − B is G-search 5-trit quantized (same
 * packing / fp32 column scales as mode 1, so identical bytes to trit5_g:
 * ceil(K/5)*Mpad + 4*N).  The exact base term x @ B is added in the worker
 * (lut_mm_idelta_add_base).  Same container/scale layout as mode 1 -> the
 * R43 Kerna-Core v1.1 rule_bank tensor (rule_bank^T [d, 4d]) is handled with
 * no extra bytes. */
static KernaLutSlot *kerna_lut_build_gsearch_idelta_slot(KernaLutSlot *s, const KernaTensor *w, uint64_t fp, int ws16) {
    const int K = w->rows, N = w->cols;
    s->src = w->d; s->K = K; s->N = N; s->ready = 0; s->fp = fp; s->packed_bytes = 0; s->mode = 2;
    s->wscale = NULL; s->wscale_f16 = NULL; s->wscale_mode = ws16 ? 1 : 0;
    int8_t *trits = (int8_t *)malloc((size_t)N * (size_t)K);
    if (ws16) s->wscale_f16 = (uint16_t *)malloc(sizeof(uint16_t) * (size_t)N);
    else      s->wscale = (float *)malloc(sizeof(float) * (size_t)N);
    float *col = (float *)malloc(sizeof(float) * (size_t)K);
    if (!trits || !col || (ws16 ? !s->wscale_f16 : !s->wscale))
        kerna_fatal("could not allocate I+Δ G-search LUT weight buffer");
    for (int j = 0; j < N; ++j) {
        for (int k = 0; k < K; ++k) col[k] = w->d[(size_t)k * (size_t)N + j];
        col[j % K] -= 1.0f;                        /* Δ column = w_col − B_col */
        if (ws16)
            (void)kerna_quant_5trit_gsearch_f16(col, K, trits + (size_t)j * (size_t)K,
                                                &s->wscale_f16[j]);
        else
            s->wscale[j] = kerna_quant_5trit_gsearch(col, K, trits + (size_t)j * (size_t)K);
    }
    free(col);
    if (lut_mat_build_tiled(&s->L, trits, N, K) == 0) {
        s->ready = 1;
        s->packed_bytes = (size_t)s->L.nblocks * (size_t)s->L.Mpad;
    }
    free(trits);
    return s;
}

/* Registry key: (w->d, fingerprint, mode, wscale_mode).  A weight used in
 * both fp32-scale and fp16-scale mode gets two independent slots. */
static KernaLutSlot *kerna_lut_get_mode_ex(const KernaTensor *w, int mode, int ws16) {
    const uint64_t fp = kerna_lut_fp(w);
    ws16 = ws16 ? 1 : 0;
    for (int i = 0; i < g_kerna_lut_count; ++i) {
        if (g_kerna_lut[i].src == w->d && g_kerna_lut[i].mode == mode
            && g_kerna_lut[i].wscale_mode == ws16) {
            if (g_kerna_lut[i].fp == fp) return &g_kerna_lut[i];
            /* stale: the arena reused this address for a different tensor */
            lut_mat_free(&g_kerna_lut[i].L);
            free(g_kerna_lut[i].wscale); g_kerna_lut[i].wscale = NULL;
            free(g_kerna_lut[i].wscale_f16); g_kerna_lut[i].wscale_f16 = NULL;
            return (mode == 2) ? kerna_lut_build_gsearch_idelta_slot(&g_kerna_lut[i], w, fp, ws16)
                 : (mode == 1) ? kerna_lut_build_gsearch_slot(&g_kerna_lut[i], w, fp, ws16)
                               : kerna_lut_build_slot(&g_kerna_lut[i], w, fp, ws16);
        }
    }
    if (g_kerna_lut_count >= KERNA_LUT_MM_MAX_SLOTS)
        kerna_fatal("too many LUT matmul weight tensors (max 256)");
    KernaLutSlot *s = &g_kerna_lut[g_kerna_lut_count++];
    memset(s, 0, sizeof(*s));
    return (mode == 2) ? kerna_lut_build_gsearch_idelta_slot(s, w, fp, ws16)
         : (mode == 1) ? kerna_lut_build_gsearch_slot(s, w, fp, ws16)
                       : kerna_lut_build_slot(s, w, fp, ws16);
}

static KernaLutSlot *kerna_lut_get_mode(const KernaTensor *w, int mode) {
    return kerna_lut_get_mode_ex(w, mode, kerna_lut_wscale_f16_enabled());
}

static KernaLutSlot *kerna_lut_get(const KernaTensor *w) { return kerna_lut_get_mode(w, 0); }

/* v1.20.0: called at the weight tensor's declaration by generated code
 * (the kerna_q8_bind pattern) so the 1.600 b/w container is built outside
 * hot loops.  No-op when the runtime lamp / shape rule routes to int8. */
static void kerna_lut_bind(KernaCtx *ctx, const KernaTensor *w) {
    (void)ctx;
    if (!kerna_lut_enabled()) return;
    if (lut_mm_auto_pick(w->cols, w->rows) == LUT_MM_PATH_DENSE) return;
    /* the token gate is per call; the container is still built at declaration
     * (it is reused by decode calls T <= KERNA_LUT_MAX_T on the same weight) */
    (void)kerna_lut_get(w);
}

/* v1.37.0: .krn / runtime loader hook -
 *   kerna_lut_pack_gsearch(ctx, w)  eagerly packs ANY f32 weight [K, N] with
 *     0-bit G-search into the 1.600 b/w tiled container (returns 1 when the
 *     G-search container is built and ready, 0 otherwise: runtime lamp off /
 *     no AVX-512 BW / KERNA_SIMD=scalar / dense shape rule).
 *   kerna_lut_bind_gsearch(ctx, w)  declaration-time bind emitted by the
 *     compiler for `ternary_matmul_gsearch` / `lut_mm_gsearch` weights.
 *   kerna_lut_matmul_gsearch(...)   end-to-end lut_mm inference: per-token
 *     absmax int8 activation quantization -> LUT matmul -> dequant with the
 *     G-search per-column wscale, exactly the kerna_lut_matmul pipeline. */
static int kerna_lut_pack_gsearch_ex(KernaCtx *ctx, const KernaTensor *w, int ws16) {
    (void)ctx;
    if (!kerna_lut_enabled()) return 0;
    if (lut_mm_auto_pick(w->cols, w->rows) == LUT_MM_PATH_DENSE) return 0;
    KernaLutSlot *s = kerna_lut_get_mode_ex(w, 1, ws16);
    return s->ready ? 1 : 0;
}

static int kerna_lut_pack_gsearch(KernaCtx *ctx, const KernaTensor *w) {
    return kerna_lut_pack_gsearch_ex(ctx, w, kerna_lut_wscale_f16_enabled());
}

/* v1.39.0: explicit fp16-column-scale pack/eval API (independent of the env
 * lamp): kerna_lut_pack_gsearch_f16 / kerna_lut_matmul_gsearch_f16 build and
 * run the mode-1 (G-search) slot with IEEE binary16 column scales. */
static int kerna_lut_pack_gsearch_f16(KernaCtx *ctx, const KernaTensor *w) {
    return kerna_lut_pack_gsearch_ex(ctx, w, 1);
}

static void kerna_lut_bind_gsearch(KernaCtx *ctx, const KernaTensor *w) {
    (void)kerna_lut_pack_gsearch(ctx, w);
}

/* Job for the pool: token slice [r0, r1) of x -> rows of out (derived from
 * (tid, nth) with kerna_split_range, like KernaInt8Job). */
typedef struct {
    KernaTensor *out;
    const KernaTensor *x;
    const KernaLutSlot *s;
} KernaLutJob;

static void kerna_lut_worker(void *argp, int tid, int nth) {
    KernaLutJob *jb = (KernaLutJob *)argp;
    const int M = jb->out->rows;
    int r0, r1;
    kerna_split_range(M, tid, nth, &r0, &r1);
    if (r1 <= r0) return;
    int wt = (tid >= 0 && tid < KERNA_MAX_THREADS) ? tid : 0;
    lut_mm_ws_t *ws = &g_kerna_lut_ws[wt];
    const int K = jb->s->K, N = jb->s->N;
    const float *xk = jb->x->d + (size_t)r0 * (size_t)K;
    float *yk = jb->out->d + (size_t)r0 * (size_t)N;
    /* e2e: per-token absmax quantize -> LUT matmul -> dequant, all in ws */
    int rc;
    if (jb->s->wscale_f16) {
        /* v1.39.0: opt-in fp16 column scales -> same pipeline, fp16 dequant */
        rc = lut_mm_e2e_lut_f32_f16scale(&jb->s->L, r1 - r0, K, xk,
                                         jb->s->wscale_f16, yk, ws);
    } else {
        rc = lut_mm_e2e_lut_f32(&jb->s->L, r1 - r0, K, xk,
                                jb->s->wscale, yk, ws);
    }
    if (rc != 0) kerna_fatal("could not reserve LUT matmul workspace");
    /* v1.38.0: I+Δ mode — add the exact implicit base term x @ B
     * ((x @ B)[t][j] = x[t][j % K]) to this worker's token rows. */
    if (jb->s->mode == 2)
        lut_mm_idelta_add_base(xk, r1 - r0, K, N, yk);
}

/* Shared dispatch of the three lut_mm matmul entry points: shape checks are
 * done by the caller; mode selects the slot kind, ws16 the column-scale kind. */
static void kerna_lut_dispatch(KernaCtx *ctx, KernaTensor *out,
                               const KernaTensor *x, const KernaTensor *w,
                               int mode, int ws16, const char *who) {
    const int M = x->rows, N = w->cols, K = x->cols;
    const long long work = (long long)M * (long long)N * (long long)K;
    const int pooled = (ctx->pool != NULL && M > 1 && work >= kerna_par_min_work());
    if (!kerna_lut_use(M, N, K, pooled ? ctx->threads : 1)) {
        kerna_int8_matmul(ctx, out, x, w);
        return;
    }
    KernaLutSlot *s = kerna_lut_get_mode_ex(w, mode, ws16);
    if (!s->ready) { (void)who; kerna_int8_matmul(ctx, out, x, w); return; }

    if (!g_kerna_lut_ws_ready) {
        for (int t = 0; t < KERNA_MAX_THREADS; ++t) lut_mm_ws_init(&g_kerna_lut_ws[t]);
        g_kerna_lut_ws_ready = 1;
    }
    KernaLutJob jb = { out, x, s };
    if (pooled) {
        kerna_pool_run(ctx->pool, kerna_lut_worker, &jb);
    } else {
        kerna_lut_worker(&jb, 0, 1);
    }
}

static void kerna_lut_matmul(KernaCtx *ctx, KernaTensor *out,
                             const KernaTensor *x, const KernaTensor *w) {
    if (x->cols != w->rows || out->rows != x->rows || out->cols != w->cols)
        kerna_fatal("ternary_matmul: shape mismatch");
    /* Runtime lamp + shape rule + token gate (kerna_lut_use): tiny shapes /
     * tokens above the gate / non-VBMI / KERNA_SIMD=scalar / KERNA_LUT_MM=0
     * stay on the existing W8A8 int8 path.  The gate sees the effective pool
     * width: nth = ctx->threads only when the pool actually splits the call. */
    kerna_lut_dispatch(ctx, out, x, w, 0, kerna_lut_wscale_f16_enabled(), "ternary_matmul");
}

/* v1.37.0: end-to-end lut_mm inference with the 0-bit G-search 5-trit packer
 * (arbitrary f32 weight).  Same shape / runtime lamp / token gate as
 * kerna_lut_matmul; when the LUT path is taken the weight is packed once
 * with kerna_lut_build_gsearch_slot (mode 1, 0 extra storage bits over RTN)
 * and inference runs lut_mm_e2e_lut_f32 with the G-search wscale vector. */
static void kerna_lut_matmul_gsearch_ex(KernaCtx *ctx, KernaTensor *out,
                                        const KernaTensor *x, const KernaTensor *w, int ws16) {
    if (x->cols != w->rows || out->rows != x->rows || out->cols != w->cols)
        kerna_fatal("ternary_matmul_gsearch: shape mismatch");
    kerna_lut_dispatch(ctx, out, x, w, 1, ws16, "ternary_matmul_gsearch");
}

static void kerna_lut_matmul_gsearch(KernaCtx *ctx, KernaTensor *out,
                                     const KernaTensor *x, const KernaTensor *w) {
    kerna_lut_matmul_gsearch_ex(ctx, out, x, w, kerna_lut_wscale_f16_enabled());
}

/* v1.39.0: explicit fp16-column-scale G-search matmul (mode 1). */
static void kerna_lut_matmul_gsearch_f16(KernaCtx *ctx, KernaTensor *out,
                                         const KernaTensor *x, const KernaTensor *w) {
    kerna_lut_matmul_gsearch_ex(ctx, out, x, w, 1);
}

/* v1.38.0: end-to-end lut_mm inference with the 0-bit G-search I+Δ codec
 * (`trit5_g_idelta`, R43) — arbitrary f32 weight w [K, N] with N % K == 0.
 *   kerna_lut_pack_gsearch_idelta(ctx, w)  eagerly packs Δ = w − B with
 *     0-bit G-search into the SAME 1.600 b/w container + fp32 column scales
 *     as the G-search slot (0 extra bytes vs trit5_g; base implicit 0 bits).
 *     Returns 1 when a mode-2 slot is ready, 0 otherwise (lamp off / no
 *     AVX-512 BW / KERNA_SIMD=scalar / dense shape rule / N % K != 0).
 *   kerna_lut_bind_gsearch_idelta(ctx, w)  declaration-time bind emitted by
 *     the compiler for `lut_mm_gsearch_idelta` weights.
 *   kerna_lut_matmul_gsearch_idelta(...)   out = x @ (B + Q_g(w − B)):
 *     per-token absmax i8 activation quant -> LUT matmul on Δ -> dequant with
 *     the G-search column scales -> add the exact base term
 *     (x @ B)[t][j] = x[t][j % K] (lut_mm_idelta_add_base in the worker).
 * Same shape / runtime lamp / token gate as kerna_lut_matmul; when the LUT
 * path is not taken the builtin falls back to the W8A8 int8 path on the
 * ORIGINAL weight w (same fallback contract as kerna_lut_matmul_gsearch). */
static int kerna_lut_pack_gsearch_idelta_ex(KernaCtx *ctx, const KernaTensor *w, int ws16) {
    (void)ctx;
    if (!w || w->rows <= 0 || w->cols <= 0 || (w->cols % w->rows) != 0) return 0;
    if (!kerna_lut_enabled()) return 0;
    if (lut_mm_auto_pick(w->cols, w->rows) == LUT_MM_PATH_DENSE) return 0;
    KernaLutSlot *s = kerna_lut_get_mode_ex(w, 2, ws16);
    return s->ready ? 1 : 0;
}

static int kerna_lut_pack_gsearch_idelta(KernaCtx *ctx, const KernaTensor *w) {
    return kerna_lut_pack_gsearch_idelta_ex(ctx, w, kerna_lut_wscale_f16_enabled());
}

/* v1.39.0: explicit fp16-column-scale I+Δ pack: builds the mode-2 slot with
 * IEEE binary16 column scales (rule_bank [256,64] = 3,328 + 512 = 3,840 B). */
static int kerna_lut_pack_gsearch_idelta_f16(KernaCtx *ctx, const KernaTensor *w) {
    return kerna_lut_pack_gsearch_idelta_ex(ctx, w, 1);
}

static void kerna_lut_bind_gsearch_idelta(KernaCtx *ctx, const KernaTensor *w) {
    (void)kerna_lut_pack_gsearch_idelta(ctx, w);
}

static void kerna_lut_matmul_gsearch_idelta_ex(KernaCtx *ctx, KernaTensor *out,
                                               const KernaTensor *x, const KernaTensor *w, int ws16) {
    if (x->cols != w->rows || out->rows != x->rows || out->cols != w->cols)
        kerna_fatal("lut_mm_gsearch_idelta: shape mismatch");
    if (w->rows <= 0 || w->cols <= 0 || (w->cols % w->rows) != 0)
        kerna_fatal("lut_mm_gsearch_idelta: weight [K, N] requires N % K == 0 (implicit block-identity base [I_K | ... | I_K]); got K and N with N % K != 0");
    kerna_lut_dispatch(ctx, out, x, w, 2, ws16, "lut_mm_gsearch_idelta");
}

static void kerna_lut_matmul_gsearch_idelta(KernaCtx *ctx, KernaTensor *out,
                                            const KernaTensor *x, const KernaTensor *w) {
    kerna_lut_matmul_gsearch_idelta_ex(ctx, out, x, w, kerna_lut_wscale_f16_enabled());
}

/* v1.39.0: explicit fp16-column-scale I+Δ matmul (mode 2). */
static void kerna_lut_matmul_gsearch_idelta_f16(KernaCtx *ctx, KernaTensor *out,
                                                const KernaTensor *x, const KernaTensor *w) {
    kerna_lut_matmul_gsearch_idelta_ex(ctx, out, x, w, 1);
}

/* ------------------------------------------------------------------------- */
/* v1.40.0: EchoQuant (arXiv:2612.48228) — low-bit anchor reuse helper      */
/*                                                                           */
/*   Anchor step a:  Y^(a) = W X^(a)   (exact W, double accumulation)        */
/*   Loop step t:    Y^(t) = Y^(a) + W_hi (X^(t) - X^(a))                    */
/*                                                                           */
/*   The anchor pair (X^(a), Y^(a)) is cached once; later loop steps only    */
/*   read the compact high-bit weight W_hi (INT8 / INT4 / 5-trit G-search,   */
/*   or exact F32 for validation) instead of re-reading the full weight W.   */
/*   Shapes: W [K, N], X [n, K], Y [n, N] (row-major, Y = X @ W).             */
/*   All buffers are heap (malloc) -> arena_peak() delta 0.                  */
/*                                                                           */
/*   API:                                                                    */
/*     kerna_echo_anchor_init(e, K, N, hi_mode)                              */
/*     kerna_echo_anchor_set(e, W, Xa, n)    anchor Y^(a)=W X^(a) + W_hi     */
/*     kerna_echo_anchor_reuse_step(e, Xt, n, Yt)        1-thread, exact     */
/*     kerna_echo_anchor_reuse_step_pool(ctx, e, Xt, n, Yt)  pool columns    */
/*     kerna_echo_anchor_whi_matmul(e, X, n, Y)   naive W_hi X (baseline)     */
/*     kerna_echo_anchor_breakeven(e, n_batch)    steps vs full-W f32 GEMM    */
/*     kerna_echo_anchor_free(e)                                             */
/*                                                                           */
/*   Honest byte model (f32 tensors = 4 B/element, W_hi = e->whi.bytes):     */
/*     anchor(n) = 4KN (W read once, fused) + 4nK (Xa read) + 4nK (Xa cache  */
/*                 write) + 4nN (Ya write) + whi.bytes (W_hi write)          */
/*     step(n)   = 4nK (Xt read) + 4nK (Xa read) + 4nN (Ya read)             */
/*                 + 4nN (Yt write) + whi.bytes (W_hi read)                  */
/*     naive W_hi only, per step = 4nK + whi.bytes + 4nN                     */
/*     naive full W f32, per step = 4nK + 4KN + 4nN                          */
/*   Break-even = smallest t with anchor + t*step <= t*naive_full.           */
/* ------------------------------------------------------------------------- */

typedef struct {
    int K, N;                  /* W [K, N]; X [n, K] -> Y [n, N]               */
    int n;                     /* anchor batch rows                           */
    int hi_mode;               /* kerna_echo_hi_mode_t                        */
    int ready;                 /* 1 = anchor cached                           */
    const float *W;            /* non-owned full-precision weight             */
    kerna_echo_whi_t whi;      /* compact W_hi (INT8/INT4/TRIT5) or W (F32)   */
    float *Xa;                 /* [n, K] cached anchor input                  */
    float *Ya;                 /* [n, N] cached anchor output                 */
    uint64_t anchor_bytes;     /* one-time anchor traffic                     */
    uint64_t step_bytes;       /* per reuse-step traffic                      */
    uint64_t whi_only_bytes;   /* per-step naive W_hi X^(t) traffic           */
    uint64_t naive_full_bytes; /* per-step full-precision W X^(t) traffic     */
    uint64_t reuse_steps;      /* reuse_step calls (accounting)               */
} kerna_echo_anchor;

static int kerna_echo_anchor_init(kerna_echo_anchor *e, int K, int N, int hi_mode)
{
    if (!e) return -1;
    memset(e, 0, sizeof(*e));
    if (K <= 0 || N <= 0) return -1;
    if (hi_mode != KERNA_ECHO_HI_INT8 && hi_mode != KERNA_ECHO_HI_INT4 &&
        hi_mode != KERNA_ECHO_HI_TRIT5 && hi_mode != KERNA_ECHO_HI_F32) return -1;
    e->K = K; e->N = N; e->hi_mode = hi_mode;
    return 0;
}

/* Free the per-anchor buffers but keep K, N, hi_mode (re-set support). */
static void kerna_echo_anchor_release(kerna_echo_anchor *e)
{
    if (!e) return;
    free(e->Xa); e->Xa = NULL;
    free(e->Ya); e->Ya = NULL;
    kerna_echo_whi_free(&e->whi);
    e->W = NULL; e->n = 0; e->ready = 0;
    e->anchor_bytes = e->step_bytes = 0;
    e->whi_only_bytes = e->naive_full_bytes = 0;
    e->reuse_steps = 0;
}

/* kerna_echo_anchor_set: build W_hi from W and cache the anchor pair
 * (X^(a), Y^(a) = W X^(a)).  W is read ONCE (fused column pass: gather
 * column j, quantize W_hi column j, accumulate Y^(a)[i][j] for all n anchor
 * rows).  Returns 0 on success, -1 on bad args / allocation failure. */
static int kerna_echo_anchor_set(kerna_echo_anchor *e, const float *W,
                                 const float *Xa, int n)
{
    if (!e || !W || !Xa || n <= 0 || e->K <= 0 || e->N <= 0) return -1;
    const int K = e->K, N = e->N;
    kerna_echo_anchor_release(e);
    if (kerna_echo_whi_begin(&e->whi, W, K, N, e->hi_mode) != 0) return -1;
    e->Xa = (float *)malloc(sizeof(float) * (size_t)n * (size_t)K);
    e->Ya = (float *)malloc(sizeof(float) * (size_t)n * (size_t)N);
    float *col = (float *)malloc(sizeof(float) * (size_t)K);
    double *acc = (double *)malloc(sizeof(double) * (size_t)n);
    if (!e->Xa || !e->Ya || !col || !acc) {
        free(col); free(acc);
        kerna_echo_anchor_release(e);
        return -1;
    }
    memcpy(e->Xa, Xa, sizeof(float) * (size_t)n * (size_t)K);
    for (int j = 0; j < N; j++) {
        for (int k = 0; k < K; k++) col[k] = W[(size_t)k * (size_t)N + (size_t)j];
        if (kerna_echo_whi_set_col(&e->whi, j, col) != 0) {
            free(col); free(acc);
            kerna_echo_anchor_release(e);
            return -1;
        }
        for (int i = 0; i < n; i++) acc[i] = 0.0;
        for (int k = 0; k < K; k++) {
            const double wkj = (double)col[k];
            for (int i = 0; i < n; i++)
                acc[i] += (double)e->Xa[(size_t)i * (size_t)K + (size_t)k] * wkj;
        }
        for (int i = 0; i < n; i++)
            e->Ya[(size_t)i * (size_t)N + (size_t)j] = (float)acc[i];
    }
    free(col); free(acc);
    e->W = W; e->n = n; e->ready = 1;
    const uint64_t K64 = (uint64_t)K, N64 = (uint64_t)N, n64 = (uint64_t)n;
    const uint64_t whb = e->whi.bytes;
    e->anchor_bytes = 4u * K64 * N64 + 8u * n64 * K64 + 4u * n64 * N64 + whb;
    e->step_bytes = 8u * n64 * K64 + 8u * n64 * N64 + whb;
    e->whi_only_bytes = 4u * n64 * K64 + whb + 4u * n64 * N64;
    e->naive_full_bytes = 4u * n64 * K64 + 4u * K64 * N64 + 4u * n64 * N64;
    e->reuse_steps = 0;
    return 0;
}

typedef struct {
    const kerna_echo_anchor *e;
    const float *dx;      /* [n, K] Xt - Xa          */
    const uint8_t *zero;  /* [n] 1 = dx row all zero */
    float *Yt;            /* [n, N]                  */
} KernaEchoReuseJob;

/* Pool worker: splits output columns j = [j0, j1).  Every element (i, j)
 * is an independent double accumulation over k = 0..K-1, so any column
 * partition gives bit-identical output. */
static void kerna_echo_reuse_worker(void *argp, int tid, int nth)
{
    KernaEchoReuseJob *jb = (KernaEchoReuseJob *)argp;
    const kerna_echo_anchor *e = jb->e;
    const int n = e->n, K = e->K, N = e->N;
    int j0, j1;
    kerna_split_range(N, tid, nth, &j0, &j1);
    if (j1 <= j0) return;
    for (int i = 0; i < n; i++) {
        const float *ya = e->Ya + (size_t)i * (size_t)N;
        float *yt = jb->Yt + (size_t)i * (size_t)N;
        if (jb->zero[i]) {   /* X^(t) == X^(a): Y^(t) == Y^(a), bit-exact */
            memcpy(yt + j0, ya + j0, sizeof(float) * (size_t)(j1 - j0));
            continue;
        }
        const float *dxi = jb->dx + (size_t)i * (size_t)K;
        for (int j = j0; j < j1; j++) {
            const double acc = kerna_echo_whi_dot_col(&e->whi, j, dxi);
            yt[j] = (float)((double)ya[j] + acc);
        }
    }
}

static int kerna_echo_reuse_prepare(const kerna_echo_anchor *e, const float *Xt,
                                    float **dx_out, uint8_t **zero_out)
{
    const int n = e->n, K = e->K;
    float *dx = (float *)malloc(sizeof(float) * (size_t)n * (size_t)K);
    uint8_t *zero = (uint8_t *)malloc((size_t)n);
    if (!dx || !zero) { free(dx); free(zero); return -1; }
    for (int i = 0; i < n; i++) {
        const float *xt = Xt + (size_t)i * (size_t)K;
        const float *xa = e->Xa + (size_t)i * (size_t)K;
        float *d = dx + (size_t)i * (size_t)K;
        int z = 1;
        for (int k = 0; k < K; k++) {
            d[k] = xt[k] - xa[k];
            if (xt[k] != xa[k]) z = 0;
        }
        zero[i] = (uint8_t)z;
    }
    *dx_out = dx;
    *zero_out = zero;
    return 0;
}

/* kerna_echo_anchor_reuse_step: Y^(t) = Y^(a) + W_hi (X^(t) - X^(a)).
 * n must equal the anchor batch size.  When X^(t)[i] == X^(a)[i] exactly,
 * row i is copied from Y^(a) -> error 0.0, bit-exact. */
static int kerna_echo_anchor_reuse_step(kerna_echo_anchor *e, const float *Xt, int n, float *Yt)
{
    if (!e || !e->ready || !Xt || !Yt || n != e->n) return -1;
    float *dx = NULL;
    uint8_t *zero = NULL;
    if (kerna_echo_reuse_prepare(e, Xt, &dx, &zero) != 0) return -1;
    KernaEchoReuseJob jb;
    jb.e = e; jb.dx = dx; jb.zero = zero; jb.Yt = Yt;
    kerna_echo_reuse_worker(&jb, 0, 1);
    free(dx); free(zero);
    e->reuse_steps++;
    return 0;
}

/* Optional pool variant: splits output columns over ctx->pool (bit-exact
 * with the 1-thread path). */
static int kerna_echo_anchor_reuse_step_pool(KernaCtx *ctx, kerna_echo_anchor *e,
                                             const float *Xt, int n, float *Yt)
{
    if (!e || !e->ready || !Xt || !Yt || n != e->n) return -1;
    float *dx = NULL;
    uint8_t *zero = NULL;
    if (kerna_echo_reuse_prepare(e, Xt, &dx, &zero) != 0) return -1;
    KernaEchoReuseJob jb;
    jb.e = e; jb.dx = dx; jb.zero = zero; jb.Yt = Yt;
    const long long work = (long long)e->n * (long long)e->K * (long long)e->N;
    if (ctx && ctx->pool && e->N > 1 && work >= kerna_par_min_work())
        kerna_pool_run(ctx->pool, kerna_echo_reuse_worker, &jb);
    else
        kerna_echo_reuse_worker(&jb, 0, 1);
    free(dx); free(zero);
    e->reuse_steps++;
    return 0;
}

/* Naive W_hi X (no anchor-correction reuse): the accuracy baseline the echo
 * path is compared against.  Y [n, N] = X [n, K] @ W_hi. */
static int kerna_echo_anchor_whi_matmul(const kerna_echo_anchor *e, const float *X,
                                        int n, float *Y)
{
    if (!e || !e->ready || !X || !Y || n <= 0) return -1;
    kerna_echo_whi_matmul_range(&e->whi, X, n, 0, e->N, Y);
    return 0;
}

/* Smallest t >= 1 with anchor(n) + t*step(n) <= t*naive_full(n) bytes;
 * 0 when the echo step is never cheaper than the full-precision GEMM. */
static long long kerna_echo_anchor_breakeven(const kerna_echo_anchor *e, int n_batch)
{
    if (!e || e->K <= 0 || e->N <= 0 || n_batch <= 0) return -1;
    const uint64_t K = (uint64_t)e->K, N = (uint64_t)e->N, n = (uint64_t)n_batch;
    uint64_t whb;
    if (e->ready) whb = e->whi.bytes;
    else if (e->hi_mode == KERNA_ECHO_HI_F32) whb = 4u * K * N;
    else if (e->hi_mode == KERNA_ECHO_HI_INT8) whb = K * N + 4u * N;
    else if (e->hi_mode == KERNA_ECHO_HI_INT4) whb = ((K + 1u) / 2u) * N + 4u * N;
    else whb = ((K + 4u) / 5u) * N + 4u * N;
    const uint64_t anchor = 4u * K * N + 8u * n * K + 4u * n * N + whb;
    const uint64_t step = 8u * n * K + 8u * n * N + whb;
    const uint64_t naive = 4u * n * K + 4u * K * N + 4u * n * N;
    if (step >= naive) return 0;
    const uint64_t d = naive - step;
    return (long long)((anchor + d - 1u) / d);
}

static void kerna_echo_anchor_free(kerna_echo_anchor *e)
{
    if (!e) return;
    kerna_echo_anchor_release(e);
    e->K = e->N = 0;
    e->hi_mode = 0;
}

/* ------------------------------------------------------------------------- */
/* v0.3.0 RSI primitives: Net2Net function-preserving width growth, copy      */
/* ------------------------------------------------------------------------- */

/* Duplicate hidden columns: dst [D, 2H] columns j and j+H both = src [D, H] col j. */
static void kerna_net2net_dup_cols2(const KernaTensor *src, KernaTensor *dst, const char *who) {
    int D = src->rows, H = src->cols;
    if (dst->rows != D || dst->cols != 2 * H) {
        fprintf(stderr, "%s: expected [%d,%d] -> [%d,%d] (got [%d,%d])\n",
                who, D, H, D, 2 * H, dst->rows, dst->cols);
        kerna_fatal("net2net_grow: incompatible weight shapes");
    }
    for (int i = 0; i < D; ++i) {
        const float *s = src->d + (size_t)i * H;
        float *d = dst->d + (size_t)i * (2 * H);
        for (int j = 0; j < H; ++j) { d[j] = s[j]; d[j + H] = s[j]; }
    }
}

/* Duplicate hidden rows with 1/2 scaling: dst [2H, D] rows j and j+H = 0.5*src [H, D] row j.
 * With duplicated columns feeding an elementwise nonlinearity this preserves the
 * layer output exactly (0.5*y + 0.5*y = y; halving is exact in binary f32). */
static void kerna_net2net_dup_rows_half2(const KernaTensor *src, KernaTensor *dst, const char *who) {
    int H = src->rows, D = src->cols;
    if (dst->rows != 2 * H || dst->cols != D) {
        fprintf(stderr, "%s: expected [%d,%d] -> [%d,%d] (got [%d,%d])\n",
                who, H, D, 2 * H, D, dst->rows, dst->cols);
        kerna_fatal("net2net_grow: incompatible weight shapes");
    }
    for (int j = 0; j < H; ++j) {
        const float *s = src->d + (size_t)j * D;
        float *d0 = dst->d + (size_t)j * D;
        float *d1 = dst->d + (size_t)(j + H) * D;
        for (int i = 0; i < D; ++i) { float v = 0.5f * s[i]; d0[i] = v; d1[i] = v; }
    }
}

/* GELU/ReLU MLP width growth H -> 2H: (w1 [D,H], w2 [H,D]) -> (w1' [D,2H], w2' [2H,D]). */
static void kerna_net2net_grow_mlp(const KernaTensor *src_w1, const KernaTensor *src_w2,
                                   KernaTensor *dst_w1, KernaTensor *dst_w2) {
    int D = src_w1->rows, H = src_w1->cols;
    if (src_w2->rows != H || src_w2->cols != D) {
        kerna_fatal("net2net_grow_mlp: w2 must be [H,D] matching w1 [D,H]");
    }
    kerna_net2net_dup_cols2(src_w1, dst_w1, "net2net_grow_mlp w1");
    kerna_net2net_dup_rows_half2(src_w2, dst_w2, "net2net_grow_mlp w2");
}

/* SwiGLU width growth H -> 2H: (wg [D,H], wu [D,H], w2 [H,D]) -> ([D,2H],[D,2H],[2H,D]). */
static void kerna_net2net_grow_swiglu(const KernaTensor *src_wg, const KernaTensor *src_wu,
                                      const KernaTensor *src_w2,
                                      KernaTensor *dst_wg, KernaTensor *dst_wu, KernaTensor *dst_w2) {
    int D = src_wg->rows, H = src_wg->cols;
    if (src_wu->rows != D || src_wu->cols != H || src_w2->rows != H || src_w2->cols != D) {
        kerna_fatal("net2net_grow_swiglu: wg/wu must be [D,H] and w2 [H,D]");
    }
    kerna_net2net_dup_cols2(src_wg, dst_wg, "net2net_grow_swiglu wg");
    kerna_net2net_dup_cols2(src_wu, dst_wu, "net2net_grow_swiglu wu");
    kerna_net2net_dup_rows_half2(src_w2, dst_w2, "net2net_grow_swiglu w2");
}

/* Deterministic symmetric-breaking noise (Net2Net Net2WiderNet style). The exact
 * growth above leaves the two duplicated halves identical, so they would receive
 * identical gradients forever (no new capacity). After the invariance check,
 * add zero-mean noise in [-scale, +scale] to the *duplicated* (second-half)
 * columns only, which desynchronises the copies so training can specialise them. */
static float kerna_noise_next(uint32_t *st) {
    uint32_t x = *st;
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    *st = x;
    float u = (float)(x >> 8) * (1.0f / 16777216.0f);
    return u * 2.0f - 1.0f;
}

static void kerna_net2net_break_symmetry_cols2(KernaTensor *dst, float scale, int32_t seed) {
    int D = dst->rows, H2 = dst->cols, H = H2 / 2;
    if (H2 % 2 != 0) kerna_fatal("net2net_break_symmetry: width must be even");
    uint32_t st = (uint32_t)seed;
    if (st == 0) st = 0x9E3779B9u;
    for (int i = 0; i < D; ++i) {
        float *row = dst->d + (size_t)i * H2;
        for (int j = H; j < H2; ++j) row[j] += scale * kerna_noise_next(&st);
    }
}

static void kerna_net2net_break_symmetry_swiglu(KernaTensor *wgw, KernaTensor *wuw,
                                                float scale, int32_t seed) {
    if (wgw->rows != wuw->rows || wgw->cols != wuw->cols)
        kerna_fatal("net2net_break_symmetry_swiglu: wg/wu wide shapes must match");
    kerna_net2net_break_symmetry_cols2(wgw, scale, seed);
    kerna_net2net_break_symmetry_cols2(wuw, scale, (int32_t)((uint32_t)seed * 31u + 7u));
}

static void kerna_net2net_break_symmetry_mlp(KernaTensor *w1w, float scale, int32_t seed) {
    kerna_net2net_break_symmetry_cols2(w1w, scale, seed);
}

/* ------------------------------------------------------------------------- */
/* v0.5.0: fused Gated DeltaNet linear-attention scan (gdn_scan)             */
/*                                                                           */
/*   q, k, v : [T, H*D]  D = per-head key/value dim; q/k are L2-normalized   */
/*            per head (q then scaled by 1/sqrt(D)) before the scan          */
/*   wb, wa  : [T, H]    write-gate (beta) / decay-gate (alpha) logits       */
/*   out     : [T, H*D]  per-head output after a per-head RMSNorm (eps 1e-6) */
/*                                                                           */
/*   per head:  P_t = a_t S_{t-1};  err_t = v_t - P_t^T k_t                  */
/*              S_t = P_t + b_t k_t err_t^T;  o_t = S_t^T q_t                */
/*   The delta-rule state S is [D x D] per head: H*D*D*4 bytes per layer,    */
/*   constant in T (vs 2*T*H*D*4 bytes for full attention K/V caches).       */
/* ------------------------------------------------------------------------- */
#define KERNA_GDN_L2_EPS 1.0e-12f
#define KERNA_GDN_STACK_MAX 4096

static float *g_kerna_v5_scratch = NULL;
static size_t g_kerna_v5_scap = 0;

static void kerna_v5_cleanup_all(void) {
    free(g_kerna_v5_scratch);
    g_kerna_v5_scratch = NULL;
    g_kerna_v5_scap = 0;
}

static float *kerna_v5_scratch_floats(size_t need, const char *what) {
    if (need > g_kerna_v5_scap) {
        float *p = (float *)realloc(g_kerna_v5_scratch, need * sizeof(float));
        if (!p) kerna_fatal(what);
        g_kerna_v5_scratch = p;
        g_kerna_v5_scap = need;
    }
    return g_kerna_v5_scratch;
}

/* Generic scalar forward for one head (used when dh != 16 or KERNA_SIMD=scalar). */
static void kerna_gdn_head_scalar(const float *q, const float *k, const float *v,
                                  const float *b, const float *a, float *out,
                                  int T, int D, int H, int dh, int h) {
    float Sb[KERNA_GDN_STACK_MAX];
    float khat[128], qhat[128], err[128], o[128];
    int nn = dh * dh;
    if (nn > KERNA_GDN_STACK_MAX || dh > 128) kerna_fatal("gdn_scan: head dim too large (dh <= 64 required)");
    memset(Sb, 0, (size_t)nn * sizeof(float));
    const float scale = 1.0f / sqrtf((float)dh);
    for (int t = 0; t < T; ++t) {
        const float *qr = q + (size_t)t * D + (size_t)h * dh;
        const float *kr = k + (size_t)t * D + (size_t)h * dh;
        const float *vr = v + (size_t)t * D + (size_t)h * dh;
        float nq = 0.0f, nk = 0.0f;
        for (int i = 0; i < dh; ++i) { nq += qr[i] * qr[i]; nk += kr[i] * kr[i]; }
        nq = sqrtf(nq); nk = sqrtf(nk);
        if (nq < KERNA_GDN_L2_EPS) nq = KERNA_GDN_L2_EPS;
        if (nk < KERNA_GDN_L2_EPS) nk = KERNA_GDN_L2_EPS;
        float qs = scale / nq, ks = 1.0f / nk;
        for (int i = 0; i < dh; ++i) { qhat[i] = qr[i] * qs; khat[i] = kr[i] * ks; }
        float beta = kerna_sigmoidf(b[(size_t)t * H + h]);
        float alpha = kerna_sigmoidf(a[(size_t)t * H + h]);
        for (int i = 0; i < nn; ++i) Sb[i] *= alpha;
        for (int j = 0; j < dh; ++j) {
            float pj = 0.0f;
            for (int i = 0; i < dh; ++i) pj += Sb[i * dh + j] * khat[i];
            err[j] = vr[j] - pj;
        }
        for (int i = 0; i < dh; ++i) {
            float bk = beta * khat[i];
            float *srow = Sb + i * dh;
            for (int j = 0; j < dh; ++j) srow[j] += bk * err[j];
        }
        float ms = 0.0f;
        for (int j = 0; j < dh; ++j) {
            float vj = 0.0f;
            for (int i = 0; i < dh; ++i) vj += Sb[i * dh + j] * qhat[i];
            o[j] = vj;
            ms += vj * vj;
        }
        ms = ms / (float)dh + KERNA_RMS_EPS;
        float r = 1.0f / sqrtf(ms);
        float *orow = out + (size_t)t * D + (size_t)h * dh;
        for (int j = 0; j < dh; ++j) orow[j] = o[j] * r;
    }
}

#if KERNA_HAS_AVX512
/* AVX-512 fast path: one zmm holds a whole dh=16 state row (and dv=16 output).
 * The 16 state rows stay in registers for the whole T loop; per step the
 * work is 64 zmm ops (scale, pred, update, readout) plus one RMSNorm. */
static void kerna_gdn_head16_avx512(const float *q, const float *k, const float *v,
                                    const float *b, const float *a, float *out,
                                    int T, int D, int H, int h) {
    __m512 S[16];
    for (int i = 0; i < 16; ++i) S[i] = _mm512_setzero_ps();
    const float scale = 0.25f; /* 1/sqrt(16) */
    float ka[16], qa[16];
    for (int t = 0; t < T; ++t) {
        const float *qr = q + (size_t)t * D + (size_t)h * 16;
        const float *kr = k + (size_t)t * D + (size_t)h * 16;
        const float *vr = v + (size_t)t * D + (size_t)h * 16;
        __m512 qv = _mm512_loadu_ps(qr);
        __m512 kv = _mm512_loadu_ps(kr);
        __m512 vv = _mm512_loadu_ps(vr);
        float nq = sqrtf(_mm512_reduce_add_ps(_mm512_mul_ps(qv, qv)));
        float nk = sqrtf(_mm512_reduce_add_ps(_mm512_mul_ps(kv, kv)));
        if (nq < KERNA_GDN_L2_EPS) nq = KERNA_GDN_L2_EPS;
        if (nk < KERNA_GDN_L2_EPS) nk = KERNA_GDN_L2_EPS;
        qv = _mm512_mul_ps(qv, _mm512_set1_ps(scale / nq));
        kv = _mm512_mul_ps(kv, _mm512_set1_ps(1.0f / nk));
        float beta = kerna_sigmoidf(b[(size_t)t * H + h]);
        float alpha = kerna_sigmoidf(a[(size_t)t * H + h]);
        __m512 va = _mm512_set1_ps(alpha);
        for (int i = 0; i < 16; ++i) S[i] = _mm512_mul_ps(S[i], va);
        _mm512_storeu_ps(ka, kv);
        _mm512_storeu_ps(qa, qv);
        __m512 pred = _mm512_setzero_ps();
        for (int i = 0; i < 16; ++i)
            pred = _mm512_fmadd_ps(_mm512_set1_ps(ka[i]), S[i], pred);
        __m512 err = _mm512_sub_ps(vv, pred);
        for (int i = 0; i < 16; ++i)
            S[i] = _mm512_fmadd_ps(_mm512_set1_ps(beta * ka[i]), err, S[i]);
        __m512 o = _mm512_setzero_ps();
        for (int i = 0; i < 16; ++i)
            o = _mm512_fmadd_ps(_mm512_set1_ps(qa[i]), S[i], o);
        float ms = _mm512_reduce_add_ps(_mm512_mul_ps(o, o)) * (1.0f / 16.0f) + KERNA_RMS_EPS;
        __m512 y = _mm512_mul_ps(o, _mm512_set1_ps(1.0f / sqrtf(ms)));
        _mm512_storeu_ps(out + (size_t)t * D + (size_t)h * 16, y);
    }
}
#endif

typedef struct {
    KernaTensor *out;
    const KernaTensor *q;
    const KernaTensor *k;
    const KernaTensor *v;
    const KernaTensor *b;
    const KernaTensor *a;
    int T, D, H, dh;
    int use_avx16;
} KernaGdnJob;

/* v1.27.0: same-binary A/B toggle.  KERNA_GDN_V126=1 restores the frozen
 * v1.26.0 kernels of BOTH gdn_scan and gdn2_scan (bit-for-bit) so the paired
 * median bench can run old and new in one binary; default = v1.27.0. */
static int g_kerna_gdn_v126_mode = -1;
static int kerna_gdn_v126_enabled(void) {
    if (g_kerna_gdn_v126_mode < 0) {
        const char *env = getenv("KERNA_GDN_V126");
        int on = 0;
        if (env && *env && (strcmp(env, "1") == 0 || strcmp(env, "on") == 0)) on = 1;
        g_kerna_gdn_v126_mode = on;
    }
    return g_kerna_gdn_v126_mode;
}

/* v1.28.0: same-binary A/B toggle.  KERNA_GDN_V127=1 restores the frozen
 * v1.27.0 AVX-512 head kernels (bit-for-bit) so the paired-median bench can
 * run v1.27 and v1.28 in one binary; default = v1.28.0. */
static int g_kerna_gdn_v127_mode = -1;
static int kerna_gdn_v127_enabled(void) {
    if (g_kerna_gdn_v127_mode < 0) {
        const char *env = getenv("KERNA_GDN_V127");
        int on = 0;
        if (env && *env && (strcmp(env, "1") == 0 || strcmp(env, "on") == 0)) on = 1;
        g_kerna_gdn_v127_mode = on;
    }
    return g_kerna_gdn_v127_mode;
}
/* v1.28.0: in-process switch for the interleaved paired bench (same core,
 * same stack layout for both paths).  force(1) = frozen v1.27 kernels,
 * force(0) = v1.28 kernels. */
static void kerna_gdn_v127_force(int on) { g_kerna_gdn_v127_mode = on ? 1 : 0; }

static void kerna_gdn_v127_scan(KernaCtx *ctx, KernaTensor *out, const KernaTensor *q, const KernaTensor *k,
                                const KernaTensor *v, const KernaTensor *wb, const KernaTensor *wa);

static void kerna_gdn_worker(void *argp, int tid, int nth) {
    KernaGdnJob *j = (KernaGdnJob *)argp;
    for (int h = tid; h < j->H; h += nth) {
#if KERNA_HAS_AVX512
        if (j->use_avx16) {
            kerna_gdn_head16_avx512(j->q->d, j->k->d, j->v->d, j->b->d, j->a->d, j->out->d,
                                    j->T, j->D, j->H, h);
            continue;
        }
#endif
        kerna_gdn_head_scalar(j->q->d, j->k->d, j->v->d, j->b->d, j->a->d, j->out->d,
                              j->T, j->D, j->H, j->dh, h);
    }
}

static void kerna_gdn_scan(KernaCtx *ctx, KernaTensor *out, const KernaTensor *q, const KernaTensor *k,
                           const KernaTensor *v, const KernaTensor *wb, const KernaTensor *wa) {
    if (!kerna_gdn_v126_enabled()) {
        kerna_gdn_v127_scan(ctx, out, q, k, v, wb, wa);
        return;
    }
    int T = q->rows, D = q->cols, H = wb->cols;
    int dh = D / H;
    KernaGdnJob j;
    j.out = out; j.q = q; j.k = k; j.v = v; j.b = wb; j.a = wa;
    j.T = T; j.D = D; j.H = H; j.dh = dh;
    j.use_avx16 = (dh == 16 && kerna_simd_enabled()) ? 1 : 0;
    long long work = (long long)T * H * dh * dh;
    if (ctx->pool && H > 1 && work >= 200000LL) {
        kerna_pool_run(ctx->pool, kerna_gdn_worker, &j);
    } else {
        kerna_gdn_worker(&j, 0, 1);
    }
}

/* ------------------------------------------------------------------------- */
/* v1.14.0: Gated DeltaNet-2 scan (gdn2_scan) — decoupled channel-wise gates  */
/*                                                                           */
/*   Clean-room C11 re-implementation of the Gated Delta Rule-2               */
/*   (NVlabs/GatedDeltaNet-2, arXiv:2605.22791 — idea only, no code copied):  */
/*     S_t = (I - k_t (b_t . k_t)^T) D_t S_{t-1} + k_t (w_t . v_t)^T          */
/*                                                                           */
/*   gdn2_scan(q, k, v, eb, ww, wd, H) -> [T, H*dh]   H = head count literal */
/*   q, k, v    : [T, H*dh]  per-head L2-normalised q/k (q then * 1/sqrt(dh)) */
/*   eb (erase) : [T, H*dh]  channel-wise erase-gate logits  b_t in [0,1]^dh  */
/*                           (key axis: which key coordinates are erased)     */
/*   ww (write) : [T, H*dh]  channel-wise write-gate logits  w_t in [0,1]^dh  */
/*                           (value axis: which value coords are committed)   */
/*   wd (decay) : [T, H*dh]  channel-wise decay logits  a_t in [0,1]^dh       */
/*                           (key axis: D_t = diag(a_t))                      */
/*   out         : [T, H*dh]  per-head RMSNorm (eps 1e-6), same rule as       */
/*                           gdn_scan                                        */
/*                                                                           */
/*   State S[i*dh+j] per head: row i = key coordinate, column j = value       */
/*   coordinate.  Per step:                                                   */
/*     A[i][j] = a_i * S[i][j]                  (row-wise channel decay)       */
/*     pred[j] = sum_i (b_i*k_i) * A[i][j]      (channel-wise erase read)     */
/*     err[j]  = w_j * v_j - pred[j]            (channel-wise write)          */
/*     S[i][j] = A[i][j] + k_i * err[j]                                       */
/*     o[j]    = sum_i q_i * S[i][j]                                        */
/*   With eb/ww/wd constant over the channels of a head (b = w = beta,         */
/*   a = alpha) the recurrence is algebraically identical to gdn_scan, so     */
/*   that broadcast-logit fixture is the collapse parity check.               */
/*                                                                           */
/* v1.16.0 BLOCK-TILED FAST PATH (default; KERNA_GDN2_TILE=0 restores the     */
/* v1.14.0 token-by-token kernels below bit-for-bit for same-binary A/B).     */
/*   Idea absorbed from ggml-org/llama.cpp CPU GDN PRs (MIT, #35262: 4-row x  */
/*   8-token fused/tiled CPU GDN scan) — principle only, zero external code:  */
/*   1) Block precompute: for a chunk of B tokens (default 16, 8 for dh>32;   */
/*      KERNA_GDN2_CHUNK overrides) the token-independent work is done as a   */
/*      block into stack buffers: q/k L2 normalisation, the three            */
/*      channel-wise sigmoids (vector: kerna_exp512 + rcp14 + 1 Newton step,  */
/*      no vdivps; scalar: same Cody-Waite polynomial as kerna_exp512), the   */
/*      products bk = b*khat and wv = w*v, and qk = qhat.khat. This removes   */
/*      libm expf (and the vdivps) from the state-dependent loop and lets    */
/*      the block overlap. Tail tokens (T % B != 0) use a short last block.   */
/*   2) Readout identity: o = qhat^T S_new = (a*qhat)^T S_old + (qhat.khat)   */
/*      err = oA + qk*err, so oA = sum_i qhat_i A_i is accumulated in         */
/*      parallel with pred (4-way accumulators on dh=16), and the readout    */
/*      no longer depends on the rank-1 update. Exact in real arithmetic.    */
/*   3) State tiling: dh=16 keeps the 16 state rows in zmm registers (same    */
/*      as v1.14.0 plus the above); dh=32/48/64 (W = dh/16 zmm per row) use   */
/*      a 2-pass L1-tiled loop that never stores A: pass 1 streams S_old     */
/*      (pred, oA), pass 2 recomputes a_i*S_old + k_i*err and stores S_new    */
/*      once (1 store + 2 loads per state element per token).                */
/*   4) Zero extra state bytes: all blocks are per-head stack buffers; the    */
/*      arena peak / plan is unchanged.                                       */
/* ------------------------------------------------------------------------- */
#define KERNA_GDN2_MAX_CHUNK 16
#define KERNA_GDN_WIDE_MAX_CHUNK 8   /* v1.33.0: dh>32 chunk buffer rows (was padded to 16) */
#define KERNA_GDN2_MAX_DH 64
#if defined(__GNUC__)
#define KERNA_GDN2_NOINLINE __attribute__((noinline))
#else
#define KERNA_GDN2_NOINLINE
#endif

/* v1.16.0: scalar twin of kerna_exp512 (Cody-Waite hi/lo ln2 split, same
 * degree-6 Cephes polynomial, 2^n from IEEE exponent bits). max rel err ~1e-7.
 * v1.27.0: NaN-preserving clamp (kerna_clamp_f_nan) instead of the ternary
 * branches that -ffast-math could fold into a NaN-swallowing clamp; for a
 * sigmoid the x < -88 result 1/(1+e^-88) rounds to 1.0 exactly, so gate
 * values are unchanged. */
static inline float kerna_gdn2_expf(float x) {
    x = kerna_clamp_f_nan(x, -88.0f, 88.0f);
    float n = rintf(x * 1.4426950408889634f);
    float r = x - n * 0.693145751953125f;
    r = r - n * 1.42860677e-6f;
    float p = 1.9875691500e-4f;
    p = p * r + 1.3981999507e-3f;
    p = p * r + 8.3334519073e-3f;
    p = p * r + 4.1665795894e-2f;
    p = p * r + 1.6666665459e-1f;
    p = p * r + 5.0000001201e-1f;
    p = p * (r * r) + (r + 1.0f);
    int e = (int)n + 127;
    if (e < 1) e = 1;
    uint32_t bits = (uint32_t)e << 23;
    float s;
    memcpy(&s, &bits, sizeof(s));
    return p * s;
}

static inline float kerna_gdn2_sigmoidf(float x) {
    return 1.0f / (1.0f + kerna_gdn2_expf(-x));
}

#if KERNA_HAS_AVX512
/* v1.16.0: AVX-512 sigmoid for the GDN-2 gate block: kerna_exp512 + rcp14 +
 * one Newton-Raphson reciprocal step (rel err <= ~1e-7 = float rounding),
 * replacing the 512-bit divider of kerna_sigmoid512. */
static inline __m512 kerna_gdn2_sigmoid512(__m512 x) {
    const __m512 one = _mm512_set1_ps(1.0f);
    __m512 d = _mm512_add_ps(one, kerna_exp512(_mm512_sub_ps(_mm512_setzero_ps(), x)));
    __m512 r = _mm512_rcp14_ps(d);
    return _mm512_mul_ps(r, _mm512_fnmadd_ps(d, r, _mm512_set1_ps(2.0f)));
}

/* v1.16.0: rsqrt with one Newton-Raphson step (same rule as
 * kerna_rmsnorm_row_avx512). */
static inline __m512 kerna_gdn2_rsqrt512(__m512 x) {
    __m512 r = _mm512_rsqrt14_ps(x);
    return _mm512_mul_ps(r, _mm512_fnmadd_ps(_mm512_mul_ps(_mm512_set1_ps(0.5f), x),
                                             _mm512_mul_ps(r, r), _mm512_set1_ps(1.5f)));
}
#endif

/* ========================================================================= */
/* v1.33.0: GDN underflow error-bound guard + conditional FP64 fallback      */
/* ========================================================================= */
/*
 * Clean-room C11 (principle only, zero external code copied) of the idea in
 * microsoft/onnxruntime#34852 "[CUDA] GatedDeltaNet: take the FP64 path of
 * the prompt scan only when it can matter" (2026-12-30):
 *
 *   A GDN scan with fast decay (5-20 nats/token) pushes the prefix decay
 *   product exp(G_i - G_0) below the FP32 normal floor 2^-126 in almost
 *   every chunk.  Recomputing every such chunk in FP64 is wasted work: the
 *   lost term is below e = M * 2^-126 (M = ordinary magnitude of the
 *   chunk), next to values of ordinary size.  An underflow changes an
 *   output by less than e and a delta by less than e times its
 *   amplification; the FP64 path can only matter where an affected output
 *   or delta is below 2^24 times that bound (one FP32 ulp of it).
 *
 * Kerna's CPU kernels are per-token 2-pass scans in chunks (<=16 tokens for
 * dh<=32, <=8 tokens for dh>32).  The v1.33.0 guard, in every shipped
 * FP32 kernel of gdn_scan / gdn2_scan:
 *   1. SCREEN each chunk: the chunk-long prefix decay product (gdn1: prod
 *      of the scalar alpha; gdn2: lane-wise per-channel product, min over
 *      channels) falls below FLT_MIN -> the chunk may have underflowed
 *      history (fast decay).  Slow decay never flags (one multiply / token).
 *   2. For a flagged chunk only: M = max(1, max|S0|, max|v| of the chunk),
 *      e = M*2^-126; amplification of a state perturbation through the rest
 *      of the chunk amp = prod_b (1 + ||bk_b||_1), bk = beta*khat*alpha
 *      (||khat||_2 = 1, so ||bk||_1 <= sqrt(dh)); bound = 2^24 * e * amp.
 *      The chunk-start state S0 is copied to a lazy thread-local heap
 *      scratch before the FP32 chunk overwrites it.
 *   3. The FP32 chunk runs as before; for a flagged chunk min|o| and
 *      min|err| (vector min, no horizontal reduce until chunk end) are
 *      tracked.
 *   4. After the chunk: if min|o| or min|err| < bound, the chunk is
 *      recomputed in FP64 from S0 (kerna_gdn_fp64_chunk -> overwrites the
 *      chunk outputs and the carried state); otherwise the FP32 result is
 *      kept bit-for-bit (no arithmetic change).
 *
 * The sequential recurrence has no intra-chunk triangular solve (no
 * "solve" amplification); amp is the delta rule's own (1+||bk||_1) chain.
 * kerna_gdn_fp64_scan is the whole-sequence FP64 evaluation (double state
 * carried for all T tokens) used by KERNA_GDN_FP64=1 as the accuracy and
 * speed baseline.  Both FP64 functions use a transient heap block
 * (dh*dh + 9*dh doubles, freed before returning); the S0 copy uses a small
 * thread-local cached buffer -> arena_peak() is untouched and the kernels'
 * stack frames do not grow.
 *
 * KERNA_GDN_FP64: "auto" (default) = FP32 chunk + underflow bound guard;
 *                 "0"/"off"     = pure FP32 (guard off, A/B baseline);
 *                 "1"/"always"  = whole scan in FP64 (baseline);
 *                 "eager"/"flag"= recompute FP64 for EVERY underflow-flagged
 *                                 chunk without the bound test (the
 *                                 "recompute whenever exp underflows"
 *                                 behaviour the bound replaces; A/B arm).
 * Stats: kerna_gdn_fp64_reset_stats / kerna_gdn_fp64_stat (atomic adds; a
 * scan may run on the worker pool).
 */
#define KERNA_GDN_GUARD_FLT_MIN 1.1754943508222875e-38  /* 2^-126 */
#define KERNA_GDN_GUARD_REL 16777216.0                  /* 2^24    */

static int g_kerna_gdn_fp64_mode = -1;
static long long g_kerna_gdn_fp64_chunks = 0;        /* gated-mode chunks */
static long long g_kerna_gdn_fp64_flagged = 0;       /* prefix decay crossed FLT_MIN */
static long long g_kerna_gdn_fp64_triggered = 0;     /* chunks recomputed in FP64 */
static long long g_kerna_gdn_fp64_always_chunks = 0; /* KERNA_GDN_FP64=1 chunks */

static int kerna_gdn_fp64_mode(void) {
    if (g_kerna_gdn_fp64_mode < 0) {
        const char *env = getenv("KERNA_GDN_FP64");
        int m = 1;
        if (env && *env) {
            if (strcmp(env, "0") == 0 || strcmp(env, "off") == 0 || strcmp(env, "never") == 0) m = 0;
            else if (strcmp(env, "1") == 0 || strcmp(env, "on") == 0 || strcmp(env, "always") == 0) m = 2;
            else if (strcmp(env, "eager") == 0 || strcmp(env, "flag") == 0) m = 3;
        }
        g_kerna_gdn_fp64_mode = m;
    }
    return g_kerna_gdn_fp64_mode;
}

/* Re-read KERNA_GDN_FP64 (tests switch modes in one process). */
static void kerna_gdn_fp64_reset_mode(void) { g_kerna_gdn_fp64_mode = -1; }

static void kerna_gdn_fp64_stat_add(long long *counter, long long n) {
#if defined(__GNUC__) || defined(__clang__)
    __atomic_fetch_add(counter, n, __ATOMIC_RELAXED);
#else
    *counter += n;
#endif
}

static void kerna_gdn_fp64_reset_stats(void) {
    __atomic_store_n(&g_kerna_gdn_fp64_chunks, 0LL, __ATOMIC_RELAXED);
    __atomic_store_n(&g_kerna_gdn_fp64_flagged, 0LL, __ATOMIC_RELAXED);
    __atomic_store_n(&g_kerna_gdn_fp64_triggered, 0LL, __ATOMIC_RELAXED);
    __atomic_store_n(&g_kerna_gdn_fp64_always_chunks, 0LL, __ATOMIC_RELAXED);
}

/* which: 0 = gated chunks, 1 = underflow-flagged chunks, 2 = FP64 recomputed
 * chunks, 3 = always-FP64 chunks. */
static long long kerna_gdn_fp64_stat(int which) {
    if (which == 0) return __atomic_load_n(&g_kerna_gdn_fp64_chunks, __ATOMIC_RELAXED);
    if (which == 1) return __atomic_load_n(&g_kerna_gdn_fp64_flagged, __ATOMIC_RELAXED);
    if (which == 2) return __atomic_load_n(&g_kerna_gdn_fp64_triggered, __ATOMIC_RELAXED);
    return __atomic_load_n(&g_kerna_gdn_fp64_always_chunks, __ATOMIC_RELAXED);
}

#if defined(_MSC_VER)
#define KERNA_GDN_TLS __declspec(thread)
#else
#define KERNA_GDN_TLS _Thread_local
#endif
static KERNA_GDN_TLS float *g_kerna_gdn_guard_scratch = NULL;
static KERNA_GDN_TLS size_t g_kerna_gdn_guard_cap = 0;

static float *kerna_gdn_guard_scratch(size_t need) {
    if (need > g_kerna_gdn_guard_cap) {
        float *p = (float *)realloc(g_kerna_gdn_guard_scratch, need * sizeof(float));
        if (!p) kerna_fatal("gdn guard scratch: out of memory");
        g_kerna_gdn_guard_scratch = p;
        g_kerna_gdn_guard_cap = need;
    }
    return g_kerna_gdn_guard_scratch;
}

static inline double kerna_gdn_dsig(double x) { return 1.0 / (1.0 + exp(-x)); }

/* v1.33.0: one head, tokens [t0, t1) in double, state Sd [dh*dh] in/out.
 * vec: 9*dh doubles scratch.  is_gdn2=1: g0=eb, g1=ww, g2=wd (all [T,D]);
 * is_gdn2=0: g0=wb, g1=wa (both [T,H]).  Same folded recurrence as the FP32
 * kernels: QA=qhat*a, KH=khat, BK=b*khat*a, AA=a, WV=w*v (gdn2) / beta*v
 * (gdn1), QK=qhat.khat; pred=sum(BK*S), oA=sum(QA*S), err=WV-pred,
 * o=oA+QK*err, S'=a*S+KH*err, out = o * rsqrt(mean(o^2)+eps). */
static void kerna_gdn_fp64_run(int is_gdn2, const float *q, const float *k, const float *v,
                               const float *g0, const float *g1, const float *g2,
                               double *Sd, double *vec, float *out,
                               int t0, int t1, int D, int H, int dh, int h) {
    double *qa = vec, *kh = vec + dh, *aa = vec + 2 * dh, *bk = vec + 3 * dh,
           *wv = vec + 4 * dh, *pred = vec + 5 * dh, *oa = vec + 6 * dh,
           *err = vec + 7 * dh, *o = vec + 8 * dh;
    const double qsc = 1.0 / sqrt((double)dh);
    for (int t = t0; t < t1; ++t) {
        const size_t row = (size_t)t * D + (size_t)h * dh;
        double nq2 = 0.0, nk2 = 0.0;
        for (int i = 0; i < dh; ++i) {
            nq2 += (double)q[row + i] * (double)q[row + i];
            nk2 += (double)k[row + i] * (double)k[row + i];
        }
        double nq = sqrt(nq2), nk = sqrt(nk2);
        if (nq < (double)KERNA_GDN_L2_EPS) nq = (double)KERNA_GDN_L2_EPS;
        if (nk < (double)KERNA_GDN_L2_EPS) nk = (double)KERNA_GDN_L2_EPS;
        const double qs = qsc / nq, ks = 1.0 / nk;
        double qk = 0.0;
        if (is_gdn2) {
            for (int i = 0; i < dh; ++i) {
                const double qi = (double)q[row + i] * qs, ki = (double)k[row + i] * ks;
                const double a = kerna_gdn_dsig((double)g2[row + i]);
                const double b = kerna_gdn_dsig((double)g0[row + i]);
                const double w = kerna_gdn_dsig((double)g1[row + i]);
                aa[i] = a; kh[i] = ki; qa[i] = qi * a; bk[i] = b * ki * a;
                wv[i] = w * (double)v[row + i];
                qk += qi * ki;
            }
        } else {
            const double a = kerna_gdn_dsig((double)g1[(size_t)t * H + h]);
            const double b = kerna_gdn_dsig((double)g0[(size_t)t * H + h]);
            for (int i = 0; i < dh; ++i) {
                const double qi = (double)q[row + i] * qs, ki = (double)k[row + i] * ks;
                aa[i] = a; kh[i] = ki; qa[i] = qi * a; bk[i] = (b * ki) * a;
                wv[i] = b * (double)v[row + i];
                qk += qi * ki;
            }
        }
        for (int j = 0; j < dh; ++j) { pred[j] = 0.0; oa[j] = 0.0; }
        for (int i = 0; i < dh; ++i) {
            const double bi = bk[i], qi = qa[i];
            const double *srow = Sd + (size_t)i * dh;
            for (int j = 0; j < dh; ++j) {
                const double sv = srow[j];
                pred[j] += bi * sv;
                oa[j] += qi * sv;
            }
        }
        double ms = 0.0;
        for (int j = 0; j < dh; ++j) {
            const double ej = wv[j] - pred[j];
            err[j] = ej;
            const double oj = oa[j] + qk * ej;
            o[j] = oj;
            ms += oj * oj;
        }
        for (int i = 0; i < dh; ++i) {
            const double ai = aa[i], ki = kh[i];
            double *srow = Sd + (size_t)i * dh;
            for (int j = 0; j < dh; ++j) srow[j] = ai * srow[j] + ki * err[j];
        }
        ms = ms / (double)dh + (double)KERNA_RMS_EPS;
        const double r = 1.0 / sqrt(ms);
        float *orow = out + row;
        for (int j = 0; j < dh; ++j) orow[j] = (float)(o[j] * r);
    }
}

/* Whole-sequence FP64 scan of one head (KERNA_GDN_FP64=1 baseline). */
static void kerna_gdn_fp64_scan(int is_gdn2, const float *q, const float *k, const float *v,
                                const float *g0, const float *g1, const float *g2,
                                float *out, int T, int D, int H, int dh, int h, int chunk) {
    const size_t nn = (size_t)dh * dh;
    double *blk = (double *)malloc((nn + 9 * (size_t)dh) * sizeof(double));
    if (!blk) kerna_fatal("gdn fp64 scan: out of memory");
    memset(blk, 0, nn * sizeof(double));
    kerna_gdn_fp64_run(is_gdn2, q, k, v, g0, g1, g2, blk, blk + nn, out, 0, T, D, H, dh, h);
    free(blk);
    kerna_gdn_fp64_stat_add(&g_kerna_gdn_fp64_always_chunks, (long long)((T + chunk - 1) / chunk));
}

/* Conditional fallback: recompute tokens [t0, t0+nb) of one head in double
 * from the chunk-start state S0 (float [dh*dh], row-major), overwriting the
 * chunk outputs and producing the chunk-end state Sout (may alias S0). */
static void kerna_gdn_fp64_chunk(int is_gdn2, const float *q, const float *k, const float *v,
                                 const float *g0, const float *g1, const float *g2,
                                 const float *S0, float *Sout, float *out,
                                 int t0, int nb, int D, int H, int dh, int h) {
    const size_t nn = (size_t)dh * dh;
    double *blk = (double *)malloc((nn + 9 * (size_t)dh) * sizeof(double));
    if (!blk) kerna_fatal("gdn fp64 chunk: out of memory");
    for (size_t i = 0; i < nn; ++i) blk[i] = (double)S0[i];
    kerna_gdn_fp64_run(is_gdn2, q, k, v, g0, g1, g2, blk, blk + nn, out, t0, t0 + nb, D, H, dh, h);
    for (size_t i = 0; i < nn; ++i) Sout[i] = (float)blk[i];
    free(blk);
}

/* v1.33.0 bound screen for a flagged chunk: first affected token index (nb
 * when none) and the amplification bound prod_b (1 + ||bk_b||_1) over the
 * affected suffix.  is_gdn2: AA is [nb][dh] per-channel alpha; gdn1: AL is
 * the scalar alpha per token.  BK is [nb][dh] for both ops. */
static int kerna_gdn_guard_screen(int is_gdn2, const float *AL, const float *AA,
                                  const float *BK, int nb, int dh, double M, double *amp_out) {
    double prod = 1.0;
    int aff = nb;
    for (int b = 0; b < nb; ++b) {
        double amin;
        if (is_gdn2) {
            const float *arow = AA + (size_t)b * dh;
            float m = arow[0];
            for (int i = 1; i < dh; ++i) if (arow[i] < m) m = arow[i];
            amin = (double)m;
        } else {
            amin = (double)AL[b];
        }
        prod *= amin;
        if (aff == nb && prod * M < (double)KERNA_GDN_GUARD_FLT_MIN) aff = b;
    }
    double amp = 1.0;
    if (aff < nb) {
        for (int b = aff; b < nb; ++b) {
            const float *brow = BK + (size_t)b * dh;
            double l1 = 0.0;
            for (int i = 0; i < dh; ++i) l1 += fabs((double)brow[i]);
            amp *= 1.0 + l1;
        }
    }
    *amp_out = amp;
    return aff;
}

static double kerna_gdn_guard_maxabs(const float *x, int n) {
    double m = 0.0;
    for (int i = 0; i < n; ++i) {
        double a = fabs((double)x[i]);
        if (a > m) m = a;
    }
    return m;
}

#if KERNA_HAS_AVX512
static inline __m512 kerna_gdn_guard_abs512(__m512 x) {
    return _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(x),
                                                _mm512_set1_epi32(0x7fffffff)));
}

/* v1.33.0 vectorised bound screen for the AVX-512 kernels (dh = 16*W): same
 * semantics as kerna_gdn_guard_screen with vector min/abs-sum reductions. */
static int kerna_gdn_guard_screen512(int is_gdn2, const float *AL, const float *AA,
                                     const float *BK, int nb, int dh, double M, double *amp_out) {
    const int W = dh / 16;
    double prod = 1.0;
    int aff = nb;
    for (int b = 0; b < nb; ++b) {
        double amin;
        if (is_gdn2) {
            const float *arow = AA + (size_t)b * dh;
            __m512 m = _mm512_loadu_ps(arow);
            for (int w = 1; w < W; ++w) m = _mm512_min_ps(m, _mm512_loadu_ps(arow + w * 16));
            amin = (double)_mm512_reduce_min_ps(m);
        } else {
            amin = (double)AL[b];
        }
        prod *= amin;
        if (aff == nb && prod * M < (double)KERNA_GDN_GUARD_FLT_MIN) aff = b;
    }
    double amp = 1.0;
    if (aff < nb) {
        for (int b = aff; b < nb; ++b) {
            const float *brow = BK + (size_t)b * dh;
            __m512 l1 = kerna_gdn_guard_abs512(_mm512_loadu_ps(brow));
            for (int w = 1; w < W; ++w)
                l1 = _mm512_add_ps(l1, kerna_gdn_guard_abs512(_mm512_loadu_ps(brow + w * 16)));
            amp *= 1.0 + (double)_mm512_reduce_add_ps(l1);
        }
    }
    *amp_out = amp;
    return aff;
}
#endif

/* --- v1.14.0 baseline kernels (KERNA_GDN2_TILE=0, exact A/B reference) --- */
static void kerna_gdn2_head_scalar_v114(const float *q, const float *k, const float *v,
                                        const float *eb, const float *ww, const float *wd,
                                        float *out, int T, int D, int H, int dh, int h) {
    float Sb[KERNA_GDN_STACK_MAX];
    float khat[128], qhat[128], err[128], o[128], bki[128], wv[128], aa[128];
    int nn = dh * dh;
    if (nn > KERNA_GDN_STACK_MAX || dh > 128) kerna_fatal("gdn2_scan: head dim too large (dh <= 64 required)");
    memset(Sb, 0, (size_t)nn * sizeof(float));
    const float scale = 1.0f / sqrtf((float)dh);
    for (int t = 0; t < T; ++t) {
        const size_t row = (size_t)t * D;
        const float *qr = q + row + (size_t)h * dh;
        const float *kr = k + row + (size_t)h * dh;
        const float *vr = v + row + (size_t)h * dh;
        const float *er = eb + row + (size_t)h * dh;
        const float *wr = ww + row + (size_t)h * dh;
        const float *dr = wd + row + (size_t)h * dh;
        float nq = 0.0f, nk = 0.0f;
        for (int i = 0; i < dh; ++i) { nq += qr[i] * qr[i]; nk += kr[i] * kr[i]; }
        nq = sqrtf(nq); nk = sqrtf(nk);
        if (nq < KERNA_GDN_L2_EPS) nq = KERNA_GDN_L2_EPS;
        if (nk < KERNA_GDN_L2_EPS) nk = KERNA_GDN_L2_EPS;
        float qs = scale / nq, ks = 1.0f / nk;
        for (int i = 0; i < dh; ++i) {
            qhat[i] = qr[i] * qs;
            khat[i] = kr[i] * ks;
            aa[i] = kerna_sigmoidf(dr[i]);
            bki[i] = kerna_sigmoidf(er[i]) * khat[i];
        }
        for (int j = 0; j < dh; ++j) wv[j] = kerna_sigmoidf(wr[j]) * vr[j];
        for (int i = 0; i < nn; ++i) Sb[i] *= aa[i / dh];
        for (int j = 0; j < dh; ++j) {
            float pj = 0.0f;
            for (int i = 0; i < dh; ++i) pj += Sb[i * dh + j] * bki[i];
            err[j] = wv[j] - pj;
        }
        for (int i = 0; i < dh; ++i) {
            float ki = khat[i];
            float *srow = Sb + i * dh;
            for (int j = 0; j < dh; ++j) srow[j] += ki * err[j];
        }
        float ms = 0.0f;
        for (int j = 0; j < dh; ++j) {
            float vj = 0.0f;
            for (int i = 0; i < dh; ++i) vj += Sb[i * dh + j] * qhat[i];
            o[j] = vj;
            ms += vj * vj;
        }
        ms = ms / (float)dh + KERNA_RMS_EPS;
        float r = 1.0f / sqrtf(ms);
        float *orow = out + row + (size_t)h * dh;
        for (int j = 0; j < dh; ++j) orow[j] = o[j] * r;
    }
}

#if KERNA_HAS_AVX512
/* v1.14.0 AVX-512 fast path: one zmm holds a whole dh=16 state row (and the
 * 16-wide gate vector).  Same register-resident state as kerna_gdn_head16_avx512;
 * the three channel-wise gates are vector sigmoids, the per-row decay and
 * erase/write coefficients are broadcast from the stored vectors. */
static void kerna_gdn2_head16_avx512_v114(const float *q, const float *k, const float *v,
                                          const float *eb, const float *ww, const float *wd,
                                          float *out, int T, int D, int H, int h) {
    __m512 S[16];
    for (int i = 0; i < 16; ++i) S[i] = _mm512_setzero_ps();
    const float scale = 0.25f; /* 1/sqrt(16) */
    float ka[16], qa[16], ba[16], aa[16];
    for (int t = 0; t < T; ++t) {
        const size_t row = (size_t)t * D + (size_t)h * 16;
        __m512 qv = _mm512_loadu_ps(q + row);
        __m512 kv = _mm512_loadu_ps(k + row);
        __m512 vv = _mm512_loadu_ps(v + row);
        float nq = sqrtf(_mm512_reduce_add_ps(_mm512_mul_ps(qv, qv)));
        float nk = sqrtf(_mm512_reduce_add_ps(_mm512_mul_ps(kv, kv)));
        if (nq < KERNA_GDN_L2_EPS) nq = KERNA_GDN_L2_EPS;
        if (nk < KERNA_GDN_L2_EPS) nk = KERNA_GDN_L2_EPS;
        qv = _mm512_mul_ps(qv, _mm512_set1_ps(scale / nq));
        kv = _mm512_mul_ps(kv, _mm512_set1_ps(1.0f / nk));
        __m512 bv = kerna_sigmoid512(_mm512_loadu_ps(eb + row));
        __m512 wv = kerna_sigmoid512(_mm512_loadu_ps(ww + row));
        __m512 av = kerna_sigmoid512(_mm512_loadu_ps(wd + row));
        _mm512_storeu_ps(ka, kv);
        _mm512_storeu_ps(qa, qv);
        _mm512_storeu_ps(ba, bv);
        _mm512_storeu_ps(aa, av);
        __m512 wvec = _mm512_mul_ps(wv, vv);
        for (int i = 0; i < 16; ++i) S[i] = _mm512_mul_ps(S[i], _mm512_set1_ps(aa[i]));
        __m512 pred = _mm512_setzero_ps();
        for (int i = 0; i < 16; ++i)
            pred = _mm512_fmadd_ps(_mm512_set1_ps(ba[i] * ka[i]), S[i], pred);
        __m512 err = _mm512_sub_ps(wvec, pred);
        for (int i = 0; i < 16; ++i)
            S[i] = _mm512_fmadd_ps(_mm512_set1_ps(ka[i]), err, S[i]);
        __m512 o = _mm512_setzero_ps();
        for (int i = 0; i < 16; ++i)
            o = _mm512_fmadd_ps(_mm512_set1_ps(qa[i]), S[i], o);
        float ms = _mm512_reduce_add_ps(_mm512_mul_ps(o, o)) * (1.0f / 16.0f) + KERNA_RMS_EPS;
        __m512 y = _mm512_mul_ps(o, _mm512_set1_ps(1.0f / sqrtf(ms)));
        _mm512_storeu_ps(out + row, y);
    }
}
#endif

/* --- v1.16.0 block-tiled kernels --------------------------------------- */

static int g_kerna_gdn2_tile_mode = -1;

static int kerna_gdn2_tile_enabled(void) {
    if (g_kerna_gdn2_tile_mode < 0) {
        const char *env = getenv("KERNA_GDN2_TILE");
        int on = 1;
        if (env && *env && (strcmp(env, "0") == 0 || strcmp(env, "off") == 0)) on = 0;
        g_kerna_gdn2_tile_mode = on;
    }
    return g_kerna_gdn2_tile_mode;
}

static int kerna_gdn2_chunk(int dh) {
    int chunk = (dh <= 32) ? 16 : KERNA_GDN_WIDE_MAX_CHUNK;
    const char *env = getenv("KERNA_GDN2_CHUNK");
    if (env && *env) {
        int v = atoi(env);
        /* v1.33.0: wide heads (dh>32) cap the chunk at KERNA_GDN_WIDE_MAX_CHUNK
         * (8) so the wide chunk buffers carry no unused padding rows. */
        int maxc = (dh > 32) ? KERNA_GDN_WIDE_MAX_CHUNK : KERNA_GDN2_MAX_CHUNK;
        if (v >= 1 && v <= maxc) chunk = v;
    }
    return chunk;
}

/* Block precompute, generic scalar (dh <= 64, any dh).  Buffers are
 * [chunk][dh] row-major: QA=qhat, KH=khat, BK=b*khat, AA=a, WV=w*v, QK=qhat.khat. */
static KERNA_GDN2_NOINLINE void kerna_gdn2_head_scalar_tiled(const float *q, const float *k, const float *v,
                                         const float *eb, const float *ww, const float *wd,
                                         float *out, int T, int D, int H, int dh, int h, int chunk) {
    const int fmode = kerna_gdn_fp64_mode();
    if (fmode == 2) {
        kerna_gdn_fp64_scan(1, q, k, v, eb, ww, wd, out, T, D, H, dh, h, chunk);
        return;
    }
    const int guard = (fmode == 1 || fmode == 3);
    float S[KERNA_GDN2_MAX_DH * KERNA_GDN2_MAX_DH];
    float QA[KERNA_GDN2_MAX_CHUNK * KERNA_GDN2_MAX_DH];
    float KH[KERNA_GDN2_MAX_CHUNK * KERNA_GDN2_MAX_DH];
    float BK[KERNA_GDN2_MAX_CHUNK * KERNA_GDN2_MAX_DH];
    float AA[KERNA_GDN2_MAX_CHUNK * KERNA_GDN2_MAX_DH];
    float WV[KERNA_GDN2_MAX_CHUNK * KERNA_GDN2_MAX_DH];
    float QK[KERNA_GDN2_MAX_CHUNK];
    float pred[KERNA_GDN2_MAX_DH], oA[KERNA_GDN2_MAX_DH], err[KERNA_GDN2_MAX_DH], o[KERNA_GDN2_MAX_DH];
    int nn = dh * dh;
    if (nn > KERNA_GDN_STACK_MAX || dh > KERNA_GDN2_MAX_DH)
        kerna_fatal("gdn2_scan: head dim too large (dh <= 64 required)");
    memset(S, 0, (size_t)nn * sizeof(float));
    const float scale = 1.0f / sqrtf((float)dh);
    for (int t0 = 0; t0 < T; t0 += chunk) {
        int nb = T - t0;
        if (nb > chunk) nb = chunk;
        for (int b = 0; b < nb; ++b) {
            const size_t row = (size_t)(t0 + b) * D + (size_t)h * dh;
            const float *qr = q + row, *kr = k + row, *vr = v + row;
            const float *er = eb + row, *wr = ww + row, *dr = wd + row;
            float *qa = QA + (size_t)b * dh, *kh = KH + (size_t)b * dh;
            float *bk = BK + (size_t)b * dh, *aa = AA + (size_t)b * dh, *wv = WV + (size_t)b * dh;
            float nq = 0.0f, nk = 0.0f;
            for (int i = 0; i < dh; ++i) { nq += qr[i] * qr[i]; nk += kr[i] * kr[i]; }
            nq = sqrtf(nq); nk = sqrtf(nk);
            if (nq < KERNA_GDN_L2_EPS) nq = KERNA_GDN_L2_EPS;
            if (nk < KERNA_GDN_L2_EPS) nk = KERNA_GDN_L2_EPS;
            float qs = scale / nq, ks = 1.0f / nk, qk = 0.0f;
            for (int i = 0; i < dh; ++i) {
                float qi = qr[i] * qs, ki = kr[i] * ks;
                qa[i] = qi; kh[i] = ki;
                bk[i] = kerna_gdn2_sigmoidf(er[i]) * ki;
                aa[i] = kerna_gdn2_sigmoidf(dr[i]);
                qk += qi * ki;
            }
            QK[b] = qk;
            for (int j = 0; j < dh; ++j) wv[j] = kerna_gdn2_sigmoidf(wr[j]) * vr[j];
        }
        int suspect = 0;
        double gbound = 0.0, mo = 1.0e300, me = 1.0e300;
        float *gS0 = NULL;
        if (guard) {
            kerna_gdn_fp64_stat_add(&g_kerna_gdn_fp64_chunks, 1);
            double pref = 1.0;
            for (int b = 0; b < nb; ++b) {
                const float *arow = AA + (size_t)b * dh;
                float amin = arow[0];
                for (int i = 1; i < dh; ++i) if (arow[i] < amin) amin = arow[i];
                pref *= (double)amin;
            }
            if (pref < (double)KERNA_GDN_GUARD_FLT_MIN) {
                kerna_gdn_fp64_stat_add(&g_kerna_gdn_fp64_flagged, 1);
                double M = kerna_gdn_guard_maxabs(S, nn);
                for (int b = 0; b < nb; ++b) {
                    double vm = kerna_gdn_guard_maxabs(v + (size_t)(t0 + b) * D + (size_t)h * dh, dh);
                    if (vm > M) M = vm;
                }
                if (M < 1.0) M = 1.0;
                double amp = 1.0;
                int aff = kerna_gdn_guard_screen(1, NULL, AA, BK, nb, dh, M, &amp);
                if (aff < nb) {
                    suspect = 1;
                    gbound = (fmode == 3) ? 1.0e308 : KERNA_GDN_GUARD_REL * (M * (double)KERNA_GDN_GUARD_FLT_MIN) * amp;
                    gS0 = kerna_gdn_guard_scratch((size_t)nn);
                    memcpy(gS0, S, (size_t)nn * sizeof(float));
                }
            }
        }
        for (int b = 0; b < nb; ++b) {
            const float *qa = QA + (size_t)b * dh, *kh = KH + (size_t)b * dh;
            const float *bk = BK + (size_t)b * dh, *aa = AA + (size_t)b * dh, *wv = WV + (size_t)b * dh;
            for (int j = 0; j < dh; ++j) { pred[j] = 0.0f; oA[j] = 0.0f; }
            for (int i = 0; i < dh; ++i) {
                float ai = aa[i], bi = bk[i], qi = qa[i];
                float *srow = S + (size_t)i * dh;
                for (int j = 0; j < dh; ++j) {
                    float aij = srow[j] * ai;
                    srow[j] = aij;
                    pred[j] += bi * aij;
                    oA[j] += qi * aij;
                }
            }
            float qk = QK[b], ms = 0.0f;
            for (int j = 0; j < dh; ++j) {
                float ej = wv[j] - pred[j];
                err[j] = ej;
                float oj = oA[j] + qk * ej;
                o[j] = oj;
                ms += oj * oj;
                if (suspect) {
                    double ao = fabs((double)oj), ae = fabs((double)ej);
                    if (ao < mo) mo = ao;
                    if (ae < me) me = ae;
                }
            }
            for (int i = 0; i < dh; ++i) {
                float ki = kh[i];
                float *srow = S + (size_t)i * dh;
                for (int j = 0; j < dh; ++j) srow[j] += ki * err[j];
            }
            ms = ms / (float)dh + KERNA_RMS_EPS;
            float r = 1.0f / sqrtf(ms);
            float *orow = out + (size_t)(t0 + b) * D + (size_t)h * dh;
            for (int j = 0; j < dh; ++j) orow[j] = o[j] * r;
        }
        if (suspect && (mo < gbound || me < gbound)) {
            kerna_gdn_fp64_chunk(1, q, k, v, eb, ww, wd, gS0, S, out, t0, nb, D, H, dh, h);
            kerna_gdn_fp64_stat_add(&g_kerna_gdn_fp64_triggered, 1);
        }
    }
}

#if KERNA_HAS_AVX512
/* Block precompute, AVX-512 (dh = 16*W, W in 1..4; stride = dh). */
static void kerna_gdn2_pre_avx512(const float *q, const float *k, const float *v,
                                  const float *eb, const float *ww, const float *wd,
                                  float *QA, float *KH, float *BK, float *AA, float *WV, float *QK,
                                  int t0, int nb, int D, int dh, int stride, int h, float scale) {
    int W = dh / 16;
#pragma clang loop vectorize(disable) interleave(disable) unroll(disable)
    for (int b = 0; b < nb; ++b) {
        const size_t row = (size_t)(t0 + b) * D + (size_t)h * dh;
        float nq = 0.0f, nk = 0.0f;
        for (int w = 0; w < W; ++w) {
            __m512 qv = _mm512_loadu_ps(q + row + w * 16);
            __m512 kv = _mm512_loadu_ps(k + row + w * 16);
            nq += _mm512_reduce_add_ps(_mm512_mul_ps(qv, qv));
            nk += _mm512_reduce_add_ps(_mm512_mul_ps(kv, kv));
        }
        nq = sqrtf(nq); nk = sqrtf(nk);
        if (nq < KERNA_GDN_L2_EPS) nq = KERNA_GDN_L2_EPS;
        if (nk < KERNA_GDN_L2_EPS) nk = KERNA_GDN_L2_EPS;
        float qs = scale / nq, ks = 1.0f / nk, qk = 0.0f;
        for (int w = 0; w < W; ++w) {
            __m512 qh = _mm512_mul_ps(_mm512_loadu_ps(q + row + w * 16), _mm512_set1_ps(qs));
            __m512 kh = _mm512_mul_ps(_mm512_loadu_ps(k + row + w * 16), _mm512_set1_ps(ks));
            __m512 vv = _mm512_loadu_ps(v + row + w * 16);
            __m512 bsv = kerna_gdn2_sigmoid512(_mm512_loadu_ps(eb + row + w * 16));
            __m512 wsv = kerna_gdn2_sigmoid512(_mm512_loadu_ps(ww + row + w * 16));
            __m512 asv = kerna_gdn2_sigmoid512(_mm512_loadu_ps(wd + row + w * 16));
            _mm512_storeu_ps(QA + (size_t)b * stride + w * 16, qh);
            _mm512_storeu_ps(KH + (size_t)b * stride + w * 16, kh);
            _mm512_storeu_ps(BK + (size_t)b * stride + w * 16, _mm512_mul_ps(bsv, kh));
            _mm512_storeu_ps(AA + (size_t)b * stride + w * 16, asv);
            _mm512_storeu_ps(WV + (size_t)b * stride + w * 16, _mm512_mul_ps(wsv, vv));
            qk += _mm512_reduce_add_ps(_mm512_mul_ps(qh, kh));
        }
        QK[b] = qk;
    }
}

/* dh=16: the 16 state rows live in named zmm variables (s0..s15) so the
 * compiler keeps them in registers; pred and oA use 4-way accumulators. */
static KERNA_GDN2_NOINLINE void kerna_gdn2_head16_avx512_tiled(const float *q, const float *k, const float *v,
                                           const float *eb, const float *ww, const float *wd,
                                           float *out, int T, int D, int H, int h, int chunk) {
    __m512 s0, s1, s2, s3, s4, s5, s6, s7, s8, s9, s10, s11, s12, s13, s14, s15;
    s0 = _mm512_setzero_ps();
    s1 = _mm512_setzero_ps();
    s2 = _mm512_setzero_ps();
    s3 = _mm512_setzero_ps();
    s4 = _mm512_setzero_ps();
    s5 = _mm512_setzero_ps();
    s6 = _mm512_setzero_ps();
    s7 = _mm512_setzero_ps();
    s8 = _mm512_setzero_ps();
    s9 = _mm512_setzero_ps();
    s10 = _mm512_setzero_ps();
    s11 = _mm512_setzero_ps();
    s12 = _mm512_setzero_ps();
    s13 = _mm512_setzero_ps();
    s14 = _mm512_setzero_ps();
    s15 = _mm512_setzero_ps();
    float QA[KERNA_GDN2_MAX_CHUNK * 16], KH[KERNA_GDN2_MAX_CHUNK * 16];
    float BK[KERNA_GDN2_MAX_CHUNK * 16], AA[KERNA_GDN2_MAX_CHUNK * 16];
    float WV[KERNA_GDN2_MAX_CHUNK * 16], QK[KERNA_GDN2_MAX_CHUNK];
    for (int t0 = 0; t0 < T; t0 += chunk) {
        int nb = T - t0;
        if (nb > chunk) nb = chunk;
        kerna_gdn2_pre_avx512(q, k, v, eb, ww, wd, QA, KH, BK, AA, WV, QK,
                              t0, nb, D, 16, 16, h, 0.25f);
        for (int b = 0; b < nb; ++b) {
            const float *aa = AA + (size_t)b * 16, *bk = BK + (size_t)b * 16;
            const float *kh = KH + (size_t)b * 16, *qa = QA + (size_t)b * 16;
            __m512 wv = _mm512_loadu_ps(WV + (size_t)b * 16);
            s0 = _mm512_mul_ps(s0, _mm512_set1_ps(aa[0]));
            s1 = _mm512_mul_ps(s1, _mm512_set1_ps(aa[1]));
            s2 = _mm512_mul_ps(s2, _mm512_set1_ps(aa[2]));
            s3 = _mm512_mul_ps(s3, _mm512_set1_ps(aa[3]));
            s4 = _mm512_mul_ps(s4, _mm512_set1_ps(aa[4]));
            s5 = _mm512_mul_ps(s5, _mm512_set1_ps(aa[5]));
            s6 = _mm512_mul_ps(s6, _mm512_set1_ps(aa[6]));
            s7 = _mm512_mul_ps(s7, _mm512_set1_ps(aa[7]));
            s8 = _mm512_mul_ps(s8, _mm512_set1_ps(aa[8]));
            s9 = _mm512_mul_ps(s9, _mm512_set1_ps(aa[9]));
            s10 = _mm512_mul_ps(s10, _mm512_set1_ps(aa[10]));
            s11 = _mm512_mul_ps(s11, _mm512_set1_ps(aa[11]));
            s12 = _mm512_mul_ps(s12, _mm512_set1_ps(aa[12]));
            s13 = _mm512_mul_ps(s13, _mm512_set1_ps(aa[13]));
            s14 = _mm512_mul_ps(s14, _mm512_set1_ps(aa[14]));
            s15 = _mm512_mul_ps(s15, _mm512_set1_ps(aa[15]));
            __m512 p0 = _mm512_mul_ps(_mm512_set1_ps(bk[0]), s0);
            __m512 r0 = _mm512_mul_ps(_mm512_set1_ps(qa[0]), s0);
            __m512 p1 = _mm512_mul_ps(_mm512_set1_ps(bk[1]), s1);
            __m512 r1 = _mm512_mul_ps(_mm512_set1_ps(qa[1]), s1);
            __m512 p2 = _mm512_mul_ps(_mm512_set1_ps(bk[2]), s2);
            __m512 r2 = _mm512_mul_ps(_mm512_set1_ps(qa[2]), s2);
            __m512 p3 = _mm512_mul_ps(_mm512_set1_ps(bk[3]), s3);
            __m512 r3 = _mm512_mul_ps(_mm512_set1_ps(qa[3]), s3);
            p0 = _mm512_fmadd_ps(_mm512_set1_ps(bk[4]), s4, p0);
            r0 = _mm512_fmadd_ps(_mm512_set1_ps(qa[4]), s4, r0);
            p1 = _mm512_fmadd_ps(_mm512_set1_ps(bk[5]), s5, p1);
            r1 = _mm512_fmadd_ps(_mm512_set1_ps(qa[5]), s5, r1);
            p2 = _mm512_fmadd_ps(_mm512_set1_ps(bk[6]), s6, p2);
            r2 = _mm512_fmadd_ps(_mm512_set1_ps(qa[6]), s6, r2);
            p3 = _mm512_fmadd_ps(_mm512_set1_ps(bk[7]), s7, p3);
            r3 = _mm512_fmadd_ps(_mm512_set1_ps(qa[7]), s7, r3);
            p0 = _mm512_fmadd_ps(_mm512_set1_ps(bk[8]), s8, p0);
            r0 = _mm512_fmadd_ps(_mm512_set1_ps(qa[8]), s8, r0);
            p1 = _mm512_fmadd_ps(_mm512_set1_ps(bk[9]), s9, p1);
            r1 = _mm512_fmadd_ps(_mm512_set1_ps(qa[9]), s9, r1);
            p2 = _mm512_fmadd_ps(_mm512_set1_ps(bk[10]), s10, p2);
            r2 = _mm512_fmadd_ps(_mm512_set1_ps(qa[10]), s10, r2);
            p3 = _mm512_fmadd_ps(_mm512_set1_ps(bk[11]), s11, p3);
            r3 = _mm512_fmadd_ps(_mm512_set1_ps(qa[11]), s11, r3);
            p0 = _mm512_fmadd_ps(_mm512_set1_ps(bk[12]), s12, p0);
            r0 = _mm512_fmadd_ps(_mm512_set1_ps(qa[12]), s12, r0);
            p1 = _mm512_fmadd_ps(_mm512_set1_ps(bk[13]), s13, p1);
            r1 = _mm512_fmadd_ps(_mm512_set1_ps(qa[13]), s13, r1);
            p2 = _mm512_fmadd_ps(_mm512_set1_ps(bk[14]), s14, p2);
            r2 = _mm512_fmadd_ps(_mm512_set1_ps(qa[14]), s14, r2);
            p3 = _mm512_fmadd_ps(_mm512_set1_ps(bk[15]), s15, p3);
            r3 = _mm512_fmadd_ps(_mm512_set1_ps(qa[15]), s15, r3);
            __m512 pred = _mm512_add_ps(_mm512_add_ps(p0, p1), _mm512_add_ps(p2, p3));
            __m512 oa = _mm512_add_ps(_mm512_add_ps(r0, r1), _mm512_add_ps(r2, r3));
            __m512 err = _mm512_sub_ps(wv, pred);
            __m512 o = _mm512_fmadd_ps(_mm512_set1_ps(QK[b]), err, oa);
            s0 = _mm512_fmadd_ps(_mm512_set1_ps(kh[0]), err, s0);
            s1 = _mm512_fmadd_ps(_mm512_set1_ps(kh[1]), err, s1);
            s2 = _mm512_fmadd_ps(_mm512_set1_ps(kh[2]), err, s2);
            s3 = _mm512_fmadd_ps(_mm512_set1_ps(kh[3]), err, s3);
            s4 = _mm512_fmadd_ps(_mm512_set1_ps(kh[4]), err, s4);
            s5 = _mm512_fmadd_ps(_mm512_set1_ps(kh[5]), err, s5);
            s6 = _mm512_fmadd_ps(_mm512_set1_ps(kh[6]), err, s6);
            s7 = _mm512_fmadd_ps(_mm512_set1_ps(kh[7]), err, s7);
            s8 = _mm512_fmadd_ps(_mm512_set1_ps(kh[8]), err, s8);
            s9 = _mm512_fmadd_ps(_mm512_set1_ps(kh[9]), err, s9);
            s10 = _mm512_fmadd_ps(_mm512_set1_ps(kh[10]), err, s10);
            s11 = _mm512_fmadd_ps(_mm512_set1_ps(kh[11]), err, s11);
            s12 = _mm512_fmadd_ps(_mm512_set1_ps(kh[12]), err, s12);
            s13 = _mm512_fmadd_ps(_mm512_set1_ps(kh[13]), err, s13);
            s14 = _mm512_fmadd_ps(_mm512_set1_ps(kh[14]), err, s14);
            s15 = _mm512_fmadd_ps(_mm512_set1_ps(kh[15]), err, s15);
            float ms = _mm512_reduce_add_ps(_mm512_mul_ps(o, o)) * (1.0f / 16.0f) + KERNA_RMS_EPS;
            __m512 rv = kerna_gdn2_rsqrt512(_mm512_set1_ps(ms));
            _mm512_storeu_ps(out + (size_t)(t0 + b) * D + (size_t)h * 16, _mm512_mul_ps(o, rv));
        }
    }
}
/* dh=32/48/64: W = dh/16 zmm per state row, 2-pass L1-tiled state loop
 * (pass 1 streams S_old for pred/oA; pass 2 recomputes a_i*S_old + k_i*err
 * and writes S_new once — zero extra stores, zero extra state bytes). */
#define KERNA_GDN2_DEFINE_WIDE_AVX512(NAME, DH, W)                                         \
static KERNA_GDN2_NOINLINE void NAME(const float *q, const float *k, const float *v,                           \
                 const float *eb, const float *ww, const float *wd, float *out,             \
                 int T, int D, int H, int h, int chunk) {                                   \
    float S[DH * DH];                                                                       \
    float QA[KERNA_GDN2_MAX_CHUNK * DH], KH[KERNA_GDN2_MAX_CHUNK * DH];                     \
    float BK[KERNA_GDN2_MAX_CHUNK * DH], AA[KERNA_GDN2_MAX_CHUNK * DH];                     \
    float WV[KERNA_GDN2_MAX_CHUNK * DH], QK[KERNA_GDN2_MAX_CHUNK];                          \
    memset(S, 0, sizeof(S));                                                                \
    const float scale = 1.0f / sqrtf((float)DH);                                            \
    for (int t0 = 0; t0 < T; t0 += chunk) {                                                 \
        int nb = T - t0 < chunk ? T - t0 : chunk;                                           \
        kerna_gdn2_pre_avx512(q, k, v, eb, ww, wd, QA, KH, BK, AA, WV, QK,                  \
                              t0, nb, D, DH, DH, h, scale);                                 \
        for (int b = 0; b < nb; ++b) {                                                      \
            const float *aa = AA + (size_t)b * DH, *bk = BK + (size_t)b * DH;               \
            const float *kh = KH + (size_t)b * DH, *qa = QA + (size_t)b * DH;               \
            __m512 pred[W], oa[W], err[W], o[W];                                            \
            for (int w = 0; w < W; ++w) {                                                   \
                pred[w] = _mm512_setzero_ps();                                              \
                oa[w] = _mm512_setzero_ps();                                                \
            }                                                                               \
            for (int i = 0; i < DH; ++i) {                                                  \
                __m512 ai = _mm512_set1_ps(aa[i]);                                          \
                __m512 bi = _mm512_set1_ps(bk[i]);                                          \
                __m512 qi = _mm512_set1_ps(qa[i]);                                          \
                const float *srow = S + (size_t)i * DH;                                     \
                for (int w = 0; w < W; ++w) {                                               \
                    __m512 sv = _mm512_mul_ps(_mm512_loadu_ps(srow + w * 16), ai);          \
                    pred[w] = _mm512_fmadd_ps(bi, sv, pred[w]);                             \
                    oa[w] = _mm512_fmadd_ps(qi, sv, oa[w]);                                 \
                }                                                                           \
            }                                                                               \
            float ms = 0.0f;                                                                \
            for (int w = 0; w < W; ++w) {                                                   \
                err[w] = _mm512_sub_ps(_mm512_loadu_ps(WV + (size_t)b * DH + w * 16), pred[w]); \
                o[w] = _mm512_fmadd_ps(_mm512_set1_ps(QK[b]), err[w], oa[w]);               \
                ms += _mm512_reduce_add_ps(_mm512_mul_ps(o[w], o[w]));                      \
            }                                                                               \
            ms = ms / (float)DH + KERNA_RMS_EPS;                                            \
            __m512 rv = kerna_gdn2_rsqrt512(_mm512_set1_ps(ms));                            \
            for (int w = 0; w < W; ++w)                                                     \
                _mm512_storeu_ps(out + (size_t)(t0 + b) * D + (size_t)h * DH + w * 16,     \
                                 _mm512_mul_ps(o[w], rv));                                  \
            for (int i = 0; i < DH; ++i) {                                                  \
                __m512 ai = _mm512_set1_ps(aa[i]);                                          \
                __m512 ki = _mm512_set1_ps(kh[i]);                                          \
                float *srow = S + (size_t)i * DH;                                           \
                for (int w = 0; w < W; ++w) {                                               \
                    __m512 sv = _mm512_mul_ps(_mm512_loadu_ps(srow + w * 16), ai);          \
                    _mm512_storeu_ps(srow + w * 16, _mm512_fmadd_ps(ki, err[w], sv));       \
                }                                                                           \
            }                                                                               \
        }                                                                                   \
    }                                                                                       \
}
static KERNA_GDN2_NOINLINE void kerna_gdn2_head32_avx512_tiled(const float *q, const float *k, const float *v,
                                           const float *eb, const float *ww, const float *wd,
                                           float *out, int T, int D, int H, int h, int chunk) {
    float S[32 * 32];
    float QA[KERNA_GDN2_MAX_CHUNK * 32], KH[KERNA_GDN2_MAX_CHUNK * 32];
    float BK[KERNA_GDN2_MAX_CHUNK * 32], AA[KERNA_GDN2_MAX_CHUNK * 32];
    float WV[KERNA_GDN2_MAX_CHUNK * 32], QK[KERNA_GDN2_MAX_CHUNK];
    memset(S, 0, sizeof(S));
    __m512 guard_vmin_o, guard_vmin_e; /* v1.33.0 guard trackers (TRACK=1 chunks only) */
    const float scale = 1.0f / sqrtf(32.0f);
    for (int t0 = 0; t0 < T; t0 += chunk) {
        int nb = T - t0 < chunk ? T - t0 : chunk;
        kerna_gdn2_pre_avx512(q, k, v, eb, ww, wd, QA, KH, BK, AA, WV, QK, t0, nb, D, 32, 32, h, scale);
        for (int b = 0; b < nb; ++b) {
            const float *aa = AA + (size_t)b * 32, *bk = BK + (size_t)b * 32;
            const float *kh = KH + (size_t)b * 32, *qa = QA + (size_t)b * 32;
            __m512 p00 = _mm512_setzero_ps(), p01 = _mm512_setzero_ps();
            __m512 p02 = _mm512_setzero_ps(), p03 = _mm512_setzero_ps();
            __m512 p10 = _mm512_setzero_ps(), p11 = _mm512_setzero_ps();
            __m512 p12 = _mm512_setzero_ps(), p13 = _mm512_setzero_ps();
            __m512 r00 = _mm512_setzero_ps(), r01 = _mm512_setzero_ps();
            __m512 r02 = _mm512_setzero_ps(), r03 = _mm512_setzero_ps();
            __m512 r10 = _mm512_setzero_ps(), r11 = _mm512_setzero_ps();
            __m512 r12 = _mm512_setzero_ps(), r13 = _mm512_setzero_ps();
#pragma clang loop unroll(disable) vectorize(disable)
            for (int i = 0; i < 32; i += 4) {
                for (int u = 0; u < 4; ++u) {
                    const int ii = i + u;
                    __m512 ai = _mm512_set1_ps(aa[ii]);
                    __m512 bi = _mm512_set1_ps(bk[ii]);
                    __m512 qi = _mm512_set1_ps(qa[ii]);
                    const float *srow = S + (size_t)ii * 32;
                    __m512 v0 = _mm512_mul_ps(_mm512_loadu_ps(srow), ai);
                    __m512 v1 = _mm512_mul_ps(_mm512_loadu_ps(srow + 16), ai);
                    if (u == 0) { p00 = _mm512_fmadd_ps(bi, v0, p00); p10 = _mm512_fmadd_ps(bi, v1, p10); r00 = _mm512_fmadd_ps(qi, v0, r00); r10 = _mm512_fmadd_ps(qi, v1, r10); }
                    if (u == 1) { p01 = _mm512_fmadd_ps(bi, v0, p01); p11 = _mm512_fmadd_ps(bi, v1, p11); r01 = _mm512_fmadd_ps(qi, v0, r01); r11 = _mm512_fmadd_ps(qi, v1, r11); }
                    if (u == 2) { p02 = _mm512_fmadd_ps(bi, v0, p02); p12 = _mm512_fmadd_ps(bi, v1, p12); r02 = _mm512_fmadd_ps(qi, v0, r02); r12 = _mm512_fmadd_ps(qi, v1, r12); }
                    if (u == 3) { p03 = _mm512_fmadd_ps(bi, v0, p03); p13 = _mm512_fmadd_ps(bi, v1, p13); r03 = _mm512_fmadd_ps(qi, v0, r03); r13 = _mm512_fmadd_ps(qi, v1, r13); }
                }
            }
            __m512 p0 = _mm512_add_ps(_mm512_add_ps(p00, p01), _mm512_add_ps(p02, p03));
            __m512 p1 = _mm512_add_ps(_mm512_add_ps(p10, p11), _mm512_add_ps(p12, p13));
            __m512 r0 = _mm512_add_ps(_mm512_add_ps(r00, r01), _mm512_add_ps(r02, r03));
            __m512 r1 = _mm512_add_ps(_mm512_add_ps(r10, r11), _mm512_add_ps(r12, r13));
            __m512 err0 = _mm512_sub_ps(_mm512_loadu_ps(WV + (size_t)b * 32), p0);
            __m512 err1 = _mm512_sub_ps(_mm512_loadu_ps(WV + (size_t)b * 32 + 16), p1);
            __m512 qkv = _mm512_set1_ps(QK[b]);
            __m512 o0 = _mm512_fmadd_ps(qkv, err0, r0);
            __m512 o1 = _mm512_fmadd_ps(qkv, err1, r1);
            float ms = (_mm512_reduce_add_ps(_mm512_mul_ps(o0, o0))
                        + _mm512_reduce_add_ps(_mm512_mul_ps(o1, o1))) * (1.0f / 32.0f) + KERNA_RMS_EPS;
            __m512 rv = kerna_gdn2_rsqrt512(_mm512_set1_ps(ms));
            float *orow = out + (size_t)(t0 + b) * D + (size_t)h * 32;
            _mm512_storeu_ps(orow, _mm512_mul_ps(o0, rv));
            _mm512_storeu_ps(orow + 16, _mm512_mul_ps(o1, rv));
#pragma clang loop unroll(disable) vectorize(disable)
            for (int i = 0; i < 32; ++i) {
                __m512 ai = _mm512_set1_ps(aa[i]);
                __m512 ki = _mm512_set1_ps(kh[i]);
                float *srow = S + (size_t)i * 32;
                _mm512_storeu_ps(srow, _mm512_fmadd_ps(ki, err0,
                                                       _mm512_mul_ps(_mm512_loadu_ps(srow), ai)));
                _mm512_storeu_ps(srow + 16, _mm512_fmadd_ps(ki, err1,
                                                            _mm512_mul_ps(_mm512_loadu_ps(srow + 16), ai)));
            }
        }
    }
}

KERNA_GDN2_DEFINE_WIDE_AVX512(kerna_gdn2_head48_avx512_tiled, 48, 3)
KERNA_GDN2_DEFINE_WIDE_AVX512(kerna_gdn2_head64_avx512_tiled, 64, 4)
#endif

typedef struct {
    KernaTensor *out;
    const KernaTensor *q;
    const KernaTensor *k;
    const KernaTensor *v;
    const KernaTensor *eb;
    const KernaTensor *ww;
    const KernaTensor *wd;
    int T, D, H, dh;
    int use_avx16;   /* v1.14.0 baseline dispatch (KERNA_GDN2_TILE=0) */
    int tile;        /* v1.16.0 block-tiled fast path */
    int avx_w;       /* 0 scalar, 1/2/3/4 = dh/16 AVX-512 tiled kernel */
    int chunk;
    int v127;        /* v1.27.0 decay-folded 2-pass kernels (default) */
} KernaGdn2Job;

static void kerna_gdn2_v127_worker(KernaGdn2Job *j, int h);

static void kerna_gdn2_worker(void *argp, int tid, int nth) {
    KernaGdn2Job *j = (KernaGdn2Job *)argp;
    for (int h = tid; h < j->H; h += nth) {
        if (j->tile) {
            if (j->v127) {
                kerna_gdn2_v127_worker(j, h);
                continue;
            }
#if KERNA_HAS_AVX512
            if (j->avx_w == 1) {
                kerna_gdn2_head16_avx512_tiled(j->q->d, j->k->d, j->v->d, j->eb->d, j->ww->d,
                                               j->wd->d, j->out->d, j->T, j->D, j->H, h, j->chunk);
                continue;
            }
            if (j->avx_w == 2) {
                kerna_gdn2_head32_avx512_tiled(j->q->d, j->k->d, j->v->d, j->eb->d, j->ww->d,
                                               j->wd->d, j->out->d, j->T, j->D, j->H, h, j->chunk);
                continue;
            }
            if (j->avx_w == 3) {
                kerna_gdn2_head48_avx512_tiled(j->q->d, j->k->d, j->v->d, j->eb->d, j->ww->d,
                                               j->wd->d, j->out->d, j->T, j->D, j->H, h, j->chunk);
                continue;
            }
            if (j->avx_w == 4) {
                kerna_gdn2_head64_avx512_tiled(j->q->d, j->k->d, j->v->d, j->eb->d, j->ww->d,
                                               j->wd->d, j->out->d, j->T, j->D, j->H, h, j->chunk);
                continue;
            }
#endif
            kerna_gdn2_head_scalar_tiled(j->q->d, j->k->d, j->v->d, j->eb->d, j->ww->d, j->wd->d,
                                         j->out->d, j->T, j->D, j->H, j->dh, h, j->chunk);
            continue;
        }
#if KERNA_HAS_AVX512
        if (j->use_avx16) {
            kerna_gdn2_head16_avx512_v114(j->q->d, j->k->d, j->v->d, j->eb->d, j->ww->d, j->wd->d,
                                          j->out->d, j->T, j->D, j->H, h);
            continue;
        }
#endif
        kerna_gdn2_head_scalar_v114(j->q->d, j->k->d, j->v->d, j->eb->d, j->ww->d, j->wd->d,
                                    j->out->d, j->T, j->D, j->H, j->dh, h);
    }
}

static void kerna_gdn2_scan(KernaCtx *ctx, KernaTensor *out, const KernaTensor *q, const KernaTensor *k,
                            const KernaTensor *v, const KernaTensor *eb, const KernaTensor *ww,
                            const KernaTensor *wd, int H) {
    int T = q->rows, D = q->cols;
    int dh = D / H;
    KernaGdn2Job j;
    j.out = out; j.q = q; j.k = k; j.v = v; j.eb = eb; j.ww = ww; j.wd = wd;
    j.T = T; j.D = D; j.H = H; j.dh = dh;
    j.tile = kerna_gdn2_tile_enabled();
    j.v127 = j.tile && !kerna_gdn_v126_enabled();
    j.use_avx16 = (!j.tile && dh == 16 && kerna_simd_enabled()) ? 1 : 0;
    j.avx_w = (j.tile && kerna_simd_enabled() && dh <= 64 && (dh % 16) == 0) ? dh / 16 : 0;
    j.chunk = j.tile ? kerna_gdn2_chunk(dh) : 1;
    long long work = (long long)T * H * dh * dh;
    if (ctx->pool && H > 1 && work >= 200000LL) {
        kerna_pool_run(ctx->pool, kerna_gdn2_worker, &j);
    } else {
        kerna_gdn2_worker(&j, 0, 1);
    }
}

/* ========================================================================= */
/* v1.27.0: GDN 2-pass fusion — decay-folded gates + register-resident state  */
/* ========================================================================= */
/*
 * Clean-room C11 (0 lines of external code) of two CPU GDN kernel ideas:
 *  - ggml-org/llama.cpp PR #32028: a [dh x dh] GDN state walked four times
 *    per token (decay, prediction, rank-1 update, readout) -> fuse into a
 *    2-pass state schedule with the per-token gate work precomputed;
 *  - ikawrakow/ik_llama.cpp PR #3401: per-token stack temporaries removed,
 *    state resident in zmm registers where it fits, NaN-preserving min/max
 *    clamp (kerna_clamp512_nan / kerna_exp512).
 *
 * Audit of the v1.26.0 loops (what was already fused, what was left):
 *  - gdn2_scan dh=16 (v1.16): 16 named zmm state rows, block precompute,
 *    readout identity -> already register-resident and 2-phase, but each
 *    token began with a 16-row decay multiply in front of the pred chain.
 *  - gdn2_scan dh=32/48/64 (v1.16): 2-pass L1-tiled state, but pass 1 did
 *    decay + pred + oA and pass 2 reloaded S and recomputed the decay
 *    multiply (2 decay muls + pred + oA + update = 5 ops per element).
 *  - gdn_scan (v0.5): scalar path walked the state 4 times per token with
 *    column-strided pred/readout; the dh=16 AVX path held S[16] in a C
 *    array (spilled), stored ka/qa per token to the stack, called libm
 *    sigmoid twice per token and did 4 state passes (decay, pred, update,
 *    readout).  Measured 14-274 us over the grid = ~10x the gdn2 scan.
 *  - generic scalar gdn2 tiled path: already decay-store + update (2-pass).
 *
 * v1.27.0 change (one kernel set serves both ops): the gate decay a moves
 * into the precomputed block buffers (decay-folded gates):
 *       BK_i = (b_i * khat_i) * a_i ,  QA_i = qhat_i * a_i , AA_i = a_i
 *       pred = sum_i BK_i * S_i ,  oA = sum_i QA_i * S_i   (reads S_old)
 *       err  = WV - pred ,  o = oA + (qhat.khat) * err
 *       S'_i = a_i * S_i + khat_i * err                    (update pass)
 * Algebraically identical to v1.16's A = a*S; pred = sum bk*A; S' = A +
 * khat*err; o = oA + qk*err.  Pass 1 never multiplies by the decay, pass 2
 * owns the only decay multiply: 4 vector ops per state element per token
 * (was 5 on wide heads), the decay leaves the recurrence critical path, and
 * the dh=16 state stays in 16 named zmm registers the whole T loop.
 * KERNA_GDN_V126=1 restores the v1.26.0 kernels bit-for-bit (same-binary
 * paired A/B); KERNA_GDN_CHUNK overrides the gdn_scan block size 1..16.
 */
static int kerna_gdn_chunk(int dh) {
    int chunk = (dh <= 32) ? 16 : KERNA_GDN_WIDE_MAX_CHUNK;
    const char *env = getenv("KERNA_GDN_CHUNK");
    if (env && *env) {
        int v = atoi(env);
        /* v1.33.0: wide heads (dh>32) cap the chunk at KERNA_GDN_WIDE_MAX_CHUNK
         * (8) so the wide chunk buffers carry no unused padding rows. */
        int maxc = (dh > 32) ? KERNA_GDN_WIDE_MAX_CHUNK : KERNA_GDN2_MAX_CHUNK;
        if (v >= 1 && v <= maxc) chunk = v;
    }
    return chunk;
}

#if KERNA_HAS_AVX512
/* v1.27.0: gate exp without the underflow mask.  For a sigmoid the x < -88
 * flush is unobservable (1/(1+e^-88) rounds to 1.0 in f32), so this is
 * bit-identical to kerna_exp512's sigmoid for every non-NaN input and two
 * instructions shorter per gate; the clamp propagates NaN. */
static inline __m512 kerna_gdn_v127_exp512(__m512 x) {
    const __m512 lo = _mm512_set1_ps(-88.0f);
    const __m512 hi = _mm512_set1_ps(88.0f);
    const __m512 log2e = _mm512_set1_ps(1.4426950408889634f);
    const __m512 ln2_hi = _mm512_set1_ps(0.693145751953125f);
    const __m512 ln2_lo = _mm512_set1_ps(1.42860677e-6f);
    x = kerna_clamp512_nan(x, lo, hi);
    __m512 n = _mm512_roundscale_ps(_mm512_mul_ps(x, log2e),
                                    _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m512 r = _mm512_fnmadd_ps(n, ln2_hi, x);
    r = _mm512_fnmadd_ps(n, ln2_lo, r);
    __m512 p = _mm512_set1_ps(1.9875691500e-4f);
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.3981999507e-3f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(8.3334519073e-3f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(4.1665795894e-2f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.6666665459e-1f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(5.0000001201e-1f));
    __m512 r2 = _mm512_mul_ps(r, r);
    p = _mm512_fmadd_ps(p, r2, _mm512_add_ps(r, _mm512_set1_ps(1.0f)));
    return _mm512_scalef_ps(p, n);
}
static inline __m512 kerna_gdn_v127_sigmoid512(__m512 x) {
    const __m512 one = _mm512_set1_ps(1.0f);
    __m512 d = _mm512_add_ps(one, kerna_gdn_v127_exp512(_mm512_sub_ps(_mm512_setzero_ps(), x)));
    __m512 r = _mm512_rcp14_ps(d);
    return _mm512_mul_ps(r, _mm512_fnmadd_ps(d, r, _mm512_set1_ps(2.0f)));
}

/* v1.27.0 AVX-512 block precompute, gdn2_scan (channel-wise gates), with the
 * decay folded into QA and BK.  Buffers are [chunk][dh] row-major: QA = qhat*a,
 * KH = khat, BK = (b*khat)*a, AA = a, WV = w*v, QK = qhat.khat. */
static void kerna_gdn_v127_pre2_avx512(const float *q, const float *k, const float *v,
                                       const float *eb, const float *ww, const float *wd,
                                       float *QA, float *KH, float *BK, float *AA,
                                       float *WV, float *QK, int t0, int nb, int D,
                                       int dh, int stride, int h, float scale) {
    int W = dh / 16;
#pragma clang loop vectorize(disable) interleave(disable) unroll(disable)
    for (int b = 0; b < nb; ++b) {
        const size_t row = (size_t)(t0 + b) * D + (size_t)h * dh;
        float nq = 0.0f, nk = 0.0f;
        for (int w = 0; w < W; ++w) {
            __m512 qv = _mm512_loadu_ps(q + row + w * 16);
            __m512 kv = _mm512_loadu_ps(k + row + w * 16);
            nq += _mm512_reduce_add_ps(_mm512_mul_ps(qv, qv));
            nk += _mm512_reduce_add_ps(_mm512_mul_ps(kv, kv));
        }
        nq = kerna_fsqrt_nan(nq); nk = kerna_fsqrt_nan(nk);
        if (nq < KERNA_GDN_L2_EPS) nq = KERNA_GDN_L2_EPS;
        if (nk < KERNA_GDN_L2_EPS) nk = KERNA_GDN_L2_EPS;
        /* v1.27.0: exact divss (kerna_rb_fdiv) so the dh=16 tree step can
         * reproduce these qhat/khat bits exactly (fast-math would allow a
         * reciprocal approximation here and break the chain==scan identity). */
        float qs = kerna_rb_fdiv(scale, nq), ks = kerna_rb_fdiv(1.0f, nk), qk = 0.0f;
        for (int w = 0; w < W; ++w) {
            __m512 qh = _mm512_mul_ps(_mm512_loadu_ps(q + row + w * 16), _mm512_set1_ps(qs));
            __m512 kh = _mm512_mul_ps(_mm512_loadu_ps(k + row + w * 16), _mm512_set1_ps(ks));
            __m512 vv = _mm512_loadu_ps(v + row + w * 16);
            __m512 bsv = kerna_gdn_v127_sigmoid512(_mm512_loadu_ps(eb + row + w * 16));
            __m512 wsv = kerna_gdn_v127_sigmoid512(_mm512_loadu_ps(ww + row + w * 16));
            __m512 asv = kerna_gdn_v127_sigmoid512(_mm512_loadu_ps(wd + row + w * 16));
            __m512 bk = _mm512_mul_ps(bsv, kh);
            _mm512_storeu_ps(QA + (size_t)b * stride + w * 16, _mm512_mul_ps(qh, asv));
            _mm512_storeu_ps(KH + (size_t)b * stride + w * 16, kh);
            _mm512_storeu_ps(BK + (size_t)b * stride + w * 16, _mm512_mul_ps(bk, asv));
            _mm512_storeu_ps(AA + (size_t)b * stride + w * 16, asv);
            _mm512_storeu_ps(WV + (size_t)b * stride + w * 16, _mm512_mul_ps(wsv, vv));
            qk += _mm512_reduce_add_ps(_mm512_mul_ps(qh, kh));
        }
        QK[b] = qk;
    }
}

/* v1.27.0 AVX-512 block precompute, gdn_scan (scalar gates), same buffers.
 * The two scalar gate logits of the whole block go through ONE vector sigmoid
 * each (gather -> sigmoid512 -> store) instead of two scalar libm expf per
 * token. */
static void kerna_gdn_v127_pre1_avx512(const float *q, const float *k, const float *v,
                                       const float *wb, const float *wa,
                                       float *QA, float *KH, float *BK, float *AL,
                                       float *WV, float *QK, int t0, int nb, int D,
                                       int dh, int stride, int h, int H, float scale) {
    int W = dh / 16;
    float al[KERNA_GDN2_MAX_CHUNK], be[KERNA_GDN2_MAX_CHUNK];
    for (int b = 0; b < KERNA_GDN2_MAX_CHUNK; ++b) {
        if (b < nb) {
            al[b] = wa[(size_t)(t0 + b) * H + h];
            be[b] = wb[(size_t)(t0 + b) * H + h];
        } else { al[b] = 0.0f; be[b] = 0.0f; }
    }
    _mm512_storeu_ps(al, kerna_gdn_v127_sigmoid512(_mm512_loadu_ps(al)));
    _mm512_storeu_ps(be, kerna_gdn_v127_sigmoid512(_mm512_loadu_ps(be)));
#pragma clang loop vectorize(disable) interleave(disable) unroll(disable)
    for (int b = 0; b < nb; ++b) {
        const size_t row = (size_t)(t0 + b) * D + (size_t)h * dh;
        const float alpha = al[b], beta = be[b];
        const float ba = beta * alpha;
        float nq = 0.0f, nk = 0.0f;
        for (int w = 0; w < W; ++w) {
            __m512 qv = _mm512_loadu_ps(q + row + w * 16);
            __m512 kv = _mm512_loadu_ps(k + row + w * 16);
            nq += _mm512_reduce_add_ps(_mm512_mul_ps(qv, qv));
            nk += _mm512_reduce_add_ps(_mm512_mul_ps(kv, kv));
        }
        nq = kerna_fsqrt_nan(nq); nk = kerna_fsqrt_nan(nk);
        if (nq < KERNA_GDN_L2_EPS) nq = KERNA_GDN_L2_EPS;
        if (nk < KERNA_GDN_L2_EPS) nk = KERNA_GDN_L2_EPS;
        /* v1.27.0: exact divss (kerna_rb_fdiv) so the dh=16 tree step can
         * reproduce these qhat/khat bits exactly (fast-math would allow a
         * reciprocal approximation here and break the chain==scan identity). */
        float qs = kerna_rb_fdiv(scale, nq), ks = kerna_rb_fdiv(1.0f, nk), qk = 0.0f;
        for (int w = 0; w < W; ++w) {
            __m512 qh = _mm512_mul_ps(_mm512_loadu_ps(q + row + w * 16), _mm512_set1_ps(qs));
            __m512 kh = _mm512_mul_ps(_mm512_loadu_ps(k + row + w * 16), _mm512_set1_ps(ks));
            __m512 vv = _mm512_loadu_ps(v + row + w * 16);
            _mm512_storeu_ps(QA + (size_t)b * stride + w * 16, _mm512_mul_ps(qh, _mm512_set1_ps(alpha)));
            _mm512_storeu_ps(KH + (size_t)b * stride + w * 16, kh);
            _mm512_storeu_ps(BK + (size_t)b * stride + w * 16, _mm512_mul_ps(kh, _mm512_set1_ps(ba)));
            if (w == 0) AL[b] = alpha; /* v1.33.0: scalar gate alpha, no dh-wide AA copy */
            _mm512_storeu_ps(WV + (size_t)b * stride + w * 16, _mm512_mul_ps(vv, _mm512_set1_ps(beta)));
            qk += _mm512_reduce_add_ps(_mm512_mul_ps(qh, kh));
        }
        QK[b] = qk;
    }
}

/* dh=16: the 16 state rows live in named zmm variables (s0..s15) for the
 * whole T loop; pass A reads S_old for pred (p0..p3) and oA (u0..u3), the
 * update pass applies the decay + rank-1 write in one fmadd per row. */
static KERNA_GDN2_NOINLINE void kerna_gdn2_v127_head16_avx512_tiled(const float *q, const float *k, const float *v,
                                           const float *eb, const float *ww, const float *wd,
                                           float *out, int T, int D, int H, int h, int chunk) {
    __m512 s0, s1, s2, s3, s4, s5, s6, s7, s8, s9, s10, s11, s12, s13, s14, s15;
    s0 = _mm512_setzero_ps(); s1 = _mm512_setzero_ps(); s2 = _mm512_setzero_ps(); s3 = _mm512_setzero_ps();
    s4 = _mm512_setzero_ps(); s5 = _mm512_setzero_ps(); s6 = _mm512_setzero_ps(); s7 = _mm512_setzero_ps();
    s8 = _mm512_setzero_ps(); s9 = _mm512_setzero_ps(); s10 = _mm512_setzero_ps(); s11 = _mm512_setzero_ps();
    s12 = _mm512_setzero_ps(); s13 = _mm512_setzero_ps(); s14 = _mm512_setzero_ps(); s15 = _mm512_setzero_ps();
    float QA[KERNA_GDN2_MAX_CHUNK * 16], KH[KERNA_GDN2_MAX_CHUNK * 16];
    float BK[KERNA_GDN2_MAX_CHUNK * 16], AA[KERNA_GDN2_MAX_CHUNK * 16];
    float WV[KERNA_GDN2_MAX_CHUNK * 16], QK[KERNA_GDN2_MAX_CHUNK];
    for (int t0 = 0; t0 < T; t0 += chunk) {
        int nb = T - t0;
        if (nb > chunk) nb = chunk;
        kerna_gdn_v127_pre2_avx512(q, k, v, eb, ww, wd, QA, KH, BK, AA, WV, QK, t0, nb, D, 16, 16, h, 0.25f);
        for (int b = 0; b < nb; ++b) {
            const float *aa = AA + (size_t)b * 16, *bk = BK + (size_t)b * 16;
            const float *kh = KH + (size_t)b * 16, *qa = QA + (size_t)b * 16;
            __m512 wv = _mm512_loadu_ps(WV + (size_t)b * 16);
            __m512 p0 = _mm512_mul_ps(_mm512_set1_ps(bk[0]), s0);
            __m512 u0 = _mm512_mul_ps(_mm512_set1_ps(qa[0]), s0);
            __m512 p1 = _mm512_mul_ps(_mm512_set1_ps(bk[1]), s1);
            __m512 u1 = _mm512_mul_ps(_mm512_set1_ps(qa[1]), s1);
            __m512 p2 = _mm512_mul_ps(_mm512_set1_ps(bk[2]), s2);
            __m512 u2 = _mm512_mul_ps(_mm512_set1_ps(qa[2]), s2);
            __m512 p3 = _mm512_mul_ps(_mm512_set1_ps(bk[3]), s3);
            __m512 u3 = _mm512_mul_ps(_mm512_set1_ps(qa[3]), s3);
            p0 = _mm512_fmadd_ps(_mm512_set1_ps(bk[4]), s4, p0);
            u0 = _mm512_fmadd_ps(_mm512_set1_ps(qa[4]), s4, u0);
            p1 = _mm512_fmadd_ps(_mm512_set1_ps(bk[5]), s5, p1);
            u1 = _mm512_fmadd_ps(_mm512_set1_ps(qa[5]), s5, u1);
            p2 = _mm512_fmadd_ps(_mm512_set1_ps(bk[6]), s6, p2);
            u2 = _mm512_fmadd_ps(_mm512_set1_ps(qa[6]), s6, u2);
            p3 = _mm512_fmadd_ps(_mm512_set1_ps(bk[7]), s7, p3);
            u3 = _mm512_fmadd_ps(_mm512_set1_ps(qa[7]), s7, u3);
            p0 = _mm512_fmadd_ps(_mm512_set1_ps(bk[8]), s8, p0);
            u0 = _mm512_fmadd_ps(_mm512_set1_ps(qa[8]), s8, u0);
            p1 = _mm512_fmadd_ps(_mm512_set1_ps(bk[9]), s9, p1);
            u1 = _mm512_fmadd_ps(_mm512_set1_ps(qa[9]), s9, u1);
            p2 = _mm512_fmadd_ps(_mm512_set1_ps(bk[10]), s10, p2);
            u2 = _mm512_fmadd_ps(_mm512_set1_ps(qa[10]), s10, u2);
            p3 = _mm512_fmadd_ps(_mm512_set1_ps(bk[11]), s11, p3);
            u3 = _mm512_fmadd_ps(_mm512_set1_ps(qa[11]), s11, u3);
            p0 = _mm512_fmadd_ps(_mm512_set1_ps(bk[12]), s12, p0);
            u0 = _mm512_fmadd_ps(_mm512_set1_ps(qa[12]), s12, u0);
            p1 = _mm512_fmadd_ps(_mm512_set1_ps(bk[13]), s13, p1);
            u1 = _mm512_fmadd_ps(_mm512_set1_ps(qa[13]), s13, u1);
            p2 = _mm512_fmadd_ps(_mm512_set1_ps(bk[14]), s14, p2);
            u2 = _mm512_fmadd_ps(_mm512_set1_ps(qa[14]), s14, u2);
            p3 = _mm512_fmadd_ps(_mm512_set1_ps(bk[15]), s15, p3);
            u3 = _mm512_fmadd_ps(_mm512_set1_ps(qa[15]), s15, u3);
            __m512 pred = _mm512_add_ps(_mm512_add_ps(p0, p1), _mm512_add_ps(p2, p3));
            __m512 oa = _mm512_add_ps(_mm512_add_ps(u0, u1), _mm512_add_ps(u2, u3));
            __m512 err = _mm512_sub_ps(wv, pred);
            __m512 o = _mm512_fmadd_ps(_mm512_set1_ps(QK[b]), err, oa);
            s0 = _mm512_fmadd_ps(_mm512_set1_ps(kh[0]), err, _mm512_mul_ps(s0, _mm512_set1_ps(aa[0])));
            s1 = _mm512_fmadd_ps(_mm512_set1_ps(kh[1]), err, _mm512_mul_ps(s1, _mm512_set1_ps(aa[1])));
            s2 = _mm512_fmadd_ps(_mm512_set1_ps(kh[2]), err, _mm512_mul_ps(s2, _mm512_set1_ps(aa[2])));
            s3 = _mm512_fmadd_ps(_mm512_set1_ps(kh[3]), err, _mm512_mul_ps(s3, _mm512_set1_ps(aa[3])));
            s4 = _mm512_fmadd_ps(_mm512_set1_ps(kh[4]), err, _mm512_mul_ps(s4, _mm512_set1_ps(aa[4])));
            s5 = _mm512_fmadd_ps(_mm512_set1_ps(kh[5]), err, _mm512_mul_ps(s5, _mm512_set1_ps(aa[5])));
            s6 = _mm512_fmadd_ps(_mm512_set1_ps(kh[6]), err, _mm512_mul_ps(s6, _mm512_set1_ps(aa[6])));
            s7 = _mm512_fmadd_ps(_mm512_set1_ps(kh[7]), err, _mm512_mul_ps(s7, _mm512_set1_ps(aa[7])));
            s8 = _mm512_fmadd_ps(_mm512_set1_ps(kh[8]), err, _mm512_mul_ps(s8, _mm512_set1_ps(aa[8])));
            s9 = _mm512_fmadd_ps(_mm512_set1_ps(kh[9]), err, _mm512_mul_ps(s9, _mm512_set1_ps(aa[9])));
            s10 = _mm512_fmadd_ps(_mm512_set1_ps(kh[10]), err, _mm512_mul_ps(s10, _mm512_set1_ps(aa[10])));
            s11 = _mm512_fmadd_ps(_mm512_set1_ps(kh[11]), err, _mm512_mul_ps(s11, _mm512_set1_ps(aa[11])));
            s12 = _mm512_fmadd_ps(_mm512_set1_ps(kh[12]), err, _mm512_mul_ps(s12, _mm512_set1_ps(aa[12])));
            s13 = _mm512_fmadd_ps(_mm512_set1_ps(kh[13]), err, _mm512_mul_ps(s13, _mm512_set1_ps(aa[13])));
            s14 = _mm512_fmadd_ps(_mm512_set1_ps(kh[14]), err, _mm512_mul_ps(s14, _mm512_set1_ps(aa[14])));
            s15 = _mm512_fmadd_ps(_mm512_set1_ps(kh[15]), err, _mm512_mul_ps(s15, _mm512_set1_ps(aa[15])));
            float ms = _mm512_reduce_add_ps(_mm512_mul_ps(o, o)) * (1.0f / 16.0f) + KERNA_RMS_EPS;
            __m512 rv = kerna_gdn2_rsqrt512(_mm512_set1_ps(ms));
            _mm512_storeu_ps(out + (size_t)(t0 + b) * D + (size_t)h * 16, _mm512_mul_ps(o, rv));
        }
    }
}

/* dh=16: the 16 state rows live in named zmm variables (s0..s15) for the
 * whole T loop; pass A reads S_old for pred (p0..p3) and oA (u0..u3), the
 * update pass applies the decay + rank-1 write in one fmadd per row. */
static KERNA_GDN2_NOINLINE void kerna_gdn_v127_head16_avx512_tiled(const float *q, const float *k, const float *v,
                                           const float *wb, const float *wa,
                                           float *out, int T, int D, int H, int h, int chunk,
                                           float *Sio) {
    __m512 s0, s1, s2, s3, s4, s5, s6, s7, s8, s9, s10, s11, s12, s13, s14, s15;
    if (Sio) {
        /* v1.27.0: optional in/out state buffer for a single-node tree step
         * (same code path -> bit-identical to sequential gdn_scan). */
        s0 = _mm512_loadu_ps(Sio + 0 * 16); s1 = _mm512_loadu_ps(Sio + 1 * 16);
        s2 = _mm512_loadu_ps(Sio + 2 * 16); s3 = _mm512_loadu_ps(Sio + 3 * 16);
        s4 = _mm512_loadu_ps(Sio + 4 * 16); s5 = _mm512_loadu_ps(Sio + 5 * 16);
        s6 = _mm512_loadu_ps(Sio + 6 * 16); s7 = _mm512_loadu_ps(Sio + 7 * 16);
        s8 = _mm512_loadu_ps(Sio + 8 * 16); s9 = _mm512_loadu_ps(Sio + 9 * 16);
        s10 = _mm512_loadu_ps(Sio + 10 * 16); s11 = _mm512_loadu_ps(Sio + 11 * 16);
        s12 = _mm512_loadu_ps(Sio + 12 * 16); s13 = _mm512_loadu_ps(Sio + 13 * 16);
        s14 = _mm512_loadu_ps(Sio + 14 * 16); s15 = _mm512_loadu_ps(Sio + 15 * 16);
    } else {
        s0 = _mm512_setzero_ps(); s1 = _mm512_setzero_ps(); s2 = _mm512_setzero_ps(); s3 = _mm512_setzero_ps();
        s4 = _mm512_setzero_ps(); s5 = _mm512_setzero_ps(); s6 = _mm512_setzero_ps(); s7 = _mm512_setzero_ps();
        s8 = _mm512_setzero_ps(); s9 = _mm512_setzero_ps(); s10 = _mm512_setzero_ps(); s11 = _mm512_setzero_ps();
        s12 = _mm512_setzero_ps(); s13 = _mm512_setzero_ps(); s14 = _mm512_setzero_ps(); s15 = _mm512_setzero_ps();
    }
    float QA[KERNA_GDN2_MAX_CHUNK * 16], KH[KERNA_GDN2_MAX_CHUNK * 16];
    float BK[KERNA_GDN2_MAX_CHUNK * 16], AL[KERNA_GDN2_MAX_CHUNK];
    float WV[KERNA_GDN2_MAX_CHUNK * 16], QK[KERNA_GDN2_MAX_CHUNK];
    for (int t0 = 0; t0 < T; t0 += chunk) {
        int nb = T - t0;
        if (nb > chunk) nb = chunk;
        kerna_gdn_v127_pre1_avx512(q, k, v, wb, wa, QA, KH, BK, AL, WV, QK, t0, nb, D, 16, 16, h, H, 0.25f);
        for (int b = 0; b < nb; ++b) {
            const float *bk = BK + (size_t)b * 16;
            const __m512 va = _mm512_set1_ps(AL[b]);
            const float *kh = KH + (size_t)b * 16, *qa = QA + (size_t)b * 16;
            __m512 wv = _mm512_loadu_ps(WV + (size_t)b * 16);
            __m512 p0 = _mm512_mul_ps(_mm512_set1_ps(bk[0]), s0);
            __m512 u0 = _mm512_mul_ps(_mm512_set1_ps(qa[0]), s0);
            __m512 p1 = _mm512_mul_ps(_mm512_set1_ps(bk[1]), s1);
            __m512 u1 = _mm512_mul_ps(_mm512_set1_ps(qa[1]), s1);
            __m512 p2 = _mm512_mul_ps(_mm512_set1_ps(bk[2]), s2);
            __m512 u2 = _mm512_mul_ps(_mm512_set1_ps(qa[2]), s2);
            __m512 p3 = _mm512_mul_ps(_mm512_set1_ps(bk[3]), s3);
            __m512 u3 = _mm512_mul_ps(_mm512_set1_ps(qa[3]), s3);
            p0 = _mm512_fmadd_ps(_mm512_set1_ps(bk[4]), s4, p0);
            u0 = _mm512_fmadd_ps(_mm512_set1_ps(qa[4]), s4, u0);
            p1 = _mm512_fmadd_ps(_mm512_set1_ps(bk[5]), s5, p1);
            u1 = _mm512_fmadd_ps(_mm512_set1_ps(qa[5]), s5, u1);
            p2 = _mm512_fmadd_ps(_mm512_set1_ps(bk[6]), s6, p2);
            u2 = _mm512_fmadd_ps(_mm512_set1_ps(qa[6]), s6, u2);
            p3 = _mm512_fmadd_ps(_mm512_set1_ps(bk[7]), s7, p3);
            u3 = _mm512_fmadd_ps(_mm512_set1_ps(qa[7]), s7, u3);
            p0 = _mm512_fmadd_ps(_mm512_set1_ps(bk[8]), s8, p0);
            u0 = _mm512_fmadd_ps(_mm512_set1_ps(qa[8]), s8, u0);
            p1 = _mm512_fmadd_ps(_mm512_set1_ps(bk[9]), s9, p1);
            u1 = _mm512_fmadd_ps(_mm512_set1_ps(qa[9]), s9, u1);
            p2 = _mm512_fmadd_ps(_mm512_set1_ps(bk[10]), s10, p2);
            u2 = _mm512_fmadd_ps(_mm512_set1_ps(qa[10]), s10, u2);
            p3 = _mm512_fmadd_ps(_mm512_set1_ps(bk[11]), s11, p3);
            u3 = _mm512_fmadd_ps(_mm512_set1_ps(qa[11]), s11, u3);
            p0 = _mm512_fmadd_ps(_mm512_set1_ps(bk[12]), s12, p0);
            u0 = _mm512_fmadd_ps(_mm512_set1_ps(qa[12]), s12, u0);
            p1 = _mm512_fmadd_ps(_mm512_set1_ps(bk[13]), s13, p1);
            u1 = _mm512_fmadd_ps(_mm512_set1_ps(qa[13]), s13, u1);
            p2 = _mm512_fmadd_ps(_mm512_set1_ps(bk[14]), s14, p2);
            u2 = _mm512_fmadd_ps(_mm512_set1_ps(qa[14]), s14, u2);
            p3 = _mm512_fmadd_ps(_mm512_set1_ps(bk[15]), s15, p3);
            u3 = _mm512_fmadd_ps(_mm512_set1_ps(qa[15]), s15, u3);
            __m512 pred = _mm512_add_ps(_mm512_add_ps(p0, p1), _mm512_add_ps(p2, p3));
            __m512 oa = _mm512_add_ps(_mm512_add_ps(u0, u1), _mm512_add_ps(u2, u3));
            __m512 err = _mm512_sub_ps(wv, pred);
            __m512 o = _mm512_fmadd_ps(_mm512_set1_ps(QK[b]), err, oa);
            s0 = _mm512_fmadd_ps(_mm512_set1_ps(kh[0]), err, _mm512_mul_ps(s0, va));
            s1 = _mm512_fmadd_ps(_mm512_set1_ps(kh[1]), err, _mm512_mul_ps(s1, va));
            s2 = _mm512_fmadd_ps(_mm512_set1_ps(kh[2]), err, _mm512_mul_ps(s2, va));
            s3 = _mm512_fmadd_ps(_mm512_set1_ps(kh[3]), err, _mm512_mul_ps(s3, va));
            s4 = _mm512_fmadd_ps(_mm512_set1_ps(kh[4]), err, _mm512_mul_ps(s4, va));
            s5 = _mm512_fmadd_ps(_mm512_set1_ps(kh[5]), err, _mm512_mul_ps(s5, va));
            s6 = _mm512_fmadd_ps(_mm512_set1_ps(kh[6]), err, _mm512_mul_ps(s6, va));
            s7 = _mm512_fmadd_ps(_mm512_set1_ps(kh[7]), err, _mm512_mul_ps(s7, va));
            s8 = _mm512_fmadd_ps(_mm512_set1_ps(kh[8]), err, _mm512_mul_ps(s8, va));
            s9 = _mm512_fmadd_ps(_mm512_set1_ps(kh[9]), err, _mm512_mul_ps(s9, va));
            s10 = _mm512_fmadd_ps(_mm512_set1_ps(kh[10]), err, _mm512_mul_ps(s10, va));
            s11 = _mm512_fmadd_ps(_mm512_set1_ps(kh[11]), err, _mm512_mul_ps(s11, va));
            s12 = _mm512_fmadd_ps(_mm512_set1_ps(kh[12]), err, _mm512_mul_ps(s12, va));
            s13 = _mm512_fmadd_ps(_mm512_set1_ps(kh[13]), err, _mm512_mul_ps(s13, va));
            s14 = _mm512_fmadd_ps(_mm512_set1_ps(kh[14]), err, _mm512_mul_ps(s14, va));
            s15 = _mm512_fmadd_ps(_mm512_set1_ps(kh[15]), err, _mm512_mul_ps(s15, va));
            float ms = _mm512_reduce_add_ps(_mm512_mul_ps(o, o)) * (1.0f / 16.0f) + KERNA_RMS_EPS;
            __m512 rv = kerna_gdn2_rsqrt512(_mm512_set1_ps(ms));
            _mm512_storeu_ps(out + (size_t)(t0 + b) * D + (size_t)h * 16, _mm512_mul_ps(o, rv));
        }
    }
    if (Sio) {
        _mm512_storeu_ps(Sio + 0 * 16, s0); _mm512_storeu_ps(Sio + 1 * 16, s1);
        _mm512_storeu_ps(Sio + 2 * 16, s2); _mm512_storeu_ps(Sio + 3 * 16, s3);
        _mm512_storeu_ps(Sio + 4 * 16, s4); _mm512_storeu_ps(Sio + 5 * 16, s5);
        _mm512_storeu_ps(Sio + 6 * 16, s6); _mm512_storeu_ps(Sio + 7 * 16, s7);
        _mm512_storeu_ps(Sio + 8 * 16, s8); _mm512_storeu_ps(Sio + 9 * 16, s9);
        _mm512_storeu_ps(Sio + 10 * 16, s10); _mm512_storeu_ps(Sio + 11 * 16, s11);
        _mm512_storeu_ps(Sio + 12 * 16, s12); _mm512_storeu_ps(Sio + 13 * 16, s13);
        _mm512_storeu_ps(Sio + 14 * 16, s14); _mm512_storeu_ps(Sio + 15 * 16, s15);
    }
}

/* Wide heads (dh=32/48/64): W = dh/16 zmm per state row, row-unrolled by 2
 * (2 accumulator sets -> no FMA latency stall at W=2), folded 2-pass state:
 * pass 1 is read-only (pred / oA from S_old), pass 2 does a_i*S_i + khat_i*err. */
/* v1.33.0: KERNA_GDN_ALPHA(i) supplies the per-row decay vector (defined by
 * each kernel: gdn2 = AA[b*DH+i] per-channel gate, gdn1 = AL[b] scalar
 * broadcast).  TRACK != 0 folds |o| and |err| into the guard trackers
 * guard_vmin_o / guard_vmin_e (dead code when TRACK is the constant 0). */
#define KERNA_GDN_V127_WIDE_STEP(DH, W, TRACK)                                                               \
    do {                                                                                   \
        __m512 pA[W], pB[W], rA[W], rB[W];                                                 \
        for (int w = 0; w < W; ++w) {                                                      \
            pA[w] = _mm512_setzero_ps(); pB[w] = _mm512_setzero_ps();                      \
            rA[w] = _mm512_setzero_ps(); rB[w] = _mm512_setzero_ps();                      \
        }                                                                                  \
        for (int i = 0; i < DH; i += 2) {                                                  \
            __m512 b0 = _mm512_set1_ps(BK[(size_t)b * DH + i]);                            \
            __m512 q0 = _mm512_set1_ps(QA[(size_t)b * DH + i]);                            \
            __m512 b1 = _mm512_set1_ps(BK[(size_t)b * DH + i + 1]);                        \
            __m512 q1 = _mm512_set1_ps(QA[(size_t)b * DH + i + 1]);                        \
            const float *s0p = S + (size_t)i * DH;                                         \
            const float *s1p = S + (size_t)(i + 1) * DH;                                   \
            for (int w = 0; w < W; ++w) {                                                  \
                __m512 v0 = _mm512_loadu_ps(s0p + w * 16);                                 \
                __m512 v1 = _mm512_loadu_ps(s1p + w * 16);                                 \
                pA[w] = _mm512_fmadd_ps(b0, v0, pA[w]);                                    \
                rA[w] = _mm512_fmadd_ps(q0, v0, rA[w]);                                    \
                pB[w] = _mm512_fmadd_ps(b1, v1, pB[w]);                                    \
                rB[w] = _mm512_fmadd_ps(q1, v1, rB[w]);                                    \
            }                                                                              \
        }                                                                                  \
        __m512 qkv = _mm512_set1_ps(QK[b]);                                                \
        float ms = 0.0f;                                                                   \
        for (int w = 0; w < W; ++w) {                                                      \
            pA[w] = _mm512_add_ps(pA[w], pB[w]);                                           \
            rA[w] = _mm512_add_ps(rA[w], rB[w]);                                           \
            rB[w] = _mm512_sub_ps(_mm512_loadu_ps(WV + (size_t)b * DH + w * 16), pA[w]);  \
            pB[w] = _mm512_fmadd_ps(qkv, rB[w], rA[w]);                                    \
            ms += _mm512_reduce_add_ps(_mm512_mul_ps(pB[w], pB[w]));                      \
        }                                                                                  \
        if (TRACK) {                                                                       \
            for (int w = 0; w < W; ++w) {                                                  \
                guard_vmin_o = _mm512_min_ps(guard_vmin_o, kerna_gdn_guard_abs512(pB[w])); \
                guard_vmin_e = _mm512_min_ps(guard_vmin_e, kerna_gdn_guard_abs512(rB[w])); \
            }                                                                              \
        }                                                                                  \
        ms = ms / (float)DH + KERNA_RMS_EPS;                                               \
        __m512 rv = kerna_gdn2_rsqrt512(_mm512_set1_ps(ms));                               \
        for (int w = 0; w < W; ++w)                                                        \
            _mm512_storeu_ps(out + (size_t)(t0 + b) * D + (size_t)h * DH + w * 16,        \
                             _mm512_mul_ps(pB[w], rv));                                    \
        for (int i = 0; i < DH; ++i) {                                                     \
            __m512 ai = KERNA_GDN_ALPHA(i);                                                \
            __m512 ki = _mm512_set1_ps(KH[(size_t)b * DH + i]);                            \
            float *srow = S + (size_t)i * DH;                                              \
            for (int w = 0; w < W; ++w)                                                    \
                _mm512_storeu_ps(srow + w * 16,                                           \
                    _mm512_fmadd_ps(ki, rB[w], _mm512_mul_ps(_mm512_loadu_ps(srow + w * 16), ai))); \
        }                                                                                  \
    } while (0)

#define KERNA_GDN_ALPHA(i) _mm512_set1_ps(AA[(size_t)b * 32 + (i)])
static KERNA_GDN2_NOINLINE void kerna_gdn2_v127_head32_avx512_tiled(const float *q, const float *k, const float *v,
                                           const float *eb, const float *ww, const float *wd,
                                           float *out, int T, int D, int H, int h, int chunk) {
    float S[32 * 32];
    float QA[KERNA_GDN2_MAX_CHUNK * 32], KH[KERNA_GDN2_MAX_CHUNK * 32];
    float BK[KERNA_GDN2_MAX_CHUNK * 32], AA[KERNA_GDN2_MAX_CHUNK * 32];
    float WV[KERNA_GDN2_MAX_CHUNK * 32], QK[KERNA_GDN2_MAX_CHUNK];
    memset(S, 0, sizeof(S));
    __m512 guard_vmin_o, guard_vmin_e; /* v1.33.0 guard trackers (TRACK=1 chunks only) */
    const float scale = 1.0f / sqrtf(32.0f);
    for (int t0 = 0; t0 < T; t0 += chunk) {
        int nb = T - t0 < chunk ? T - t0 : chunk;
        kerna_gdn_v127_pre2_avx512(q, k, v, eb, ww, wd, QA, KH, BK, AA, WV, QK, t0, nb, D, 32, 32, h, scale);
        for (int b = 0; b < nb; ++b) {
            KERNA_GDN_V127_WIDE_STEP(32, 2, 0);
        }
    }
}

#undef KERNA_GDN_ALPHA

#define KERNA_GDN_ALPHA(i) _mm512_set1_ps(AA[(size_t)b * 48 + (i)])
static KERNA_GDN2_NOINLINE void kerna_gdn2_v127_head48_avx512_tiled(const float *q, const float *k, const float *v,
                                           const float *eb, const float *ww, const float *wd,
                                           float *out, int T, int D, int H, int h, int chunk) {
    float S[48 * 48];
    float QA[KERNA_GDN2_MAX_CHUNK * 48], KH[KERNA_GDN2_MAX_CHUNK * 48];
    float BK[KERNA_GDN2_MAX_CHUNK * 48], AA[KERNA_GDN2_MAX_CHUNK * 48];
    float WV[KERNA_GDN2_MAX_CHUNK * 48], QK[KERNA_GDN2_MAX_CHUNK];
    memset(S, 0, sizeof(S));
    __m512 guard_vmin_o, guard_vmin_e; /* v1.33.0 guard trackers (TRACK=1 chunks only) */
    const float scale = 1.0f / sqrtf(48.0f);
    for (int t0 = 0; t0 < T; t0 += chunk) {
        int nb = T - t0 < chunk ? T - t0 : chunk;
        kerna_gdn_v127_pre2_avx512(q, k, v, eb, ww, wd, QA, KH, BK, AA, WV, QK, t0, nb, D, 48, 48, h, scale);
        for (int b = 0; b < nb; ++b) {
            KERNA_GDN_V127_WIDE_STEP(48, 3, 0);
        }
    }
}

#undef KERNA_GDN_ALPHA

#define KERNA_GDN_ALPHA(i) _mm512_set1_ps(AA[(size_t)b * 64 + (i)])
static KERNA_GDN2_NOINLINE void kerna_gdn2_v127_head64_avx512_tiled(const float *q, const float *k, const float *v,
                                           const float *eb, const float *ww, const float *wd,
                                           float *out, int T, int D, int H, int h, int chunk) {
    float S[64 * 64];
    float QA[KERNA_GDN2_MAX_CHUNK * 64], KH[KERNA_GDN2_MAX_CHUNK * 64];
    float BK[KERNA_GDN2_MAX_CHUNK * 64], AA[KERNA_GDN2_MAX_CHUNK * 64];
    float WV[KERNA_GDN2_MAX_CHUNK * 64], QK[KERNA_GDN2_MAX_CHUNK];
    memset(S, 0, sizeof(S));
    __m512 guard_vmin_o, guard_vmin_e; /* v1.33.0 guard trackers (TRACK=1 chunks only) */
    const float scale = 1.0f / sqrtf(64.0f);
    for (int t0 = 0; t0 < T; t0 += chunk) {
        int nb = T - t0 < chunk ? T - t0 : chunk;
        kerna_gdn_v127_pre2_avx512(q, k, v, eb, ww, wd, QA, KH, BK, AA, WV, QK, t0, nb, D, 64, 64, h, scale);
        for (int b = 0; b < nb; ++b) {
            KERNA_GDN_V127_WIDE_STEP(64, 4, 0);
        }
    }
}

#undef KERNA_GDN_ALPHA

#define KERNA_GDN_ALPHA(i) _mm512_set1_ps(AL[b])
static KERNA_GDN2_NOINLINE void kerna_gdn_v127_head32_avx512_tiled(const float *q, const float *k, const float *v,
                                           const float *wb, const float *wa,
                                           float *out, int T, int D, int H, int h, int chunk) {
    const int fmode = kerna_gdn_fp64_mode();
    if (fmode == 2) {
        kerna_gdn_fp64_scan(0, q, k, v, wb, wa, NULL, out, T, D, H, 32, h, chunk);
        return;
    }
    const int guard = (fmode == 1 || fmode == 3);
    float S[32 * 32];
    float QA[KERNA_GDN2_MAX_CHUNK * 32], KH[KERNA_GDN2_MAX_CHUNK * 32];
    float BK[KERNA_GDN2_MAX_CHUNK * 32], AL[KERNA_GDN2_MAX_CHUNK];
    float WV[KERNA_GDN2_MAX_CHUNK * 32], QK[KERNA_GDN2_MAX_CHUNK];
    memset(S, 0, sizeof(S));
    __m512 guard_vmin_o, guard_vmin_e; /* v1.33.0 guard trackers (TRACK=1 chunks only) */
    const float scale = 1.0f / sqrtf(32.0f);
    for (int t0 = 0; t0 < T; t0 += chunk) {
        int nb = T - t0 < chunk ? T - t0 : chunk;
        kerna_gdn_v127_pre1_avx512(q, k, v, wb, wa, QA, KH, BK, AL, WV, QK, t0, nb, D, 32, 32, h, H, scale);
        if (guard) {
            kerna_gdn_fp64_stat_add(&g_kerna_gdn_fp64_chunks, 1);
            double prod = 1.0;
            for (int b = 0; b < nb; ++b) prod *= (double)AL[b];
            if (prod < (double)KERNA_GDN_GUARD_FLT_MIN) {
                kerna_gdn_fp64_stat_add(&g_kerna_gdn_fp64_flagged, 1);
                double M = kerna_gdn_guard_maxabs(S, 32 * 32);
                for (int b = 0; b < nb; ++b) {
                    double vm = kerna_gdn_guard_maxabs(v + (size_t)(t0 + b) * D + (size_t)h * 32, 32);
                    if (vm > M) M = vm;
                }
                if (M < 1.0) M = 1.0;
                double amp = 1.0;
                int aff = kerna_gdn_guard_screen512(0, AL, NULL, BK, nb, 32, M, &amp);
                if (aff < nb) {
                    double gbound = (fmode == 3) ? 1.0e308 : KERNA_GDN_GUARD_REL * (M * (double)KERNA_GDN_GUARD_FLT_MIN) * amp;
                    float *gS0 = kerna_gdn_guard_scratch((size_t)32 * 32);
                    memcpy(gS0, S, (size_t)32 * 32 * sizeof(float));
                    guard_vmin_o = _mm512_set1_ps(3.4028234663852886e+38f);
                    guard_vmin_e = _mm512_set1_ps(3.4028234663852886e+38f);
                    for (int b = 0; b < nb; ++b) {
                        KERNA_GDN_V127_WIDE_STEP(32, 2, 1);
                    }
                    if ((double)_mm512_reduce_min_ps(guard_vmin_o) < gbound ||
                        (double)_mm512_reduce_min_ps(guard_vmin_e) < gbound) {
                        kerna_gdn_fp64_chunk(0, q, k, v, wb, wa, NULL, gS0, S, out, t0, nb, D, H, 32, h);
                        kerna_gdn_fp64_stat_add(&g_kerna_gdn_fp64_triggered, 1);
                    }
                    continue;
                }
            }
        }
        for (int b = 0; b < nb; ++b) {
            KERNA_GDN_V127_WIDE_STEP(32, 2, 0);
        }
    }
}
#undef KERNA_GDN_ALPHA

#define KERNA_GDN_ALPHA(i) _mm512_set1_ps(AL[b])
static KERNA_GDN2_NOINLINE void kerna_gdn_v127_head48_avx512_tiled(const float *q, const float *k, const float *v,
                                           const float *wb, const float *wa,
                                           float *out, int T, int D, int H, int h, int chunk) {
    const int fmode = kerna_gdn_fp64_mode();
    if (fmode == 2) {
        kerna_gdn_fp64_scan(0, q, k, v, wb, wa, NULL, out, T, D, H, 48, h, chunk);
        return;
    }
    const int guard = (fmode == 1 || fmode == 3);
    float S[48 * 48];
    float QA[KERNA_GDN_WIDE_MAX_CHUNK * 48], KH[KERNA_GDN_WIDE_MAX_CHUNK * 48];
    float BK[KERNA_GDN_WIDE_MAX_CHUNK * 48], AL[KERNA_GDN_WIDE_MAX_CHUNK];
    float WV[KERNA_GDN_WIDE_MAX_CHUNK * 48], QK[KERNA_GDN_WIDE_MAX_CHUNK];
    memset(S, 0, sizeof(S));
    __m512 guard_vmin_o, guard_vmin_e; /* v1.33.0 guard trackers (TRACK=1 chunks only) */
    const float scale = 1.0f / sqrtf(48.0f);
    for (int t0 = 0; t0 < T; t0 += chunk) {
        int nb = T - t0 < chunk ? T - t0 : chunk;
        kerna_gdn_v127_pre1_avx512(q, k, v, wb, wa, QA, KH, BK, AL, WV, QK, t0, nb, D, 48, 48, h, H, scale);
        if (guard) {
            kerna_gdn_fp64_stat_add(&g_kerna_gdn_fp64_chunks, 1);
            double prod = 1.0;
            for (int b = 0; b < nb; ++b) prod *= (double)AL[b];
            if (prod < (double)KERNA_GDN_GUARD_FLT_MIN) {
                kerna_gdn_fp64_stat_add(&g_kerna_gdn_fp64_flagged, 1);
                double M = kerna_gdn_guard_maxabs(S, 48 * 48);
                for (int b = 0; b < nb; ++b) {
                    double vm = kerna_gdn_guard_maxabs(v + (size_t)(t0 + b) * D + (size_t)h * 48, 48);
                    if (vm > M) M = vm;
                }
                if (M < 1.0) M = 1.0;
                double amp = 1.0;
                int aff = kerna_gdn_guard_screen512(0, AL, NULL, BK, nb, 48, M, &amp);
                if (aff < nb) {
                    double gbound = (fmode == 3) ? 1.0e308 : KERNA_GDN_GUARD_REL * (M * (double)KERNA_GDN_GUARD_FLT_MIN) * amp;
                    float *gS0 = kerna_gdn_guard_scratch((size_t)48 * 48);
                    memcpy(gS0, S, (size_t)48 * 48 * sizeof(float));
                    guard_vmin_o = _mm512_set1_ps(3.4028234663852886e+38f);
                    guard_vmin_e = _mm512_set1_ps(3.4028234663852886e+38f);
                    for (int b = 0; b < nb; ++b) {
                        KERNA_GDN_V127_WIDE_STEP(48, 3, 1);
                    }
                    if ((double)_mm512_reduce_min_ps(guard_vmin_o) < gbound ||
                        (double)_mm512_reduce_min_ps(guard_vmin_e) < gbound) {
                        kerna_gdn_fp64_chunk(0, q, k, v, wb, wa, NULL, gS0, S, out, t0, nb, D, H, 48, h);
                        kerna_gdn_fp64_stat_add(&g_kerna_gdn_fp64_triggered, 1);
                    }
                    continue;
                }
            }
        }
        for (int b = 0; b < nb; ++b) {
            KERNA_GDN_V127_WIDE_STEP(48, 3, 0);
        }
    }
}
#undef KERNA_GDN_ALPHA

#define KERNA_GDN_ALPHA(i) _mm512_set1_ps(AL[b])
static KERNA_GDN2_NOINLINE void kerna_gdn_v127_head64_avx512_tiled(const float *q, const float *k, const float *v,
                                           const float *wb, const float *wa,
                                           float *out, int T, int D, int H, int h, int chunk) {
    const int fmode = kerna_gdn_fp64_mode();
    if (fmode == 2) {
        kerna_gdn_fp64_scan(0, q, k, v, wb, wa, NULL, out, T, D, H, 64, h, chunk);
        return;
    }
    const int guard = (fmode == 1 || fmode == 3);
    float S[64 * 64];
    float QA[KERNA_GDN_WIDE_MAX_CHUNK * 64], KH[KERNA_GDN_WIDE_MAX_CHUNK * 64];
    float BK[KERNA_GDN_WIDE_MAX_CHUNK * 64], AL[KERNA_GDN_WIDE_MAX_CHUNK];
    float WV[KERNA_GDN_WIDE_MAX_CHUNK * 64], QK[KERNA_GDN_WIDE_MAX_CHUNK];
    memset(S, 0, sizeof(S));
    __m512 guard_vmin_o, guard_vmin_e; /* v1.33.0 guard trackers (TRACK=1 chunks only) */
    const float scale = 1.0f / sqrtf(64.0f);
    for (int t0 = 0; t0 < T; t0 += chunk) {
        int nb = T - t0 < chunk ? T - t0 : chunk;
        kerna_gdn_v127_pre1_avx512(q, k, v, wb, wa, QA, KH, BK, AL, WV, QK, t0, nb, D, 64, 64, h, H, scale);
        if (guard) {
            kerna_gdn_fp64_stat_add(&g_kerna_gdn_fp64_chunks, 1);
            double prod = 1.0;
            for (int b = 0; b < nb; ++b) prod *= (double)AL[b];
            if (prod < (double)KERNA_GDN_GUARD_FLT_MIN) {
                kerna_gdn_fp64_stat_add(&g_kerna_gdn_fp64_flagged, 1);
                double M = kerna_gdn_guard_maxabs(S, 64 * 64);
                for (int b = 0; b < nb; ++b) {
                    double vm = kerna_gdn_guard_maxabs(v + (size_t)(t0 + b) * D + (size_t)h * 64, 64);
                    if (vm > M) M = vm;
                }
                if (M < 1.0) M = 1.0;
                double amp = 1.0;
                int aff = kerna_gdn_guard_screen512(0, AL, NULL, BK, nb, 64, M, &amp);
                if (aff < nb) {
                    double gbound = (fmode == 3) ? 1.0e308 : KERNA_GDN_GUARD_REL * (M * (double)KERNA_GDN_GUARD_FLT_MIN) * amp;
                    float *gS0 = kerna_gdn_guard_scratch((size_t)64 * 64);
                    memcpy(gS0, S, (size_t)64 * 64 * sizeof(float));
                    guard_vmin_o = _mm512_set1_ps(3.4028234663852886e+38f);
                    guard_vmin_e = _mm512_set1_ps(3.4028234663852886e+38f);
                    for (int b = 0; b < nb; ++b) {
                        KERNA_GDN_V127_WIDE_STEP(64, 4, 1);
                    }
                    if ((double)_mm512_reduce_min_ps(guard_vmin_o) < gbound ||
                        (double)_mm512_reduce_min_ps(guard_vmin_e) < gbound) {
                        kerna_gdn_fp64_chunk(0, q, k, v, wb, wa, NULL, gS0, S, out, t0, nb, D, H, 64, h);
                        kerna_gdn_fp64_stat_add(&g_kerna_gdn_fp64_triggered, 1);
                    }
                    continue;
                }
            }
        }
        for (int b = 0; b < nb; ++b) {
            KERNA_GDN_V127_WIDE_STEP(64, 4, 0);
        }
    }
}
#undef KERNA_GDN_ALPHA

/* ========================================================================= */
/* v1.28.0: fused batch precompute — dh-specialized, single-pass, inline     */
/* ========================================================================= */
/* v1.27.0 called one generic kerna_gdn_v127_pre2_avx512 / pre1_avx512 out of
 * line for every chunk of every head (13 stack args per call, and for the
 * register-resident dh=16 gdn2 kernel all 16 state zmm spilled/reloaded
 * around the call).  Profiling the v1.27 kernels (precompute-only probe of
 * kerna_gdn_v127_pre2_avx512 against the full gdn2_scan) showed the block
 * precompute — per-token L2 norm with scalar sqrtss/divss, the gate sigmoids
 * (3 per 16-channel vector for gdn2), and the QA/BK/AA/KH/WV/QK
 * materialisation — carried ~55% (dh=16 gdn2) / ~31% (dh=32) / ~24% (dh=48)
 * / ~20% (dh=64) of the scan time.
 *
 * The v1.28 precompute:
 *   - is dh-specialized static inline (W = dh/16 becomes a compile-time
 *     constant; the runtime W loop and its peeled remainder disappear);
 *   - is single-pass: the q/k zmm vectors loaded for the norm reduction stay
 *     in registers for the scale multiply (v1.27 reloaded q and k);
 *   - keeps the exact v1.27 arithmetic per token (w ascending, kerna_fsqrt_nan
 *     + kerna_rb_fdiv + kerna_gdn_v127_sigmoid512 with the NaN-preserving
 *     kerna_clamp512_nan, same store order), so v1.28 == v1.27 bit-for-bit on
 *     gdn2 dh 8/12/16/32/48 and gdn1 dh 8/12/32/48/64, and within 2 ULP
 *     (rel L2 <= 7.6e-8) on the reassociated 4-way norm sum of gdn2 dh=64 and
 *     on gdn1 dh=16 (test_v128_fused_pre.c T1).
 * KERNA_GDN_V127=1 restores the frozen v1.27.0 kernel set of the SAME binary
 * (paired A/B toggle).  Per-op/dh adoption is recorded in the worker
 * dispatch below; arms that did not win stay on v1.27. */
#define KERNA_GDN_V128_PRE2(BITS, DH)                                                     \
static inline void kerna_gdn_v128_pre2_##BITS(const float *q, const float *k, const float *v, \
                                              const float *eb, const float *ww, const float *wd, \
                                              float *QA, float *KH, float *BK, float *AA, \
                                              float *WV, float *QK, int t0, int nb, int D, \
                                              int h, float scale) {                       \
    enum { W = (DH) / 16 };                                                               \
    for (int b = 0; b < nb; ++b) {                                                        \
        const size_t row = (size_t)(t0 + b) * D + (size_t)h * (DH);                       \
        __m512 qv[W], kv[W];                                                              \
        float nq = 0.0f, nk = 0.0f;                                                       \
        for (int w = 0; w < W; ++w) {                                                     \
            qv[w] = _mm512_loadu_ps(q + row + w * 16);                                    \
            kv[w] = _mm512_loadu_ps(k + row + w * 16);                                    \
            nq += _mm512_reduce_add_ps(_mm512_mul_ps(qv[w], qv[w]));                      \
            nk += _mm512_reduce_add_ps(_mm512_mul_ps(kv[w], kv[w]));                      \
        }                                                                                 \
        nq = kerna_fsqrt_nan(nq); nk = kerna_fsqrt_nan(nk);                               \
        if (nq < KERNA_GDN_L2_EPS) nq = KERNA_GDN_L2_EPS;                                 \
        if (nk < KERNA_GDN_L2_EPS) nk = KERNA_GDN_L2_EPS;                                 \
        float qs = kerna_rb_fdiv(scale, nq), ks = kerna_rb_fdiv(1.0f, nk), qk = 0.0f;     \
        for (int w = 0; w < W; ++w) {                                                     \
            __m512 qh = _mm512_mul_ps(qv[w], _mm512_set1_ps(qs));                         \
            __m512 kh = _mm512_mul_ps(kv[w], _mm512_set1_ps(ks));                         \
            __m512 vv = _mm512_loadu_ps(v + row + w * 16);                                \
            __m512 bsv = kerna_gdn_v127_sigmoid512(_mm512_loadu_ps(eb + row + w * 16));   \
            __m512 wsv = kerna_gdn_v127_sigmoid512(_mm512_loadu_ps(ww + row + w * 16));   \
            __m512 asv = kerna_gdn_v127_sigmoid512(_mm512_loadu_ps(wd + row + w * 16));   \
            __m512 bk = _mm512_mul_ps(bsv, kh);                                           \
            _mm512_storeu_ps(QA + (size_t)b * (DH) + w * 16, _mm512_mul_ps(qh, asv));     \
            _mm512_storeu_ps(KH + (size_t)b * (DH) + w * 16, kh);                         \
            _mm512_storeu_ps(BK + (size_t)b * (DH) + w * 16, _mm512_mul_ps(bk, asv));     \
            _mm512_storeu_ps(AA + (size_t)b * (DH) + w * 16, asv);                        \
            _mm512_storeu_ps(WV + (size_t)b * (DH) + w * 16, _mm512_mul_ps(wsv, vv));     \
            qk += _mm512_reduce_add_ps(_mm512_mul_ps(qh, kh));                            \
        }                                                                                 \
        QK[b] = qk;                                                                       \
    }                                                                                     \
}

#define KERNA_GDN_V128_PRE1(BITS, DH)                                                     \
static inline void kerna_gdn_v128_pre1_##BITS(const float *q, const float *k, const float *v, \
                                              const float *wb, const float *wa,           \
                                              float *QA, float *KH, float *BK, float *AL, \
                                              float *WV, float *QK, int t0, int nb, int D, \
                                              int h, int H, float scale) {                \
    enum { W = (DH) / 16 };                                                               \
    float al[KERNA_GDN2_MAX_CHUNK], be[KERNA_GDN2_MAX_CHUNK];                             \
    for (int b = 0; b < KERNA_GDN2_MAX_CHUNK; ++b) {                                      \
        if (b < nb) {                                                                     \
            al[b] = wa[(size_t)(t0 + b) * H + h];                                         \
            be[b] = wb[(size_t)(t0 + b) * H + h];                                         \
        } else { al[b] = 0.0f; be[b] = 0.0f; }                                            \
    }                                                                                     \
    _mm512_storeu_ps(al, kerna_gdn_v127_sigmoid512(_mm512_loadu_ps(al)));                 \
    _mm512_storeu_ps(be, kerna_gdn_v127_sigmoid512(_mm512_loadu_ps(be)));                 \
    for (int b = 0; b < nb; ++b) {                                                        \
        const size_t row = (size_t)(t0 + b) * D + (size_t)h * (DH);                       \
        const float alpha = al[b], beta = be[b];                                          \
        const float ba = beta * alpha;                                                    \
        __m512 qv[W], kv[W];                                                              \
        float nq = 0.0f, nk = 0.0f;                                                       \
        for (int w = 0; w < W; ++w) {                                                     \
            qv[w] = _mm512_loadu_ps(q + row + w * 16);                                    \
            kv[w] = _mm512_loadu_ps(k + row + w * 16);                                    \
            nq += _mm512_reduce_add_ps(_mm512_mul_ps(qv[w], qv[w]));                      \
            nk += _mm512_reduce_add_ps(_mm512_mul_ps(kv[w], kv[w]));                      \
        }                                                                                 \
        nq = kerna_fsqrt_nan(nq); nk = kerna_fsqrt_nan(nk);                               \
        if (nq < KERNA_GDN_L2_EPS) nq = KERNA_GDN_L2_EPS;                                 \
        if (nk < KERNA_GDN_L2_EPS) nk = KERNA_GDN_L2_EPS;                                 \
        float qs = kerna_rb_fdiv(scale, nq), ks = kerna_rb_fdiv(1.0f, nk), qk = 0.0f;     \
        for (int w = 0; w < W; ++w) {                                                     \
            __m512 qh = _mm512_mul_ps(qv[w], _mm512_set1_ps(qs));                         \
            __m512 kh = _mm512_mul_ps(kv[w], _mm512_set1_ps(ks));                         \
            __m512 vv = _mm512_loadu_ps(v + row + w * 16);                                \
            _mm512_storeu_ps(QA + (size_t)b * (DH) + w * 16,                              \
                             _mm512_mul_ps(qh, _mm512_set1_ps(alpha)));                   \
            _mm512_storeu_ps(KH + (size_t)b * (DH) + w * 16, kh);                         \
            _mm512_storeu_ps(BK + (size_t)b * (DH) + w * 16,                              \
                             _mm512_mul_ps(kh, _mm512_set1_ps(ba)));                      \
            if (w == 0) AL[b] = alpha; /* v1.33.0: scalar alpha, AA copy removed */       \
            _mm512_storeu_ps(WV + (size_t)b * (DH) + w * 16,                              \
                             _mm512_mul_ps(vv, _mm512_set1_ps(beta)));                    \
            qk += _mm512_reduce_add_ps(_mm512_mul_ps(qh, kh));                            \
        }                                                                                 \
        QK[b] = qk;                                                                       \
    }                                                                                     \
}

KERNA_GDN_V128_PRE2(16, 16)
KERNA_GDN_V128_PRE2(32, 32)
KERNA_GDN_V128_PRE2(48, 48)
KERNA_GDN_V128_PRE2(64, 64)
KERNA_GDN_V128_PRE1(16, 16)
KERNA_GDN_V128_PRE1(32, 32)
KERNA_GDN_V128_PRE1(48, 48)
KERNA_GDN_V128_PRE1(64, 64)


/* v1.33.0: one token of the gdn2 dh=16 kernel (states s0..s15 in scope).
 * TRACK != 0 also folds |o| and |err| into the guard minimum trackers; TRACK
 * is a compile-time constant so the non-suspect fast path carries no extra
 * live registers and is bit-identical to v1.32.0. */
#define KERNA_GDN2_V128_DH16_STEP(TRACK) \
    do { \
            const float *aa = AA + (size_t)b * 16, *bk = BK + (size_t)b * 16; \
            const float *kh = KH + (size_t)b * 16, *qa = QA + (size_t)b * 16; \
            __m512 wv = _mm512_loadu_ps(WV + (size_t)b * 16); \
            __m512 p0 = _mm512_mul_ps(_mm512_set1_ps(bk[0]), s0); \
            __m512 u0 = _mm512_mul_ps(_mm512_set1_ps(qa[0]), s0); \
            __m512 p1 = _mm512_mul_ps(_mm512_set1_ps(bk[1]), s1); \
            __m512 u1 = _mm512_mul_ps(_mm512_set1_ps(qa[1]), s1); \
            __m512 p2 = _mm512_mul_ps(_mm512_set1_ps(bk[2]), s2); \
            __m512 u2 = _mm512_mul_ps(_mm512_set1_ps(qa[2]), s2); \
            __m512 p3 = _mm512_mul_ps(_mm512_set1_ps(bk[3]), s3); \
            __m512 u3 = _mm512_mul_ps(_mm512_set1_ps(qa[3]), s3); \
            p0 = _mm512_fmadd_ps(_mm512_set1_ps(bk[4]), s4, p0); \
            u0 = _mm512_fmadd_ps(_mm512_set1_ps(qa[4]), s4, u0); \
            p1 = _mm512_fmadd_ps(_mm512_set1_ps(bk[5]), s5, p1); \
            u1 = _mm512_fmadd_ps(_mm512_set1_ps(qa[5]), s5, u1); \
            p2 = _mm512_fmadd_ps(_mm512_set1_ps(bk[6]), s6, p2); \
            u2 = _mm512_fmadd_ps(_mm512_set1_ps(qa[6]), s6, u2); \
            p3 = _mm512_fmadd_ps(_mm512_set1_ps(bk[7]), s7, p3); \
            u3 = _mm512_fmadd_ps(_mm512_set1_ps(qa[7]), s7, u3); \
            p0 = _mm512_fmadd_ps(_mm512_set1_ps(bk[8]), s8, p0); \
            u0 = _mm512_fmadd_ps(_mm512_set1_ps(qa[8]), s8, u0); \
            p1 = _mm512_fmadd_ps(_mm512_set1_ps(bk[9]), s9, p1); \
            u1 = _mm512_fmadd_ps(_mm512_set1_ps(qa[9]), s9, u1); \
            p2 = _mm512_fmadd_ps(_mm512_set1_ps(bk[10]), s10, p2); \
            u2 = _mm512_fmadd_ps(_mm512_set1_ps(qa[10]), s10, u2); \
            p3 = _mm512_fmadd_ps(_mm512_set1_ps(bk[11]), s11, p3); \
            u3 = _mm512_fmadd_ps(_mm512_set1_ps(qa[11]), s11, u3); \
            p0 = _mm512_fmadd_ps(_mm512_set1_ps(bk[12]), s12, p0); \
            u0 = _mm512_fmadd_ps(_mm512_set1_ps(qa[12]), s12, u0); \
            p1 = _mm512_fmadd_ps(_mm512_set1_ps(bk[13]), s13, p1); \
            u1 = _mm512_fmadd_ps(_mm512_set1_ps(qa[13]), s13, u1); \
            p2 = _mm512_fmadd_ps(_mm512_set1_ps(bk[14]), s14, p2); \
            u2 = _mm512_fmadd_ps(_mm512_set1_ps(qa[14]), s14, u2); \
            p3 = _mm512_fmadd_ps(_mm512_set1_ps(bk[15]), s15, p3); \
            u3 = _mm512_fmadd_ps(_mm512_set1_ps(qa[15]), s15, u3); \
            __m512 pred = _mm512_add_ps(_mm512_add_ps(p0, p1), _mm512_add_ps(p2, p3)); \
            __m512 oa = _mm512_add_ps(_mm512_add_ps(u0, u1), _mm512_add_ps(u2, u3)); \
            __m512 err = _mm512_sub_ps(wv, pred); \
            __m512 o = _mm512_fmadd_ps(_mm512_set1_ps(QK[b]), err, oa); \
    if (TRACK) { guard_vmin_o = _mm512_min_ps(guard_vmin_o, kerna_gdn_guard_abs512(o)); guard_vmin_e = _mm512_min_ps(guard_vmin_e, kerna_gdn_guard_abs512(err)); } \
            s0 = _mm512_fmadd_ps(_mm512_set1_ps(kh[0]), err, _mm512_mul_ps(s0, _mm512_set1_ps(aa[0]))); \
            s1 = _mm512_fmadd_ps(_mm512_set1_ps(kh[1]), err, _mm512_mul_ps(s1, _mm512_set1_ps(aa[1]))); \
            s2 = _mm512_fmadd_ps(_mm512_set1_ps(kh[2]), err, _mm512_mul_ps(s2, _mm512_set1_ps(aa[2]))); \
            s3 = _mm512_fmadd_ps(_mm512_set1_ps(kh[3]), err, _mm512_mul_ps(s3, _mm512_set1_ps(aa[3]))); \
            s4 = _mm512_fmadd_ps(_mm512_set1_ps(kh[4]), err, _mm512_mul_ps(s4, _mm512_set1_ps(aa[4]))); \
            s5 = _mm512_fmadd_ps(_mm512_set1_ps(kh[5]), err, _mm512_mul_ps(s5, _mm512_set1_ps(aa[5]))); \
            s6 = _mm512_fmadd_ps(_mm512_set1_ps(kh[6]), err, _mm512_mul_ps(s6, _mm512_set1_ps(aa[6]))); \
            s7 = _mm512_fmadd_ps(_mm512_set1_ps(kh[7]), err, _mm512_mul_ps(s7, _mm512_set1_ps(aa[7]))); \
            s8 = _mm512_fmadd_ps(_mm512_set1_ps(kh[8]), err, _mm512_mul_ps(s8, _mm512_set1_ps(aa[8]))); \
            s9 = _mm512_fmadd_ps(_mm512_set1_ps(kh[9]), err, _mm512_mul_ps(s9, _mm512_set1_ps(aa[9]))); \
            s10 = _mm512_fmadd_ps(_mm512_set1_ps(kh[10]), err, _mm512_mul_ps(s10, _mm512_set1_ps(aa[10]))); \
            s11 = _mm512_fmadd_ps(_mm512_set1_ps(kh[11]), err, _mm512_mul_ps(s11, _mm512_set1_ps(aa[11]))); \
            s12 = _mm512_fmadd_ps(_mm512_set1_ps(kh[12]), err, _mm512_mul_ps(s12, _mm512_set1_ps(aa[12]))); \
            s13 = _mm512_fmadd_ps(_mm512_set1_ps(kh[13]), err, _mm512_mul_ps(s13, _mm512_set1_ps(aa[13]))); \
            s14 = _mm512_fmadd_ps(_mm512_set1_ps(kh[14]), err, _mm512_mul_ps(s14, _mm512_set1_ps(aa[14]))); \
            s15 = _mm512_fmadd_ps(_mm512_set1_ps(kh[15]), err, _mm512_mul_ps(s15, _mm512_set1_ps(aa[15]))); \
            float ms = _mm512_reduce_add_ps(_mm512_mul_ps(o, o)) * (1.0f / 16.0f) + KERNA_RMS_EPS; \
            __m512 rv = kerna_gdn2_rsqrt512(_mm512_set1_ps(ms)); \
            _mm512_storeu_ps(out + (size_t)(t0 + b) * D + (size_t)h * 16, _mm512_mul_ps(o, rv)); \
 \
    } while (0)

static KERNA_GDN2_NOINLINE void kerna_gdn2_v128_head16_avx512_tiled(const float *q, const float *k, const float *v,
                                           const float *eb, const float *ww, const float *wd,
                                           float *out, int T, int D, int H, int h, int chunk) {
    const int fmode = kerna_gdn_fp64_mode();
    if (fmode == 2) {
        kerna_gdn_fp64_scan(1, q, k, v, eb, ww, wd, out, T, D, H, 16, h, chunk);
        return;
    }
    const int guard = (fmode == 1 || fmode == 3);
    __m512 guard_vmin_o, guard_vmin_e; /* v1.33.0 guard trackers (TRACK=1 chunks only) */
    __m512 s0, s1, s2, s3, s4, s5, s6, s7, s8, s9, s10, s11, s12, s13, s14, s15;
    s0 = _mm512_setzero_ps(); s1 = _mm512_setzero_ps(); s2 = _mm512_setzero_ps(); s3 = _mm512_setzero_ps();
    s4 = _mm512_setzero_ps(); s5 = _mm512_setzero_ps(); s6 = _mm512_setzero_ps(); s7 = _mm512_setzero_ps();
    s8 = _mm512_setzero_ps(); s9 = _mm512_setzero_ps(); s10 = _mm512_setzero_ps(); s11 = _mm512_setzero_ps();
    s12 = _mm512_setzero_ps(); s13 = _mm512_setzero_ps(); s14 = _mm512_setzero_ps(); s15 = _mm512_setzero_ps();
    float QA[KERNA_GDN2_MAX_CHUNK * 16], KH[KERNA_GDN2_MAX_CHUNK * 16];
    float BK[KERNA_GDN2_MAX_CHUNK * 16], AA[KERNA_GDN2_MAX_CHUNK * 16];
    float WV[KERNA_GDN2_MAX_CHUNK * 16], QK[KERNA_GDN2_MAX_CHUNK];
    for (int t0 = 0; t0 < T; t0 += chunk) {
        int nb = T - t0;
        if (nb > chunk) nb = chunk;
        kerna_gdn_v128_pre2_16(q, k, v, eb, ww, wd, QA, KH, BK, AA, WV, QK, t0, nb, D, h, 0.25f);
        if (!guard) {
            for (int b = 0; b < nb; ++b) { KERNA_GDN2_V128_DH16_STEP(0); }
            continue;
        }
        kerna_gdn_fp64_stat_add(&g_kerna_gdn_fp64_chunks, 1);
        int suspect = 0;
        double gbound = 0.0;
        float *gS0 = NULL;
        {
            __m512 pref = _mm512_set1_ps(1.0f);
            for (int b = 0; b < nb; ++b)
                pref = _mm512_mul_ps(pref, _mm512_loadu_ps(AA + (size_t)b * 16));
            if (_mm512_reduce_min_ps(pref) < KERNA_GDN_GUARD_FLT_MIN) {
                kerna_gdn_fp64_stat_add(&g_kerna_gdn_fp64_flagged, 1);
                __m512 am = kerna_gdn_guard_abs512(s0);
                am = _mm512_max_ps(am, kerna_gdn_guard_abs512(s1));
                am = _mm512_max_ps(am, kerna_gdn_guard_abs512(s2));
                am = _mm512_max_ps(am, kerna_gdn_guard_abs512(s3));
                am = _mm512_max_ps(am, kerna_gdn_guard_abs512(s4));
                am = _mm512_max_ps(am, kerna_gdn_guard_abs512(s5));
                am = _mm512_max_ps(am, kerna_gdn_guard_abs512(s6));
                am = _mm512_max_ps(am, kerna_gdn_guard_abs512(s7));
                am = _mm512_max_ps(am, kerna_gdn_guard_abs512(s8));
                am = _mm512_max_ps(am, kerna_gdn_guard_abs512(s9));
                am = _mm512_max_ps(am, kerna_gdn_guard_abs512(s10));
                am = _mm512_max_ps(am, kerna_gdn_guard_abs512(s11));
                am = _mm512_max_ps(am, kerna_gdn_guard_abs512(s12));
                am = _mm512_max_ps(am, kerna_gdn_guard_abs512(s13));
                am = _mm512_max_ps(am, kerna_gdn_guard_abs512(s14));
                am = _mm512_max_ps(am, kerna_gdn_guard_abs512(s15));
                double M = (double)_mm512_reduce_max_ps(am);
                __m512 vam = _mm512_setzero_ps();
                for (int b = 0; b < nb; ++b)
                    vam = _mm512_max_ps(vam, kerna_gdn_guard_abs512(
                        _mm512_loadu_ps(v + (size_t)(t0 + b) * D + (size_t)h * 16)));
                {
                    double vm = (double)_mm512_reduce_max_ps(vam);
                    if (vm > M) M = vm;
                }
                if (M < 1.0) M = 1.0;
                double amp = 1.0;
                int aff = kerna_gdn_guard_screen512(1, NULL, AA, BK, nb, 16, M, &amp);
                if (aff < nb) {
                    suspect = 1;
                    gbound = (fmode == 3) ? 1.0e308 : KERNA_GDN_GUARD_REL * (M * (double)KERNA_GDN_GUARD_FLT_MIN) * amp;
                    gS0 = kerna_gdn_guard_scratch(2 * (size_t)16 * 16);
                    _mm512_storeu_ps(gS0 + 0 * 16, s0);
                    _mm512_storeu_ps(gS0 + 1 * 16, s1);
                    _mm512_storeu_ps(gS0 + 2 * 16, s2);
                    _mm512_storeu_ps(gS0 + 3 * 16, s3);
                    _mm512_storeu_ps(gS0 + 4 * 16, s4);
                    _mm512_storeu_ps(gS0 + 5 * 16, s5);
                    _mm512_storeu_ps(gS0 + 6 * 16, s6);
                    _mm512_storeu_ps(gS0 + 7 * 16, s7);
                    _mm512_storeu_ps(gS0 + 8 * 16, s8);
                    _mm512_storeu_ps(gS0 + 9 * 16, s9);
                    _mm512_storeu_ps(gS0 + 10 * 16, s10);
                    _mm512_storeu_ps(gS0 + 11 * 16, s11);
                    _mm512_storeu_ps(gS0 + 12 * 16, s12);
                    _mm512_storeu_ps(gS0 + 13 * 16, s13);
                    _mm512_storeu_ps(gS0 + 14 * 16, s14);
                    _mm512_storeu_ps(gS0 + 15 * 16, s15);
                }
            }
        }
        if (!suspect) {
            for (int b = 0; b < nb; ++b) { KERNA_GDN2_V128_DH16_STEP(0); }
            continue;
        }
        guard_vmin_o = _mm512_set1_ps(3.4028234663852886e+38f);
        guard_vmin_e = _mm512_set1_ps(3.4028234663852886e+38f);
        for (int b = 0; b < nb; ++b) { KERNA_GDN2_V128_DH16_STEP(1); }
        {
            double mo = (double)_mm512_reduce_min_ps(guard_vmin_o);
            double me = (double)_mm512_reduce_min_ps(guard_vmin_e);
            if (mo < gbound || me < gbound) {
                float *gSout = gS0 + (size_t)16 * 16;
                kerna_gdn_fp64_chunk(1, q, k, v, eb, ww, wd, gS0, gSout, out, t0, nb, D, H, 16, h);
                    s0 = _mm512_loadu_ps(gSout + 0 * 16);
                    s1 = _mm512_loadu_ps(gSout + 1 * 16);
                    s2 = _mm512_loadu_ps(gSout + 2 * 16);
                    s3 = _mm512_loadu_ps(gSout + 3 * 16);
                    s4 = _mm512_loadu_ps(gSout + 4 * 16);
                    s5 = _mm512_loadu_ps(gSout + 5 * 16);
                    s6 = _mm512_loadu_ps(gSout + 6 * 16);
                    s7 = _mm512_loadu_ps(gSout + 7 * 16);
                    s8 = _mm512_loadu_ps(gSout + 8 * 16);
                    s9 = _mm512_loadu_ps(gSout + 9 * 16);
                    s10 = _mm512_loadu_ps(gSout + 10 * 16);
                    s11 = _mm512_loadu_ps(gSout + 11 * 16);
                    s12 = _mm512_loadu_ps(gSout + 12 * 16);
                    s13 = _mm512_loadu_ps(gSout + 13 * 16);
                    s14 = _mm512_loadu_ps(gSout + 14 * 16);
                    s15 = _mm512_loadu_ps(gSout + 15 * 16);
                kerna_gdn_fp64_stat_add(&g_kerna_gdn_fp64_triggered, 1);
            }
        }
    }
}


/* dh=16: the 16 state rows live in named zmm variables (s0..s15) for the
 * whole T loop; pass A reads S_old for pred (p0..p3) and oA (u0..u3), the
 * update pass applies the decay + rank-1 write in one fmadd per row. */
/* v1.33.0: one token of the gdn1 dh=16 kernel (states s0..s15 in scope;
 * the scalar gate alpha of the token is broadcast once into va). */
#define KERNA_GDN_V128_DH16_STEP(TRACK) \
    do { \
            const float *bk = BK + (size_t)b * 16; \
            const __m512 va = _mm512_set1_ps(AL[b]); \
            const float *kh = KH + (size_t)b * 16, *qa = QA + (size_t)b * 16; \
            __m512 wv = _mm512_loadu_ps(WV + (size_t)b * 16); \
            __m512 p0 = _mm512_mul_ps(_mm512_set1_ps(bk[0]), s0); \
            __m512 u0 = _mm512_mul_ps(_mm512_set1_ps(qa[0]), s0); \
            __m512 p1 = _mm512_mul_ps(_mm512_set1_ps(bk[1]), s1); \
            __m512 u1 = _mm512_mul_ps(_mm512_set1_ps(qa[1]), s1); \
            __m512 p2 = _mm512_mul_ps(_mm512_set1_ps(bk[2]), s2); \
            __m512 u2 = _mm512_mul_ps(_mm512_set1_ps(qa[2]), s2); \
            __m512 p3 = _mm512_mul_ps(_mm512_set1_ps(bk[3]), s3); \
            __m512 u3 = _mm512_mul_ps(_mm512_set1_ps(qa[3]), s3); \
            p0 = _mm512_fmadd_ps(_mm512_set1_ps(bk[4]), s4, p0); \
            u0 = _mm512_fmadd_ps(_mm512_set1_ps(qa[4]), s4, u0); \
            p1 = _mm512_fmadd_ps(_mm512_set1_ps(bk[5]), s5, p1); \
            u1 = _mm512_fmadd_ps(_mm512_set1_ps(qa[5]), s5, u1); \
            p2 = _mm512_fmadd_ps(_mm512_set1_ps(bk[6]), s6, p2); \
            u2 = _mm512_fmadd_ps(_mm512_set1_ps(qa[6]), s6, u2); \
            p3 = _mm512_fmadd_ps(_mm512_set1_ps(bk[7]), s7, p3); \
            u3 = _mm512_fmadd_ps(_mm512_set1_ps(qa[7]), s7, u3); \
            p0 = _mm512_fmadd_ps(_mm512_set1_ps(bk[8]), s8, p0); \
            u0 = _mm512_fmadd_ps(_mm512_set1_ps(qa[8]), s8, u0); \
            p1 = _mm512_fmadd_ps(_mm512_set1_ps(bk[9]), s9, p1); \
            u1 = _mm512_fmadd_ps(_mm512_set1_ps(qa[9]), s9, u1); \
            p2 = _mm512_fmadd_ps(_mm512_set1_ps(bk[10]), s10, p2); \
            u2 = _mm512_fmadd_ps(_mm512_set1_ps(qa[10]), s10, u2); \
            p3 = _mm512_fmadd_ps(_mm512_set1_ps(bk[11]), s11, p3); \
            u3 = _mm512_fmadd_ps(_mm512_set1_ps(qa[11]), s11, u3); \
            p0 = _mm512_fmadd_ps(_mm512_set1_ps(bk[12]), s12, p0); \
            u0 = _mm512_fmadd_ps(_mm512_set1_ps(qa[12]), s12, u0); \
            p1 = _mm512_fmadd_ps(_mm512_set1_ps(bk[13]), s13, p1); \
            u1 = _mm512_fmadd_ps(_mm512_set1_ps(qa[13]), s13, u1); \
            p2 = _mm512_fmadd_ps(_mm512_set1_ps(bk[14]), s14, p2); \
            u2 = _mm512_fmadd_ps(_mm512_set1_ps(qa[14]), s14, u2); \
            p3 = _mm512_fmadd_ps(_mm512_set1_ps(bk[15]), s15, p3); \
            u3 = _mm512_fmadd_ps(_mm512_set1_ps(qa[15]), s15, u3); \
            __m512 pred = _mm512_add_ps(_mm512_add_ps(p0, p1), _mm512_add_ps(p2, p3)); \
            __m512 oa = _mm512_add_ps(_mm512_add_ps(u0, u1), _mm512_add_ps(u2, u3)); \
            __m512 err = _mm512_sub_ps(wv, pred); \
            __m512 o = _mm512_fmadd_ps(_mm512_set1_ps(QK[b]), err, oa); \
    if (TRACK) { guard_vmin_o = _mm512_min_ps(guard_vmin_o, kerna_gdn_guard_abs512(o)); guard_vmin_e = _mm512_min_ps(guard_vmin_e, kerna_gdn_guard_abs512(err)); } \
            s0 = _mm512_fmadd_ps(_mm512_set1_ps(kh[0]), err, _mm512_mul_ps(s0, va)); \
            s1 = _mm512_fmadd_ps(_mm512_set1_ps(kh[1]), err, _mm512_mul_ps(s1, va)); \
            s2 = _mm512_fmadd_ps(_mm512_set1_ps(kh[2]), err, _mm512_mul_ps(s2, va)); \
            s3 = _mm512_fmadd_ps(_mm512_set1_ps(kh[3]), err, _mm512_mul_ps(s3, va)); \
            s4 = _mm512_fmadd_ps(_mm512_set1_ps(kh[4]), err, _mm512_mul_ps(s4, va)); \
            s5 = _mm512_fmadd_ps(_mm512_set1_ps(kh[5]), err, _mm512_mul_ps(s5, va)); \
            s6 = _mm512_fmadd_ps(_mm512_set1_ps(kh[6]), err, _mm512_mul_ps(s6, va)); \
            s7 = _mm512_fmadd_ps(_mm512_set1_ps(kh[7]), err, _mm512_mul_ps(s7, va)); \
            s8 = _mm512_fmadd_ps(_mm512_set1_ps(kh[8]), err, _mm512_mul_ps(s8, va)); \
            s9 = _mm512_fmadd_ps(_mm512_set1_ps(kh[9]), err, _mm512_mul_ps(s9, va)); \
            s10 = _mm512_fmadd_ps(_mm512_set1_ps(kh[10]), err, _mm512_mul_ps(s10, va)); \
            s11 = _mm512_fmadd_ps(_mm512_set1_ps(kh[11]), err, _mm512_mul_ps(s11, va)); \
            s12 = _mm512_fmadd_ps(_mm512_set1_ps(kh[12]), err, _mm512_mul_ps(s12, va)); \
            s13 = _mm512_fmadd_ps(_mm512_set1_ps(kh[13]), err, _mm512_mul_ps(s13, va)); \
            s14 = _mm512_fmadd_ps(_mm512_set1_ps(kh[14]), err, _mm512_mul_ps(s14, va)); \
            s15 = _mm512_fmadd_ps(_mm512_set1_ps(kh[15]), err, _mm512_mul_ps(s15, va)); \
            float ms = _mm512_reduce_add_ps(_mm512_mul_ps(o, o)) * (1.0f / 16.0f) + KERNA_RMS_EPS; \
            __m512 rv = kerna_gdn2_rsqrt512(_mm512_set1_ps(ms)); \
            _mm512_storeu_ps(out + (size_t)(t0 + b) * D + (size_t)h * 16, _mm512_mul_ps(o, rv)); \
 \
    } while (0)

static KERNA_GDN2_NOINLINE void kerna_gdn_v128_head16_avx512_tiled(const float *q, const float *k, const float *v,
                                           const float *wb, const float *wa,
                                           float *out, int T, int D, int H, int h, int chunk,
                                           float *Sio) {
    const int fmode = kerna_gdn_fp64_mode();
    if (fmode == 2) {
        if (!Sio) {
            kerna_gdn_fp64_scan(0, q, k, v, wb, wa, NULL, out, T, D, H, 16, h, chunk);
            return;
        }
        /* Sio path (tree step, T=1): FP64 chunk from the carried state */
        float *gSout = kerna_gdn_guard_scratch((size_t)16 * 16);
        kerna_gdn_fp64_chunk(0, q, k, v, wb, wa, NULL, Sio, gSout, out, 0, T, D, H, 16, h);
        memcpy(Sio, gSout, (size_t)16 * 16 * sizeof(float));
        kerna_gdn_fp64_stat_add(&g_kerna_gdn_fp64_always_chunks, (long long)((T + chunk - 1) / chunk));
        return;
    }
    const int guard = (fmode == 1 || fmode == 3);
    __m512 guard_vmin_o, guard_vmin_e; /* v1.33.0 guard trackers (TRACK=1 chunks only) */
    __m512 s0, s1, s2, s3, s4, s5, s6, s7, s8, s9, s10, s11, s12, s13, s14, s15;
    if (Sio) {
        /* v1.27.0: optional in/out state buffer for a single-node tree step
         * (same code path -> bit-identical to sequential gdn_scan). */
        s0 = _mm512_loadu_ps(Sio + 0 * 16); s1 = _mm512_loadu_ps(Sio + 1 * 16);
        s2 = _mm512_loadu_ps(Sio + 2 * 16); s3 = _mm512_loadu_ps(Sio + 3 * 16);
        s4 = _mm512_loadu_ps(Sio + 4 * 16); s5 = _mm512_loadu_ps(Sio + 5 * 16);
        s6 = _mm512_loadu_ps(Sio + 6 * 16); s7 = _mm512_loadu_ps(Sio + 7 * 16);
        s8 = _mm512_loadu_ps(Sio + 8 * 16); s9 = _mm512_loadu_ps(Sio + 9 * 16);
        s10 = _mm512_loadu_ps(Sio + 10 * 16); s11 = _mm512_loadu_ps(Sio + 11 * 16);
        s12 = _mm512_loadu_ps(Sio + 12 * 16); s13 = _mm512_loadu_ps(Sio + 13 * 16);
        s14 = _mm512_loadu_ps(Sio + 14 * 16); s15 = _mm512_loadu_ps(Sio + 15 * 16);
    } else {
        s0 = _mm512_setzero_ps(); s1 = _mm512_setzero_ps(); s2 = _mm512_setzero_ps(); s3 = _mm512_setzero_ps();
        s4 = _mm512_setzero_ps(); s5 = _mm512_setzero_ps(); s6 = _mm512_setzero_ps(); s7 = _mm512_setzero_ps();
        s8 = _mm512_setzero_ps(); s9 = _mm512_setzero_ps(); s10 = _mm512_setzero_ps(); s11 = _mm512_setzero_ps();
        s12 = _mm512_setzero_ps(); s13 = _mm512_setzero_ps(); s14 = _mm512_setzero_ps(); s15 = _mm512_setzero_ps();
    }
    float QA[KERNA_GDN2_MAX_CHUNK * 16], KH[KERNA_GDN2_MAX_CHUNK * 16];
    float BK[KERNA_GDN2_MAX_CHUNK * 16], AL[KERNA_GDN2_MAX_CHUNK];
    float WV[KERNA_GDN2_MAX_CHUNK * 16], QK[KERNA_GDN2_MAX_CHUNK];
    for (int t0 = 0; t0 < T; t0 += chunk) {
        int nb = T - t0;
        if (nb > chunk) nb = chunk;
        kerna_gdn_v128_pre1_16(q, k, v, wb, wa, QA, KH, BK, AL, WV, QK, t0, nb, D, h, H, 0.25f);
        if (!guard) {
            for (int b = 0; b < nb; ++b) { KERNA_GDN_V128_DH16_STEP(0); }
            continue;
        }
        kerna_gdn_fp64_stat_add(&g_kerna_gdn_fp64_chunks, 1);
        int suspect = 0;
        double gbound = 0.0;
        float *gS0 = NULL;
        {
            double prod = 1.0;
            for (int b = 0; b < nb; ++b) prod *= (double)AL[b];
            if (prod < (double)KERNA_GDN_GUARD_FLT_MIN) {
                kerna_gdn_fp64_stat_add(&g_kerna_gdn_fp64_flagged, 1);
                __m512 am = kerna_gdn_guard_abs512(s0);
                am = _mm512_max_ps(am, kerna_gdn_guard_abs512(s1));
                am = _mm512_max_ps(am, kerna_gdn_guard_abs512(s2));
                am = _mm512_max_ps(am, kerna_gdn_guard_abs512(s3));
                am = _mm512_max_ps(am, kerna_gdn_guard_abs512(s4));
                am = _mm512_max_ps(am, kerna_gdn_guard_abs512(s5));
                am = _mm512_max_ps(am, kerna_gdn_guard_abs512(s6));
                am = _mm512_max_ps(am, kerna_gdn_guard_abs512(s7));
                am = _mm512_max_ps(am, kerna_gdn_guard_abs512(s8));
                am = _mm512_max_ps(am, kerna_gdn_guard_abs512(s9));
                am = _mm512_max_ps(am, kerna_gdn_guard_abs512(s10));
                am = _mm512_max_ps(am, kerna_gdn_guard_abs512(s11));
                am = _mm512_max_ps(am, kerna_gdn_guard_abs512(s12));
                am = _mm512_max_ps(am, kerna_gdn_guard_abs512(s13));
                am = _mm512_max_ps(am, kerna_gdn_guard_abs512(s14));
                am = _mm512_max_ps(am, kerna_gdn_guard_abs512(s15));
                double M = (double)_mm512_reduce_max_ps(am);
                __m512 vam = _mm512_setzero_ps();
                for (int b = 0; b < nb; ++b)
                    vam = _mm512_max_ps(vam, kerna_gdn_guard_abs512(
                        _mm512_loadu_ps(v + (size_t)(t0 + b) * D + (size_t)h * 16)));
                {
                    double vm = (double)_mm512_reduce_max_ps(vam);
                    if (vm > M) M = vm;
                }
                if (M < 1.0) M = 1.0;
                double amp = 1.0;
                int aff = kerna_gdn_guard_screen512(0, AL, NULL, BK, nb, 16, M, &amp);
                if (aff < nb) {
                    suspect = 1;
                    gbound = (fmode == 3) ? 1.0e308 : KERNA_GDN_GUARD_REL * (M * (double)KERNA_GDN_GUARD_FLT_MIN) * amp;
                    gS0 = kerna_gdn_guard_scratch(2 * (size_t)16 * 16);
                    _mm512_storeu_ps(gS0 + 0 * 16, s0);
                    _mm512_storeu_ps(gS0 + 1 * 16, s1);
                    _mm512_storeu_ps(gS0 + 2 * 16, s2);
                    _mm512_storeu_ps(gS0 + 3 * 16, s3);
                    _mm512_storeu_ps(gS0 + 4 * 16, s4);
                    _mm512_storeu_ps(gS0 + 5 * 16, s5);
                    _mm512_storeu_ps(gS0 + 6 * 16, s6);
                    _mm512_storeu_ps(gS0 + 7 * 16, s7);
                    _mm512_storeu_ps(gS0 + 8 * 16, s8);
                    _mm512_storeu_ps(gS0 + 9 * 16, s9);
                    _mm512_storeu_ps(gS0 + 10 * 16, s10);
                    _mm512_storeu_ps(gS0 + 11 * 16, s11);
                    _mm512_storeu_ps(gS0 + 12 * 16, s12);
                    _mm512_storeu_ps(gS0 + 13 * 16, s13);
                    _mm512_storeu_ps(gS0 + 14 * 16, s14);
                    _mm512_storeu_ps(gS0 + 15 * 16, s15);
                }
            }
        }
        if (!suspect) {
            for (int b = 0; b < nb; ++b) { KERNA_GDN_V128_DH16_STEP(0); }
            continue;
        }
        guard_vmin_o = _mm512_set1_ps(3.4028234663852886e+38f);
        guard_vmin_e = _mm512_set1_ps(3.4028234663852886e+38f);
        for (int b = 0; b < nb; ++b) { KERNA_GDN_V128_DH16_STEP(1); }
        {
            double mo = (double)_mm512_reduce_min_ps(guard_vmin_o);
            double me = (double)_mm512_reduce_min_ps(guard_vmin_e);
            if (mo < gbound || me < gbound) {
                float *gSout = gS0 + (size_t)16 * 16;
                kerna_gdn_fp64_chunk(0, q, k, v, wb, wa, NULL, gS0, gSout, out, t0, nb, D, H, 16, h);
                    s0 = _mm512_loadu_ps(gSout + 0 * 16);
                    s1 = _mm512_loadu_ps(gSout + 1 * 16);
                    s2 = _mm512_loadu_ps(gSout + 2 * 16);
                    s3 = _mm512_loadu_ps(gSout + 3 * 16);
                    s4 = _mm512_loadu_ps(gSout + 4 * 16);
                    s5 = _mm512_loadu_ps(gSout + 5 * 16);
                    s6 = _mm512_loadu_ps(gSout + 6 * 16);
                    s7 = _mm512_loadu_ps(gSout + 7 * 16);
                    s8 = _mm512_loadu_ps(gSout + 8 * 16);
                    s9 = _mm512_loadu_ps(gSout + 9 * 16);
                    s10 = _mm512_loadu_ps(gSout + 10 * 16);
                    s11 = _mm512_loadu_ps(gSout + 11 * 16);
                    s12 = _mm512_loadu_ps(gSout + 12 * 16);
                    s13 = _mm512_loadu_ps(gSout + 13 * 16);
                    s14 = _mm512_loadu_ps(gSout + 14 * 16);
                    s15 = _mm512_loadu_ps(gSout + 15 * 16);
                kerna_gdn_fp64_stat_add(&g_kerna_gdn_fp64_triggered, 1);
            }
        }
    }
    if (Sio) {
        _mm512_storeu_ps(Sio + 0 * 16, s0); _mm512_storeu_ps(Sio + 1 * 16, s1);
        _mm512_storeu_ps(Sio + 2 * 16, s2); _mm512_storeu_ps(Sio + 3 * 16, s3);
        _mm512_storeu_ps(Sio + 4 * 16, s4); _mm512_storeu_ps(Sio + 5 * 16, s5);
        _mm512_storeu_ps(Sio + 6 * 16, s6); _mm512_storeu_ps(Sio + 7 * 16, s7);
        _mm512_storeu_ps(Sio + 8 * 16, s8); _mm512_storeu_ps(Sio + 9 * 16, s9);
        _mm512_storeu_ps(Sio + 10 * 16, s10); _mm512_storeu_ps(Sio + 11 * 16, s11);
        _mm512_storeu_ps(Sio + 12 * 16, s12); _mm512_storeu_ps(Sio + 13 * 16, s13);
        _mm512_storeu_ps(Sio + 14 * 16, s14); _mm512_storeu_ps(Sio + 15 * 16, s15);
    }
}


/* Wide heads (dh=32/48/64): W = dh/16 zmm per state row, row-unrolled by 2
 * (2 accumulator sets -> no FMA latency stall at W=2), folded 2-pass state:
 * pass 1 is read-only (pred / oA from S_old), pass 2 does a_i*S_i + khat_i*err. */
/* v1.33.0: KERNA_GDN_ALPHA(i) supplies the per-row decay vector (defined by
 * each kernel: gdn2 = AA[b*DH+i] per-channel gate, gdn1 = AL[b] scalar
 * broadcast).  TRACK != 0 folds |o| and |err| into the guard trackers
 * guard_vmin_o / guard_vmin_e (dead code when TRACK is the constant 0). */
#define KERNA_GDN_V128_WIDE_STEP(DH, W, TRACK)                                                               \
    do {                                                                                   \
        __m512 pA[W], pB[W], rA[W], rB[W];                                                 \
        for (int w = 0; w < W; ++w) {                                                      \
            pA[w] = _mm512_setzero_ps(); pB[w] = _mm512_setzero_ps();                      \
            rA[w] = _mm512_setzero_ps(); rB[w] = _mm512_setzero_ps();                      \
        }                                                                                  \
        for (int i = 0; i < DH; i += 2) {                                                  \
            __m512 b0 = _mm512_set1_ps(BK[(size_t)b * DH + i]);                            \
            __m512 q0 = _mm512_set1_ps(QA[(size_t)b * DH + i]);                            \
            __m512 b1 = _mm512_set1_ps(BK[(size_t)b * DH + i + 1]);                        \
            __m512 q1 = _mm512_set1_ps(QA[(size_t)b * DH + i + 1]);                        \
            const float *s0p = S + (size_t)i * DH;                                         \
            const float *s1p = S + (size_t)(i + 1) * DH;                                   \
            for (int w = 0; w < W; ++w) {                                                  \
                __m512 v0 = _mm512_loadu_ps(s0p + w * 16);                                 \
                __m512 v1 = _mm512_loadu_ps(s1p + w * 16);                                 \
                pA[w] = _mm512_fmadd_ps(b0, v0, pA[w]);                                    \
                rA[w] = _mm512_fmadd_ps(q0, v0, rA[w]);                                    \
                pB[w] = _mm512_fmadd_ps(b1, v1, pB[w]);                                    \
                rB[w] = _mm512_fmadd_ps(q1, v1, rB[w]);                                    \
            }                                                                              \
        }                                                                                  \
        __m512 qkv = _mm512_set1_ps(QK[b]);                                                \
        float ms = 0.0f;                                                                   \
        for (int w = 0; w < W; ++w) {                                                      \
            pA[w] = _mm512_add_ps(pA[w], pB[w]);                                           \
            rA[w] = _mm512_add_ps(rA[w], rB[w]);                                           \
            rB[w] = _mm512_sub_ps(_mm512_loadu_ps(WV + (size_t)b * DH + w * 16), pA[w]);  \
            pB[w] = _mm512_fmadd_ps(qkv, rB[w], rA[w]);                                    \
            ms += _mm512_reduce_add_ps(_mm512_mul_ps(pB[w], pB[w]));                      \
        }                                                                                  \
        if (TRACK) {                                                                       \
            for (int w = 0; w < W; ++w) {                                                  \
                guard_vmin_o = _mm512_min_ps(guard_vmin_o, kerna_gdn_guard_abs512(pB[w])); \
                guard_vmin_e = _mm512_min_ps(guard_vmin_e, kerna_gdn_guard_abs512(rB[w])); \
            }                                                                              \
        }                                                                                  \
        ms = ms / (float)DH + KERNA_RMS_EPS;                                               \
        __m512 rv = kerna_gdn2_rsqrt512(_mm512_set1_ps(ms));                               \
        for (int w = 0; w < W; ++w)                                                        \
            _mm512_storeu_ps(out + (size_t)(t0 + b) * D + (size_t)h * DH + w * 16,        \
                             _mm512_mul_ps(pB[w], rv));                                    \
        for (int i = 0; i < DH; ++i) {                                                     \
            __m512 ai = KERNA_GDN_ALPHA(i);                                                \
            __m512 ki = _mm512_set1_ps(KH[(size_t)b * DH + i]);                            \
            float *srow = S + (size_t)i * DH;                                              \
            for (int w = 0; w < W; ++w)                                                    \
                _mm512_storeu_ps(srow + w * 16,                                           \
                    _mm512_fmadd_ps(ki, rB[w], _mm512_mul_ps(_mm512_loadu_ps(srow + w * 16), ai))); \
        }                                                                                  \
    } while (0)

#define KERNA_GDN_ALPHA(i) _mm512_set1_ps(AA[(size_t)b * 32 + (i)])
static KERNA_GDN2_NOINLINE void kerna_gdn2_v128_head32_avx512_tiled(const float *q, const float *k, const float *v,
                                           const float *eb, const float *ww, const float *wd,
                                           float *out, int T, int D, int H, int h, int chunk) {
    const int fmode = kerna_gdn_fp64_mode();
    if (fmode == 2) {
        kerna_gdn_fp64_scan(1, q, k, v, eb, ww, wd, out, T, D, H, 32, h, chunk);
        return;
    }
    const int guard = (fmode == 1 || fmode == 3);
    float S[32 * 32];
    float QA[KERNA_GDN2_MAX_CHUNK * 32], KH[KERNA_GDN2_MAX_CHUNK * 32];
    float BK[KERNA_GDN2_MAX_CHUNK * 32], AA[KERNA_GDN2_MAX_CHUNK * 32];
    float WV[KERNA_GDN2_MAX_CHUNK * 32], QK[KERNA_GDN2_MAX_CHUNK];
    memset(S, 0, sizeof(S));
    __m512 guard_vmin_o, guard_vmin_e; /* v1.33.0 guard trackers (TRACK=1 chunks only) */
    const float scale = 1.0f / sqrtf(32.0f);
    for (int t0 = 0; t0 < T; t0 += chunk) {
        int nb = T - t0 < chunk ? T - t0 : chunk;
        kerna_gdn_v128_pre2_32(q, k, v, eb, ww, wd, QA, KH, BK, AA, WV, QK, t0, nb, D, h, scale);
        if (guard) {
            kerna_gdn_fp64_stat_add(&g_kerna_gdn_fp64_chunks, 1);
            __m512 pref = _mm512_set1_ps(1.0f);
            for (int b = 0; b < nb; ++b) {
                const float *arow = AA + (size_t)b * 32;
                for (int w = 0; w < 2; ++w)
                    pref = _mm512_mul_ps(pref, _mm512_loadu_ps(arow + w * 16));
            }
            if (_mm512_reduce_min_ps(pref) < KERNA_GDN_GUARD_FLT_MIN) {
                kerna_gdn_fp64_stat_add(&g_kerna_gdn_fp64_flagged, 1);
                double M = kerna_gdn_guard_maxabs(S, 32 * 32);
                for (int b = 0; b < nb; ++b) {
                    double vm = kerna_gdn_guard_maxabs(v + (size_t)(t0 + b) * D + (size_t)h * 32, 32);
                    if (vm > M) M = vm;
                }
                if (M < 1.0) M = 1.0;
                double amp = 1.0;
                int aff = kerna_gdn_guard_screen512(1, NULL, AA, BK, nb, 32, M, &amp);
                if (aff < nb) {
                    double gbound = (fmode == 3) ? 1.0e308 : KERNA_GDN_GUARD_REL * (M * (double)KERNA_GDN_GUARD_FLT_MIN) * amp;
                    float *gS0 = kerna_gdn_guard_scratch((size_t)32 * 32);
                    memcpy(gS0, S, (size_t)32 * 32 * sizeof(float));
                    guard_vmin_o = _mm512_set1_ps(3.4028234663852886e+38f);
                    guard_vmin_e = _mm512_set1_ps(3.4028234663852886e+38f);
                    for (int b = 0; b < nb; ++b) {
                        KERNA_GDN_V128_WIDE_STEP(32, 2, 1);
                    }
                    if ((double)_mm512_reduce_min_ps(guard_vmin_o) < gbound ||
                        (double)_mm512_reduce_min_ps(guard_vmin_e) < gbound) {
                        kerna_gdn_fp64_chunk(1, q, k, v, eb, ww, wd, gS0, S, out, t0, nb, D, H, 32, h);
                        kerna_gdn_fp64_stat_add(&g_kerna_gdn_fp64_triggered, 1);
                    }
                    continue;
                }
            }
        }
        for (int b = 0; b < nb; ++b) {
            KERNA_GDN_V128_WIDE_STEP(32, 2, 0);
        }
    }
}
#undef KERNA_GDN_ALPHA

#define KERNA_GDN_ALPHA(i) _mm512_set1_ps(AA[(size_t)b * 48 + (i)])
static KERNA_GDN2_NOINLINE void kerna_gdn2_v128_head48_avx512_tiled(const float *q, const float *k, const float *v,
                                           const float *eb, const float *ww, const float *wd,
                                           float *out, int T, int D, int H, int h, int chunk) {
    const int fmode = kerna_gdn_fp64_mode();
    if (fmode == 2) {
        kerna_gdn_fp64_scan(1, q, k, v, eb, ww, wd, out, T, D, H, 48, h, chunk);
        return;
    }
    const int guard = (fmode == 1 || fmode == 3);
    float S[48 * 48];
    float QA[KERNA_GDN_WIDE_MAX_CHUNK * 48], KH[KERNA_GDN_WIDE_MAX_CHUNK * 48];
    float BK[KERNA_GDN_WIDE_MAX_CHUNK * 48], AA[KERNA_GDN_WIDE_MAX_CHUNK * 48];
    float WV[KERNA_GDN_WIDE_MAX_CHUNK * 48], QK[KERNA_GDN_WIDE_MAX_CHUNK];
    memset(S, 0, sizeof(S));
    __m512 guard_vmin_o, guard_vmin_e; /* v1.33.0 guard trackers (TRACK=1 chunks only) */
    const float scale = 1.0f / sqrtf(48.0f);
    for (int t0 = 0; t0 < T; t0 += chunk) {
        int nb = T - t0 < chunk ? T - t0 : chunk;
        kerna_gdn_v128_pre2_48(q, k, v, eb, ww, wd, QA, KH, BK, AA, WV, QK, t0, nb, D, h, scale);
        if (guard) {
            kerna_gdn_fp64_stat_add(&g_kerna_gdn_fp64_chunks, 1);
            __m512 pref = _mm512_set1_ps(1.0f);
            for (int b = 0; b < nb; ++b) {
                const float *arow = AA + (size_t)b * 48;
                for (int w = 0; w < 3; ++w)
                    pref = _mm512_mul_ps(pref, _mm512_loadu_ps(arow + w * 16));
            }
            if (_mm512_reduce_min_ps(pref) < KERNA_GDN_GUARD_FLT_MIN) {
                kerna_gdn_fp64_stat_add(&g_kerna_gdn_fp64_flagged, 1);
                double M = kerna_gdn_guard_maxabs(S, 48 * 48);
                for (int b = 0; b < nb; ++b) {
                    double vm = kerna_gdn_guard_maxabs(v + (size_t)(t0 + b) * D + (size_t)h * 48, 48);
                    if (vm > M) M = vm;
                }
                if (M < 1.0) M = 1.0;
                double amp = 1.0;
                int aff = kerna_gdn_guard_screen512(1, NULL, AA, BK, nb, 48, M, &amp);
                if (aff < nb) {
                    double gbound = (fmode == 3) ? 1.0e308 : KERNA_GDN_GUARD_REL * (M * (double)KERNA_GDN_GUARD_FLT_MIN) * amp;
                    float *gS0 = kerna_gdn_guard_scratch((size_t)48 * 48);
                    memcpy(gS0, S, (size_t)48 * 48 * sizeof(float));
                    guard_vmin_o = _mm512_set1_ps(3.4028234663852886e+38f);
                    guard_vmin_e = _mm512_set1_ps(3.4028234663852886e+38f);
                    for (int b = 0; b < nb; ++b) {
                        KERNA_GDN_V128_WIDE_STEP(48, 3, 1);
                    }
                    if ((double)_mm512_reduce_min_ps(guard_vmin_o) < gbound ||
                        (double)_mm512_reduce_min_ps(guard_vmin_e) < gbound) {
                        kerna_gdn_fp64_chunk(1, q, k, v, eb, ww, wd, gS0, S, out, t0, nb, D, H, 48, h);
                        kerna_gdn_fp64_stat_add(&g_kerna_gdn_fp64_triggered, 1);
                    }
                    continue;
                }
            }
        }
        for (int b = 0; b < nb; ++b) {
            KERNA_GDN_V128_WIDE_STEP(48, 3, 0);
        }
    }
}
#undef KERNA_GDN_ALPHA

#define KERNA_GDN_ALPHA(i) _mm512_set1_ps(AA[(size_t)b * 64 + (i)])
static KERNA_GDN2_NOINLINE void kerna_gdn2_v128_head64_avx512_tiled(const float *q, const float *k, const float *v,
                                           const float *eb, const float *ww, const float *wd,
                                           float *out, int T, int D, int H, int h, int chunk) {
    const int fmode = kerna_gdn_fp64_mode();
    if (fmode == 2) {
        kerna_gdn_fp64_scan(1, q, k, v, eb, ww, wd, out, T, D, H, 64, h, chunk);
        return;
    }
    const int guard = (fmode == 1 || fmode == 3);
    float S[64 * 64];
    float QA[KERNA_GDN_WIDE_MAX_CHUNK * 64], KH[KERNA_GDN_WIDE_MAX_CHUNK * 64];
    float BK[KERNA_GDN_WIDE_MAX_CHUNK * 64], AA[KERNA_GDN_WIDE_MAX_CHUNK * 64];
    float WV[KERNA_GDN_WIDE_MAX_CHUNK * 64], QK[KERNA_GDN_WIDE_MAX_CHUNK];
    memset(S, 0, sizeof(S));
    __m512 guard_vmin_o, guard_vmin_e; /* v1.33.0 guard trackers (TRACK=1 chunks only) */
    const float scale = 1.0f / sqrtf(64.0f);
    for (int t0 = 0; t0 < T; t0 += chunk) {
        int nb = T - t0 < chunk ? T - t0 : chunk;
        kerna_gdn_v128_pre2_64(q, k, v, eb, ww, wd, QA, KH, BK, AA, WV, QK, t0, nb, D, h, scale);
        if (guard) {
            kerna_gdn_fp64_stat_add(&g_kerna_gdn_fp64_chunks, 1);
            __m512 pref = _mm512_set1_ps(1.0f);
            for (int b = 0; b < nb; ++b) {
                const float *arow = AA + (size_t)b * 64;
                for (int w = 0; w < 4; ++w)
                    pref = _mm512_mul_ps(pref, _mm512_loadu_ps(arow + w * 16));
            }
            if (_mm512_reduce_min_ps(pref) < KERNA_GDN_GUARD_FLT_MIN) {
                kerna_gdn_fp64_stat_add(&g_kerna_gdn_fp64_flagged, 1);
                double M = kerna_gdn_guard_maxabs(S, 64 * 64);
                for (int b = 0; b < nb; ++b) {
                    double vm = kerna_gdn_guard_maxabs(v + (size_t)(t0 + b) * D + (size_t)h * 64, 64);
                    if (vm > M) M = vm;
                }
                if (M < 1.0) M = 1.0;
                double amp = 1.0;
                int aff = kerna_gdn_guard_screen512(1, NULL, AA, BK, nb, 64, M, &amp);
                if (aff < nb) {
                    double gbound = (fmode == 3) ? 1.0e308 : KERNA_GDN_GUARD_REL * (M * (double)KERNA_GDN_GUARD_FLT_MIN) * amp;
                    float *gS0 = kerna_gdn_guard_scratch((size_t)64 * 64);
                    memcpy(gS0, S, (size_t)64 * 64 * sizeof(float));
                    guard_vmin_o = _mm512_set1_ps(3.4028234663852886e+38f);
                    guard_vmin_e = _mm512_set1_ps(3.4028234663852886e+38f);
                    for (int b = 0; b < nb; ++b) {
                        KERNA_GDN_V128_WIDE_STEP(64, 4, 1);
                    }
                    if ((double)_mm512_reduce_min_ps(guard_vmin_o) < gbound ||
                        (double)_mm512_reduce_min_ps(guard_vmin_e) < gbound) {
                        kerna_gdn_fp64_chunk(1, q, k, v, eb, ww, wd, gS0, S, out, t0, nb, D, H, 64, h);
                        kerna_gdn_fp64_stat_add(&g_kerna_gdn_fp64_triggered, 1);
                    }
                    continue;
                }
            }
        }
        for (int b = 0; b < nb; ++b) {
            KERNA_GDN_V128_WIDE_STEP(64, 4, 0);
        }
    }
}
#undef KERNA_GDN_ALPHA

#endif

/* v1.27.0 generic scalar token step (dh not a multiple of 16, dh <= 64, or
 * KERNA_SIMD=scalar): decay-folded 2-pass, row-major (the v1.26 gdn_scan
 * scalar path was 4-pass with column-strided pred / readout). */
/* v1.27.0 generic scalar token step (dh not a multiple of 16, dh <= 64, or
 * KERNA_SIMD=scalar): decay-folded 2-pass, row-major (the v1.26 gdn_scan
 * scalar path was 4-pass with column-strided pred / readout).
 * v1.33.0: the scalar gate alpha is one float (the dh-wide AA broadcast
 * buffer is gone); _track also folds min|o| / min|err| into the guard. */
/* v1.27.0 generic scalar token step (dh not a multiple of 16, dh <= 64, or
 * KERNA_SIMD=scalar): decay-folded 2-pass, row-major (the v1.26 gdn_scan
 * scalar path was 4-pass with column-strided pred / readout).
 * v1.33.0: the scalar gate alpha is one float (the dh-wide AA broadcast
 * buffer is gone); min_o/min_e (non-NULL in an underflow-flagged chunk) fold
 * min|o| / min|err| into the guard.  One compiled body for both modes keeps
 * the flagged-chunk result bit-identical to the plain path. */
static void kerna_gdn_v127_step_scalar(float *S, float *out, int dh,
                                       const float *qa, const float *kh, const float *bk,
                                       float alpha, const float *wv, float qk,
                                       double *min_o, double *min_e) {
    float pred[KERNA_GDN2_MAX_DH], oa[KERNA_GDN2_MAX_DH], err[KERNA_GDN2_MAX_DH];
    for (int j = 0; j < dh; ++j) { pred[j] = 0.0f; oa[j] = 0.0f; }
    for (int i = 0; i < dh; ++i) {
        const float bi = bk[i], qi = qa[i];
        const float *srow = S + (size_t)i * dh;
        for (int j = 0; j < dh; ++j) {
            const float sv = srow[j];
            pred[j] += bi * sv;
            oa[j] += qi * sv;
        }
    }
    float ms = 0.0f;
    for (int j = 0; j < dh; ++j) {
        const float ej = wv[j] - pred[j];
        err[j] = ej;
        oa[j] = oa[j] + qk * ej;
        ms += oa[j] * oa[j];
        if (min_o) {
            double ao = fabs((double)oa[j]), ae = fabs((double)ej);
            if (ao < *min_o) *min_o = ao;
            if (ae < *min_e) *min_e = ae;
        }
    }
    ms = ms / (float)dh + KERNA_RMS_EPS;
    const float r = 1.0f / sqrtf(ms);
    for (int j = 0; j < dh; ++j) out[j] = oa[j] * r;
    for (int i = 0; i < dh; ++i) {
        const float ai = alpha, ki = kh[i];
        float *srow = S + (size_t)i * dh;
        for (int j = 0; j < dh; ++j) srow[j] = ai * srow[j] + ki * err[j];
    }
}

static void kerna_gdn_v127_step_scalar_track(float *S, float *out, int dh,
                                             const float *qa, const float *kh, const float *bk,
                                             float alpha, const float *wv, float qk,
                                             double *min_o, double *min_e) {
    float pred[KERNA_GDN2_MAX_DH], oa[KERNA_GDN2_MAX_DH], err[KERNA_GDN2_MAX_DH];
    for (int j = 0; j < dh; ++j) { pred[j] = 0.0f; oa[j] = 0.0f; }
    for (int i = 0; i < dh; ++i) {
        const float bi = bk[i], qi = qa[i];
        const float *srow = S + (size_t)i * dh;
        for (int j = 0; j < dh; ++j) {
            const float sv = srow[j];
            pred[j] += bi * sv;
            oa[j] += qi * sv;
        }
    }
    float ms = 0.0f;
    for (int j = 0; j < dh; ++j) {
        const float ej = wv[j] - pred[j];
        err[j] = ej;
        oa[j] = oa[j] + qk * ej;
        ms += oa[j] * oa[j];
        double ao = fabs((double)oa[j]), ae = fabs((double)ej);
        if (ao < *min_o) *min_o = ao;
        if (ae < *min_e) *min_e = ae;
    }
    ms = ms / (float)dh + KERNA_RMS_EPS;
    const float r = 1.0f / sqrtf(ms);
    for (int j = 0; j < dh; ++j) out[j] = oa[j] * r;
    for (int i = 0; i < dh; ++i) {
        const float ai = alpha, ki = kh[i];
        float *srow = S + (size_t)i * dh;
        for (int j = 0; j < dh; ++j) srow[j] = ai * srow[j] + ki * err[j];
    }
}

static KERNA_GDN2_NOINLINE void kerna_gdn_v127_head_scalar_tiled(const float *q, const float *k,
                                         const float *v, const float *wb, const float *wa,
                                         float *out, int T, int D, int H, int dh, int h, int chunk,
                                         float *Sio) {
    const int fmode = kerna_gdn_fp64_mode();
    if (fmode == 2) {
        if (!Sio) {
            kerna_gdn_fp64_scan(0, q, k, v, wb, wa, NULL, out, T, D, H, dh, h, chunk);
            return;
        }
        float *gS0 = kerna_gdn_guard_scratch((size_t)dh * dh);
        kerna_gdn_fp64_chunk(0, q, k, v, wb, wa, NULL, Sio, gS0, out, 0, T, D, H, dh, h);
        memcpy(Sio, gS0, (size_t)dh * dh * sizeof(float));
        kerna_gdn_fp64_stat_add(&g_kerna_gdn_fp64_always_chunks, (long long)((T + chunk - 1) / chunk));
        return;
    }
    const int guard = (fmode == 1 || fmode == 3);
    float S[KERNA_GDN2_MAX_DH * KERNA_GDN2_MAX_DH];
    float QA[KERNA_GDN2_MAX_CHUNK * KERNA_GDN2_MAX_DH], KH[KERNA_GDN2_MAX_CHUNK * KERNA_GDN2_MAX_DH];
    float BK[KERNA_GDN2_MAX_CHUNK * KERNA_GDN2_MAX_DH], AL[KERNA_GDN2_MAX_CHUNK];
    float WV[KERNA_GDN2_MAX_CHUNK * KERNA_GDN2_MAX_DH], QK[KERNA_GDN2_MAX_CHUNK];
    if (dh > KERNA_GDN2_MAX_DH)
        kerna_fatal("gdn_scan: head dim too large (dh <= 64 required)");
    if (Sio) memcpy(S, Sio, (size_t)(dh * dh) * sizeof(float));
    else memset(S, 0, (size_t)(dh * dh) * sizeof(float));
    const float scale = 1.0f / sqrtf((float)dh);
    for (int t0 = 0; t0 < T; t0 += chunk) {
        int nb = T - t0;
        if (nb > chunk) nb = chunk;
        for (int b = 0; b < nb; ++b) {
            const size_t row = (size_t)(t0 + b) * D + (size_t)h * dh;
            const float *qr = q + row, *kr = k + row, *vr = v + row;
            float *qa = QA + (size_t)b * dh, *kh = KH + (size_t)b * dh;
            float *bk = BK + (size_t)b * dh, *wv = WV + (size_t)b * dh;
            const float alpha = kerna_gdn2_sigmoidf(wa[(size_t)(t0 + b) * H + h]);
            const float beta = kerna_gdn2_sigmoidf(wb[(size_t)(t0 + b) * H + h]);
            const float ba = beta * alpha;
            AL[b] = alpha; /* v1.33.0: scalar alpha per token (no dh-wide AA copy) */
            float nq = 0.0f, nk = 0.0f;
            for (int i = 0; i < dh; ++i) { nq += qr[i] * qr[i]; nk += kr[i] * kr[i]; }
            nq = sqrtf(nq); nk = sqrtf(nk);
            if (nq < KERNA_GDN_L2_EPS) nq = KERNA_GDN_L2_EPS;
            if (nk < KERNA_GDN_L2_EPS) nk = KERNA_GDN_L2_EPS;
            const float qs = scale / nq, ks = 1.0f / nk;
            float qk = 0.0f;
            for (int i = 0; i < dh; ++i) {
                const float qi = qr[i] * qs, ki = kr[i] * ks;
                kh[i] = ki;
                qa[i] = qi * alpha;
                bk[i] = ki * ba;
                qk += qi * ki;
            }
            for (int j = 0; j < dh; ++j) wv[j] = beta * vr[j];
            QK[b] = qk;
        }
        int suspect = 0;
        double gbound = 0.0, mo = 1.0e300, me = 1.0e300;
        float *gS0 = NULL;
        if (guard) {
            kerna_gdn_fp64_stat_add(&g_kerna_gdn_fp64_chunks, 1);
            double prod = 1.0;
            for (int b = 0; b < nb; ++b) prod *= (double)AL[b];
            if (prod < (double)KERNA_GDN_GUARD_FLT_MIN) {
                kerna_gdn_fp64_stat_add(&g_kerna_gdn_fp64_flagged, 1);
                double M = kerna_gdn_guard_maxabs(S, dh * dh);
                for (int b = 0; b < nb; ++b) {
                    double vm = kerna_gdn_guard_maxabs(v + (size_t)(t0 + b) * D + (size_t)h * dh, dh);
                    if (vm > M) M = vm;
                }
                if (M < 1.0) M = 1.0;
                double amp = 1.0;
                int aff = kerna_gdn_guard_screen(0, AL, NULL, BK, nb, dh, M, &amp);
                if (aff < nb) {
                    suspect = 1;
                    gbound = (fmode == 3) ? 1.0e308 : KERNA_GDN_GUARD_REL * (M * (double)KERNA_GDN_GUARD_FLT_MIN) * amp;
                    gS0 = kerna_gdn_guard_scratch((size_t)dh * dh);
                    memcpy(gS0, S, (size_t)dh * dh * sizeof(float));
                }
            }
        }
        for (int b = 0; b < nb; ++b) {
            kerna_gdn_v127_step_scalar(S, out + (size_t)(t0 + b) * D + (size_t)h * dh, dh,
                QA + (size_t)b * dh, KH + (size_t)b * dh, BK + (size_t)b * dh,
                AL[b], WV + (size_t)b * dh, QK[b],
                suspect ? &mo : NULL, suspect ? &me : NULL);
        }
        if (suspect && (mo < gbound || me < gbound)) {
            kerna_gdn_fp64_chunk(0, q, k, v, wb, wa, NULL, gS0, S, out, t0, nb, D, H, dh, h);
            kerna_gdn_fp64_stat_add(&g_kerna_gdn_fp64_triggered, 1);
        }
    }
    if (Sio) memcpy(Sio, S, (size_t)(dh * dh) * sizeof(float));
}

/* ========================================================================= */
/* v1.34.0: Context-First DeltaNet scan (cfdn_scan) — vector-first update     */
/* ========================================================================= */
/*
 * Clean-room C11 (idea only, zero external code copied) of Context-First
 * DeltaNet (CFDN), discovered by an autonomous AI research team and reported
 * in "Building AI Research Teams for Autonomous Discovery of Linear Attention
 * Architectures" (arXiv:2610.28887, Appendix D.1, CC BY 4.0):
 *
 *   cfdn_scan(q, k, v, eb, ww, wd, theta, u, H) -> [T, H*dh]
 *     q,k,v      : [T, D]  raw q/k (per-head L2-normalised inside), v value
 *     eb,ww,wd   : [T, D]  channel-wise erase / write / decay gate logits
 *                          (same conventions as gdn2_scan: b, w, a = sigmoid)
 *     theta      : [H, 1]  per-head origin weight logit (theta_h)
 *     u          : [H, dh] per-head raw origin vector (u_h)
 *     H          : head count literal, D = H*dh, dh <= 64
 *     out        : [T, D]  per-head RMSNorm (eps 1e-6) of the raw readout
 *
 * CFDN augments GDN2's recurrent matrix memory S (dh x dh) with ONE shared
 * recurrent context vector m (dh).  Per token and head (paper eqs. 4-10):
 *
 *   rho = sigmoid(theta)/8,  s = sqrt(1-rho),  c = sqrt(rho)
 *   mu  = u / (8 * sqrt(1 + ||u||^2))                     (learned origin)
 *   beta = mean_i b_i,   kappa = 1 + (1-rho)(||mu||^2 - 2 k^T mu)
 *   addr = s (k - mu),   e = b .* addr                    (write/erase addr)
 *   Sbar = diag(a) S_{t-1}
 *   delta = w.*v - (Sbar^T e + c beta m_{t-1})            (joint prediction)
 *   m_t   = m_{t-1} + (c/kappa) delta                     <-- VECTOR FIRST
 *   delta_rem = w.*v - Sbar^T e - c beta m_t
 *   S_t   = Sbar + (addr/kappa) delta_rem^T               <-- MATRIX fits the
 *                                                             remaining error
 *   o_raw = (s S_t^T (q - mu) + c m_t) / sqrt(dk)
 *
 * With mu = 0 and rho -> 0 (theta -> -inf) the recurrence collapses exactly
 * to gdn2_scan (c = 0, s = 1, kappa = 1), which is the parity fixture.
 *
 * Kernel algebra (same 2-pass decay-folded schedule as the v1.27/v1.28 GDN
 * kernels, zero extra state bytes):
 *   pass 1 (reads S_old): pred = sum_i (e_i a_i) S_old_i          [BK = e.*a]
 *                         oA   = sum_i (s a_i (q-mu)_i) S_old_i  [QR]
 *   delta = wv - pred - c beta m_prev
 *   m_t   = m_prev + (c/kappa) delta
 *   drem  = (1 - c^2 beta / kappa) delta          (paper eq. 6, exact)
 *   o     = ( oA + s (addr.(q-mu))/kappa drem + c m_t ) / sqrt(dh)
 *   pass 2 (updates S): S_i = a_i S_old_i + (addr_i/kappa) drem
 *
 * v1.35.0 changes (this release — all inside runtime/kerna.h):
 *   1) dh-specialised inline fused precompute (v1.28 approach): the v1.34
 *      generic out-of-line precompute forced the dh=16 kernel to spill all
 *      16 state zmm + m around every chunk call and pushed 16 stack args
 *      per chunk; the v1.35 static inline per-DH precompute keeps q/k in
 *      registers (single pass), stores the scalar-independent buffers
 *      (BK/QR/AA/WV) immediately, holds only addr for the final UPD scale,
 *      and packs the three per-token reductions (beta, km, aqd) through
 *      kerna_cfdn_hsum3_512 (one packed horizontal sum) plus the two norm
 *      sums through kerna_cfdn_hsum2_512.
 *   2) v1.33-style FP64 underflow error-bound guard (KERNA_GDN_FP64 env is
 *      shared: auto = FP32 + bound guard, 0 = pure FP32, eager = FP64 for
 *      every underflow-flagged chunk, 1 = whole scan in FP64).  The chunk
 *      prefix decay product min(min_i a_i) < FLT_MIN flags a chunk; the
 *      cfdn bound screens the affected suffix and amplifies the error
 *      through the cfdn coupling  factor_b = 1 + ||bk_b||_1 (||upd_b||_1 fr
 *      + cinv) + ||upd_b||_1 fr cb + cinv cb; the flagged chunk's min|o| /
 *      min|delta| are tracked and the chunk is recomputed in FP64 from the
 *      saved (S0, m0) when below the bound.  Stats reuse the v1.33
 *      kerna_gdn_fp64_reset_stats / kerna_gdn_fp64_stat API.
 *   3) @grad backward kernel kerna_grad_cfdn_scan (static reverse-mode AD,
 *      all eight tensor inputs dq, dk, dv, deb, dww, dwd, dtheta, du);
 *      scalar double-precision reverse sweep over a double forward
 *      recompute, so the compiler's v1.34 inference-only restriction is
 *      removed.
 */
#define KERNA_CFDN_CH16 16
#define KERNA_CFDN_CHWIDE KERNA_GDN_WIDE_MAX_CHUNK

static int kerna_cfdn_chunk(int dh) {
    return (dh <= 32) ? KERNA_CFDN_CH16 : KERNA_CFDN_CHWIDE;
}

/* per-head CFDN parameters from theta_h and u_h (scalar, shared by both paths) */
static void kerna_cfdn_head_params(const float *theta, const float *u, int h, int dh,
                                   float *mu, float *rho_out, float *sr_out,
                                   float *cs_out, float *mu2_out) {
    float rho = kerna_gdn2_sigmoidf(theta[h]) * 0.125f;
    float uu = 0.0f;
    for (int i = 0; i < dh; ++i) {
        float ui = u[(size_t)h * dh + i];
        uu += ui * ui;
    }
    float un = 8.0f * sqrtf(1.0f + uu);
    float inv = 1.0f / un;
    float mu2 = 0.0f;
    for (int i = 0; i < dh; ++i) {
        float mi = u[(size_t)h * dh + i] * inv;
        mu[i] = mi;
        mu2 += mi * mi;
    }
    *rho_out = rho;
    *sr_out = sqrtf(1.0f - rho);
    *cs_out = sqrtf(rho);
    *mu2_out = mu2;
}

/* ---- v1.35 FP64 guard support (shared KERNA_GDN_FP64 env + stats) --------- */
/* double-precision per-head parameters (same formulas as the FP32 params) */
static void kerna_cfdn_dparams(float theta_h, const float *u_h, int dh, double *mu,
                               double *rho_out, double *sr_out, double *cs_out,
                               double *mu2_out) {
    /* v1.35.0: the FP32 kernels' sigmoid clamps its argument to +-88 in
     * exp (kerna_gdn_v127_exp512 / kerna_gdn2_expf); theta enters through
     * sqrt(sigmoid(theta)/8) = cs, so a clamped theta beyond |theta|>88 must
     * be clamped here too (otherwise theta=-100 gives cs 2.7e-20 in FP32 vs
     * 6.8e-23 in FP64 and the FP64 fallback would change model constants
     * instead of just restoring precision). */
    double th = (double)theta_h;
    if (th > 88.0) th = 88.0;
    if (th < -88.0) th = -88.0;
    double rho = kerna_gdn_dsig(th) * 0.125;
    double uu = 0.0;
    for (int i = 0; i < dh; ++i) {
        double ui = (double)u_h[i];
        uu += ui * ui;
    }
    double un = 8.0 * sqrt(1.0 + uu);
    double mu2 = 0.0;
    for (int i = 0; i < dh; ++i) {
        double mi = (double)u_h[i] / un;
        mu[i] = mi;
        mu2 += mi * mi;
    }
    *rho_out = rho;
    *sr_out = sqrt(1.0 - rho);
    *cs_out = sqrt(rho);
    *mu2_out = mu2;
}

/* Whole-sequence (or chunk, when t1-t0 < T) double CFDN recurrence for one
 * head.  vec: 18*dh doubles scratch.  State in/out: Sd [dh*dh], md [dh]. */
static void kerna_cfdn_fp64_run(float theta_h, const float *u_h,
                                const float *q, const float *k, const float *v,
                                const float *eb, const float *ww, const float *wd,
                                double *Sd, double *md, double *vec, float *out,
                                int t0, int t1, int D, int H, int dh, int h) {
    double mu[KERNA_GDN2_MAX_DH];
    double rho, sr, cs, mu2;
    kerna_cfdn_dparams(theta_h, u_h, dh, mu, &rho, &sr, &cs, &mu2);
    (void)H;
    double *qhat = vec, *khat = vec + dh, *bb = vec + 2 * dh, *aa = vec + 3 * dh,
           *wv = vec + 4 * dh, *qd = vec + 5 * dh, *adr = vec + 6 * dh,
           *bk = vec + 7 * dh, *qr = vec + 8 * dh, *pred = vec + 9 * dh,
           *oa = vec + 10 * dh, *drem = vec + 11 * dh, *o = vec + 12 * dh,
           *upd = vec + 13 * dh, *mnew = vec + 14 * dh, *delta = vec + 15 * dh;
    const double scale = 1.0 / sqrt((double)dh);
    for (int t = t0; t < t1; ++t) {
        const size_t row = (size_t)t * D + (size_t)h * dh;
        double nq2 = 0.0, nk2 = 0.0, bsum = 0.0, km = 0.0, aqd = 0.0;
        for (int i = 0; i < dh; ++i) {
            nq2 += (double)q[row + i] * (double)q[row + i];
            nk2 += (double)k[row + i] * (double)k[row + i];
        }
        double nq = sqrt(nq2), nk = sqrt(nk2);
        if (nq < (double)KERNA_GDN_L2_EPS) nq = (double)KERNA_GDN_L2_EPS;
        if (nk < (double)KERNA_GDN_L2_EPS) nk = (double)KERNA_GDN_L2_EPS;
        const double qs = 1.0 / nq, ks = 1.0 / nk;
        for (int i = 0; i < dh; ++i) {
            const double qi = (double)q[row + i] * qs, ki = (double)k[row + i] * ks;
            const double b = kerna_gdn_dsig((double)eb[row + i]);
            const double a = kerna_gdn_dsig((double)wd[row + i]);
            const double w = kerna_gdn_dsig((double)ww[row + i]);
            qhat[i] = qi; khat[i] = ki; bb[i] = b; aa[i] = a;
            qd[i] = qi - mu[i];
            adr[i] = sr * (ki - mu[i]);
            bk[i] = b * adr[i] * a;
            qr[i] = sr * a * qd[i];
            wv[i] = w * (double)v[row + i];
            bsum += b; km += ki * mu[i]; aqd += adr[i] * qd[i];
        }
        const double beta = bsum / (double)dh;
        const double kappa = 1.0 + (1.0 - rho) * (mu2 - 2.0 * km);
        const double invk = 1.0 / kappa;
        const double cb = cs * beta, cinv = cs * invk;
        const double rc = sr * aqd * invk;
        const double fr = 1.0 - cs * cs * beta * invk;
        for (int j = 0; j < dh; ++j) { pred[j] = 0.0; oa[j] = 0.0; }
        for (int i = 0; i < dh; ++i) {
            const double bi = bk[i], qi = qr[i];
            const double *srow = Sd + (size_t)i * dh;
            for (int j = 0; j < dh; ++j) {
                pred[j] += bi * srow[j];
                oa[j] += qi * srow[j];
            }
            upd[i] = adr[i] * invk;
        }
        double ms = 0.0;
        for (int j = 0; j < dh; ++j) {
            const double dj = wv[j] - pred[j] - cb * md[j];
            const double mj = md[j] + cinv * dj;
            const double drj = fr * dj;
            const double oj = scale * (oa[j] + rc * drj + cs * mj);
            delta[j] = dj; drem[j] = drj; mnew[j] = mj; o[j] = oj;
            ms += oj * oj;
        }
        ms = ms / (double)dh + (double)KERNA_RMS_EPS;
        const double r = 1.0 / sqrt(ms);
        for (int j = 0; j < dh; ++j) {
            md[j] = mnew[j];
            out[row + j] = (float)(o[j] * r);
        }
        for (int i = 0; i < dh; ++i) {
            const double ai = aa[i], ui = upd[i];
            double *srow = Sd + (size_t)i * dh;
            for (int j = 0; j < dh; ++j) srow[j] = ai * srow[j] + ui * drem[j];
        }
    }
    (void)delta; (void)o;
}

/* Whole-sequence FP64 scan of one head (KERNA_GDN_FP64=1 baseline). */
static void kerna_cfdn_fp64_scan(float theta_h, const float *u_h,
                                 const float *q, const float *k, const float *v,
                                 const float *eb, const float *ww, const float *wd,
                                 float *out, int T, int D, int H, int dh, int h, int chunk) {
    const size_t nn = (size_t)dh * dh;
    double *blk = (double *)malloc((nn + (size_t)dh + 18 * (size_t)dh) * sizeof(double));
    if (!blk) kerna_fatal("cfdn fp64 scan: out of memory");
    memset(blk, 0, (nn + (size_t)dh) * sizeof(double));
    kerna_cfdn_fp64_run(theta_h, u_h, q, k, v, eb, ww, wd, blk, blk + nn,
                        blk + nn + dh, out, 0, T, D, H, dh, h);
    free(blk);
    kerna_gdn_fp64_stat_add(&g_kerna_gdn_fp64_always_chunks, (long long)((T + chunk - 1) / chunk));
}

/* Conditional fallback: recompute tokens [t0, t0+nb) of one head in double
 * from the chunk-start state (S0, m0); overwrite the chunk outputs and write
 * the chunk-end state (Sout, mout). */
static void kerna_cfdn_fp64_chunk(float theta_h, const float *u_h,
                                  const float *q, const float *k, const float *v,
                                  const float *eb, const float *ww, const float *wd,
                                  const float *S0, const float *m0,
                                  float *Sout, float *mout, float *out,
                                  int t0, int nb, int D, int H, int dh, int h) {
    const size_t nn = (size_t)dh * dh;
    double *blk = (double *)malloc((nn + (size_t)dh + 18 * (size_t)dh) * sizeof(double));
    if (!blk) kerna_fatal("cfdn fp64 chunk: out of memory");
    for (size_t i = 0; i < nn; ++i) blk[i] = (double)S0[i];
    for (int i = 0; i < dh; ++i) blk[nn + i] = (double)m0[i];
    kerna_cfdn_fp64_run(theta_h, u_h, q, k, v, eb, ww, wd, blk, blk + nn,
                        blk + nn + dh, out, t0, t0 + nb, D, H, dh, h);
    for (size_t i = 0; i < nn; ++i) Sout[i] = (float)blk[i];
    for (int i = 0; i < dh; ++i) mout[i] = (float)blk[nn + i];
    free(blk);
}

/* cfdn error-bound screen (scalar): first affected token (nb = none) and the
 * cfdn amplification factor prod_b (1 + ||bk_b||_1 (||upd_b||_1 fr_b + cinv_b)
 * + ||upd_b||_1 fr_b cb_b + cinv_b cb_b).  Mirrors kerna_gdn_guard_screen. */
static int kerna_cfdn_guard_screen(const float *AA, const float *BK, const float *UPD,
                                   const float *CB, const float *CINV, const float *FR,
                                   int nb, int dh, double M, double *amp_out) {
    double prod = 1.0;
    int aff = nb;
    for (int b = 0; b < nb; ++b) {
        const float *arow = AA + (size_t)b * dh;
        float m = arow[0];
        for (int i = 1; i < dh; ++i) if (arow[i] < m) m = arow[i];
        prod *= (double)m;
        if (aff == nb && prod * M < (double)KERNA_GDN_GUARD_FLT_MIN) aff = b;
    }
    double amp = 1.0;
    if (aff < nb) {
        for (int b = aff; b < nb; ++b) {
            const float *brow = BK + (size_t)b * dh, *urow = UPD + (size_t)b * dh;
            double l1b = 0.0, l1u = 0.0;
            for (int i = 0; i < dh; ++i) {
                l1b += fabs((double)brow[i]);
                l1u += fabs((double)urow[i]);
            }
            const double cb = (double)CB[b], cinv = (double)CINV[b], fr = (double)FR[b];
            amp *= 1.0 + l1b * (l1u * fr + cinv) + l1u * fr * cb + cinv * cb;
        }
    }
    *amp_out = amp;
    return aff;
}

#if KERNA_HAS_AVX512
/* v1.35 packed horizontal sums: two / three zmm vectors -> scalars in ONE
 * reduction sequence (AVX-512F only).  Same arithmetic result up to the
 * reassociated addition order (~1 ULP) as _mm512_reduce_add_ps. */
static inline void kerna_cfdn_hsum2_512(__m512 x, __m512 y, float *sx, float *sy) {
    __m512 u1 = _mm512_shuffle_f32x4(x, y, 0x44); /* [x0,x1,y0,y1] */
    __m512 u2 = _mm512_shuffle_f32x4(x, y, 0xEE); /* [x2,x3,y2,y3] */
    __m512 w = _mm512_add_ps(u1, u2);
    w = _mm512_add_ps(w, _mm512_shuffle_f32x4(w, w, 0xB1)); /* [X, X, Y, Y] */
    w = _mm512_add_ps(w, _mm512_shuffle_ps(w, w, 0xB1));
    w = _mm512_add_ps(w, _mm512_shuffle_ps(w, w, 0x4E));
    *sx = _mm_cvtss_f32(_mm512_castps512_ps128(w));
    *sy = _mm_cvtss_f32(_mm512_extractf32x4_ps(w, 2));
}

static inline void kerna_cfdn_hsum3_512(__m512 x, __m512 y, __m512 z,
                                        float *sx, float *sy, float *sz) {
    __m512 u1 = _mm512_shuffle_f32x4(x, y, 0x44); /* [x0,x1,y0,y1] */
    __m512 u2 = _mm512_shuffle_f32x4(x, y, 0xEE); /* [x2,x3,y2,y3] */
    __m512 wxy = _mm512_add_ps(u1, u2);
    wxy = _mm512_add_ps(wxy, _mm512_shuffle_f32x4(wxy, wxy, 0xB1)); /* [X, X, Y, Y] */
    __m512 wz = _mm512_add_ps(z, _mm512_shuffle_f32x4(z, z, 0xB1));
    wz = _mm512_add_ps(wz, _mm512_shuffle_f32x4(wz, wz, 0x4E));     /* [Z, ..] */
    __m512 q = _mm512_shuffle_f32x4(wxy, wz, 0x08);                 /* [X, Y, Z, Z] */
    q = _mm512_add_ps(q, _mm512_shuffle_ps(q, q, 0xB1));
    q = _mm512_add_ps(q, _mm512_shuffle_ps(q, q, 0x4E));
    *sx = _mm_cvtss_f32(_mm512_castps512_ps128(q));
    *sy = _mm_cvtss_f32(_mm512_extractf32x4_ps(q, 1));
    *sz = _mm_cvtss_f32(_mm512_extractf32x4_ps(q, 2));
}

/* v1.35 dh-specialised inline fused precompute (v1.28 approach): W = DH/16 is
 * a compile-time constant, q/k are loaded once and reused for the norm
 * multiply, BK/QR/AA/WV are stored immediately (they do not depend on the
 * per-token scalars), only adr is held in registers for the final UPD scale,
 * and the three per-token dot products go through kerna_cfdn_hsum3_512. */
#define KERNA_CFDN_V135_PRE(BITS, DH)                                                      \
static inline void kerna_cfdn_v135_pre_##BITS(                                             \
        const float *q, const float *k, const float *v, const float *eb,                   \
        const float *ww, const float *wd, const float *mu, float rho, float sr,            \
        float cs, float mu2, float *BK, float *QR, float *AA, float *UPD, float *WV,       \
        float *CB, float *CINV, float *RC, float *FR, float *CR, float scale,              \
        int t0, int nb, int D, int h) {                                                    \
    enum { W = (DH) / 16 };                                                                \
    const __m512 vsr = _mm512_set1_ps(sr);                                                 \
    const __m512 vscale_sr = _mm512_set1_ps(scale * sr);                                   \
    for (int b = 0; b < nb; ++b) {                                                         \
        const size_t row = (size_t)(t0 + b) * D + (size_t)h * (DH);                        \
        __m512 qv[W], kv[W], adrv[W];                                                      \
        __m512 vq2 = _mm512_setzero_ps(), vk2 = _mm512_setzero_ps();                       \
        for (int w = 0; w < W; ++w) {                                                      \
            qv[w] = _mm512_loadu_ps(q + row + w * 16);                                     \
            kv[w] = _mm512_loadu_ps(k + row + w * 16);                                     \
            vq2 = _mm512_fmadd_ps(qv[w], qv[w], vq2);                                      \
            vk2 = _mm512_fmadd_ps(kv[w], kv[w], vk2);                                      \
        }                                                                                  \
        float nq, nk;                                                                      \
        kerna_cfdn_hsum2_512(vq2, vk2, &nq, &nk);                                         \
        nq = kerna_fsqrt_nan(nq); nk = kerna_fsqrt_nan(nk);                                \
        if (nq < KERNA_GDN_L2_EPS) nq = KERNA_GDN_L2_EPS;                                  \
        if (nk < KERNA_GDN_L2_EPS) nk = KERNA_GDN_L2_EPS;                                  \
        const __m512 vqs = _mm512_set1_ps(kerna_rb_fdiv(1.0f, nq));                        \
        const __m512 vks = _mm512_set1_ps(kerna_rb_fdiv(1.0f, nk));                        \
        __m512 vbs = _mm512_setzero_ps(), vkm = _mm512_setzero_ps();                       \
        __m512 vaqd = _mm512_setzero_ps();                                                 \
        for (int w = 0; w < W; ++w) {                                                      \
            const __m512 muv = _mm512_loadu_ps(mu + w * 16);                               \
            const __m512 qh = _mm512_mul_ps(qv[w], vqs);                                   \
            const __m512 kh = _mm512_mul_ps(kv[w], vks);                                   \
            const __m512 vv = _mm512_loadu_ps(v + row + w * 16);                           \
            const __m512 bsv = kerna_gdn_v127_sigmoid512(_mm512_loadu_ps(eb + row + w * 16)); \
            const __m512 wsv = kerna_gdn_v127_sigmoid512(_mm512_loadu_ps(ww + row + w * 16)); \
            const __m512 asv = kerna_gdn_v127_sigmoid512(_mm512_loadu_ps(wd + row + w * 16)); \
            const __m512 qd = _mm512_sub_ps(qh, muv);                                      \
            const __m512 adr = _mm512_mul_ps(vsr, _mm512_sub_ps(kh, muv));                 \
            const size_t off = (size_t)b * (DH) + w * 16;                                  \
            _mm512_storeu_ps(BK + off, _mm512_mul_ps(_mm512_mul_ps(bsv, adr), asv));      \
            _mm512_storeu_ps(QR + off, _mm512_mul_ps(_mm512_mul_ps(asv, qd), vscale_sr));   \
            _mm512_storeu_ps(AA + off, asv);                                               \
            _mm512_storeu_ps(WV + off, _mm512_mul_ps(wsv, vv));                            \
            adrv[w] = adr;                                                                 \
            vbs = _mm512_add_ps(vbs, bsv);                                                 \
            vkm = _mm512_fmadd_ps(kh, muv, vkm);                                           \
            vaqd = _mm512_fmadd_ps(adr, qd, vaqd);                                         \
        }                                                                                  \
        float bsum, km, aqd;                                                               \
        kerna_cfdn_hsum3_512(vbs, vkm, vaqd, &bsum, &km, &aqd);                            \
        const float beta = bsum * (1.0f / (float)(DH));                                    \
        const float kappa = 1.0f + (1.0f - rho) * (mu2 - 2.0f * km);                       \
        const float invk = kerna_rb_fdiv(1.0f, kappa);                                     \
        const __m512 vik = _mm512_set1_ps(invk);                                           \
        for (int w = 0; w < W; ++w)                                                        \
            _mm512_storeu_ps(UPD + (size_t)b * (DH) + w * 16, _mm512_mul_ps(adrv[w], vik)); \
        CB[b] = cs * beta;                                                                 \
        CINV[b] = cs * invk;                                                               \
        RC[b] = scale * sr * aqd * invk;                                                   \
        FR[b] = 1.0f - cs * cs * beta * invk;                                              \
        CR[b] = scale * cs;                                                                \
    }                                                                                      \
}
KERNA_CFDN_V135_PRE(16, 16)
KERNA_CFDN_V135_PRE(32, 32)
KERNA_CFDN_V135_PRE(48, 48)
KERNA_CFDN_V135_PRE(64, 64)


/* cfdn vectorised bound screen (dh = 16*W): same semantics as
 * kerna_cfdn_guard_screen. */
static int kerna_cfdn_guard_screen512(const float *AA, const float *BK, const float *UPD,
                                      const float *CB, const float *CINV, const float *FR,
                                      int nb, int dh, double M, double *amp_out) {
    const int W = dh / 16;
    double prod = 1.0;
    int aff = nb;
    for (int b = 0; b < nb; ++b) {
        const float *arow = AA + (size_t)b * dh;
        __m512 m = _mm512_loadu_ps(arow);
        for (int w = 1; w < W; ++w) m = _mm512_min_ps(m, _mm512_loadu_ps(arow + w * 16));
        prod *= (double)_mm512_reduce_min_ps(m);
        if (aff == nb && prod * M < (double)KERNA_GDN_GUARD_FLT_MIN) aff = b;
    }
    double amp = 1.0;
    if (aff < nb) {
        for (int b = aff; b < nb; ++b) {
            const float *brow = BK + (size_t)b * dh, *urow = UPD + (size_t)b * dh;
            __m512 lb = kerna_gdn_guard_abs512(_mm512_loadu_ps(brow));
            __m512 lu = kerna_gdn_guard_abs512(_mm512_loadu_ps(urow));
            for (int w = 1; w < W; ++w) {
                lb = _mm512_add_ps(lb, kerna_gdn_guard_abs512(_mm512_loadu_ps(brow + w * 16)));
                lu = _mm512_add_ps(lu, kerna_gdn_guard_abs512(_mm512_loadu_ps(urow + w * 16)));
            }
            const double l1b = (double)_mm512_reduce_add_ps(lb);
            const double l1u = (double)_mm512_reduce_add_ps(lu);
            const double cb = (double)CB[b], cinv = (double)CINV[b], fr = (double)FR[b];
            amp *= 1.0 + l1b * (l1u * fr + cinv) + l1u * fr * cb + cinv * cb;
        }
    }
    *amp_out = amp;
    return aff;
}

/* v1.37.0 dh=16 late-scalar precompute: the heavy v1.35 per-token scalar
 * block (kappa / 1/kappa divss / CB / CINV / RC / FR / CR) is moved out of
 * the throughput-bound precompute loop into the latency-bound dh16 step,
 * where it runs in parallel with the p0..p3/qr state reduction.  Precompute
 * stores the raw shared-address vector ADR (instead of UPD = ADR*invk) and
 * three scalar sums BS/KM/AQD; the step derives invk with one rcp14+Newton
 * (rel err ~1e-8) and folds invk*FR into drem2 = (invk*FR)*delta, so the
 * state update is s_i = a_i s_i + ADR_i*drem2 and o = oa + (scale*sr*aqd)*
 * drem2 + CR*mnew.  Algebraically identical to v1.35 (reassociated rounding,
 * <= 1 ulp). */
static inline void kerna_cfdn_v137_pre16(
        const float *q, const float *k, const float *v, const float *eb,
        const float *ww, const float *wd, const float *mu, float sr,
        float *BK, float *QR, float *AA, float *ADR, float *WV,
        float *S3, float scale, int t0, int nb, int D, int h) {
    const __m512 vsr = _mm512_set1_ps(sr);
    const __m512 vscale_sr = _mm512_set1_ps(scale * sr);
    for (int b = 0; b < nb; ++b) {
        const size_t row = (size_t)(t0 + b) * D + (size_t)h * 16;
        const __m512 qv = _mm512_loadu_ps(q + row);
        const __m512 kv = _mm512_loadu_ps(k + row);
        const __m512 vq2 = _mm512_mul_ps(qv, qv);
        const __m512 vk2 = _mm512_mul_ps(kv, kv);
        float nq, nk;
        kerna_cfdn_hsum2_512(vq2, vk2, &nq, &nk);
        nq = kerna_fsqrt_nan(nq); nk = kerna_fsqrt_nan(nk);
        if (nq < KERNA_GDN_L2_EPS) nq = KERNA_GDN_L2_EPS;
        if (nk < KERNA_GDN_L2_EPS) nk = KERNA_GDN_L2_EPS;
        const __m512 vqs = _mm512_set1_ps(kerna_rb_fdiv(1.0f, nq));
        const __m512 vks = _mm512_set1_ps(kerna_rb_fdiv(1.0f, nk));
        const __m512 muv = _mm512_loadu_ps(mu);
        const __m512 qh = _mm512_mul_ps(qv, vqs);
        const __m512 kh = _mm512_mul_ps(kv, vks);
        const __m512 vv = _mm512_loadu_ps(v + row);
        const __m512 bsv = kerna_gdn_v127_sigmoid512(_mm512_loadu_ps(eb + row));
        const __m512 wsv = kerna_gdn_v127_sigmoid512(_mm512_loadu_ps(ww + row));
        const __m512 asv = kerna_gdn_v127_sigmoid512(_mm512_loadu_ps(wd + row));
        const __m512 qd = _mm512_sub_ps(qh, muv);
        const __m512 adr = _mm512_mul_ps(vsr, _mm512_sub_ps(kh, muv));
        const size_t off = (size_t)b * 16;
        _mm512_storeu_ps(BK + off, _mm512_mul_ps(_mm512_mul_ps(bsv, adr), asv));
        _mm512_storeu_ps(QR + off, _mm512_mul_ps(_mm512_mul_ps(asv, qd), vscale_sr));
        _mm512_storeu_ps(AA + off, asv);
        _mm512_storeu_ps(WV + off, _mm512_mul_ps(wsv, vv));
        _mm512_storeu_ps(ADR + off, adr);
        float bsum, km, aqd;
        kerna_cfdn_hsum3_512(bsv, _mm512_mul_ps(kh, muv), _mm512_mul_ps(adr, qd),
                              &bsum, &km, &aqd);
        S3[(size_t)b * 4 + 0] = bsum; S3[(size_t)b * 4 + 1] = km; S3[(size_t)b * 4 + 2] = aqd;
    }
}

#define KERNA_CFDN_V137_DH16_STEP(TRACK)                                                   \
    do {                                                                                   \
        const float *bk = BK + (size_t)b * 16, *qr = QR + (size_t)b * 16;                  \
        const float *aa = AA + (size_t)b * 16, *adr = ADR + (size_t)b * 16;                \
        const float *ss3 = S3 + (size_t)b * 4;                                              \
        __m512 p0 = _mm512_mul_ps(_mm512_set1_ps(bk[0]), s0);                              \
        __m512 p1 = _mm512_mul_ps(_mm512_set1_ps(bk[1]), s1);                              \
        __m512 p2 = _mm512_mul_ps(_mm512_set1_ps(bk[2]), s2);                              \
        __m512 p3 = _mm512_mul_ps(_mm512_set1_ps(bk[3]), s3);                              \
        __m512 r0 = _mm512_mul_ps(_mm512_set1_ps(qr[0]), s0);                              \
        __m512 r1 = _mm512_mul_ps(_mm512_set1_ps(qr[1]), s1);                              \
        __m512 r2 = _mm512_mul_ps(_mm512_set1_ps(qr[2]), s2);                              \
        __m512 r3 = _mm512_mul_ps(_mm512_set1_ps(qr[3]), s3);                              \
        p0 = _mm512_fmadd_ps(_mm512_set1_ps(bk[4]), s4, p0);                               \
        r0 = _mm512_fmadd_ps(_mm512_set1_ps(qr[4]), s4, r0);                               \
        p1 = _mm512_fmadd_ps(_mm512_set1_ps(bk[5]), s5, p1);                               \
        r1 = _mm512_fmadd_ps(_mm512_set1_ps(qr[5]), s5, r1);                               \
        p2 = _mm512_fmadd_ps(_mm512_set1_ps(bk[6]), s6, p2);                               \
        r2 = _mm512_fmadd_ps(_mm512_set1_ps(qr[6]), s6, r2);                               \
        p3 = _mm512_fmadd_ps(_mm512_set1_ps(bk[7]), s7, p3);                               \
        r3 = _mm512_fmadd_ps(_mm512_set1_ps(qr[7]), s7, r3);                               \
        p0 = _mm512_fmadd_ps(_mm512_set1_ps(bk[8]), s8, p0);                               \
        r0 = _mm512_fmadd_ps(_mm512_set1_ps(qr[8]), s8, r0);                               \
        p1 = _mm512_fmadd_ps(_mm512_set1_ps(bk[9]), s9, p1);                               \
        r1 = _mm512_fmadd_ps(_mm512_set1_ps(qr[9]), s9, r1);                               \
        p2 = _mm512_fmadd_ps(_mm512_set1_ps(bk[10]), s10, p2);                             \
        r2 = _mm512_fmadd_ps(_mm512_set1_ps(qr[10]), s10, r2);                             \
        p3 = _mm512_fmadd_ps(_mm512_set1_ps(bk[11]), s11, p3);                             \
        r3 = _mm512_fmadd_ps(_mm512_set1_ps(qr[11]), s11, r3);                             \
        p0 = _mm512_fmadd_ps(_mm512_set1_ps(bk[12]), s12, p0);                             \
        r0 = _mm512_fmadd_ps(_mm512_set1_ps(qr[12]), s12, r0);                             \
        p1 = _mm512_fmadd_ps(_mm512_set1_ps(bk[13]), s13, p1);                             \
        r1 = _mm512_fmadd_ps(_mm512_set1_ps(qr[13]), s13, r1);                             \
        p2 = _mm512_fmadd_ps(_mm512_set1_ps(bk[14]), s14, p2);                             \
        r2 = _mm512_fmadd_ps(_mm512_set1_ps(qr[14]), s14, r2);                             \
        p3 = _mm512_fmadd_ps(_mm512_set1_ps(bk[15]), s15, p3);                             \
        r3 = _mm512_fmadd_ps(_mm512_set1_ps(qr[15]), s15, r3);                             \
        __m512 pred = _mm512_add_ps(_mm512_add_ps(p0, p1), _mm512_add_ps(p2, p3));         \
        __m512 oa = _mm512_add_ps(_mm512_add_ps(r0, r1), _mm512_add_ps(r2, r3));           \
        /* late scalar block (off the state chain, overlaps the p/r reduction) */           \
        const float beta = ss3[0] * (1.0f / 16.0f);                                         \
        const float kappa = 1.0f + (1.0f - rho) * (mu2 - 2.0f * ss3[1]);                    \
        const float invk = kerna_rb_fdiv(1.0f, kappa);                                     \
        const float cb = cs * beta;                                                        \
        const float cinv = cs * invk;                                                      \
        const float fr = 1.0f - cs * cs * beta * invk;                                     \
        const float adq = scale_ * sr * ss3[2];                                             \
        const float frinv = fr * invk;                                                     \
        const float cr = scale_ * cs;                                                      \
        __m512 delta = _mm512_fnmadd_ps(_mm512_set1_ps(cb), mv,                            \
                                        _mm512_sub_ps(_mm512_loadu_ps(WV + (size_t)b * 16), pred)); \
        __m512 mnew = _mm512_fmadd_ps(_mm512_set1_ps(cinv), delta, mv);                    \
        __m512 drem2 = _mm512_mul_ps(_mm512_set1_ps(frinv), delta);                        \
        __m512 o = _mm512_fmadd_ps(_mm512_set1_ps(adq), drem2,                             \
                                   _mm512_fmadd_ps(_mm512_set1_ps(cr), mnew, oa));         \
        if (TRACK) {                                                                       \
            guard_vmin_o = _mm512_min_ps(guard_vmin_o, kerna_gdn_guard_abs512(o));         \
            guard_vmin_e = _mm512_min_ps(guard_vmin_e, kerna_gdn_guard_abs512(delta));     \
        }                                                                                  \
        float ms = _mm512_reduce_add_ps(_mm512_mul_ps(o, o)) * (1.0f / 16.0f) + KERNA_RMS_EPS; \
        __m512 rv = kerna_gdn2_rsqrt512(_mm512_set1_ps(ms));                               \
        _mm512_storeu_ps(out + (size_t)(t0 + b) * D + (size_t)h * 16, _mm512_mul_ps(o, rv)); \
        s0 = _mm512_fmadd_ps(_mm512_set1_ps(adr[0]), drem2, _mm512_mul_ps(s0, _mm512_set1_ps(aa[0]))); \
        s1 = _mm512_fmadd_ps(_mm512_set1_ps(adr[1]), drem2, _mm512_mul_ps(s1, _mm512_set1_ps(aa[1]))); \
        s2 = _mm512_fmadd_ps(_mm512_set1_ps(adr[2]), drem2, _mm512_mul_ps(s2, _mm512_set1_ps(aa[2]))); \
        s3 = _mm512_fmadd_ps(_mm512_set1_ps(adr[3]), drem2, _mm512_mul_ps(s3, _mm512_set1_ps(aa[3]))); \
        s4 = _mm512_fmadd_ps(_mm512_set1_ps(adr[4]), drem2, _mm512_mul_ps(s4, _mm512_set1_ps(aa[4]))); \
        s5 = _mm512_fmadd_ps(_mm512_set1_ps(adr[5]), drem2, _mm512_mul_ps(s5, _mm512_set1_ps(aa[5]))); \
        s6 = _mm512_fmadd_ps(_mm512_set1_ps(adr[6]), drem2, _mm512_mul_ps(s6, _mm512_set1_ps(aa[6]))); \
        s7 = _mm512_fmadd_ps(_mm512_set1_ps(adr[7]), drem2, _mm512_mul_ps(s7, _mm512_set1_ps(aa[7]))); \
        s8 = _mm512_fmadd_ps(_mm512_set1_ps(adr[8]), drem2, _mm512_mul_ps(s8, _mm512_set1_ps(aa[8]))); \
        s9 = _mm512_fmadd_ps(_mm512_set1_ps(adr[9]), drem2, _mm512_mul_ps(s9, _mm512_set1_ps(aa[9]))); \
        s10 = _mm512_fmadd_ps(_mm512_set1_ps(adr[10]), drem2, _mm512_mul_ps(s10, _mm512_set1_ps(aa[10]))); \
        s11 = _mm512_fmadd_ps(_mm512_set1_ps(adr[11]), drem2, _mm512_mul_ps(s11, _mm512_set1_ps(aa[11]))); \
        s12 = _mm512_fmadd_ps(_mm512_set1_ps(adr[12]), drem2, _mm512_mul_ps(s12, _mm512_set1_ps(aa[12]))); \
        s13 = _mm512_fmadd_ps(_mm512_set1_ps(adr[13]), drem2, _mm512_mul_ps(s13, _mm512_set1_ps(aa[13]))); \
        s14 = _mm512_fmadd_ps(_mm512_set1_ps(adr[14]), drem2, _mm512_mul_ps(s14, _mm512_set1_ps(aa[14]))); \
        s15 = _mm512_fmadd_ps(_mm512_set1_ps(adr[15]), drem2, _mm512_mul_ps(s15, _mm512_set1_ps(aa[15]))); \
        mv = mnew;                                                                         \
    } while (0)

/* dh=16 token step (states s0..s15 + m in scope).  TRACK != 0 folds |o| and
 * |delta| into the guard trackers; TRACK is a compile-time constant so the
 * fast path carries no extra work. */
#define KERNA_CFDN_V135_DH16_STEP(TRACK)                                                   \
    do {                                                                                   \
        const float *bk = BK + (size_t)b * 16, *qr = QR + (size_t)b * 16;                  \
        const float *aa = AA + (size_t)b * 16, *up = UPD + (size_t)b * 16;                 \
        __m512 p0 = _mm512_mul_ps(_mm512_set1_ps(bk[0]), s0);                              \
        __m512 p1 = _mm512_mul_ps(_mm512_set1_ps(bk[1]), s1);                              \
        __m512 p2 = _mm512_mul_ps(_mm512_set1_ps(bk[2]), s2);                              \
        __m512 p3 = _mm512_mul_ps(_mm512_set1_ps(bk[3]), s3);                              \
        __m512 r0 = _mm512_mul_ps(_mm512_set1_ps(qr[0]), s0);                              \
        __m512 r1 = _mm512_mul_ps(_mm512_set1_ps(qr[1]), s1);                              \
        __m512 r2 = _mm512_mul_ps(_mm512_set1_ps(qr[2]), s2);                              \
        __m512 r3 = _mm512_mul_ps(_mm512_set1_ps(qr[3]), s3);                              \
        p0 = _mm512_fmadd_ps(_mm512_set1_ps(bk[4]), s4, p0);                               \
        r0 = _mm512_fmadd_ps(_mm512_set1_ps(qr[4]), s4, r0);                               \
        p1 = _mm512_fmadd_ps(_mm512_set1_ps(bk[5]), s5, p1);                               \
        r1 = _mm512_fmadd_ps(_mm512_set1_ps(qr[5]), s5, r1);                               \
        p2 = _mm512_fmadd_ps(_mm512_set1_ps(bk[6]), s6, p2);                               \
        r2 = _mm512_fmadd_ps(_mm512_set1_ps(qr[6]), s6, r2);                               \
        p3 = _mm512_fmadd_ps(_mm512_set1_ps(bk[7]), s7, p3);                               \
        r3 = _mm512_fmadd_ps(_mm512_set1_ps(qr[7]), s7, r3);                               \
        p0 = _mm512_fmadd_ps(_mm512_set1_ps(bk[8]), s8, p0);                               \
        r0 = _mm512_fmadd_ps(_mm512_set1_ps(qr[8]), s8, r0);                               \
        p1 = _mm512_fmadd_ps(_mm512_set1_ps(bk[9]), s9, p1);                               \
        r1 = _mm512_fmadd_ps(_mm512_set1_ps(qr[9]), s9, r1);                               \
        p2 = _mm512_fmadd_ps(_mm512_set1_ps(bk[10]), s10, p2);                             \
        r2 = _mm512_fmadd_ps(_mm512_set1_ps(qr[10]), s10, r2);                             \
        p3 = _mm512_fmadd_ps(_mm512_set1_ps(bk[11]), s11, p3);                             \
        r3 = _mm512_fmadd_ps(_mm512_set1_ps(qr[11]), s11, r3);                             \
        p0 = _mm512_fmadd_ps(_mm512_set1_ps(bk[12]), s12, p0);                             \
        r0 = _mm512_fmadd_ps(_mm512_set1_ps(qr[12]), s12, r0);                             \
        p1 = _mm512_fmadd_ps(_mm512_set1_ps(bk[13]), s13, p1);                             \
        r1 = _mm512_fmadd_ps(_mm512_set1_ps(qr[13]), s13, r1);                             \
        p2 = _mm512_fmadd_ps(_mm512_set1_ps(bk[14]), s14, p2);                             \
        r2 = _mm512_fmadd_ps(_mm512_set1_ps(qr[14]), s14, r2);                             \
        p3 = _mm512_fmadd_ps(_mm512_set1_ps(bk[15]), s15, p3);                             \
        r3 = _mm512_fmadd_ps(_mm512_set1_ps(qr[15]), s15, r3);                             \
        __m512 pred = _mm512_add_ps(_mm512_add_ps(p0, p1), _mm512_add_ps(p2, p3));         \
        __m512 oa = _mm512_add_ps(_mm512_add_ps(r0, r1), _mm512_add_ps(r2, r3));           \
        __m512 delta = _mm512_fnmadd_ps(_mm512_set1_ps(CB[b]), mv,                         \
                                        _mm512_sub_ps(_mm512_loadu_ps(WV + (size_t)b * 16), pred)); \
        __m512 mnew = _mm512_fmadd_ps(_mm512_set1_ps(CINV[b]), delta, mv);                 \
        __m512 drem = _mm512_mul_ps(_mm512_set1_ps(FR[b]), delta);                         \
        __m512 o = _mm512_fmadd_ps(_mm512_set1_ps(RC[b]), drem,                            \
                                   _mm512_fmadd_ps(_mm512_set1_ps(CR[b]), mnew, oa));      \
        if (TRACK) {                                                                       \
            guard_vmin_o = _mm512_min_ps(guard_vmin_o, kerna_gdn_guard_abs512(o));         \
            guard_vmin_e = _mm512_min_ps(guard_vmin_e, kerna_gdn_guard_abs512(delta));     \
        }                                                                                  \
        float ms = _mm512_reduce_add_ps(_mm512_mul_ps(o, o)) * (1.0f / 16.0f) + KERNA_RMS_EPS; \
        __m512 rv = kerna_gdn2_rsqrt512(_mm512_set1_ps(ms));                               \
        _mm512_storeu_ps(out + (size_t)(t0 + b) * D + (size_t)h * 16, _mm512_mul_ps(o, rv)); \
        s0 = _mm512_fmadd_ps(_mm512_set1_ps(up[0]), drem, _mm512_mul_ps(s0, _mm512_set1_ps(aa[0]))); \
        s1 = _mm512_fmadd_ps(_mm512_set1_ps(up[1]), drem, _mm512_mul_ps(s1, _mm512_set1_ps(aa[1]))); \
        s2 = _mm512_fmadd_ps(_mm512_set1_ps(up[2]), drem, _mm512_mul_ps(s2, _mm512_set1_ps(aa[2]))); \
        s3 = _mm512_fmadd_ps(_mm512_set1_ps(up[3]), drem, _mm512_mul_ps(s3, _mm512_set1_ps(aa[3]))); \
        s4 = _mm512_fmadd_ps(_mm512_set1_ps(up[4]), drem, _mm512_mul_ps(s4, _mm512_set1_ps(aa[4]))); \
        s5 = _mm512_fmadd_ps(_mm512_set1_ps(up[5]), drem, _mm512_mul_ps(s5, _mm512_set1_ps(aa[5]))); \
        s6 = _mm512_fmadd_ps(_mm512_set1_ps(up[6]), drem, _mm512_mul_ps(s6, _mm512_set1_ps(aa[6]))); \
        s7 = _mm512_fmadd_ps(_mm512_set1_ps(up[7]), drem, _mm512_mul_ps(s7, _mm512_set1_ps(aa[7]))); \
        s8 = _mm512_fmadd_ps(_mm512_set1_ps(up[8]), drem, _mm512_mul_ps(s8, _mm512_set1_ps(aa[8]))); \
        s9 = _mm512_fmadd_ps(_mm512_set1_ps(up[9]), drem, _mm512_mul_ps(s9, _mm512_set1_ps(aa[9]))); \
        s10 = _mm512_fmadd_ps(_mm512_set1_ps(up[10]), drem, _mm512_mul_ps(s10, _mm512_set1_ps(aa[10]))); \
        s11 = _mm512_fmadd_ps(_mm512_set1_ps(up[11]), drem, _mm512_mul_ps(s11, _mm512_set1_ps(aa[11]))); \
        s12 = _mm512_fmadd_ps(_mm512_set1_ps(up[12]), drem, _mm512_mul_ps(s12, _mm512_set1_ps(aa[12]))); \
        s13 = _mm512_fmadd_ps(_mm512_set1_ps(up[13]), drem, _mm512_mul_ps(s13, _mm512_set1_ps(aa[13]))); \
        s14 = _mm512_fmadd_ps(_mm512_set1_ps(up[14]), drem, _mm512_mul_ps(s14, _mm512_set1_ps(aa[14]))); \
        s15 = _mm512_fmadd_ps(_mm512_set1_ps(up[15]), drem, _mm512_mul_ps(s15, _mm512_set1_ps(aa[15]))); \
        mv = mnew;                                                                         \
    } while (0)

/* dh=16: the 16 state rows plus the context vector m live in named zmm
 * registers for the whole T loop; pass 1 reads S_old for pred (p0/p1) and
 * oA (r0/r1), pass 2 applies the decay + rank-1 write in one fmadd per row. */
static KERNA_GDN2_NOINLINE void kerna_cfdn_head16_avx512(
        const float *q, const float *k, const float *v, const float *eb,
        const float *ww, const float *wd, const float *mu, float rho, float sr,
        float cs, float mu2, float theta_h, const float *u_h, float *out,
        int T, int D, int H, int h, int chunk) {
    const int fmode = kerna_gdn_fp64_mode();
    if (fmode == 2) {
        kerna_cfdn_fp64_scan(theta_h, u_h, q, k, v, eb, ww, wd, out, T, D, H, 16, h, chunk);
        return;
    }
    const int guard = (fmode == 1 || fmode == 3);
    __m512 guard_vmin_o, guard_vmin_e;
    __m512 s0 = _mm512_setzero_ps(), s1 = _mm512_setzero_ps();
    __m512 s2 = _mm512_setzero_ps(), s3 = _mm512_setzero_ps();
    __m512 s4 = _mm512_setzero_ps(), s5 = _mm512_setzero_ps();
    __m512 s6 = _mm512_setzero_ps(), s7 = _mm512_setzero_ps();
    __m512 s8 = _mm512_setzero_ps(), s9 = _mm512_setzero_ps();
    __m512 s10 = _mm512_setzero_ps(), s11 = _mm512_setzero_ps();
    __m512 s12 = _mm512_setzero_ps(), s13 = _mm512_setzero_ps();
    __m512 s14 = _mm512_setzero_ps(), s15 = _mm512_setzero_ps();
    __m512 mv = _mm512_setzero_ps();
    float BK[KERNA_CFDN_CH16 * 16], QR[KERNA_CFDN_CH16 * 16], AA[KERNA_CFDN_CH16 * 16];
    float ADR[KERNA_CFDN_CH16 * 16], WV[KERNA_CFDN_CH16 * 16];
    float S3[KERNA_CFDN_CH16 * 4];
    const float scale_ = 0.25f;
    for (int t0 = 0; t0 < T; t0 += chunk) {
        int nb = T - t0;
        if (nb > chunk) nb = chunk;
        kerna_cfdn_v137_pre16(q, k, v, eb, ww, wd, mu, sr,
                              BK, QR, AA, ADR, WV, S3, scale_,
                              t0, nb, D, h);
        if (!guard) {
            for (int b = 0; b < nb; ++b) { KERNA_CFDN_V137_DH16_STEP(0); }
            continue;
        }
        kerna_gdn_fp64_stat_add(&g_kerna_gdn_fp64_chunks, 1);
        int suspect = 0;
        double gbound = 0.0;
        float *gS0 = NULL;
        {
            __m512 pref = _mm512_set1_ps(1.0f);
            for (int b = 0; b < nb; ++b)
                pref = _mm512_mul_ps(pref, _mm512_loadu_ps(AA + (size_t)b * 16));
            if (_mm512_reduce_min_ps(pref) < KERNA_GDN_GUARD_FLT_MIN) {
                kerna_gdn_fp64_stat_add(&g_kerna_gdn_fp64_flagged, 1);
                __m512 am = kerna_gdn_guard_abs512(s0);
                am = _mm512_max_ps(am, kerna_gdn_guard_abs512(s1));
                am = _mm512_max_ps(am, kerna_gdn_guard_abs512(s2));
                am = _mm512_max_ps(am, kerna_gdn_guard_abs512(s3));
                am = _mm512_max_ps(am, kerna_gdn_guard_abs512(s4));
                am = _mm512_max_ps(am, kerna_gdn_guard_abs512(s5));
                am = _mm512_max_ps(am, kerna_gdn_guard_abs512(s6));
                am = _mm512_max_ps(am, kerna_gdn_guard_abs512(s7));
                am = _mm512_max_ps(am, kerna_gdn_guard_abs512(s8));
                am = _mm512_max_ps(am, kerna_gdn_guard_abs512(s9));
                am = _mm512_max_ps(am, kerna_gdn_guard_abs512(s10));
                am = _mm512_max_ps(am, kerna_gdn_guard_abs512(s11));
                am = _mm512_max_ps(am, kerna_gdn_guard_abs512(s12));
                am = _mm512_max_ps(am, kerna_gdn_guard_abs512(s13));
                am = _mm512_max_ps(am, kerna_gdn_guard_abs512(s14));
                am = _mm512_max_ps(am, kerna_gdn_guard_abs512(s15));
                am = _mm512_max_ps(am, kerna_gdn_guard_abs512(mv));
                double M = (double)_mm512_reduce_max_ps(am);
                __m512 vam = _mm512_setzero_ps();
                for (int b = 0; b < nb; ++b)
                    vam = _mm512_max_ps(vam, kerna_gdn_guard_abs512(
                        _mm512_loadu_ps(v + (size_t)(t0 + b) * D + (size_t)h * 16)));
                {
                    double vm = (double)_mm512_reduce_max_ps(vam);
                    if (vm > M) M = vm;
                }
                if (M < 1.0) M = 1.0;
                double amp = 1.0;
                float UPDg[KERNA_CFDN_CH16 * 16], CBo[KERNA_CFDN_CH16], CINVo[KERNA_CFDN_CH16], FRo[KERNA_CFDN_CH16];
                for (int b = 0; b < nb; ++b) {
                    const float *ss3 = S3 + (size_t)b * 4;
                    const float bb = ss3[0] * (1.0f / 16.0f);
                    const float kk = 1.0f + (1.0f - rho) * (mu2 - 2.0f * ss3[1]);
                    const float ik = kerna_rb_fdiv(1.0f, kk);
                    CBo[b] = cs * bb; CINVo[b] = cs * ik; FRo[b] = 1.0f - cs * cs * bb * ik;
                    for (int i = 0; i < 16; ++i) UPDg[b * 16 + i] = ADR[b * 16 + i] * ik;
                }
                int aff = kerna_cfdn_guard_screen512(AA, BK, UPDg, CBo, CINVo, FRo, nb, 16, M, &amp);
                if (aff < nb) {
                    suspect = 1;
                    gbound = (fmode == 3) ? 1.0e308 : KERNA_GDN_GUARD_REL * (M * (double)KERNA_GDN_GUARD_FLT_MIN) * amp;
                    gS0 = kerna_gdn_guard_scratch(2 * ((size_t)16 * 16 + 16));
                    _mm512_storeu_ps(gS0 + 0 * 16, s0);
                    _mm512_storeu_ps(gS0 + 1 * 16, s1);
                    _mm512_storeu_ps(gS0 + 2 * 16, s2);
                    _mm512_storeu_ps(gS0 + 3 * 16, s3);
                    _mm512_storeu_ps(gS0 + 4 * 16, s4);
                    _mm512_storeu_ps(gS0 + 5 * 16, s5);
                    _mm512_storeu_ps(gS0 + 6 * 16, s6);
                    _mm512_storeu_ps(gS0 + 7 * 16, s7);
                    _mm512_storeu_ps(gS0 + 8 * 16, s8);
                    _mm512_storeu_ps(gS0 + 9 * 16, s9);
                    _mm512_storeu_ps(gS0 + 10 * 16, s10);
                    _mm512_storeu_ps(gS0 + 11 * 16, s11);
                    _mm512_storeu_ps(gS0 + 12 * 16, s12);
                    _mm512_storeu_ps(gS0 + 13 * 16, s13);
                    _mm512_storeu_ps(gS0 + 14 * 16, s14);
                    _mm512_storeu_ps(gS0 + 15 * 16, s15);
                    _mm512_storeu_ps(gS0 + 16 * 16, mv);
                }
            }
        }
        if (!suspect) {
            for (int b = 0; b < nb; ++b) { KERNA_CFDN_V137_DH16_STEP(0); }
            continue;
        }
        guard_vmin_o = _mm512_set1_ps(3.4028234663852886e+38f);
        guard_vmin_e = _mm512_set1_ps(3.4028234663852886e+38f);
        for (int b = 0; b < nb; ++b) { KERNA_CFDN_V137_DH16_STEP(1); }
        {
            double mo = (double)_mm512_reduce_min_ps(guard_vmin_o);
            double me = (double)_mm512_reduce_min_ps(guard_vmin_e);
            if (mo < gbound || me < gbound) {
                const size_t nn = 256;
                float *gm0 = gS0 + nn;
                float *gSout = gS0 + nn + 16;
                float *gmout = gSout + nn;
                kerna_cfdn_fp64_chunk(theta_h, u_h, q, k, v, eb, ww, wd,
                                      gS0, gm0, gSout, gmout, out, t0, nb, D, H, 16, h);
                s0 = _mm512_loadu_ps(gSout + 0 * 16);
                s1 = _mm512_loadu_ps(gSout + 1 * 16);
                s2 = _mm512_loadu_ps(gSout + 2 * 16);
                s3 = _mm512_loadu_ps(gSout + 3 * 16);
                s4 = _mm512_loadu_ps(gSout + 4 * 16);
                s5 = _mm512_loadu_ps(gSout + 5 * 16);
                s6 = _mm512_loadu_ps(gSout + 6 * 16);
                s7 = _mm512_loadu_ps(gSout + 7 * 16);
                s8 = _mm512_loadu_ps(gSout + 8 * 16);
                s9 = _mm512_loadu_ps(gSout + 9 * 16);
                s10 = _mm512_loadu_ps(gSout + 10 * 16);
                s11 = _mm512_loadu_ps(gSout + 11 * 16);
                s12 = _mm512_loadu_ps(gSout + 12 * 16);
                s13 = _mm512_loadu_ps(gSout + 13 * 16);
                s14 = _mm512_loadu_ps(gSout + 14 * 16);
                s15 = _mm512_loadu_ps(gSout + 15 * 16);
                mv = _mm512_loadu_ps(gmout);
                kerna_gdn_fp64_stat_add(&g_kerna_gdn_fp64_triggered, 1);
            }
        }
    }
}

/* dh=32/48/64: W = dh/16 zmm state columns per row, L1-tiled 2-pass state
 * loop; the W-wide context vector m lives in registers.  TRACK != 0 folds
 * |o| / |delta| into the guard trackers. */
/* v1.37.0 wide-head (dh=32/48/64) late-scalar precompute: same v1.35 vector
 * math but stores ADR (shared address, no invk) + one 4-float scalar row S3
 * instead of UPD and the five coefficient arrays; the coefficient math runs
 * in the step (like the dh16 V137 path) using rcp14+Newton for 1/kappa and
 * folds invk*FR into drem2 = frian*delta. */
#define KERNA_CFDN_V137_PRE(BITS, DH)                                                      \
static inline void kerna_cfdn_v137_pre_##BITS(                                             \
        const float *q, const float *k, const float *v, const float *eb,                   \
        const float *ww, const float *wd, const float *mu, float sr,                       \
        float *BK, float *QR, float *AA, float *ADR, float *WV, float *S3,                 \
        float scale, int t0, int nb, int D, int h) {                                       \
    enum { W = (DH) / 16 };                                                                \
    const __m512 vsr = _mm512_set1_ps(sr);                                                 \
    const __m512 vscale_sr = _mm512_set1_ps(scale * sr);                                   \
    for (int b = 0; b < nb; ++b) {                                                         \
        const size_t row = (size_t)(t0 + b) * D + (size_t)h * (DH);                        \
        __m512 qv[W], kv[W], adrv[W];                                                      \
        __m512 vq2 = _mm512_setzero_ps(), vk2 = _mm512_setzero_ps();                       \
        for (int w = 0; w < W; ++w) {                                                      \
            qv[w] = _mm512_loadu_ps(q + row + w * 16);                                     \
            kv[w] = _mm512_loadu_ps(k + row + w * 16);                                     \
            vq2 = _mm512_fmadd_ps(qv[w], qv[w], vq2);                                      \
            vk2 = _mm512_fmadd_ps(kv[w], kv[w], vk2);                                      \
        }                                                                                  \
        float nq, nk;                                                                      \
        kerna_cfdn_hsum2_512(vq2, vk2, &nq, &nk);                                         \
        nq = kerna_fsqrt_nan(nq); nk = kerna_fsqrt_nan(nk);                               \
        if (nq < KERNA_GDN_L2_EPS) nq = KERNA_GDN_L2_EPS;                                  \
        if (nk < KERNA_GDN_L2_EPS) nk = KERNA_GDN_L2_EPS;                                  \
        const __m512 vqs = _mm512_set1_ps(kerna_rb_fdiv(1.0f, nq));                        \
        const __m512 vks = _mm512_set1_ps(kerna_rb_fdiv(1.0f, nk));                        \
        __m512 vbs = _mm512_setzero_ps(), vkm = _mm512_setzero_ps();                       \
        __m512 vaqd = _mm512_setzero_ps();                                                 \
        for (int w = 0; w < W; ++w) {                                                      \
            const __m512 muv = _mm512_loadu_ps(mu + w * 16);                               \
            const __m512 qh = _mm512_mul_ps(qv[w], vqs);                                   \
            const __m512 kh = _mm512_mul_ps(kv[w], vks);                                   \
            const __m512 vv = _mm512_loadu_ps(v + row + w * 16);                           \
            const __m512 bsv = kerna_gdn_v127_sigmoid512(_mm512_loadu_ps(eb + row + w * 16)); \
            const __m512 wsv = kerna_gdn_v127_sigmoid512(_mm512_loadu_ps(ww + row + w * 16)); \
            const __m512 asv = kerna_gdn_v127_sigmoid512(_mm512_loadu_ps(wd + row + w * 16)); \
            const __m512 qd = _mm512_sub_ps(qh, muv);                                      \
            const __m512 adr = _mm512_mul_ps(vsr, _mm512_sub_ps(kh, muv));                 \
            const size_t off = (size_t)b * (DH) + w * 16;                                  \
            _mm512_storeu_ps(BK + off, _mm512_mul_ps(_mm512_mul_ps(bsv, adr), asv));      \
            _mm512_storeu_ps(QR + off, _mm512_mul_ps(_mm512_mul_ps(asv, qd), vscale_sr)); \
            _mm512_storeu_ps(AA + off, asv);                                               \
            _mm512_storeu_ps(WV + off, _mm512_mul_ps(wsv, vv));                            \
            _mm512_storeu_ps(ADR + off, adr);                                             \
            adrv[w] = adr;                                                                 \
            vbs = _mm512_add_ps(vbs, bsv);                                                 \
            vkm = _mm512_fmadd_ps(kh, muv, vkm);                                           \
            vaqd = _mm512_fmadd_ps(adr, qd, vaqd);                                         \
        }                                                                                  \
        float bsum, km, aqd;                                                               \
        kerna_cfdn_hsum3_512(vbs, vkm, vaqd, &bsum, &km, &aqd);                            \
        S3[(size_t)b * 4 + 0] = bsum; S3[(size_t)b * 4 + 1] = km; S3[(size_t)b * 4 + 2] = aqd; \
    }                                                                                      \
}
KERNA_CFDN_V137_PRE(32, 32)
KERNA_CFDN_V137_PRE(48, 48)
KERNA_CFDN_V137_PRE(64, 64)

#define KERNA_CFDN_V137_WIDE_STEP(DH, W, TRACK)                                            \
    do {                                                                                   \
        __m512 pred[W], oa[W], delta[W], mnew[W], drem2[W], o[W];                          \
        for (int w = 0; w < W; ++w) { pred[w] = _mm512_setzero_ps(); oa[w] = _mm512_setzero_ps(); } \
        for (int i = 0; i < (DH); ++i) {                                                   \
            __m512 bi = _mm512_set1_ps(BK[(size_t)b * (DH) + i]);                          \
            __m512 qi = _mm512_set1_ps(QR[(size_t)b * (DH) + i]);                          \
            const float *srow = S + (size_t)i * (DH);                                      \
            for (int w = 0; w < W; ++w) {                                                  \
                __m512 sv = _mm512_loadu_ps(srow + w * 16);                                \
                pred[w] = _mm512_fmadd_ps(bi, sv, pred[w]);                                \
                oa[w] = _mm512_fmadd_ps(qi, sv, oa[w]);                                    \
            }                                                                              \
        }                                                                                  \
        const float *ss3 = S3 + (size_t)b * 4;                                             \
        const float beta = ss3[0] * (1.0f / (float)(DH));                                        \
        const float kappa = 1.0f + (1.0f - rho) * (mu2 - 2.0f * ss3[1]);                   \
        __m128 rcp = _mm_rcp14_ps(_mm_set_ss(kappa));                                      \
        const float invk = _mm_cvtss_f32(_mm_mul_ps(rcp, _mm_fnmadd_ps(_mm_set_ss(kappa), rcp, _mm_set1_ps(2.0f)))); \
        const float cb = cs * beta;                                                        \
        const float cinv = cs * invk;                                                      \
        const float fr = 1.0f - cs * cs * beta * invk;                                     \
        const float adq = scale * sr * ss3[2];                                             \
        const float frinv = fr * invk;                                                     \
        const float cr = scale * cs;                                                       \
        float ms = 0.0f;                                                                   \
        for (int w = 0; w < W; ++w) {                                                      \
            delta[w] = _mm512_fnmadd_ps(_mm512_set1_ps(cb), mv[w],                         \
                    _mm512_sub_ps(_mm512_loadu_ps(WV + (size_t)b * (DH) + w * 16), pred[w])); \
            mnew[w] = _mm512_fmadd_ps(_mm512_set1_ps(cinv), delta[w], mv[w]);              \
            drem2[w] = _mm512_mul_ps(_mm512_set1_ps(frinv), delta[w]);                     \
            o[w] = _mm512_fmadd_ps(_mm512_set1_ps(adq), drem2[w],                          \
                    _mm512_fmadd_ps(_mm512_set1_ps(cr), mnew[w], oa[w]));                  \
            ms += _mm512_reduce_add_ps(_mm512_mul_ps(o[w], o[w]));                         \
            mv[w] = mnew[w];                                                               \
        }                                                                                  \
        if (TRACK) {                                                                       \
            for (int w = 0; w < W; ++w) {                                                  \
                guard_vmin_o = _mm512_min_ps(guard_vmin_o, kerna_gdn_guard_abs512(o[w]));  \
                guard_vmin_e = _mm512_min_ps(guard_vmin_e, kerna_gdn_guard_abs512(delta[w])); \
            }                                                                              \
        }                                                                                  \
        ms = ms / (float)(DH) + KERNA_RMS_EPS;                                             \
        __m512 rv = kerna_gdn2_rsqrt512(_mm512_set1_ps(ms));                               \
        for (int w = 0; w < W; ++w)                                                        \
            _mm512_storeu_ps(out + (size_t)(t0 + b) * D + (size_t)h * (DH) + w * 16,       \
                             _mm512_mul_ps(o[w], rv));                                     \
        for (int i = 0; i < (DH); ++i) {                                                   \
            __m512 ai = _mm512_set1_ps(AA[(size_t)b * (DH) + i]);                          \
            __m512 ui = _mm512_set1_ps(ADR[(size_t)b * (DH) + i]);                         \
            float *srow = S + (size_t)i * (DH);                                            \
            for (int w = 0; w < W; ++w)                                                    \
                _mm512_storeu_ps(srow + w * 16,                                            \
                    _mm512_fmadd_ps(ui, drem2[w], _mm512_mul_ps(_mm512_loadu_ps(srow + w * 16), ai))); \
        }                                                                                  \
    } while (0)

#define KERNA_CFDN_V137_DEFINE_WIDE_AVX512(NAME, DH, W, CH, PRE)                           \
static KERNA_GDN2_NOINLINE void NAME(                                                      \
        const float *q, const float *k, const float *v, const float *eb,                   \
        const float *ww, const float *wd, const float *mu, float rho, float sr,            \
        float cs, float mu2, float theta_h, const float *u_h, float *out,                  \
        int T, int D, int H, int h, int chunk) {                                           \
    const int fmode = kerna_gdn_fp64_mode();                                               \
    if (fmode == 2) {                                                                      \
        kerna_cfdn_fp64_scan(theta_h, u_h, q, k, v, eb, ww, wd, out, T, D, H, (DH), h, chunk); \
        return;                                                                            \
    }                                                                                      \
    const int guard = (fmode == 1 || fmode == 3);                                          \
    float S[(DH) * (DH)];                                                                  \
    float BK[CH * (DH)], QR[CH * (DH)], AA[CH * (DH)], ADR[CH * (DH)], WV[CH * (DH)];      \
    float S3[CH * 4];                                                                      \
    __m512 mv[W];                                                                          \
    __m512 guard_vmin_o, guard_vmin_e;                                                     \
    memset(S, 0, sizeof(S));                                                               \
    for (int w = 0; w < W; ++w) mv[w] = _mm512_setzero_ps();                               \
    const float scale = 1.0f / sqrtf((float)(DH));                                         \
    for (int t0 = 0; t0 < T; t0 += chunk) {                                                \
        int nb = T - t0 < chunk ? T - t0 : chunk;                                          \
        PRE(q, k, v, eb, ww, wd, mu, sr, BK, QR, AA, ADR, WV, S3, scale, t0, nb, D, h);    \
        if (guard) {                                                                       \
            kerna_gdn_fp64_stat_add(&g_kerna_gdn_fp64_chunks, 1);                          \
            __m512 pref = _mm512_set1_ps(1.0f);                                            \
            for (int b = 0; b < nb; ++b) {                                                 \
                const float *arow = AA + (size_t)b * (DH);                                 \
                for (int w = 0; w < W; ++w)                                                \
                    pref = _mm512_mul_ps(pref, _mm512_loadu_ps(arow + w * 16));            \
            }                                                                              \
            if (_mm512_reduce_min_ps(pref) < KERNA_GDN_GUARD_FLT_MIN) {                    \
                kerna_gdn_fp64_stat_add(&g_kerna_gdn_fp64_flagged, 1);                     \
                double M = kerna_gdn_guard_maxabs(S, (DH) * (DH));                         \
                for (int w = 0; w < W; ++w) {                                              \
                    float mt[16];                                                          \
                    _mm512_storeu_ps(mt, mv[w]);                                           \
                    double mm = kerna_gdn_guard_maxabs(mt, 16);                            \
                    if (mm > M) M = mm;                                                    \
                }                                                                          \
                for (int b = 0; b < nb; ++b) {                                             \
                    double vm = kerna_gdn_guard_maxabs(v + (size_t)(t0 + b) * D + (size_t)h * (DH), (DH)); \
                    if (vm > M) M = vm;                                                    \
                }                                                                          \
                if (M < 1.0) M = 1.0;                                                      \
                double amp = 1.0;                                                          \
                float UPDg[CH * (DH)], CBo[CH], CINVo[CH], FRo[CH];                        \
                for (int b = 0; b < nb; ++b) {                                             \
                    const float *ss3 = S3 + (size_t)b * 4;                                 \
                    const float bb = ss3[0] * (1.0f / (float)(DH));                              \
                    const float kk = 1.0f + (1.0f - rho) * (mu2 - 2.0f * ss3[1]);          \
                    const float ik = kerna_rb_fdiv(1.0f, kk);                              \
                    CBo[b] = cs * bb; CINVo[b] = cs * ik; FRo[b] = 1.0f - cs * cs * bb * ik; \
                    for (int i = 0; i < (DH); ++i) UPDg[b * (DH) + i] = ADR[b * (DH) + i] * ik; \
                }                                                                          \
                int aff = kerna_cfdn_guard_screen512(AA, BK, UPDg, CBo, CINVo, FRo, nb, (DH), M, &amp); \
                if (aff < nb) {                                                            \
                    double gbound = (fmode == 3) ? 1.0e308 : KERNA_GDN_GUARD_REL * (M * (double)KERNA_GDN_GUARD_FLT_MIN) * amp; \
                    const size_t nn = (size_t)(DH) * (DH);                                 \
                    float *gS0 = kerna_gdn_guard_scratch(2 * (nn + (DH)));                 \
                    memcpy(gS0, S, nn * sizeof(float));                                    \
                    for (int w = 0; w < W; ++w) _mm512_storeu_ps(gS0 + nn + w * 16, mv[w]); \
                    guard_vmin_o = _mm512_set1_ps(3.4028234663852886e+38f);                \
                    guard_vmin_e = _mm512_set1_ps(3.4028234663852886e+38f);                \
                    for (int b = 0; b < nb; ++b) { KERNA_CFDN_V137_WIDE_STEP(DH, W, 1); }  \
                    if ((double)_mm512_reduce_min_ps(guard_vmin_o) < gbound ||             \
                        (double)_mm512_reduce_min_ps(guard_vmin_e) < gbound) {             \
                        float *gm0 = gS0 + nn;                                             \
                        float *gSout = gS0 + nn + (DH);                                    \
                        float *gmout = gSout + nn;                                         \
                        kerna_cfdn_fp64_chunk(theta_h, u_h, q, k, v, eb, ww, wd,           \
                                              gS0, gm0, gSout, gmout, out, t0, nb, D, H, (DH), h); \
                        memcpy(S, gSout, nn * sizeof(float));                              \
                        for (int w = 0; w < W; ++w) mv[w] = _mm512_loadu_ps(gmout + w * 16); \
                        kerna_gdn_fp64_stat_add(&g_kerna_gdn_fp64_triggered, 1);           \
                    }                                                                      \
                    continue;                                                              \
                }                                                                          \
            }                                                                              \
        }                                                                                  \
        for (int b = 0; b < nb; ++b) { KERNA_CFDN_V137_WIDE_STEP(DH, W, 0); }              \
    }                                                                                      \
}
KERNA_CFDN_V137_DEFINE_WIDE_AVX512(kerna_cfdn_head32_avx512, 32, 2, 16, kerna_cfdn_v137_pre_32)
KERNA_CFDN_V137_DEFINE_WIDE_AVX512(kerna_cfdn_head48_avx512, 48, 3, KERNA_CFDN_CHWIDE, kerna_cfdn_v137_pre_48)
KERNA_CFDN_V137_DEFINE_WIDE_AVX512(kerna_cfdn_head64_avx512, 64, 4, KERNA_CFDN_CHWIDE, kerna_cfdn_v137_pre_64)

#define KERNA_CFDN_V135_WIDE_STEP(DH, W, TRACK)                                            \
    do {                                                                                   \
        __m512 pred[W], oa[W], delta[W], mnew[W], drem[W], o[W];                           \
        for (int w = 0; w < W; ++w) { pred[w] = _mm512_setzero_ps(); oa[w] = _mm512_setzero_ps(); } \
        for (int i = 0; i < (DH); ++i) {                                                   \
            __m512 bi = _mm512_set1_ps(BK[(size_t)b * (DH) + i]);                          \
            __m512 qi = _mm512_set1_ps(QR[(size_t)b * (DH) + i]);                          \
            const float *srow = S + (size_t)i * (DH);                                      \
            for (int w = 0; w < W; ++w) {                                                  \
                __m512 sv = _mm512_loadu_ps(srow + w * 16);                                \
                pred[w] = _mm512_fmadd_ps(bi, sv, pred[w]);                                \
                oa[w] = _mm512_fmadd_ps(qi, sv, oa[w]);                                    \
            }                                                                              \
        }                                                                                  \
        float ms = 0.0f;                                                                   \
        for (int w = 0; w < W; ++w) {                                                      \
            delta[w] = _mm512_fnmadd_ps(_mm512_set1_ps(CB[b]), mv[w],                      \
                    _mm512_sub_ps(_mm512_loadu_ps(WV + (size_t)b * (DH) + w * 16), pred[w])); \
            mnew[w] = _mm512_fmadd_ps(_mm512_set1_ps(CINV[b]), delta[w], mv[w]);           \
            drem[w] = _mm512_mul_ps(_mm512_set1_ps(FR[b]), delta[w]);                      \
            o[w] = _mm512_fmadd_ps(_mm512_set1_ps(RC[b]), drem[w],                         \
                    _mm512_fmadd_ps(_mm512_set1_ps(CR[b]), mnew[w], oa[w]));               \
            ms += _mm512_reduce_add_ps(_mm512_mul_ps(o[w], o[w]));                         \
            mv[w] = mnew[w];                                                               \
        }                                                                                  \
        if (TRACK) {                                                                       \
            for (int w = 0; w < W; ++w) {                                                  \
                guard_vmin_o = _mm512_min_ps(guard_vmin_o, kerna_gdn_guard_abs512(o[w]));  \
                guard_vmin_e = _mm512_min_ps(guard_vmin_e, kerna_gdn_guard_abs512(delta[w])); \
            }                                                                              \
        }                                                                                  \
        ms = ms / (float)(DH) + KERNA_RMS_EPS;                                             \
        __m512 rv = kerna_gdn2_rsqrt512(_mm512_set1_ps(ms));                               \
        for (int w = 0; w < W; ++w)                                                        \
            _mm512_storeu_ps(out + (size_t)(t0 + b) * D + (size_t)h * (DH) + w * 16,       \
                             _mm512_mul_ps(o[w], rv));                                     \
        for (int i = 0; i < (DH); ++i) {                                                   \
            __m512 ai = _mm512_set1_ps(AA[(size_t)b * (DH) + i]);                          \
            __m512 ui = _mm512_set1_ps(UPD[(size_t)b * (DH) + i]);                         \
            float *srow = S + (size_t)i * (DH);                                            \
            for (int w = 0; w < W; ++w)                                                    \
                _mm512_storeu_ps(srow + w * 16,                                            \
                    _mm512_fmadd_ps(ui, drem[w], _mm512_mul_ps(_mm512_loadu_ps(srow + w * 16), ai))); \
        }                                                                                  \
    } while (0)

#define KERNA_CFDN_V135_DEFINE_WIDE_AVX512(NAME, DH, W, CH, PRE)                           \
static KERNA_GDN2_NOINLINE void NAME(                                                      \
        const float *q, const float *k, const float *v, const float *eb,                   \
        const float *ww, const float *wd, const float *mu, float rho, float sr,            \
        float cs, float mu2, float theta_h, const float *u_h, float *out,                  \
        int T, int D, int H, int h, int chunk) {                                           \
    const int fmode = kerna_gdn_fp64_mode();                                               \
    if (fmode == 2) {                                                                      \
        kerna_cfdn_fp64_scan(theta_h, u_h, q, k, v, eb, ww, wd, out, T, D, H, (DH), h, chunk); \
        return;                                                                            \
    }                                                                                      \
    const int guard = (fmode == 1 || fmode == 3);                                          \
    float S[(DH) * (DH)];                                                                  \
    float BK[CH * (DH)], QR[CH * (DH)], AA[CH * (DH)], UPD[CH * (DH)], WV[CH * (DH)];      \
    float CB[CH], CINV[CH], RC[CH], FR[CH], CR[CH];                                        \
    __m512 mv[W];                                                                          \
    __m512 guard_vmin_o, guard_vmin_e;                                                     \
    memset(S, 0, sizeof(S));                                                               \
    for (int w = 0; w < W; ++w) mv[w] = _mm512_setzero_ps();                               \
    const float scale = 1.0f / sqrtf((float)(DH));                                         \
    for (int t0 = 0; t0 < T; t0 += chunk) {                                                \
        int nb = T - t0 < chunk ? T - t0 : chunk;                                          \
        PRE(q, k, v, eb, ww, wd, mu, rho, sr, cs, mu2,                                     \
            BK, QR, AA, UPD, WV, CB, CINV, RC, FR, CR, scale, t0, nb, D, h);               \
        if (guard) {                                                                       \
            kerna_gdn_fp64_stat_add(&g_kerna_gdn_fp64_chunks, 1);                          \
            __m512 pref = _mm512_set1_ps(1.0f);                                            \
            for (int b = 0; b < nb; ++b) {                                                 \
                const float *arow = AA + (size_t)b * (DH);                                 \
                for (int w = 0; w < W; ++w)                                                \
                    pref = _mm512_mul_ps(pref, _mm512_loadu_ps(arow + w * 16));            \
            }                                                                              \
            if (_mm512_reduce_min_ps(pref) < KERNA_GDN_GUARD_FLT_MIN) {                    \
                kerna_gdn_fp64_stat_add(&g_kerna_gdn_fp64_flagged, 1);                     \
                double M = kerna_gdn_guard_maxabs(S, (DH) * (DH));                         \
                for (int w = 0; w < W; ++w) {                                              \
                    float mt[16];                                                          \
                    _mm512_storeu_ps(mt, mv[w]);                                           \
                    double mm = kerna_gdn_guard_maxabs(mt, 16);                            \
                    if (mm > M) M = mm;                                                    \
                }                                                                          \
                for (int b = 0; b < nb; ++b) {                                             \
                    double vm = kerna_gdn_guard_maxabs(v + (size_t)(t0 + b) * D + (size_t)h * (DH), (DH)); \
                    if (vm > M) M = vm;                                                    \
                }                                                                          \
                if (M < 1.0) M = 1.0;                                                      \
                double amp = 1.0;                                                          \
                int aff = kerna_cfdn_guard_screen512(AA, BK, UPD, CB, CINV, FR, nb, (DH), M, &amp); \
                if (aff < nb) {                                                            \
                    double gbound = (fmode == 3) ? 1.0e308 : KERNA_GDN_GUARD_REL * (M * (double)KERNA_GDN_GUARD_FLT_MIN) * amp; \
                    const size_t nn = (size_t)(DH) * (DH);                                 \
                    float *gS0 = kerna_gdn_guard_scratch(2 * (nn + (DH)));                 \
                    memcpy(gS0, S, nn * sizeof(float));                                    \
                    for (int w = 0; w < W; ++w) _mm512_storeu_ps(gS0 + nn + w * 16, mv[w]); \
                    guard_vmin_o = _mm512_set1_ps(3.4028234663852886e+38f);                \
                    guard_vmin_e = _mm512_set1_ps(3.4028234663852886e+38f);                \
                    for (int b = 0; b < nb; ++b) { KERNA_CFDN_V135_WIDE_STEP(DH, W, 1); }  \
                    if ((double)_mm512_reduce_min_ps(guard_vmin_o) < gbound ||             \
                        (double)_mm512_reduce_min_ps(guard_vmin_e) < gbound) {             \
                        float *gm0 = gS0 + nn;                                             \
                        float *gSout = gS0 + nn + (DH);                                    \
                        float *gmout = gSout + nn;                                         \
                        kerna_cfdn_fp64_chunk(theta_h, u_h, q, k, v, eb, ww, wd,           \
                                              gS0, gm0, gSout, gmout, out, t0, nb, D, H, (DH), h); \
                        memcpy(S, gSout, nn * sizeof(float));                              \
                        for (int w = 0; w < W; ++w) mv[w] = _mm512_loadu_ps(gmout + w * 16); \
                        kerna_gdn_fp64_stat_add(&g_kerna_gdn_fp64_triggered, 1);           \
                    }                                                                      \
                    continue;                                                              \
                }                                                                          \
            }                                                                              \
        }                                                                                  \
        for (int b = 0; b < nb; ++b) { KERNA_CFDN_V135_WIDE_STEP(DH, W, 0); }              \
    }                                                                                      \
}
#endif /* KERNA_HAS_AVX512 */

/* scalar token step (pre-scaled QR / rc / cr like the AVX path):
 *   o_j = oa_j + rc drem_j + cr mnew_j;  m' = m + cinv delta;
 *   drem = fr delta;  S_i = a_i S_i + upd_i drem.  min_o/min_d (non-NULL in
 * an underflow-flagged chunk) fold min|o| / min|delta| into the guard. */
static void kerna_cfdn_step_scalar(float *S, float *m, float *out, int dh,
                                   const float *bk, const float *qr, const float *aa,
                                   const float *up, const float *wv,
                                   float cb, float cinv, float rc, float fr, float cr,
                                   double *min_o, double *min_d) {
    float pred[KERNA_GDN2_MAX_DH], oa[KERNA_GDN2_MAX_DH], drem[KERNA_GDN2_MAX_DH];
    float o[KERNA_GDN2_MAX_DH], mnew[KERNA_GDN2_MAX_DH], delta[KERNA_GDN2_MAX_DH];
    for (int j = 0; j < dh; ++j) { pred[j] = 0.0f; oa[j] = 0.0f; }
    for (int i = 0; i < dh; ++i) {
        const float bi = bk[i], qi = qr[i];
        const float *srow = S + (size_t)i * dh;
        for (int j = 0; j < dh; ++j) {
            const float sv = srow[j];
            pred[j] += bi * sv;
            oa[j] += qi * sv;
        }
    }
    float ms = 0.0f;
    for (int j = 0; j < dh; ++j) {
        const float dj = wv[j] - pred[j] - cb * m[j];
        const float mj = m[j] + cinv * dj;
        const float drj = fr * dj;
        const float oj = oa[j] + rc * drj + cr * mj;
        delta[j] = dj; drem[j] = drj; mnew[j] = mj; o[j] = oj;
        ms += oj * oj;
        if (min_o) {
            const double ao = fabs((double)oj), ad = fabs((double)dj);
            if (ao < *min_o) *min_o = ao;
            if (ad < *min_d) *min_d = ad;
        }
    }
    ms = ms / (float)dh + KERNA_RMS_EPS;
    const float r = 1.0f / sqrtf(ms);
    for (int j = 0; j < dh; ++j) {
        out[j] = o[j] * r;
        m[j] = mnew[j];
    }
    for (int i = 0; i < dh; ++i) {
        const float ai = aa[i], ui = up[i];
        float *srow = S + (size_t)i * dh;
        for (int j = 0; j < dh; ++j) srow[j] = ai * srow[j] + ui * drem[j];
    }
}

/* scalar CFDN path (dh 1..64; KERNA_SIMD=scalar or dh % 16 != 0): chunked
 * precompute (same buffers as the AVX path) + step, with the same FP64
 * guard / mode handling as the AVX kernels. */
static void kerna_cfdn_head_scalar(const float *q, const float *k, const float *v,
                                   const float *eb, const float *ww, const float *wd,
                                   const float *mu, float rho, float sr, float cs, float mu2,
                                   float theta_h, const float *u_h, float *out,
                                   int T, int D, int H, int dh, int h, int chunk) {
    const int fmode = kerna_gdn_fp64_mode();
    if (fmode == 2) {
        kerna_cfdn_fp64_scan(theta_h, u_h, q, k, v, eb, ww, wd, out, T, D, H, dh, h, chunk);
        return;
    }
    const int guard = (fmode == 1 || fmode == 3);
    float S[KERNA_GDN2_MAX_DH * KERNA_GDN2_MAX_DH];
    float m[KERNA_GDN2_MAX_DH];
    int nn = dh * dh;
    if (nn > KERNA_GDN_STACK_MAX || dh > KERNA_GDN2_MAX_DH)
        kerna_fatal("cfdn_scan: head dim too large (dh <= 64 required)");
    memset(S, 0, (size_t)nn * sizeof(float));
    memset(m, 0, (size_t)dh * sizeof(float));
    const float scale = 1.0f / sqrtf((float)dh);
    float BK[KERNA_GDN2_MAX_CHUNK * KERNA_GDN2_MAX_DH], QR[KERNA_GDN2_MAX_CHUNK * KERNA_GDN2_MAX_DH];
    float AA[KERNA_GDN2_MAX_CHUNK * KERNA_GDN2_MAX_DH], UPD[KERNA_GDN2_MAX_CHUNK * KERNA_GDN2_MAX_DH];
    float WV[KERNA_GDN2_MAX_CHUNK * KERNA_GDN2_MAX_DH];
    float CB[KERNA_GDN2_MAX_CHUNK], CINV[KERNA_GDN2_MAX_CHUNK], RC[KERNA_GDN2_MAX_CHUNK];
    float FR[KERNA_GDN2_MAX_CHUNK], CR[KERNA_GDN2_MAX_CHUNK];
    const float cr_s = scale * cs;
    for (int t0 = 0; t0 < T; t0 += chunk) {
        int nb = T - t0;
        if (nb > chunk) nb = chunk;
        for (int b = 0; b < nb; ++b) {
            const size_t row = (size_t)(t0 + b) * D + (size_t)h * dh;
            const float *src_q = q + row, *src_k = k + row, *src_v = v + row;
            const float *src_e = eb + row, *src_w = ww + row, *src_d = wd + row;
            float *bk = BK + (size_t)b * dh, *qr = QR + (size_t)b * dh;
            float *aa = AA + (size_t)b * dh, *up = UPD + (size_t)b * dh, *wv = WV + (size_t)b * dh;
            float nq = 0.0f, nk = 0.0f;
            for (int i = 0; i < dh; ++i) { nq += src_q[i] * src_q[i]; nk += src_k[i] * src_k[i]; }
            nq = sqrtf(nq); nk = sqrtf(nk);
            if (nq < KERNA_GDN_L2_EPS) nq = KERNA_GDN_L2_EPS;
            if (nk < KERNA_GDN_L2_EPS) nk = KERNA_GDN_L2_EPS;
            float qs = 1.0f / nq, ks = 1.0f / nk;
            float bsum = 0.0f, km = 0.0f, aqd = 0.0f;
            for (int i = 0; i < dh; ++i) {
                float qi = src_q[i] * qs, ki = src_k[i] * ks;
                float b = kerna_gdn2_sigmoidf(src_e[i]);
                float a = kerna_gdn2_sigmoidf(src_d[i]);
                float qd = qi - mu[i];
                float adr = sr * (ki - mu[i]);
                bk[i] = b * adr * a;
                qr[i] = scale * (sr * a) * qd;
                aa[i] = a;
                up[i] = adr;
                wv[i] = kerna_gdn2_sigmoidf(src_w[i]) * src_v[i];
                bsum += b; km += ki * mu[i]; aqd += adr * qd;
            }
            float beta = bsum / (float)dh;
            float kappa = 1.0f + (1.0f - rho) * (mu2 - 2.0f * km);
            float invk = 1.0f / kappa;
            for (int i = 0; i < dh; ++i) up[i] *= invk;
            CB[b] = cs * beta;
            CINV[b] = cs * invk;
            RC[b] = scale * sr * aqd * invk;
            FR[b] = 1.0f - cs * cs * beta * invk;
            CR[b] = cr_s;
        }
        int suspect = 0;
        double gbound = 0.0, mo = 1.0e300, me = 1.0e300;
        float *gS0 = NULL;
        if (guard) {
            kerna_gdn_fp64_stat_add(&g_kerna_gdn_fp64_chunks, 1);
            double prod = 1.0;
            for (int b = 0; b < nb; ++b) {
                const float *arow = AA + (size_t)b * dh;
                float am = arow[0];
                for (int i = 1; i < dh; ++i) if (arow[i] < am) am = arow[i];
                prod *= (double)am;
            }
            if (prod < (double)KERNA_GDN_GUARD_FLT_MIN) {
                kerna_gdn_fp64_stat_add(&g_kerna_gdn_fp64_flagged, 1);
                double M = kerna_gdn_guard_maxabs(S, nn);
                double mm = kerna_gdn_guard_maxabs(m, dh);
                if (mm > M) M = mm;
                for (int b = 0; b < nb; ++b) {
                    double vm = kerna_gdn_guard_maxabs(v + (size_t)(t0 + b) * D + (size_t)h * dh, dh);
                    if (vm > M) M = vm;
                }
                if (M < 1.0) M = 1.0;
                double amp = 1.0;
                int aff = kerna_cfdn_guard_screen(AA, BK, UPD, CB, CINV, FR, nb, dh, M, &amp);
                if (aff < nb) {
                    suspect = 1;
                    gbound = (fmode == 3) ? 1.0e308 : KERNA_GDN_GUARD_REL * (M * (double)KERNA_GDN_GUARD_FLT_MIN) * amp;
                    gS0 = kerna_gdn_guard_scratch(2 * ((size_t)nn + dh));
                    memcpy(gS0, S, (size_t)nn * sizeof(float));
                    memcpy(gS0 + nn, m, (size_t)dh * sizeof(float));
                }
            }
        }
        for (int b = 0; b < nb; ++b) {
            kerna_cfdn_step_scalar(S, m, out + (size_t)(t0 + b) * D + (size_t)h * dh, dh,
                                   BK + (size_t)b * dh, QR + (size_t)b * dh, AA + (size_t)b * dh,
                                   UPD + (size_t)b * dh, WV + (size_t)b * dh,
                                   CB[b], CINV[b], RC[b], FR[b], CR[b],
                                   suspect ? &mo : NULL, suspect ? &me : NULL);
        }
        if (suspect && (mo < gbound || me < gbound)) {
            float *gm0 = gS0 + nn;
            float *gSout = gS0 + nn + dh;
            float *gmout = gSout + nn;
            kerna_cfdn_fp64_chunk(theta_h, u_h, q, k, v, eb, ww, wd,
                                  gS0, gm0, gSout, gmout, out, t0, nb, D, H, dh, h);
            memcpy(S, gSout, (size_t)nn * sizeof(float));
            memcpy(m, gmout, (size_t)dh * sizeof(float));
            kerna_gdn_fp64_stat_add(&g_kerna_gdn_fp64_triggered, 1);
        }
    }
}

typedef struct {
    KernaTensor *out;
    const KernaTensor *q, *k, *v, *eb, *ww, *wd, *theta, *u;
    int T, D, H, dh;
    int avx_w;
    int chunk;
} KernaCfdnJob;

static void kerna_cfdn_worker(void *argp, int tid, int nth) {
    KernaCfdnJob *j = (KernaCfdnJob *)argp;
    float mu[KERNA_GDN2_MAX_DH];
    for (int h = tid; h < j->H; h += nth) {
        float rho, sr, cs, mu2;
        kerna_cfdn_head_params(j->theta->d, j->u->d, h, j->dh, mu, &rho, &sr, &cs, &mu2);
        const float theta_h = j->theta->d[h];
        const float *u_h = j->u->d + (size_t)h * j->dh;
#if KERNA_HAS_AVX512
        if (j->avx_w == 1) {
            kerna_cfdn_head16_avx512(j->q->d, j->k->d, j->v->d, j->eb->d, j->ww->d,
                                     j->wd->d, mu, rho, sr, cs, mu2, theta_h, u_h,
                                     j->out->d, j->T, j->D, j->H, h, j->chunk);
            continue;
        }
        if (j->avx_w == 2) {
            kerna_cfdn_head32_avx512(j->q->d, j->k->d, j->v->d, j->eb->d, j->ww->d,
                                     j->wd->d, mu, rho, sr, cs, mu2, theta_h, u_h,
                                     j->out->d, j->T, j->D, j->H, h, j->chunk);
            continue;
        }
        if (j->avx_w == 3) {
            kerna_cfdn_head48_avx512(j->q->d, j->k->d, j->v->d, j->eb->d, j->ww->d,
                                     j->wd->d, mu, rho, sr, cs, mu2, theta_h, u_h,
                                     j->out->d, j->T, j->D, j->H, h, j->chunk);
            continue;
        }
        if (j->avx_w == 4) {
            kerna_cfdn_head64_avx512(j->q->d, j->k->d, j->v->d, j->eb->d, j->ww->d,
                                     j->wd->d, mu, rho, sr, cs, mu2, theta_h, u_h,
                                     j->out->d, j->T, j->D, j->H, h, j->chunk);
            continue;
        }
#endif
        kerna_cfdn_head_scalar(j->q->d, j->k->d, j->v->d, j->eb->d, j->ww->d, j->wd->d,
                               mu, rho, sr, cs, mu2, theta_h, u_h, j->out->d,
                               j->T, j->D, j->H, j->dh, h, j->chunk);
    }
}

static void kerna_cfdn_scan(KernaCtx *ctx, KernaTensor *out,
                            const KernaTensor *q, const KernaTensor *k, const KernaTensor *v,
                            const KernaTensor *eb, const KernaTensor *ww, const KernaTensor *wd,
                            const KernaTensor *theta, const KernaTensor *u, int H) {
    int T = q->rows, D = q->cols;
    if (T < 1) kerna_fatal("cfdn_scan: empty sequence");
    if (H < 1 || D % H != 0) kerna_fatal("cfdn_scan: q width must be divisible by head count");
    int dh = D / H;
    if (dh < 1 || dh > KERNA_GDN2_MAX_DH)
        kerna_fatal("cfdn_scan: head dim too large (dh <= 64 required)");
    if (theta->rows != H || theta->cols != 1)
        kerna_fatal("cfdn_scan: theta must be [H, 1]");
    if (u->rows != H || u->cols != dh)
        kerna_fatal("cfdn_scan: u must be [H, dh]");
    KernaCfdnJob j;
    j.out = out; j.q = q; j.k = k; j.v = v; j.eb = eb; j.ww = ww; j.wd = wd;
    j.theta = theta; j.u = u;
    j.T = T; j.D = D; j.H = H; j.dh = dh;
    j.avx_w = (kerna_simd_enabled() && dh <= 64 && (dh % 16) == 0) ? dh / 16 : 0;
    j.chunk = kerna_cfdn_chunk(dh);
    long long work = (long long)T * H * dh * dh;
    if (ctx->pool && H > 1 && work >= 200000LL) {
        kerna_pool_run(ctx->pool, kerna_cfdn_worker, &j);
    } else {
        kerna_cfdn_worker(&j, 0, 1);
    }
}

/* v1.28.0 gdn2_scan head dispatch: v1.28 fused-precompute kernels by default,
 * frozen v1.27 kernels under KERNA_GDN_V127=1. */
static void kerna_gdn2_v127_worker(KernaGdn2Job *j, int h) {
#if KERNA_HAS_AVX512
    const int legacy = kerna_gdn_v127_enabled();
    if (j->avx_w == 1) {
        if (legacy)
            kerna_gdn2_v127_head16_avx512_tiled(j->q->d, j->k->d, j->v->d, j->eb->d, j->ww->d,
                                                j->wd->d, j->out->d, j->T, j->D, j->H, h, j->chunk);
        else
            kerna_gdn2_v128_head16_avx512_tiled(j->q->d, j->k->d, j->v->d, j->eb->d, j->ww->d,
                                                j->wd->d, j->out->d, j->T, j->D, j->H, h, j->chunk);
        return;
    }
    if (j->avx_w == 2) {
        if (legacy)
            kerna_gdn2_v127_head32_avx512_tiled(j->q->d, j->k->d, j->v->d, j->eb->d, j->ww->d,
                                                j->wd->d, j->out->d, j->T, j->D, j->H, h, j->chunk);
        else
            kerna_gdn2_v128_head32_avx512_tiled(j->q->d, j->k->d, j->v->d, j->eb->d, j->ww->d,
                                                j->wd->d, j->out->d, j->T, j->D, j->H, h, j->chunk);
        return;
    }
    if (j->avx_w == 3) {
        if (legacy)
            kerna_gdn2_v127_head48_avx512_tiled(j->q->d, j->k->d, j->v->d, j->eb->d, j->ww->d,
                                                j->wd->d, j->out->d, j->T, j->D, j->H, h, j->chunk);
        else
            kerna_gdn2_v128_head48_avx512_tiled(j->q->d, j->k->d, j->v->d, j->eb->d, j->ww->d,
                                                j->wd->d, j->out->d, j->T, j->D, j->H, h, j->chunk);
        return;
    }
    if (j->avx_w == 4) {
        if (legacy)
            kerna_gdn2_v127_head64_avx512_tiled(j->q->d, j->k->d, j->v->d, j->eb->d, j->ww->d,
                                                j->wd->d, j->out->d, j->T, j->D, j->H, h, j->chunk);
        else
            kerna_gdn2_v128_head64_avx512_tiled(j->q->d, j->k->d, j->v->d, j->eb->d, j->ww->d,
                                                j->wd->d, j->out->d, j->T, j->D, j->H, h, j->chunk);
        return;
    }
#endif
    /* scalar fallback (dh not a multiple of 16, dh <= 64, or KERNA_SIMD=scalar):
     * the v1.16 scalar tiled kernel is already a decay-store 2-pass loop and
     * measured 0.88-0.96x of this v1.27 fold -> the folded scalar gdn2
     * specialisation was rejected; keep the v1.16 scalar kernel. */
    kerna_gdn2_head_scalar_tiled(j->q->d, j->k->d, j->v->d, j->eb->d, j->ww->d,
                                 j->wd->d, j->out->d, j->T, j->D, j->H, j->dh, h, j->chunk);
}

typedef struct {
    KernaTensor *out;
    const KernaTensor *q;
    const KernaTensor *k;
    const KernaTensor *v;
    const KernaTensor *wb;
    const KernaTensor *wa;
    int T, D, H, dh;
    int avx_w;
    int chunk;
} KernaGdnV127Job;

static void kerna_gdn_v127_worker(void *argp, int tid, int nth) {
    KernaGdnV127Job *j = (KernaGdnV127Job *)argp;
    for (int h = tid; h < j->H; h += nth) {
#if KERNA_HAS_AVX512
        const int legacy = kerna_gdn_v127_enabled();
        if (j->avx_w == 1) {
            if (legacy)
                kerna_gdn_v127_head16_avx512_tiled(j->q->d, j->k->d, j->v->d, j->wb->d, j->wa->d,
                                                   j->out->d, j->T, j->D, j->H, h, j->chunk, NULL);
            else
                kerna_gdn_v128_head16_avx512_tiled(j->q->d, j->k->d, j->v->d, j->wb->d, j->wa->d,
                                                   j->out->d, j->T, j->D, j->H, h, j->chunk, NULL);
            continue;
        }
        /* gdn1 wide heads (dh=32/48/64): the v1.28 inlined precompute measured
         * 0.82-0.90x there (register pressure inside the wide step) and the
         * out-of-line variant only 1.00-1.01x -> v1.27.0 kernel kept. */
        if (j->avx_w == 2) {
            kerna_gdn_v127_head32_avx512_tiled(j->q->d, j->k->d, j->v->d, j->wb->d, j->wa->d,
                                               j->out->d, j->T, j->D, j->H, h, j->chunk);
            continue;
        }
        if (j->avx_w == 3) {
            kerna_gdn_v127_head48_avx512_tiled(j->q->d, j->k->d, j->v->d, j->wb->d, j->wa->d,
                                               j->out->d, j->T, j->D, j->H, h, j->chunk);
            continue;
        }
        if (j->avx_w == 4) {
            kerna_gdn_v127_head64_avx512_tiled(j->q->d, j->k->d, j->v->d, j->wb->d, j->wa->d,
                                               j->out->d, j->T, j->D, j->H, h, j->chunk);
            continue;
        }
#endif
        kerna_gdn_v127_head_scalar_tiled(j->q->d, j->k->d, j->v->d, j->wb->d, j->wa->d,
                                        j->out->d, j->T, j->D, j->H, j->dh, h, j->chunk, NULL);
    }
}

static void kerna_gdn_v127_scan(KernaCtx *ctx, KernaTensor *out, const KernaTensor *q,
                                const KernaTensor *k, const KernaTensor *v,
                                const KernaTensor *wb, const KernaTensor *wa) {
    int T = q->rows, D = q->cols, H = wb->cols;
    int dh = D / H;
    KernaGdnV127Job j;
    j.out = out; j.q = q; j.k = k; j.v = v; j.wb = wb; j.wa = wa;
    j.T = T; j.D = D; j.H = H; j.dh = dh;
    j.avx_w = (kerna_simd_enabled() && dh <= 64 && (dh % 16) == 0) ? dh / 16 : 0;
    j.chunk = kerna_gdn_chunk(dh);
    long long work = (long long)T * H * dh * dh;
    if (ctx->pool && H > 1 && work >= 200000LL) {
        kerna_pool_run(ctx->pool, kerna_gdn_v127_worker, &j);
    } else {
        kerna_gdn_v127_worker(&j, 0, 1);
    }
}

/* ========================================================================= */
/* v1.4.0: TreeStack-style snapshot-free GDN recursive-layer tree verify     */
/* ========================================================================= */
/*
 * gdn_verify_tree(q, k, v, wb, wa, parents, state0) -> [N, H*D]
 *
 * q, k, v : [N, H*dh]  one row per draft-tree node (per-head L2 norm and
 *                      q scale 1/sqrt(dh) exactly as gdn_scan)
 * wb, wa  : [N, H]     write / decay gate logits per node
 * parents : [N]        f32 integer parent index in topological order
 *                      (parents[i] < i; -1 = root attached to state0)
 * state0  : [H, dh*dh] flattened initial state S per head ([i*dh+j] layout,
 *                      zeros() = fresh prefix)
 * out     : [N, H*dh]  per-node RMSNorm'ed GDN output (same rule as gdn_scan)
 *
 * TreeStack idea (arXiv:2612.44947, minimal C11 prototype): instead of cloning
 * the [dh x dh] recurrent state for every node (N states), keep ONE working
 * state and a minimal stack of saved snapshots. Children are visited in
 * ascending Ershov/Sethi-Ullman demand with the largest-demand child LAST
 * ("Ershov-Last"); a snapshot is taken only for the non-last children and its
 * slot is reused after each restored subtree. Peak live saved slots =
 * E(tree) - 1, so a chain needs 0 slots and a perfect binary tree of N nodes
 * needs O(log N) (e.g. N=127 -> 6 slots). The restore is a snapshot copy (no
 * inverse-update error) and the kernel is inference-only.
 *
 * gdn_tree_slots(parents) -> i32 returns that peak saved-slot count (E0 - 1)
 * so callers can size/compare memory without running the kernel.
 */
typedef struct {
    int N, nroots, slots, E0;
    int *deg;    /* [N]      number of children (sorted ascending E)        */
    int *off;    /* [N+1]    CSR offsets into child                          */
    int *child;  /* [N]      children, each node's slice sorted by E asc     */
    int *roots;  /* [N]      parent == -1 roots, sorted by E asc             */
    int *E;      /* [N]      Ershov/Sethi-Ullman demand of each subtree      */
} KernaTreePlan;

static void kerna_tree_plan_build(const KernaTensor *parents, int *mem, KernaTreePlan *pl) {
    int N = parents->size;
    if (N < 1) kerna_fatal("gdn_verify_tree: empty parents tensor");
    int *deg = mem;
    int *off = deg + N;
    int *child = off + (N + 1);
    int *roots = child + N;
    int *E = roots + N;
    for (int i = 0; i < N; ++i) deg[i] = 0;
    int nroots = 0;
    for (int i = 0; i < N; ++i) {
        float pf = parents->d[i];
        int p = (int)pf;
        if (!(pf == (float)p) || p < -1 || p >= i)
            kerna_fatal("gdn_verify_tree: parents[i] must be an integer in [-1, i-1] (topological order)");
        if (p < 0) roots[nroots++] = i;
        else deg[p]++;
    }
    off[0] = 0;
    for (int v = 0; v < N; ++v) off[v + 1] = off[v] + deg[v];
    /* reuse E as a fill cursor before E is computed */
    for (int v = 0; v < N; ++v) E[v] = off[v];
    for (int i = 0; i < N; ++i) {
        int p = (int)parents->d[i];
        if (p >= 0) child[E[p]++] = i;
    }
    /* E bottom-up: every child has a larger index than its parent */
    for (int v = N - 1; v >= 0; --v) {
        int s = off[v], d = deg[v];
        for (int a = s + 1; a < s + d; ++a) {   /* insertion sort by E asc */
            int key = child[a], ek = E[key], b = a - 1;
            while (b >= s && E[child[b]] > ek) { child[b + 1] = child[b]; --b; }
            child[b + 1] = key;
        }
        int e = 1;
        for (int r = 0; r < d; ++r) {
            int cand = E[child[s + r]] + (d - 1 - r);
            if (cand > e) e = cand;
        }
        E[v] = e;
    }
    for (int a = 1; a < nroots; ++a) {           /* sort roots by E asc */
        int key = roots[a], ek = E[key], b = a - 1;
        while (b >= 0 && E[roots[b]] > ek) { roots[b + 1] = roots[b]; --b; }
        roots[b + 1] = key;
    }
    int e0 = 1;
    for (int r = 0; r < nroots; ++r) {
        int cand = E[roots[r]] + (nroots - 1 - r);
        if (cand > e0) e0 = cand;
    }
    pl->N = N; pl->nroots = nroots; pl->E0 = e0; pl->slots = e0 - 1;
    pl->deg = deg; pl->off = off; pl->child = child; pl->roots = roots; pl->E = E;
}

static int32_t kerna_gdn_tree_slots(const KernaTensor *parents) {
    int N = parents->size;
    if (N < 1) kerna_fatal("gdn_tree_slots: empty parents tensor");
    int *mem = kerna_v14_scratch_i((size_t)5 * (size_t)N + 8);
    KernaTreePlan pl;
    kerna_tree_plan_build(parents, mem, &pl);
    return (int32_t)pl.slots;
}

/* One GDN delta-rule step on the [dh x dh] state of one head, in place.
 * Formula/order identical to kerna_gdn_head_scalar (v0.5.0). */
static void kerna_gdn_tree_step_scalar(float *S, const float *qr, const float *kr,
                                       const float *vr, float beta, float alpha,
                                       float *orow, int dh) {
    float khat[128], qhat[128], err[128], o[128];
    int nn = dh * dh;
    const float scale = 1.0f / sqrtf((float)dh);
    float nq = 0.0f, nk = 0.0f;
    for (int i = 0; i < dh; ++i) { nq += qr[i] * qr[i]; nk += kr[i] * kr[i]; }
    nq = sqrtf(nq); nk = sqrtf(nk);
    if (nq < KERNA_GDN_L2_EPS) nq = KERNA_GDN_L2_EPS;
    if (nk < KERNA_GDN_L2_EPS) nk = KERNA_GDN_L2_EPS;
    float qs = scale / nq, ks = 1.0f / nk;
    for (int i = 0; i < dh; ++i) { qhat[i] = qr[i] * qs; khat[i] = kr[i] * ks; }
    for (int i = 0; i < nn; ++i) S[i] *= alpha;
    for (int j = 0; j < dh; ++j) {
        float pj = 0.0f;
        for (int i = 0; i < dh; ++i) pj += S[i * dh + j] * khat[i];
        err[j] = vr[j] - pj;
    }
    for (int i = 0; i < dh; ++i) {
        float bk = beta * khat[i];
        float *srow = S + i * dh;
        for (int j = 0; j < dh; ++j) srow[j] += bk * err[j];
    }
    float ms = 0.0f;
    for (int j = 0; j < dh; ++j) {
        float vj = 0.0f;
        for (int i = 0; i < dh; ++i) vj += S[i * dh + j] * qhat[i];
        o[j] = vj;
        ms += vj * vj;
    }
    ms = ms / (float)dh + KERNA_RMS_EPS;
    float r = 1.0f / sqrtf(ms);
    for (int j = 0; j < dh; ++j) orow[j] = o[j] * r;
}

#if KERNA_HAS_AVX512
/* dh=16 AVX-512 tree step: v1.27.0 runs the single node through the SAME
 * v1.27.0 gdn_scan dh=16 kernel (T=1, state in/out via Sio), so a chain tree
 * is bit-identical to sequential gdn_scan (v1.5 / v1.7 / v1.8 exactness). */
static void kerna_gdn_tree_step16_avx512(float *S, const float *qrow, const float *krow,
                                         const float *vrow, const float *wbrow, const float *warow,
                                         float *orow, int D, int H, int h) {
    /* v1.28.0: follow the scan dispatch so a chain tree stays bit-identical to
     * the sequential gdn_scan (v1.5 / v1.7 / v1.8 exactness). */
    if (kerna_gdn_v127_enabled())
        kerna_gdn_v127_head16_avx512_tiled(qrow, krow, vrow, wbrow, warow, orow, 1, D, H, h, 1, S);
    else
        kerna_gdn_v128_head16_avx512_tiled(qrow, krow, vrow, wbrow, warow, orow, 1, D, H, h, 1, S);
}

#endif

#if KERNA_HAS_AVX512
/* v1.13.0 dh=8 / dh%16==0 tree step kernels (defined after the dispatcher) */
static void kerna_gdn_tree_step8_avx512(float *S, const float *qr, const float *kr,
                                        const float *vr, float beta, float alpha,
                                        float *orow);
static void kerna_gdn_tree_step_avx512(float *S, const float *qr, const float *kr,
                                       const float *vr, float beta, float alpha,
                                       float *orow, int dh);
#endif

static void kerna_gdn_tree_enter(float *W, int node, const KernaTensor *q, const KernaTensor *k,
                                 const KernaTensor *v, const KernaTensor *wb, const KernaTensor *wa,
                                 int H, int D, int dh, int nn, float *outd) {
    for (int h = 0; h < H; ++h) {
        const float *qr = q->d + (size_t)node * D + (size_t)h * dh;
        const float *kr = k->d + (size_t)node * D + (size_t)h * dh;
        const float *vr = v->d + (size_t)node * D + (size_t)h * dh;
        float beta = kerna_sigmoidf(wb->d[(size_t)node * H + h]);
        float alpha = kerna_sigmoidf(wa->d[(size_t)node * H + h]);
        float *S = W + (size_t)h * nn;
        float *orow = outd + (size_t)node * D + (size_t)h * dh;
        /* v1.13.0: one step dispatch shared by gdn_verify_tree (f32),
         * gdn_verify_tree_i8 and gdn_verify_tree_i8c: AVX-512 for
         * dh=8/16/32/48/64 when SIMD is enabled, C11 scalar otherwise.  Using
         * the same kernel for the same dh keeps the chain (slots == 0)
         * output bit-identical across the three tree builtins. */
#if KERNA_HAS_AVX512
        if (kerna_simd_enabled()) {
            if (dh == 16) {
                kerna_gdn_tree_step16_avx512(S, q->d + (size_t)node * D, k->d + (size_t)node * D,
                                             v->d + (size_t)node * D, wb->d + (size_t)node * H,
                                             wa->d + (size_t)node * H, outd + (size_t)node * D,
                                             D, H, h);
                continue;
            }
            if (dh == 8) { kerna_gdn_tree_step8_avx512(S, qr, kr, vr, beta, alpha, orow); continue; }
            if (dh > 16 && (dh & 15) == 0) {
                kerna_gdn_tree_step_avx512(S, qr, kr, vr, beta, alpha, orow, dh);
                continue;
            }
        }
#endif
        if (dh == 16) {
            /* v1.27.0: scalar dh=16 node step goes through the same v1.27.0
             * scalar gdn_scan kernel (T=1, state in/out) so scalar-mode tree
             * chains stay bit-identical to scalar gdn_scan. */
            kerna_gdn_v127_head_scalar_tiled(q->d + (size_t)node * D, k->d + (size_t)node * D,
                                             v->d + (size_t)node * D, wb->d + (size_t)node * H,
                                             wa->d + (size_t)node * H, outd + (size_t)node * D,
                                             1, D, H, 16, h, 1, S);
            continue;
        }
        kerna_gdn_tree_step_scalar(S, qr, kr, vr, beta, alpha, orow, dh);
    }
}

/* ========================================================================= */
/* v1.13.0: AVX-512 tree-verification step for the remaining i8c head dims    */
/* ========================================================================= */
/*
 * gdn_verify_tree_i8c (v1.8.0) already ran the dh=16 tree step through the
 * v1.5.0 register-resident kernel; its dh=8, 32, 48 and 64 fixtures fell back
 * to the scalar step and dh=8/32/64 snapshots to the scalar pack/unpack.  The
 * kernels below fill those paths (selected at runtime, KERNA_SIMD=scalar
 * keeps the C11 scalar fallback).  The step kernels are used by the one
 * kerna_gdn_tree_enter dispatch shared by gdn_verify_tree (f32),
 * gdn_verify_tree_i8 and gdn_verify_tree_i8c (chain == f32 tree stays
 * bit-identical at every dh); the per-column snapshot pack/unpack is i8c's:
 *
 *   dh = 8          one 8-lane masked zmm row per state row
 *   dh = 32/48/64   streaming zmm column blocks of 16, rows read from memory
 * Per column the accumulation over i is ascending and fused (fma), the same
 * op order as kerna_gdn_tree_step_scalar; only the horizontal RMS sum is
 * summed over the stored rows sequentially (same order as the scalar loop).
 */
#if KERNA_HAS_AVX512
static void kerna_gdn_tree_step8_avx512(float *S, const float *qr, const float *kr,
                                        const float *vr, float beta, float alpha,
                                        float *orow) {
    const __mmask16 km = (__mmask16)0xFF;
    __m512 ss[8];
    for (int i = 0; i < 8; ++i) ss[i] = _mm512_maskz_loadu_ps(km, S + i * 8);
    const float scale = 1.0f / sqrtf(8.0f);
    float nq = 0.0f, nk = 0.0f;
    for (int i = 0; i < 8; ++i) { nq += qr[i] * qr[i]; nk += kr[i] * kr[i]; }
    nq = sqrtf(nq); nk = sqrtf(nk);
    if (nq < KERNA_GDN_L2_EPS) nq = KERNA_GDN_L2_EPS;
    if (nk < KERNA_GDN_L2_EPS) nk = KERNA_GDN_L2_EPS;
    float qs = scale / nq, ks = 1.0f / nk;
    float ka[16], qa[16];
    __m512 qv = _mm512_mul_ps(_mm512_maskz_loadu_ps(km, qr), _mm512_set1_ps(qs));
    __m512 kv = _mm512_mul_ps(_mm512_maskz_loadu_ps(km, kr), _mm512_set1_ps(ks));
    __m512 vv = _mm512_maskz_loadu_ps(km, vr);
    __m512 va = _mm512_set1_ps(alpha);
    for (int i = 0; i < 8; ++i) ss[i] = _mm512_mul_ps(ss[i], va);
    _mm512_storeu_ps(ka, kv);
    _mm512_storeu_ps(qa, qv);
    __m512 pred = _mm512_setzero_ps();
    for (int i = 0; i < 8; ++i)
        pred = _mm512_fmadd_ps(_mm512_set1_ps(ka[i]), ss[i], pred);
    __m512 err = _mm512_sub_ps(vv, pred);
    for (int i = 0; i < 8; ++i)
        ss[i] = _mm512_fmadd_ps(_mm512_set1_ps(beta * ka[i]), err, ss[i]);
    __m512 o = _mm512_setzero_ps();
    for (int i = 0; i < 8; ++i)
        o = _mm512_fmadd_ps(_mm512_set1_ps(qa[i]), ss[i], o);
    float ov[16];
    _mm512_storeu_ps(ov, o);
    float ms = 0.0f;
    for (int j = 0; j < 8; ++j) ms += ov[j] * ov[j];
    ms = ms / 8.0f + KERNA_RMS_EPS;
    __m512 y = _mm512_mul_ps(o, _mm512_set1_ps(1.0f / sqrtf(ms)));
    _mm512_mask_storeu_ps(orow, km, y);
    for (int i = 0; i < 8; ++i) _mm512_mask_storeu_ps(S + i * 8, km, ss[i]);
}

static void kerna_gdn_tree_step_avx512(float *S, const float *qr, const float *kr,
                                       const float *vr, float beta, float alpha,
                                       float *orow, int dh) {
    float khat[64], qhat[64];
    float nq = 0.0f, nk = 0.0f;
    for (int i = 0; i < dh; ++i) { nq += qr[i] * qr[i]; nk += kr[i] * kr[i]; }
    nq = sqrtf(nq); nk = sqrtf(nk);
    if (nq < KERNA_GDN_L2_EPS) nq = KERNA_GDN_L2_EPS;
    if (nk < KERNA_GDN_L2_EPS) nk = KERNA_GDN_L2_EPS;
    const float scale = 1.0f / sqrtf((float)dh);
    float qs = scale / nq, ks = 1.0f / nk;
    for (int i = 0; i < dh; ++i) { qhat[i] = qr[i] * qs; khat[i] = kr[i] * ks; }
    int nc = dh / 16;
    __m512 va = _mm512_set1_ps(alpha);
    __m512 pred[4], err[4], o[4];
    for (int c = 0; c < nc; ++c) pred[c] = _mm512_setzero_ps();
    for (int i = 0; i < dh; ++i) {
        float *row = S + (size_t)i * dh;
        __m512 kv = _mm512_set1_ps(khat[i]);
        for (int c = 0; c < nc; ++c) {
            __m512 sv = _mm512_mul_ps(_mm512_loadu_ps(row + 16 * c), va);
            _mm512_storeu_ps(row + 16 * c, sv);
            pred[c] = _mm512_fmadd_ps(kv, sv, pred[c]);
        }
    }
    for (int c = 0; c < nc; ++c)
        err[c] = _mm512_sub_ps(_mm512_loadu_ps(vr + 16 * c), pred[c]);
    for (int i = 0; i < dh; ++i) {
        float *row = S + (size_t)i * dh;
        __m512 bk = _mm512_set1_ps(beta * khat[i]);
        for (int c = 0; c < nc; ++c)
            _mm512_storeu_ps(row + 16 * c,
                             _mm512_fmadd_ps(bk, err[c], _mm512_loadu_ps(row + 16 * c)));
    }
    for (int c = 0; c < nc; ++c) o[c] = _mm512_setzero_ps();
    for (int i = 0; i < dh; ++i) {
        const float *row = S + (size_t)i * dh;
        __m512 qv = _mm512_set1_ps(qhat[i]);
        for (int c = 0; c < nc; ++c)
            o[c] = _mm512_fmadd_ps(qv, _mm512_loadu_ps(row + 16 * c), o[c]);
    }
    float ov[64];
    for (int c = 0; c < nc; ++c) _mm512_storeu_ps(ov + 16 * c, o[c]);
    float ms = 0.0f;
    for (int j = 0; j < dh; ++j) ms += ov[j] * ov[j];
    ms = ms / (float)dh + KERNA_RMS_EPS;
    __m512 inv = _mm512_set1_ps(1.0f / sqrtf(ms));
    for (int c = 0; c < nc; ++c) _mm512_storeu_ps(orow + 16 * c, _mm512_mul_ps(o[c], inv));
}
#endif

/* Node step dispatch for gdn_verify_tree_i8c (v1.13.0) is the shared
 * kerna_gdn_tree_enter above (AVX-512 for dh=8/16/32/48/64 when SIMD is
 * enabled, scalar otherwise). */

#define KERNA_TREE_EV_ENTER 0
#define KERNA_TREE_EV_SAVE 1
#define KERNA_TREE_EV_RESTORE 2

/* Schedule a node's children (or the virtual root's roots) onto the LIFO
 * event stack in reverse: for i < m-1 the pop order is SAVE, ENTER child,
 * RESTORE; the last child (largest E) is ENTERed without a snapshot. */
static int kerna_tree_push_children(int *ev, int sp, const int *list, int m, int base_slot) {
    for (int i = m - 1; i >= 0; --i) {
        /* push in reverse pop order: SAVE -> ENTER child -> RESTORE */
        if (i < m - 1) {
            ev[2 * sp] = KERNA_TREE_EV_RESTORE; ev[2 * sp + 1] = base_slot; ++sp;
        }
        ev[2 * sp] = KERNA_TREE_EV_ENTER; ev[2 * sp + 1] = list[i]; ++sp;
        if (i < m - 1) {
            ev[2 * sp] = KERNA_TREE_EV_SAVE; ev[2 * sp + 1] = base_slot; ++sp;
        }
    }
    return sp;
}

static void kerna_gdn_verify_tree(KernaCtx *ctx, KernaTensor *out,
                                  const KernaTensor *q, const KernaTensor *k, const KernaTensor *v,
                                  const KernaTensor *wb, const KernaTensor *wa,
                                  const KernaTensor *parents, const KernaTensor *state0) {
    (void)ctx;
    int N = parents->size;
    int D = q->cols, H = wb->cols;
    if (N < 1) kerna_fatal("gdn_verify_tree: empty tree");
    if (q->rows != N) kerna_fatal("gdn_verify_tree: q rows must equal parents length");
    if (D % H != 0) kerna_fatal("gdn_verify_tree: q width must be divisible by head count");
    int dh = D / H;
    int nn = dh * dh;
    if (dh < 1 || dh > 64) kerna_fatal("gdn_verify_tree: head dim out of range (1..64)");
    if (state0->rows != H || state0->cols != nn)
        kerna_fatal("gdn_verify_tree: state0 must be [H, dh*dh]");

    int *imem = kerna_v14_scratch_i((size_t)13 * (size_t)N + 32);
    KernaTreePlan pl;
    kerna_tree_plan_build(parents, imem, &pl);
    int *ev = imem + 5 * N + 8;      /* 4N+8 events, 2 ints each */

    size_t state_floats = (size_t)(1 + pl.slots) * (size_t)H * (size_t)nn;
    float *fmem = kerna_v14_scratch_f(state_floats);
    float *W = fmem;
    float *slotbuf = fmem + (size_t)H * nn;
    memcpy(W, state0->d, (size_t)H * nn * sizeof(float));

    int evsp = kerna_tree_push_children(ev, 0, pl.roots, pl.nroots, 0);
    int sp_slots = 0;
    while (evsp > 0) {
        --evsp;
        int type = ev[2 * evsp], val = ev[2 * evsp + 1];
        if (type == KERNA_TREE_EV_SAVE) {
            if (val != sp_slots || val >= pl.slots)
                kerna_fatal("gdn_verify_tree: internal snapshot slot overflow");
            memcpy(slotbuf + (size_t)val * H * nn, W, (size_t)H * nn * sizeof(float));
            ++sp_slots;
        } else if (type == KERNA_TREE_EV_RESTORE) {
            if (val != sp_slots - 1)
                kerna_fatal("gdn_verify_tree: internal snapshot slot mismatch");
            memcpy(W, slotbuf + (size_t)val * H * nn, (size_t)H * nn * sizeof(float));
            --sp_slots;
        } else {
            int u = val;
            kerna_gdn_tree_enter(W, u, q, k, v, wb, wa, H, D, dh, nn, out->d);
            int m = pl.deg[u];
            if (m > 0)
                evsp = kerna_tree_push_children(ev, evsp, pl.child + pl.off[u], m, sp_slots);
        }
    }
    if (sp_slots != 0) kerna_fatal("gdn_verify_tree: internal slot leak");
}

/* ========================================================================= */
/* v1.7.0: INT8 snapshot-stack GDN tree verification                         */
/* ========================================================================= */
/*
 * gdn_verify_tree_i8(q, k, v, wb, wa, parents, state0) -> [N, H*D]
 *
 * Same arguments, tree plan (Ershov-Last, gdn_tree_slots) and per-node math
 * as the v1.4.0 gdn_verify_tree, but every saved snapshot slot is stored as
 * per-head symmetric INT8 + one f32 scale per head (the Track B M4_GALA
 * finding: a GDN recurrent state tolerates int8 with no measurable loss):
 *
 *     scale = amax(S_head) / 127        (round half away from zero, kerna_q8_round)
 *     code  = clamp(round(S / scale), -127, 127)     (1 byte per element)
 *     S_restored = code * scale
 *
 * The active working state W stays f32: a chain (slots == 0) never snapshots
 * and is bit-identical to gdn_verify_tree / sequential gdn_scan, and a branch
 * restore pays exactly ONE int8 round trip (no per-step re-quantization
 * error accumulation; the v1.7 parity report compares that against the
 * rejected "quantize the working state every step" alternative in NumPy).
 *
 * Memory per call (heap scratch, outside arena_peak()):
 *     working state  H * dh * dh * 4 B                   (f32, unchanged)
 *     f32 snapshot   H * dh * dh * 4 B per slot          (v1.4.0)
 *     i8 snapshot    H * dh * dh + 4 * H B per slot      (this kernel)
 * per-slot ratio 4*dh*dh/(dh*dh+4): 3.94x at dh=16, 3.76x at dh=8.
 * Inference-only: @grad rejects the builtin at build time.
 */
static int8_t *g_kerna_v17_bscratch = NULL;
static size_t g_kerna_v17_bcap = 0;

static void kerna_v17_cleanup_all(void) {
    free(g_kerna_v17_bscratch); g_kerna_v17_bscratch = NULL; g_kerna_v17_bcap = 0;
}

static int8_t *kerna_v17_scratch_b(size_t need) {
    if (need > g_kerna_v17_bcap) {
        size_t cap = g_kerna_v17_bcap ? g_kerna_v17_bcap : 1024;
        while (cap < need) cap *= 2;
        int8_t *p = (int8_t *)realloc(g_kerna_v17_bscratch, cap);
        if (!p) kerna_fatal("v1.7 scratch: out of memory");
        g_kerna_v17_bscratch = p; g_kerna_v17_bcap = cap;
    }
    return g_kerna_v17_bscratch;
}

/* Pack one [nn] f32 head state into nn int8 codes; returns the head scale. */
static float kerna_gdn_tree_pack_head_i8(const float *S, int nn, int8_t *codes) {
    float amax = 0.0f;
    for (int i = 0; i < nn; ++i) {
        float a = S[i] < 0.0f ? -S[i] : S[i];
        if (a > amax) amax = a;
    }
    float sc = amax / 127.0f;
    float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    for (int i = 0; i < nn; ++i) codes[i] = kerna_q8_round(S[i] * inv);
    return sc;
}

static void kerna_gdn_tree_unpack_head_i8(const int8_t *codes, int nn, float sc, float *S) {
    for (int i = 0; i < nn; ++i) S[i] = (float)codes[i] * sc;
}

static void kerna_gdn_verify_tree_i8(KernaCtx *ctx, KernaTensor *out,
                                     const KernaTensor *q, const KernaTensor *k, const KernaTensor *v,
                                     const KernaTensor *wb, const KernaTensor *wa,
                                     const KernaTensor *parents, const KernaTensor *state0) {
    (void)ctx;
    int N = parents->size;
    int D = q->cols, H = wb->cols;
    if (N < 1) kerna_fatal("gdn_verify_tree_i8: empty tree");
    if (q->rows != N) kerna_fatal("gdn_verify_tree_i8: q rows must equal parents length");
    if (D % H != 0) kerna_fatal("gdn_verify_tree_i8: q width must be divisible by head count");
    int dh = D / H;
    int nn = dh * dh;
    if (dh < 1 || dh > 64) kerna_fatal("gdn_verify_tree_i8: head dim out of range (1..64)");
    if (state0->rows != H || state0->cols != nn)
        kerna_fatal("gdn_verify_tree_i8: state0 must be [H, dh*dh]");

    int *imem = kerna_v14_scratch_i((size_t)13 * (size_t)N + 32);
    KernaTreePlan pl;
    kerna_tree_plan_build(parents, imem, &pl);
    int *ev = imem + 5 * N + 8;      /* 4N+8 events, 2 ints each */

    /* one v14 float block: working state W [H*nn] + per-slot scales [slots*H] */
    float *fmem = kerna_v14_scratch_f((size_t)H * (size_t)nn + (size_t)pl.slots * (size_t)H);
    float *W = fmem;
    float *scales = fmem + (size_t)H * (size_t)nn;
    int8_t *codes = NULL;
    if (pl.slots > 0)
        codes = kerna_v17_scratch_b((size_t)pl.slots * (size_t)H * (size_t)nn);
    memcpy(W, state0->d, (size_t)H * (size_t)nn * sizeof(float));

    int evsp = kerna_tree_push_children(ev, 0, pl.roots, pl.nroots, 0);
    int sp_slots = 0;
    while (evsp > 0) {
        --evsp;
        int type = ev[2 * evsp], val = ev[2 * evsp + 1];
        if (type == KERNA_TREE_EV_SAVE) {
            if (val != sp_slots || val >= pl.slots)
                kerna_fatal("gdn_verify_tree_i8: internal snapshot slot overflow");
            for (int h = 0; h < H; ++h) {
                int8_t *cq = codes + ((size_t)val * H + (size_t)h) * (size_t)nn;
                scales[(size_t)val * H + (size_t)h] =
                    kerna_gdn_tree_pack_head_i8(W + (size_t)h * nn, nn, cq);
            }
            ++sp_slots;
        } else if (type == KERNA_TREE_EV_RESTORE) {
            if (val != sp_slots - 1)
                kerna_fatal("gdn_verify_tree_i8: internal snapshot slot mismatch");
            for (int h = 0; h < H; ++h) {
                const int8_t *cq = codes + ((size_t)val * H + (size_t)h) * (size_t)nn;
                kerna_gdn_tree_unpack_head_i8(cq, nn, scales[(size_t)val * H + (size_t)h],
                                              W + (size_t)h * nn);
            }
            --sp_slots;
        } else {
            int u = val;
            kerna_gdn_tree_enter(W, u, q, k, v, wb, wa, H, D, dh, nn, out->d);
            int m = pl.deg[u];
            if (m > 0)
                evsp = kerna_tree_push_children(ev, evsp, pl.child + pl.off[u], m, sp_slots);
        }
    }
    if (sp_slots != 0) kerna_fatal("gdn_verify_tree_i8: internal slot leak");
}

/* ========================================================================= */
/* v1.8.0: per-channel INT8 snapshot-stack GDN tree verification            */
/* ========================================================================= */
/*
 * gdn_verify_tree_i8c(q, k, v, wb, wa, parents, state0) -> [N, H*D]
 *
 * Same arguments, tree plan (Ershov-Last, gdn_tree_slots) and per-node math
 * as gdn_verify_tree / gdn_verify_tree_i8, but every saved snapshot slot is
 * stored as PER-CHANNEL (per-column) symmetric INT8: each column j of the
 * [dh x dh] per-head state gets its own f32 scale.
 *
 *     amax_j = max_i |S[i*dh + j]| ;  scale_j = amax_j / 127
 *     code[i*dh + j] = clamp(round_half_away(S[i*dh+j] / scale_j), -127, 127)
 *     S_restored[i*dh + j] = code[i*dh + j] * scale_j
 *
 * The active working state W stays f32 (a chain with slots == 0 never
 * snapshots and is bit-identical to gdn_verify_tree / gdn_scan).
 *
 * Why per-column: the v1.7.0 outlier-10x fixture (q,k channel 0 x10, v
 * channel 3 x10) puts a ~10x outlier in the value-channel axis of the state
 * (its columns), so the v1.7.0 single per-head amax spends ~3 bits of every
 * other column on range (rel L2 0.90-1.71% at outlier 10x). Per-column
 * scaling gives each column its own range: 0.16-0.24% rel L2 at outlier 10x
 * (4.8-7.2x smaller error than per-head) and 0.24-0.30% uniform (1.6x better
 * than per-head 0.41-0.48%), measured in tests/test_v18_parity.py.
 *
 * Memory per call (heap scratch, outside arena_peak()):
 *     working state  H * dh * dh * 4 B                       (f32, unchanged)
 *     cell codes     H * dh * dh * 1 B per slot              (int8)
 *     cell scales    H * dh * 4 B per slot                   (f32 per column)
 * per-slot ratio 4*dh*dh/(dh*dh+4*dh) = 4*dh/(dh+4): 3.20x at dh=16
 * (1,280 B vs 4,096 B), 2.67x at dh=8 (192 B vs 512 B).
 * Inference-only: @grad rejects the builtin at build time.
 */
static void kerna_gdn_tree_pack_head_i8c(const float *S, int dh, int8_t *codes, float *scales) {
    /* Row-major loops (inner index j is contiguous in S and codes): the
     * column amax is accumulated over rows with unit-stride vector loads, then
     * each row is quantized with its column's inv scale.  Column-strided inner
     * loops cost ~3x extra latency on AVX-512 (measured in bench_v180).
     *
     * v1.13.0: the AVX-512 path now covers every dh that is 8 or a multiple
     * of 16 (dh = 8 via an 8-lane mask, dh = 32/48/64 column blocks of 16);
     * any other dh and KERNA_SIMD=scalar keep the C11 scalar fallback. */
#if KERNA_HAS_AVX512
    if (kerna_simd_enabled() && (dh == 8 || (dh & 15) == 0)) {
        const __m512 sgn = _mm512_set1_ps(-0.0f);
        const __m512 h127 = _mm512_set1_ps(127.0f);
        const __m512 vhalf = _mm512_set1_ps(0.5f);
        int nc = dh < 16 ? 1 : dh / 16;
        for (int c = 0; c < nc; ++c) {
            int w = dh - 16 * c < 16 ? dh - 16 * c : 16;
            __mmask16 km = (w == 16) ? (__mmask16)0xFFFF : (__mmask16)((1u << w) - 1u);
            __m512 amax = _mm512_setzero_ps();
            for (int i = 0; i < dh; ++i) {
                __m512 r = (km == (__mmask16)0xFFFF)
                               ? _mm512_loadu_ps(S + i * dh + 16 * c)
                               : _mm512_maskz_loadu_ps(km, S + i * dh + 16 * c);
                amax = _mm512_max_ps(amax, _mm512_andnot_ps(sgn, r));
            }
            __m512 sc = _mm512_div_ps(amax, h127);
            if (km == (__mmask16)0xFFFF) _mm512_storeu_ps(scales + 16 * c, sc);
            else _mm512_mask_storeu_ps(scales + 16 * c, km, sc);
            __mmask16 nz = _mm512_mask_cmp_ps_mask(km, sc, _mm512_setzero_ps(), _CMP_GT_OQ);
            __m512 inv = _mm512_maskz_div_ps(nz, _mm512_set1_ps(1.0f), sc);
            for (int i = 0; i < dh; ++i) {
                __m512 x = (km == (__mmask16)0xFFFF)
                               ? _mm512_loadu_ps(S + i * dh + 16 * c)
                               : _mm512_maskz_loadu_ps(km, S + i * dh + 16 * c);
                __m512 v = _mm512_mul_ps(x, inv);
                __m512 a = _mm512_add_ps(_mm512_andnot_ps(sgn, v), vhalf);
                a = _mm512_min_ps(_mm512_floor_ps(a), h127);
                __m512i iv = _mm512_cvtps_epi32(a);   /* trunc of non-negative = round half away */
                __mmask16 neg = _mm512_mask_cmp_ps_mask(km, v, _mm512_setzero_ps(), _CMP_LT_OQ);
                iv = _mm512_mask_sub_epi32(iv, neg, _mm512_setzero_si512(), iv);
                if (km == (__mmask16)0xFFFF)
                    _mm_storeu_si128((__m128i *)(void *)(codes + i * dh + 16 * c),
                                     _mm512_cvtepi32_epi8(iv));
                else
                    _mm_mask_storeu_epi8((__m128i *)(void *)(codes + i * dh + 16 * c), km,
                                         _mm512_cvtepi32_epi8(iv));
            }
        }
        return;
    }
#endif
    float amax[64], inv[64];
    for (int j = 0; j < dh; ++j) amax[j] = 0.0f;
    for (int i = 0; i < dh; ++i) {
        const float *srow = S + i * dh;
        for (int j = 0; j < dh; ++j) {
            float a = srow[j] < 0.0f ? -srow[j] : srow[j];
            if (a > amax[j]) amax[j] = a;
        }
    }
    for (int j = 0; j < dh; ++j) {
        float sc = amax[j] / 127.0f;
        scales[j] = sc;
        inv[j] = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    }
    for (int i = 0; i < dh; ++i) {
        const float *srow = S + i * dh;
        int8_t *crow = codes + i * dh;
        for (int j = 0; j < dh; ++j) crow[j] = kerna_q8_round(srow[j] * inv[j]);
    }
}

static void kerna_gdn_tree_unpack_head_i8c(const int8_t *codes, int dh, const float *scales, float *S) {
#if KERNA_HAS_AVX512
    if (kerna_simd_enabled() && (dh == 8 || (dh & 15) == 0)) {
        int nc = dh < 16 ? 1 : dh / 16;
        for (int c = 0; c < nc; ++c) {
            int w = dh - 16 * c < 16 ? dh - 16 * c : 16;
            __mmask16 km = (w == 16) ? (__mmask16)0xFFFF : (__mmask16)((1u << w) - 1u);
            __m512 sc = (km == (__mmask16)0xFFFF)
                            ? _mm512_loadu_ps(scales + 16 * c)
                            : _mm512_maskz_loadu_ps(km, scales + 16 * c);
            for (int i = 0; i < dh; ++i) {
                const int8_t *cp = codes + i * dh + 16 * c;
                __m128i cb = (km == (__mmask16)0xFFFF)
                                 ? _mm_loadu_si128((const __m128i *)(const void *)cp)
                                 : _mm_maskz_loadu_epi8(km, cp);
                __m512 f = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(cb));
                __m512 r = _mm512_mul_ps(f, sc);
                if (km == (__mmask16)0xFFFF) _mm512_storeu_ps(S + i * dh + 16 * c, r);
                else _mm512_mask_storeu_ps(S + i * dh + 16 * c, km, r);
            }
        }
        return;
    }
#endif
    for (int i = 0; i < dh; ++i) {
        const int8_t *crow = codes + i * dh;
        float *srow = S + i * dh;
        for (int j = 0; j < dh; ++j) srow[j] = (float)crow[j] * scales[j];
    }
}

static void kerna_gdn_verify_tree_i8c(KernaCtx *ctx, KernaTensor *out,
                                      const KernaTensor *q, const KernaTensor *k, const KernaTensor *v,
                                      const KernaTensor *wb, const KernaTensor *wa,
                                      const KernaTensor *parents, const KernaTensor *state0) {
    (void)ctx;
    int N = parents->size;
    int D = q->cols, H = wb->cols;
    if (N < 1) kerna_fatal("gdn_verify_tree_i8c: empty tree");
    if (q->rows != N) kerna_fatal("gdn_verify_tree_i8c: q rows must equal parents length");
    if (D % H != 0) kerna_fatal("gdn_verify_tree_i8c: q width must be divisible by head count");
    int dh = D / H;
    int nn = dh * dh;
    if (dh < 1 || dh > 64) kerna_fatal("gdn_verify_tree_i8c: head dim out of range (1..64)");
    if (state0->rows != H || state0->cols != nn)
        kerna_fatal("gdn_verify_tree_i8c: state0 must be [H, dh*dh]");

    int *imem = kerna_v14_scratch_i((size_t)13 * (size_t)N + 32);
    KernaTreePlan pl;
    kerna_tree_plan_build(parents, imem, &pl);
    int *ev = imem + 5 * N + 8;      /* 4N+8 events, 2 ints each */

    /* one v14 float block: working state W [H*nn] + per-slot column scales [slots*H*dh] */
    float *fmem = kerna_v14_scratch_f((size_t)H * (size_t)nn + (size_t)pl.slots * (size_t)H * (size_t)dh);
    float *W = fmem;
    float *scales = fmem + (size_t)H * (size_t)nn;
    int8_t *codes = NULL;
    if (pl.slots > 0)
        codes = kerna_v17_scratch_b((size_t)pl.slots * (size_t)H * (size_t)nn);
    memcpy(W, state0->d, (size_t)H * (size_t)nn * sizeof(float));

    int evsp = kerna_tree_push_children(ev, 0, pl.roots, pl.nroots, 0);
    int sp_slots = 0;
    while (evsp > 0) {
        --evsp;
        int type = ev[2 * evsp], val = ev[2 * evsp + 1];
        if (type == KERNA_TREE_EV_SAVE) {
            if (val != sp_slots || val >= pl.slots)
                kerna_fatal("gdn_verify_tree_i8c: internal snapshot slot overflow");
            for (int h = 0; h < H; ++h) {
                int8_t *cq = codes + ((size_t)val * H + (size_t)h) * (size_t)nn;
                float *sq = scales + ((size_t)val * H + (size_t)h) * (size_t)dh;
                kerna_gdn_tree_pack_head_i8c(W + (size_t)h * nn, dh, cq, sq);
            }
            ++sp_slots;
        } else if (type == KERNA_TREE_EV_RESTORE) {
            if (val != sp_slots - 1)
                kerna_fatal("gdn_verify_tree_i8c: internal snapshot slot mismatch");
            for (int h = 0; h < H; ++h) {
                const int8_t *cq = codes + ((size_t)val * H + (size_t)h) * (size_t)nn;
                const float *sq = scales + ((size_t)val * H + (size_t)h) * (size_t)dh;
                kerna_gdn_tree_unpack_head_i8c(cq, dh, sq, W + (size_t)h * nn);
            }
            --sp_slots;
        } else {
            int u = val;
            /* v1.13.0: i8c step dispatch (shared AVX-512 dh=8/16/32/48/64) */
            kerna_gdn_tree_enter(W, u, q, k, v, wb, wa, H, D, dh, nn, out->d);
            int m = pl.deg[u];
            if (m > 0)
                evsp = kerna_tree_push_children(ev, evsp, pl.child + pl.off[u], m, sp_slots);
        }
    }
    if (sp_slots != 0) kerna_fatal("gdn_verify_tree_i8c: internal slot leak");
}

/* ---- gdn_scan reverse-mode kernel (static-autodiff target) ---- */

typedef struct {
    KernaTensor *dq, *dk, *dv, *dwb, *dwa;
    const KernaTensor *dy, *q, *k, *v, *wb, *wa;
    int T, D, H, dh;
    float *scratch;
    size_t per;
} KernaGdnGradJob;

#if KERNA_HAS_AVX512
/* v0.6.0: AVX-512 dh=16 reverse-mode kernel. Mirrors the forward fast path:
 * the forward recompute keeps the 16 state rows in zmm registers (same math
 * as kerna_gdn_head16_avx512) and stores S_t, o_t, err_t, r_t; the reverse
 * sweep keeps the adjoint dS (16 zmm rows) in registers across the whole
 * reverse T loop. All per-row reductions are over dh=16. */
static void kerna_gdn_grad_head16_avx512(KernaGdnGradJob *j, int h, float *scratch) {
    const int T = j->T, D = j->D, H = j->H;
    const float *q = j->q->d, *k = j->k->d, *v = j->v->d;
    const float *b = j->wb->d, *a = j->wa->d, *dy = j->dy->d;
    float *dq = j->dq->d, *dk = j->dk->d, *dv = j->dv->d;
    float *dwb = j->dwb->d, *dwa = j->dwa->d;
    const int nn = 256; /* 16 x 16 */
    const float eps = KERNA_GDN_L2_EPS;
    float *Sstore = scratch;                     /* [T][256] */
    float *ostore = Sstore + (size_t)T * nn;     /* [T][16] */
    float *estore = ostore + (size_t)T * 16;     /* [T][16] err */
    float *rstore = estore + (size_t)T * 16;     /* [T] */
    const __m512 vscale = _mm512_set1_ps(0.25f); /* 1/sqrt(16) */

    /* ---- forward recompute, saving S_t, o_t (unscaled), err_t, r_t ---- */
    __m512 S[16];
    for (int i = 0; i < 16; ++i) S[i] = _mm512_setzero_ps();
    for (int t = 0; t < T; ++t) {
        const float *qr = q + (size_t)t * D + (size_t)h * 16;
        const float *kr = k + (size_t)t * D + (size_t)h * 16;
        const float *vr = v + (size_t)t * D + (size_t)h * 16;
        __m512 qv = _mm512_loadu_ps(qr);
        __m512 kv = _mm512_loadu_ps(kr);
        __m512 vv = _mm512_loadu_ps(vr);
        float nq = sqrtf(_mm512_reduce_add_ps(_mm512_mul_ps(qv, qv)));
        float nk = sqrtf(_mm512_reduce_add_ps(_mm512_mul_ps(kv, kv)));
        if (nq < eps) nq = eps;
        if (nk < eps) nk = eps;
        qv = _mm512_mul_ps(qv, _mm512_set1_ps(0.25f / nq));
        kv = _mm512_mul_ps(kv, _mm512_set1_ps(1.0f / nk));
        float beta = kerna_sigmoidf(b[(size_t)t * H + h]);
        float alpha = kerna_sigmoidf(a[(size_t)t * H + h]);
        __m512 va = _mm512_set1_ps(alpha);
        for (int i = 0; i < 16; ++i) S[i] = _mm512_mul_ps(S[i], va);
        float ka[16], qa[16];
        _mm512_storeu_ps(ka, kv);
        _mm512_storeu_ps(qa, qv);
        __m512 pred = _mm512_setzero_ps();
        for (int i = 0; i < 16; ++i)
            pred = _mm512_fmadd_ps(_mm512_set1_ps(ka[i]), S[i], pred);
        __m512 err = _mm512_sub_ps(vv, pred);
        for (int i = 0; i < 16; ++i)
            S[i] = _mm512_fmadd_ps(_mm512_set1_ps(beta * ka[i]), err, S[i]);
        __m512 o = _mm512_setzero_ps();
        for (int i = 0; i < 16; ++i)
            o = _mm512_fmadd_ps(_mm512_set1_ps(qa[i]), S[i], o);
        float ms = _mm512_reduce_add_ps(_mm512_mul_ps(o, o)) * (1.0f / 16.0f) + KERNA_RMS_EPS;
        float r = 1.0f / sqrtf(ms);
        for (int i = 0; i < 16; ++i)
            _mm512_storeu_ps(Sstore + (size_t)t * nn + (size_t)i * 16, S[i]);
        _mm512_storeu_ps(ostore + (size_t)t * 16, o);
        _mm512_storeu_ps(estore + (size_t)t * 16, err);
        rstore[t] = r;
    }

    /* ---- reverse sweep: dS rows live in carry[16] zmm across T ---- */
    __m512 carry[16];
    for (int i = 0; i < 16; ++i) carry[i] = _mm512_setzero_ps();
    for (int t = T - 1; t >= 0; --t) {
        const size_t roff = (size_t)t * D + (size_t)h * 16;
        const float *dyr = dy + roff;
        const float *St = Sstore + (size_t)t * nn;
        const float *err_t = estore + (size_t)t * 16;
        __m512 dyv = _mm512_loadu_ps(dyr);
        __m512 ot = _mm512_loadu_ps(ostore + (size_t)t * 16);
        __m512 errv = _mm512_loadu_ps(err_t);
        float r = rstore[t];
        /* RMSNorm backward: y = r o -> do = r dy - (r^2 o / dh)(dy . y) */
        __m512 vr = _mm512_set1_ps(r);
        __m512 yv = _mm512_mul_ps(vr, ot);
        float doty = _mm512_reduce_add_ps(_mm512_mul_ps(dyv, yv));
        __m512 vdo = _mm512_sub_ps(_mm512_mul_ps(vr, dyv),
                                   _mm512_mul_ps(_mm512_set1_ps(r * r * doty * (1.0f / 16.0f)), ot));
        /* recompute qhat, khat, beta, alpha */
        const float *qr = q + roff, *kr = k + roff;
        __m512 qrv = _mm512_loadu_ps(qr), krv = _mm512_loadu_ps(kr);
        float nq = sqrtf(_mm512_reduce_add_ps(_mm512_mul_ps(qrv, qrv)));
        float nk = sqrtf(_mm512_reduce_add_ps(_mm512_mul_ps(krv, krv)));
        if (nq < eps) nq = eps;
        if (nk < eps) nk = eps;
        __m512 uq = _mm512_mul_ps(qrv, _mm512_set1_ps(1.0f / nq)); /* q / nq */
        __m512 uk = _mm512_mul_ps(krv, _mm512_set1_ps(1.0f / nk)); /* k / nk */
        __m512 qhatv = _mm512_mul_ps(uq, vscale);
        float qa[16], ka[16], dqhat[16], dkhat[16];
        _mm512_storeu_ps(qa, qhatv);
        _mm512_storeu_ps(ka, uk);
        float beta = kerna_sigmoidf(b[(size_t)t * H + h]);
        float alpha = kerna_sigmoidf(a[(size_t)t * H + h]);
        /* dqhat_i = S_t[i,:] . do */
        for (int i = 0; i < 16; ++i) {
            __m512 srow = _mm512_loadu_ps(St + (size_t)i * 16);
            dqhat[i] = _mm512_reduce_add_ps(_mm512_mul_ps(srow, vdo));
        }
        /* dS_i = carry_i + qhat_i * do (in place into carry) */
        for (int i = 0; i < 16; ++i)
            carry[i] = _mm512_fmadd_ps(_mm512_set1_ps(qa[i]), vdo, carry[i]);
        /* sj = sum_i khat_i dS_i ; dbeta = sj . err ; derr = beta sj */
        __m512 sj = _mm512_setzero_ps();
        for (int i = 0; i < 16; ++i)
            sj = _mm512_fmadd_ps(_mm512_set1_ps(ka[i]), carry[i], sj);
        float dbeta = _mm512_reduce_add_ps(_mm512_mul_ps(sj, errv));
        __m512 derr = _mm512_mul_ps(_mm512_set1_ps(beta), sj);
        /* dP_i = dS_i - khat_i derr ; dkhat_i = beta dS_i.err - alpha S_{t-1,i}.derr
         * dalpha = sum dP_i . S_{t-1,i} ; next carry_i = alpha dP_i */
        const float *Sprev = (t > 0) ? (Sstore + (size_t)(t - 1) * nn) : NULL;
        float dalpha = 0.0f;
        __m512 valpha = _mm512_set1_ps(alpha);
        for (int i = 0; i < 16; ++i) {
            __m512 dsi = carry[i];
            float dks = beta * _mm512_reduce_add_ps(_mm512_mul_ps(dsi, errv));
            __m512 dp = _mm512_fnmadd_ps(_mm512_set1_ps(ka[i]), derr, dsi);
            float dkp = 0.0f;
            if (Sprev) {
                __m512 spr = _mm512_loadu_ps(Sprev + (size_t)i * 16);
                dkp = -alpha * _mm512_reduce_add_ps(_mm512_mul_ps(spr, derr));
                dalpha += _mm512_reduce_add_ps(_mm512_mul_ps(dp, spr));
                carry[i] = _mm512_mul_ps(valpha, dp);
            } else {
                carry[i] = _mm512_setzero_ps();
            }
            dkhat[i] = dks + dkp;
        }
        /* dv += derr */
        _mm512_storeu_ps(dv + roff, _mm512_add_ps(_mm512_loadu_ps(dv + roff), derr));
        /* q/k L2-normalize chain rule */
        __m512 dqhatv = _mm512_loadu_ps(dqhat);
        float dotq = _mm512_reduce_add_ps(_mm512_mul_ps(dqhatv, uq));
        __m512 dqv = _mm512_mul_ps(_mm512_set1_ps(0.25f / nq),
                                   _mm512_fnmadd_ps(uq, _mm512_set1_ps(dotq), dqhatv));
        _mm512_storeu_ps(dq + roff, _mm512_add_ps(_mm512_loadu_ps(dq + roff), dqv));
        __m512 dkhatv = _mm512_loadu_ps(dkhat);
        float dotk = _mm512_reduce_add_ps(_mm512_mul_ps(dkhatv, uk));
        __m512 dkv = _mm512_mul_ps(_mm512_set1_ps(1.0f / nk),
                                   _mm512_fnmadd_ps(uk, _mm512_set1_ps(dotk), dkhatv));
        _mm512_storeu_ps(dk + roff, _mm512_add_ps(_mm512_loadu_ps(dk + roff), dkv));
        /* sigmoid gate logits */
        dwb[(size_t)t * H + h] += dbeta * beta * (1.0f - beta);
        dwa[(size_t)t * H + h] += dalpha * alpha * (1.0f - alpha);
    }
}
#endif

static void kerna_gdn_grad_head(KernaGdnGradJob *j, int h, float *scratch) {
    const int T = j->T, D = j->D, H = j->H, dh = j->dh;
#if KERNA_HAS_AVX512
    if (dh == 16 && kerna_simd_enabled()) {
        kerna_gdn_grad_head16_avx512(j, h, scratch);
        return;
    }
#endif
    const float *q = j->q->d, *k = j->k->d, *v = j->v->d;
    const float *b = j->wb->d, *a = j->wa->d, *dy = j->dy->d;
    float *dq = j->dq->d, *dk = j->dk->d, *dv = j->dv->d;
    float *dwb = j->dwb->d, *dwa = j->dwa->d;
    const int nn = dh * dh;
    if (nn > KERNA_GDN_STACK_MAX || dh > 128) kerna_fatal("gdn_scan grad: head dim too large (dh <= 64 required)");
    float *Sstore = scratch;                     /* [T][nn] */
    float *ostore = Sstore + (size_t)T * nn;     /* [T][dh] */
    float *estore = ostore + (size_t)T * dh;     /* [T][dh] err */
    float *rstore = estore + (size_t)T * dh;     /* [T] */
    float khat[128], qhat[128], err[128], o[128], do_[128], dqhat[128], dkhat[128], derr[128];
    float dS[KERNA_GDN_STACK_MAX], carry[KERNA_GDN_STACK_MAX], dP[KERNA_GDN_STACK_MAX];
    const float scale = 1.0f / sqrtf((float)dh);

    /* ---- forward recompute, saving S_t, o_t, err_t, r_t ---- */
    float *S = dP; /* running state */
    memset(S, 0, (size_t)nn * sizeof(float));
    for (int t = 0; t < T; ++t) {
        const float *qr = q + (size_t)t * D + (size_t)h * dh;
        const float *kr = k + (size_t)t * D + (size_t)h * dh;
        const float *vr = v + (size_t)t * D + (size_t)h * dh;
        float nq = 0.0f, nk = 0.0f;
        for (int i = 0; i < dh; ++i) { nq += qr[i] * qr[i]; nk += kr[i] * kr[i]; }
        nq = sqrtf(nq); nk = sqrtf(nk);
        if (nq < KERNA_GDN_L2_EPS) nq = KERNA_GDN_L2_EPS;
        if (nk < KERNA_GDN_L2_EPS) nk = KERNA_GDN_L2_EPS;
        for (int i = 0; i < dh; ++i) { qhat[i] = qr[i] * (scale / nq); khat[i] = kr[i] * (1.0f / nk); }
        float beta = kerna_sigmoidf(b[(size_t)t * H + h]);
        float alpha = kerna_sigmoidf(a[(size_t)t * H + h]);
        for (int i = 0; i < nn; ++i) S[i] *= alpha;
        for (int jj = 0; jj < dh; ++jj) {
            float pj = 0.0f;
            for (int i = 0; i < dh; ++i) pj += S[i * dh + jj] * khat[i];
            err[jj] = vr[jj] - pj;
        }
        for (int i = 0; i < dh; ++i) {
            float bk = beta * khat[i];
            float *srow = S + i * dh;
            for (int jj = 0; jj < dh; ++jj) srow[jj] += bk * err[jj];
        }
        float ms = 0.0f;
        for (int jj = 0; jj < dh; ++jj) {
            float vj = 0.0f;
            for (int i = 0; i < dh; ++i) vj += S[i * dh + jj] * qhat[i];
            o[jj] = vj;
            ms += vj * vj;
        }
        ms = ms / (float)dh + KERNA_RMS_EPS;
        float r = 1.0f / sqrtf(ms);
        memcpy(Sstore + (size_t)t * nn, S, (size_t)nn * sizeof(float));
        memcpy(ostore + (size_t)t * dh, o, (size_t)dh * sizeof(float));
        memcpy(estore + (size_t)t * dh, err, (size_t)dh * sizeof(float));
        rstore[t] = r;
    }

    /* ---- reverse sweep ---- */
    memset(carry, 0, (size_t)nn * sizeof(float)); /* dL/dS_t carried from t+1 */
    for (int t = T - 1; t >= 0; --t) {
        const int roff = t * D + h * dh;
        const float *dyr = dy + roff;
        const float *St = Sstore + (size_t)t * nn;
        const float *ot = ostore + (size_t)t * dh;
        const float *err_t = estore + (size_t)t * dh;
        float r = rstore[t];
        /* RMSNorm backward: y = r o -> do = r dy - (r y / dh)(dy . y) */
        float doty = 0.0f;
        for (int jj = 0; jj < dh; ++jj) doty += dyr[jj] * (r * ot[jj]);
        for (int jj = 0; jj < dh; ++jj) do_[jj] = r * dyr[jj] - (r * r * ot[jj] / (float)dh) * doty;
        /* recompute qhat, khat, beta, alpha */
        const float *qr = q + roff, *kr = k + roff;
        float nq = 0.0f, nk = 0.0f;
        for (int i = 0; i < dh; ++i) { nq += qr[i] * qr[i]; nk += kr[i] * kr[i]; }
        nq = sqrtf(nq); nk = sqrtf(nk);
        if (nq < KERNA_GDN_L2_EPS) nq = KERNA_GDN_L2_EPS;
        if (nk < KERNA_GDN_L2_EPS) nk = KERNA_GDN_L2_EPS;
        for (int i = 0; i < dh; ++i) { qhat[i] = qr[i] * (scale / nq); khat[i] = kr[i] * (1.0f / nk); }
        float beta = kerna_sigmoidf(b[(size_t)t * H + h]);
        float alpha = kerna_sigmoidf(a[(size_t)t * H + h]);
        /* dqhat = S_t @ do */
        for (int i = 0; i < dh; ++i) {
            float acc = 0.0f;
            const float *srow = St + i * dh;
            for (int jj = 0; jj < dh; ++jj) acc += srow[jj] * do_[jj];
            dqhat[i] = acc;
        }
        /* dS = carry + qhat outer do */
        for (int i = 0; i < dh; ++i) {
            float qi = qhat[i];
            for (int jj = 0; jj < dh; ++jj)
                dS[i * dh + jj] = carry[i * dh + jj] + qi * do_[jj];
        }
        /* dbeta, derr = beta dS^T khat, dkhat_S = beta dS err */
        float dbeta = 0.0f;
        for (int jj = 0; jj < dh; ++jj) {
            float sj = 0.0f;
            for (int i = 0; i < dh; ++i) sj += dS[i * dh + jj] * khat[i];
            dbeta += sj * err_t[jj];
            derr[jj] = beta * sj;
        }
        for (int i = 0; i < dh; ++i) {
            float acc = 0.0f;
            const float *srow = dS + i * dh;
            for (int jj = 0; jj < dh; ++jj) acc += srow[jj] * err_t[jj];
            dkhat[i] = beta * acc;
        }
        /* P_t = alpha S_{t-1}; dP = dS - khat outer derr;
           dkhat += P @ (-derr); dalpha = <dP, S_{t-1}>; carry = alpha dP */
        const float *Sprev = (t > 0) ? (Sstore + (size_t)(t - 1) * nn) : NULL;
        float dalpha = 0.0f;
        for (int i = 0; i < dh; ++i) {
            float ki = khat[i];
            float accp = 0.0f;
            for (int jj = 0; jj < dh; ++jj) {
                float sprev = Sprev ? Sprev[i * dh + jj] : 0.0f;
                accp += (alpha * sprev) * (-derr[jj]);
                float dpij = dS[i * dh + jj] - ki * derr[jj];
                dP[i * dh + jj] = dpij;
                dalpha += dpij * sprev;
            }
            dkhat[i] += accp;
        }
        for (int i = 0; i < nn; ++i) carry[i] = alpha * dP[i];
        /* dv = derr */
        float *dvr = dv + roff;
        for (int jj = 0; jj < dh; ++jj) dvr[jj] += derr[jj];
        /* q/k L2-normalize chain rule */
        float *dqr = dq + roff;
        float dotq = 0.0f;
        for (int i = 0; i < dh; ++i) dotq += dqhat[i] * (qr[i] / nq);
        for (int i = 0; i < dh; ++i) {
            float u = qr[i] / nq;
            dqr[i] += (scale / nq) * (dqhat[i] - u * dotq);
        }
        float *dkr = dk + roff;
        float dotk = 0.0f;
        for (int i = 0; i < dh; ++i) dotk += dkhat[i] * (kr[i] / nk);
        for (int i = 0; i < dh; ++i) {
            float u = kr[i] / nk;
            dkr[i] += (1.0f / nk) * (dkhat[i] - u * dotk);
        }
        /* sigmoid gates */
        dwb[(size_t)t * H + h] += dbeta * beta * (1.0f - beta);
        dwa[(size_t)t * H + h] += dalpha * alpha * (1.0f - alpha);
    }
}

static void kerna_gdn_grad_worker(void *argp, int tid, int nth) {
    KernaGdnGradJob *j = (KernaGdnGradJob *)argp;
    float *scratch = j->scratch + (size_t)tid * j->per;
    for (int h = tid; h < j->H; h += nth) kerna_gdn_grad_head(j, h, scratch);
}

static void kerna_grad_gdn_scan(KernaCtx *ctx, KernaTensor *dq, KernaTensor *dk, KernaTensor *dv,
                                KernaTensor *dwb, KernaTensor *dwa, const KernaTensor *dy,
                                const KernaTensor *q, const KernaTensor *k, const KernaTensor *v,
                                const KernaTensor *wb, const KernaTensor *wa) {
    int T = q->rows, D = q->cols, H = wb->cols, dh = D / H;
    size_t per = (size_t)T * ((size_t)dh * dh + 2 * (size_t)dh + 1);
    long long work = (long long)T * H * dh * dh;
    int use_pool = (ctx->pool && H > 1 && work >= 200000LL);
    int nth = use_pool ? ctx->threads : 1;
    if (nth < 1) nth = 1;
    float *scratch = kerna_v5_scratch_floats((size_t)nth * per, "could not allocate GDN gradient scratch");
    KernaGdnGradJob j;
    j.dq = dq; j.dk = dk; j.dv = dv; j.dwb = dwb; j.dwa = dwa;
    j.dy = dy; j.q = q; j.k = k; j.v = v; j.wb = wb; j.wa = wa;
    j.T = T; j.D = D; j.H = H; j.dh = dh;
    j.scratch = scratch;
    j.per = per;
    if (use_pool) kerna_pool_run(ctx->pool, kerna_gdn_grad_worker, &j);
    else kerna_gdn_grad_worker(&j, 0, 1);
}

/* ------------------------------------------------------------------------- */
/* v1.17.0: Gated DeltaNet-2 scan reverse-mode kernel (static-autodiff target) */
/*                                                                           */
/*   gdn2_scan(q, k, v, eb, ww, wd, H) -> [T, H*dh]  (forward v1.14/v1.16)    */
/*   reverse mode: given dy [T, H*dh] -> dq, dk, dv, deb, dww, dwd [T, H*dh]  */
/*                                                                           */
/*   Per head h and token t (all channel vectors of length dh):              */
/*     qh = q * (1/sqrt(dh)) / max(||q||, eps),  kh = k / max(||k||, eps)    */
/*     b = sigmoid(eb)  (erase, key axis),  w = sigmoid(ww) (write, val)      */
/*     a = sigmoid(wd)  (decay, key axis),  bk = b * kh,  wv = w * v         */
/*     A[i][j] = a_i S_{t-1}[i][j]                                           */
/*     pred[j] = sum_i bk_i A[i][j],  err[j] = wv_j - pred[j]                */
/*     S_t[i][j] = A[i][j] + kh_i err[j]                                     */
/*     o[j] = sum_i qh_i S_t[i][j],   y = RMSNorm(o, eps 1e-6)               */
/*                                                                           */
/*   Reverse sweep (carry = dL/dS_t from t+1):                               */
/*     do   = r dy - (r^2/dh)(dy . y) o            (RMSNorm backward)        */
/*     dqh_i = sum_j S_t[i][j] do_j ;  dS[i][j] = carry[i][j] + qh_i do_j    */
/*     derr_j = sum_i kh_i dS[i][j] ;  dkh_i = sum_j dS[i][j] err_j          */
/*     dA[i][j] = dS[i][j] - bk_i derr_j                                     */
/*     dbk_i = -sum_j A[i][j] derr_j  ->  db_i = dbk_i kh_i, dkh_i += dbk_i b_i */
/*     da_i = sum_j dA[i][j] S_{t-1}[i][j] ;  carry <- a_i dA[i][j]          */
/*     dv_j += w_j derr_j ;  dww_j += v_j derr_j w_j(1-w_j)                  */
/*     deb_i += db_i b_i(1-b_i) ;  dwd_i += da_i a_i(1-a_i)                  */
/*     dq, dk: per-head L2-norm chain rule (clamp branch: raw norm < eps     */
/*     freezes the norm, so only the linear term survives), dq carries the   */
/*     1/sqrt(dh) factor.                                                    */
/*   Scratch per head: T*(dh*dh + 2*dh + 1) f32 (S_t, o_t, err_t, r_t) in the */
/*   shared heap scratch outside the arena (same policy as gdn_scan grad);   */
/*   the arena peak is unchanged.                                            */
/*   AVX-512 dh=16 path mirrors the forward fast path (16 state rows in zmm, */
/*   channel-wise gates via kerna_gdn2_sigmoid512).  v1.18.0 adds the same   */
/*   AVX-512 reverse sweep for wide heads dh=32/48/64 (W = dh/16 zmm per     */
/*   state row, kerna_gdn2_grad_head{32,48,64}_avx512); all other shapes     */
/*   (dh <= 64, incl. non-multiples of 16) use the generic scalar path.      */
/* ------------------------------------------------------------------------- */

typedef struct {
    KernaTensor *dq, *dk, *dv, *deb, *dww, *dwd;
    const KernaTensor *dy, *q, *k, *v, *eb, *ww, *wd;
    int T, D, H, dh;
    float *scratch;
    size_t per;
} KernaGdn2GradJob;

#if KERNA_HAS_AVX512
static void kerna_gdn2_grad_head16_avx512(KernaGdn2GradJob *j, int h, float *scratch) {
    const int T = j->T, D = j->D;
    const int nn = 256; /* 16 x 16 */
    const float eps = KERNA_GDN_L2_EPS;
    const float *q = j->q->d, *k = j->k->d, *v = j->v->d;
    const float *eb = j->eb->d, *ww = j->ww->d, *wd = j->wd->d, *dy = j->dy->d;
    float *dq = j->dq->d, *dk = j->dk->d, *dv = j->dv->d;
    float *deb = j->deb->d, *dww = j->dww->d, *dwd = j->dwd->d;
    float *Sstore = scratch;                         /* [T][256] */
    float *ostore = Sstore + (size_t)T * nn;         /* [T][16] */
    float *estore = ostore + (size_t)T * 16;         /* [T][16] err */
    float *rstore = estore + (size_t)T * 16;         /* [T] */
    const __m512 vscale = _mm512_set1_ps(0.25f);

    /* ---- forward recompute, saving S_t, o_t (unscaled), err_t, r_t ---- */
    __m512 S[16];
    for (int i = 0; i < 16; ++i) S[i] = _mm512_setzero_ps();
    float ba[16], ka[16], qa[16], aa[16];
    for (int t = 0; t < T; ++t) {
        const size_t roff = (size_t)t * D + (size_t)h * 16;
        __m512 qv = _mm512_loadu_ps(q + roff);
        __m512 kv = _mm512_loadu_ps(k + roff);
        __m512 vv = _mm512_loadu_ps(v + roff);
        float nq = sqrtf(_mm512_reduce_add_ps(_mm512_mul_ps(qv, qv)));
        float nk = sqrtf(_mm512_reduce_add_ps(_mm512_mul_ps(kv, kv)));
        if (nq < eps) nq = eps;
        if (nk < eps) nk = eps;
        qv = _mm512_mul_ps(qv, _mm512_set1_ps(0.25f / nq));
        kv = _mm512_mul_ps(kv, _mm512_set1_ps(1.0f / nk));
        __m512 bv = kerna_gdn2_sigmoid512(_mm512_loadu_ps(eb + roff));
        __m512 wv = kerna_gdn2_sigmoid512(_mm512_loadu_ps(ww + roff));
        __m512 av = kerna_gdn2_sigmoid512(_mm512_loadu_ps(wd + roff));
        _mm512_storeu_ps(ka, kv);
        _mm512_storeu_ps(qa, qv);
        _mm512_storeu_ps(ba, bv);
        _mm512_storeu_ps(aa, av);
        __m512 wvec = _mm512_mul_ps(wv, vv);
        for (int i = 0; i < 16; ++i) S[i] = _mm512_mul_ps(S[i], _mm512_set1_ps(aa[i]));
        __m512 pred = _mm512_setzero_ps();
        for (int i = 0; i < 16; ++i)
            pred = _mm512_fmadd_ps(_mm512_set1_ps(ba[i] * ka[i]), S[i], pred);
        __m512 err = _mm512_sub_ps(wvec, pred);
        for (int i = 0; i < 16; ++i)
            S[i] = _mm512_fmadd_ps(_mm512_set1_ps(ka[i]), err, S[i]);
        __m512 o = _mm512_setzero_ps();
        for (int i = 0; i < 16; ++i)
            o = _mm512_fmadd_ps(_mm512_set1_ps(qa[i]), S[i], o);
        float ms = _mm512_reduce_add_ps(_mm512_mul_ps(o, o)) * (1.0f / 16.0f) + KERNA_RMS_EPS;
        for (int i = 0; i < 16; ++i)
            _mm512_storeu_ps(Sstore + (size_t)t * nn + (size_t)i * 16, S[i]);
        _mm512_storeu_ps(ostore + (size_t)t * 16, o);
        _mm512_storeu_ps(estore + (size_t)t * 16, err);
        rstore[t] = 1.0f / sqrtf(ms);
    }

    /* ---- reverse sweep: carry = dL/dS_t in 16 zmm rows ---- */
    __m512 carry[16], dS[16];
    for (int i = 0; i < 16; ++i) carry[i] = _mm512_setzero_ps();
    for (int t = T - 1; t >= 0; --t) {
        const size_t roff = (size_t)t * D + (size_t)h * 16;
        const float *dyr = dy + roff;
        const float *St = Sstore + (size_t)t * nn;
        const float *Sprev = (t > 0) ? (Sstore + (size_t)(t - 1) * nn) : NULL;
        __m512 dyv = _mm512_loadu_ps(dyr);
        __m512 ot = _mm512_loadu_ps(ostore + (size_t)t * 16);
        __m512 errv = _mm512_loadu_ps(estore + (size_t)t * 16);
        const float r = rstore[t];
        /* RMSNorm backward: y = r o -> do = r dy - (r^2/dh)(dy . y) o */
        float doty = _mm512_reduce_add_ps(_mm512_mul_ps(dyv, _mm512_mul_ps(_mm512_set1_ps(r), ot)));
        __m512 vdo = _mm512_sub_ps(_mm512_mul_ps(_mm512_set1_ps(r), dyv),
                                   _mm512_mul_ps(_mm512_set1_ps(r * r * doty * (1.0f / 16.0f)), ot));
        /* recompute qhat, khat, gates */
        __m512 qrv = _mm512_loadu_ps(q + roff), krv = _mm512_loadu_ps(k + roff), vrv = _mm512_loadu_ps(v + roff);
        float nqraw = sqrtf(_mm512_reduce_add_ps(_mm512_mul_ps(qrv, qrv)));
        float nkraw = sqrtf(_mm512_reduce_add_ps(_mm512_mul_ps(krv, krv)));
        float nq = nqraw < eps ? eps : nqraw;
        float nk = nkraw < eps ? eps : nkraw;
        __m512 uq = _mm512_mul_ps(qrv, _mm512_set1_ps(1.0f / nq));       /* q / nq */
        __m512 uk = _mm512_mul_ps(krv, _mm512_set1_ps(1.0f / nk));       /* k / nk */
        __m512 qhatv = _mm512_mul_ps(uq, vscale);
        __m512 bsv = kerna_gdn2_sigmoid512(_mm512_loadu_ps(eb + roff));
        __m512 wsv = kerna_gdn2_sigmoid512(_mm512_loadu_ps(ww + roff));
        __m512 asv = kerna_gdn2_sigmoid512(_mm512_loadu_ps(wd + roff));
        _mm512_storeu_ps(ba, bsv);
        _mm512_storeu_ps(ka, uk);
        _mm512_storeu_ps(qa, qhatv);
        _mm512_storeu_ps(aa, asv);
        float dqh[16], dkh[16], dbrow[16], darow[16];
        /* dqh = S_t @ do ;  dS = carry + qhat (x) do */
        for (int i = 0; i < 16; ++i) {
            __m512 srow = _mm512_loadu_ps(St + (size_t)i * 16);
            dqh[i] = _mm512_reduce_add_ps(_mm512_mul_ps(srow, vdo));
            dS[i] = _mm512_fmadd_ps(_mm512_set1_ps(qa[i]), vdo, carry[i]);
        }
        /* derr = dS^T khat ;  dkhat = dS err */
        __m512 derr = _mm512_setzero_ps();
        for (int i = 0; i < 16; ++i)
            derr = _mm512_fmadd_ps(_mm512_set1_ps(ka[i]), dS[i], derr);
        for (int i = 0; i < 16; ++i)
            dkh[i] = _mm512_reduce_add_ps(_mm512_mul_ps(dS[i], errv));
        /* dA = dS - bk (x) derr ; dbk = -A derr ; da = <dA, Sprev> ;
         * carry <- a * dA ; db = dbk * khat ; dkhat += dbk * b */
        for (int i = 0; i < 16; ++i) {
            __m512 dAi = _mm512_fnmadd_ps(_mm512_set1_ps(ba[i] * ka[i]), derr, dS[i]);
            __m512 sp = Sprev ? _mm512_loadu_ps(Sprev + (size_t)i * 16) : _mm512_setzero_ps();
            float dbk = -aa[i] * _mm512_reduce_add_ps(_mm512_mul_ps(sp, derr));
            darow[i] = _mm512_reduce_add_ps(_mm512_mul_ps(dAi, sp));
            carry[i] = _mm512_mul_ps(_mm512_set1_ps(aa[i]), dAi);
            dbrow[i] = dbk * ka[i];
            dkh[i] += dbk * ba[i];
        }
        __m512 dbv = _mm512_loadu_ps(dbrow), dav = _mm512_loadu_ps(darow);
        __m512 one = _mm512_set1_ps(1.0f);
        /* dv += w derr ; dww += v derr w(1-w) */
        _mm512_storeu_ps(dv + roff, _mm512_fmadd_ps(wsv, derr, _mm512_loadu_ps(dv + roff)));
        _mm512_storeu_ps(dww + roff, _mm512_add_ps(_mm512_loadu_ps(dww + roff),
            _mm512_mul_ps(_mm512_mul_ps(vrv, derr), _mm512_mul_ps(wsv, _mm512_sub_ps(one, wsv)))));
        /* deb += db b(1-b) ; dwd += da a(1-a) */
        _mm512_storeu_ps(deb + roff, _mm512_add_ps(_mm512_loadu_ps(deb + roff),
            _mm512_mul_ps(dbv, _mm512_mul_ps(bsv, _mm512_sub_ps(one, bsv)))));
        _mm512_storeu_ps(dwd + roff, _mm512_add_ps(_mm512_loadu_ps(dwd + roff),
            _mm512_mul_ps(dav, _mm512_mul_ps(asv, _mm512_sub_ps(one, asv)))));
        /* L2-norm chain rules */
        __m512 dqhv = _mm512_loadu_ps(dqh);
        __m512 dqv;
        if (nqraw >= eps) {
            float dotq = _mm512_reduce_add_ps(_mm512_mul_ps(dqhv, uq));
            dqv = _mm512_mul_ps(_mm512_set1_ps(0.25f / nq),
                                _mm512_fnmadd_ps(uq, _mm512_set1_ps(dotq), dqhv));
        } else {
            dqv = _mm512_mul_ps(_mm512_set1_ps(0.25f / nq), dqhv);
        }
        _mm512_storeu_ps(dq + roff, _mm512_add_ps(_mm512_loadu_ps(dq + roff), dqv));
        __m512 dkhv = _mm512_loadu_ps(dkh);
        __m512 dkv;
        if (nkraw >= eps) {
            float dotk = _mm512_reduce_add_ps(_mm512_mul_ps(dkhv, uk));
            dkv = _mm512_mul_ps(_mm512_set1_ps(1.0f / nk),
                                _mm512_fnmadd_ps(uk, _mm512_set1_ps(dotk), dkhv));
        } else {
            dkv = _mm512_mul_ps(_mm512_set1_ps(1.0f / nk), dkhv);
        }
        _mm512_storeu_ps(dk + roff, _mm512_add_ps(_mm512_loadu_ps(dk + roff), dkv));
    }
}

/* v1.18.0 / v1.19.0: AVX-512 reverse-mode kernels for wide heads (dh = 16*W, W = 2/3/4).
 * v1.19.0 transposed-carry (column-major state) formulation:
 *   - forward recompute is a single fused column pass on column-major state
 *     (a state column is W zmm over i blocks): each column j is self-contained
 *     -> A_j = a (*) S_{t-1,j}; pred_j = <bk, A_j>, oa_j = <qhat, A_j> (paired
 *     kerna_red2_512); err_j = wv_j - pred_j; o_j = oa_j + qk err_j;
 *     S_t[:,j] = A_j + err_j khat, stored to Sstore[t] column-major.  The
 *     scratch layout T*(dh^2 + 2 dh + 1) f32/head is unchanged (zero extra
 *     arena bytes);
 *   - reverse sweep is column-major: dqh_i, dkh_i, da_i, dbk_i are vector
 *     accumulations over columns (4*dh row horizontal reduces per token in
 *     v1.18.0 -> dh/2 paired reductions per token):
 *       derr_j = <khat, carry_j> + qk do_j
 *       dqh = sum_j do_j St_j ; dkh = sum_j err_j carry_j + qhat do_err
 *       dS = carry + qhat (x) do ; da = sum_j dS (*) Sprev_j - bk (*) dbk_raw
 *       dbk_raw = <Sprev, derr> ; dbk = -a (*) dbk_raw
 *       carry = a (*) dS - (a*bk) (x) derr
 *     plus a vectorised per-channel epilogue (deb, dwd, dk chain rule).
 * v1.18.0 baseline (row-major state, 4*dh horizontal reduces per token):
 *   pass 1: derr_acc <- carry^T khat ; dkh_i <- <carry_i, err> ;
 *           dqh_i <- <S_t,i, do> ; derr = derr_acc + (qhat.khat) do ;
 *           dkh_i += qhat_i (do . err)
 *   pass 2: dA_i = carry_i + qhat_i do - (b_i khat_i) derr ;
 *           da_i = <dA_i, S_{t-1,i}> ; dbk_i = -a_i <S_{t-1,i}, derr> ;
 *           carry_i <- a_i dA_i                                            */
static inline void kerna_red2_512(__m512 a, __m512 b, float *ra, float *rb) {
    __m256 a_lo = _mm512_castps512_ps256(a);
    __m256 a_hi = _mm512_extractf32x8_ps(a, 1);
    __m256 b_lo = _mm512_castps512_ps256(b);
    __m256 b_hi = _mm512_extractf32x8_ps(b, 1);
    __m256 sa = _mm256_add_ps(a_lo, a_hi);
    __m256 sb = _mm256_add_ps(b_lo, b_hi);
    __m128 a4 = _mm_add_ps(_mm256_castps256_ps128(sa), _mm256_extractf128_ps(sa, 1));
    __m128 b4 = _mm_add_ps(_mm256_castps256_ps128(sb), _mm256_extractf128_ps(sb, 1));
    __m128 h = _mm_hadd_ps(a4, b4);
    h = _mm_hadd_ps(h, h);
    *ra = _mm_cvtss_f32(h);
    *rb = _mm_cvtss_f32(_mm_shuffle_ps(h, h, 0x55));
}

/* v1.19.0: transposed-carry (column-major state) wide-head reverse kernel
 * (KERNA_GDN2_GRAD_DEFINE_WIDE_AVX512(NAME, DH, W): dh = 16*W, W = 2/3/4).
 *   - forward recompute: one fused column-major pass (state lives in Sstore[t],
 *     a column j is W zmm over i blocks); pred_j / oa_j use paired kerna_red2_512.
 *   - reverse sweep: pass DA (2 columns/iter, paired red2 for derr_j) then
 *     pass B (per column dS/da/dbk/carry) + vectorised per-channel epilogue.
 * Zero extra arena bytes: carry[DH*W] is a per-head stack buffer and the heap
 * scratch layout T*(dh^2 + 2 dh + 1) f32 per head is unchanged. */
#define KERNA_GDN2_GRAD_DEFINE_WIDE_AVX512(NAME, DH, W)                                    \
static KERNA_GDN2_NOINLINE void NAME(KernaGdn2GradJob *j, int h, float *scratch) {         \
    const int T = j->T, D = j->D;                                                          \
    const int nn = DH * DH;                                                                \
    const float eps = KERNA_GDN_L2_EPS;                                                    \
    const float scale = 1.0f / sqrtf((float)DH);                                           \
    const float *q = j->q->d, *k = j->k->d, *v = j->v->d;                                  \
    const float *eb = j->eb->d, *ww = j->ww->d, *wd = j->wd->d, *dy = j->dy->d;            \
    float *dq = j->dq->d, *dk = j->dk->d, *dv = j->dv->d;                                  \
    float *deb = j->deb->d, *dww = j->dww->d, *dwd = j->dwd->d;                            \
    float *Sstore = scratch;                         /* [T][nn] col-major */               \
    float *ostore = Sstore + (size_t)T * nn;         /* [T][DH] */                         \
    float *estore = ostore + (size_t)T * DH;         /* [T][DH] */                         \
    float *rstore = estore + (size_t)T * DH;         /* [T] */                             \
    __m512 carry[DH * W];  /* col-major carry: col jj at jj*W+w */                         \
    for (int i = 0; i < DH * W; ++i)                                                       \
        carry[i] = _mm512_setzero_ps();                                                    \
    /* ---- fused single-pass column-major forward recompute (state lives in Sstore[t]) */ \
    {                                                                                      \
        for (int t = 0; t < T; ++t) {                                                      \
            const size_t roff = (size_t)t * D + (size_t)h * DH;                            \
            const float *Sp = (t > 0) ? (Sstore + (size_t)(t - 1) * nn) : NULL;            \
            float *St = Sstore + (size_t)t * nn;                                           \
            __m512 qrv[W], krv[W], vrv[W], qhatv[W], khatv[W], bkv[W], asv[W];             \
            for (int w = 0; w < W; ++w) {                                                  \
                qrv[w] = _mm512_loadu_ps(q + roff + w * 16);                               \
                krv[w] = _mm512_loadu_ps(k + roff + w * 16);                               \
                vrv[w] = _mm512_loadu_ps(v + roff + w * 16);                               \
            }                                                                              \
            __m512 nqacc = _mm512_setzero_ps(), nkacc = _mm512_setzero_ps();               \
            for (int w = 0; w < W; ++w) {                                                  \
                nqacc = _mm512_fmadd_ps(qrv[w], qrv[w], nqacc);                            \
                nkacc = _mm512_fmadd_ps(krv[w], krv[w], nkacc);                            \
            }                                                                              \
            float nqs, nks;                                                                \
            kerna_red2_512(nqacc, nkacc, &nqs, &nks);                                      \
            float nq = sqrtf(nqs), nk = sqrtf(nks);                                        \
            if (nq < eps) nq = eps;                                                        \
            if (nk < eps) nk = eps;                                                        \
            const __m512 qs = _mm512_set1_ps(scale / nq);                                  \
            const __m512 ks = _mm512_set1_ps(1.0f / nk);                                   \
            __m512 qkacc = _mm512_setzero_ps();                                            \
            float wvS[DH];                                                                 \
            for (int w = 0; w < W; ++w) {                                                  \
                qhatv[w] = _mm512_mul_ps(qrv[w], qs);                                      \
                khatv[w] = _mm512_mul_ps(krv[w], ks);                                      \
                __m512 bsv = kerna_gdn2_sigmoid512(_mm512_loadu_ps(eb + roff + w * 16));   \
                __m512 wsv = kerna_gdn2_sigmoid512(_mm512_loadu_ps(ww + roff + w * 16));   \
                asv[w] = kerna_gdn2_sigmoid512(_mm512_loadu_ps(wd + roff + w * 16));       \
                bkv[w] = _mm512_mul_ps(bsv, khatv[w]);                                     \
                _mm512_storeu_ps(wvS + w * 16, _mm512_mul_ps(wsv, vrv[w]));                \
                qkacc = _mm512_fmadd_ps(qhatv[w], khatv[w], qkacc);                        \
            }                                                                              \
            const float qk = _mm512_reduce_add_ps(qkacc);                                  \
            float *ot = ostore + (size_t)t * DH;                                           \
            float *et = estore + (size_t)t * DH;                                           \
            float ms0 = 0.0f, ms1 = 0.0f;                                                  \
            for (int jj = 0; jj < DH; jj += 2) {                                           \
                __m512 pa = _mm512_setzero_ps(), pb = _mm512_setzero_ps();                 \
                __m512 qa = _mm512_setzero_ps(), qb = _mm512_setzero_ps();                 \
                __m512 Aa[W], Ab[W];                                                       \
                for (int w = 0; w < W; ++w) {                                              \
                    __m512 oa_ = Sp ? _mm512_loadu_ps(Sp + (size_t)jj * DH + w * 16)       \
                                    : _mm512_setzero_ps();                                 \
                    __m512 ob_ = Sp ? _mm512_loadu_ps(Sp + (size_t)(jj + 1) * DH + w * 16) \
                                    : _mm512_setzero_ps();                                 \
                    Aa[w] = _mm512_mul_ps(oa_, asv[w]);                                    \
                    Ab[w] = _mm512_mul_ps(ob_, asv[w]);                                    \
                    pa = _mm512_fmadd_ps(bkv[w], Aa[w], pa);                               \
                    pb = _mm512_fmadd_ps(bkv[w], Ab[w], pb);                               \
                    qa = _mm512_fmadd_ps(qhatv[w], Aa[w], qa);                             \
                    qb = _mm512_fmadd_ps(qhatv[w], Ab[w], qb);                             \
                }                                                                          \
                float pa_, pb_, qa_, qb_;                                                  \
                kerna_red2_512(pa, pb, &pa_, &pb_);                                        \
                kerna_red2_512(qa, qb, &qa_, &qb_);                                        \
                const float ea = wvS[jj] - pa_, eb_ = wvS[jj + 1] - pb_;                   \
                const float oa = qa_ + qk * ea, ob = qb_ + qk * eb_;                       \
                et[jj] = ea; et[jj + 1] = eb_;                                             \
                ot[jj] = oa; ot[jj + 1] = ob;                                              \
                ms0 += oa * oa; ms1 += ob * ob;                                            \
                const __m512 vea = _mm512_set1_ps(ea), veb = _mm512_set1_ps(eb_);          \
                for (int w = 0; w < W; ++w) {                                              \
                    _mm512_storeu_ps(St + (size_t)jj * DH + w * 16,                        \
                                     _mm512_fmadd_ps(vea, khatv[w], Aa[w]));               \
                    _mm512_storeu_ps(St + (size_t)(jj + 1) * DH + w * 16,                  \
                                     _mm512_fmadd_ps(veb, khatv[w], Ab[w]));               \
                }                                                                          \
            }                                                                              \
            float ms = (ms0 + ms1) / (float)DH + KERNA_RMS_EPS;                            \
            rstore[t] = 1.0f / sqrtf(ms);                                                  \
        }                                                                                  \
    }                                                                                      \
    /* ---- reverse sweep (column-major / transposed-carry) ---- */                         \
    for (int t = T - 1; t >= 0; --t) {                                                     \
        const size_t roff = (size_t)t * D + (size_t)h * DH;                                \
        const float *St = Sstore + (size_t)t * nn;                                         \
        const float *Sprev = (t > 0) ? (Sstore + (size_t)(t - 1) * nn) : NULL;             \
        __m512 dyv[W], ov[W], errv[W], dov[W], qrv[W], krv[W], vrv[W];                    \
        for (int w = 0; w < W; ++w) {                                                      \
            dyv[w] = _mm512_loadu_ps(dy + roff + w * 16);                                  \
            ov[w] = _mm512_loadu_ps(ostore + (size_t)t * DH + w * 16);                     \
            errv[w] = _mm512_loadu_ps(estore + (size_t)t * DH + w * 16);                   \
            qrv[w] = _mm512_loadu_ps(q + roff + w * 16);                                   \
            krv[w] = _mm512_loadu_ps(k + roff + w * 16);                                   \
            vrv[w] = _mm512_loadu_ps(v + roff + w * 16);                                   \
        }                                                                                  \
        const float r = rstore[t];                                                         \
        const __m512 rv = _mm512_set1_ps(r);                                               \
        __m512 dyacc = _mm512_setzero_ps();                                                \
        for (int w = 0; w < W; ++w)                                                        \
            dyacc = _mm512_fmadd_ps(dyv[w], _mm512_mul_ps(rv, ov[w]), dyacc);              \
        const float doty = _mm512_reduce_add_ps(dyacc);                                    \
        const __m512 vc = _mm512_set1_ps(r * r * doty / (float)DH);                        \
        for (int w = 0; w < W; ++w)                                                        \
            dov[w] = _mm512_sub_ps(_mm512_mul_ps(rv, dyv[w]), _mm512_mul_ps(vc, ov[w]));   \
        __m512 nqacc = _mm512_setzero_ps(), nkacc = _mm512_setzero_ps();                   \
        for (int w = 0; w < W; ++w) {                                                      \
            nqacc = _mm512_fmadd_ps(qrv[w], qrv[w], nqacc);                                \
            nkacc = _mm512_fmadd_ps(krv[w], krv[w], nkacc);                                \
        }                                                                                  \
        float nqsum, nksum;                                                                \
        kerna_red2_512(nqacc, nkacc, &nqsum, &nksum);                                      \
        const float nqraw = sqrtf(nqsum), nkraw = sqrtf(nksum);                            \
        const float nq = nqraw < eps ? eps : nqraw;                                        \
        const float nk = nkraw < eps ? eps : nkraw;                                        \
        const __m512 vuq = _mm512_set1_ps(1.0f / nq);                                      \
        const __m512 vuk = _mm512_set1_ps(1.0f / nk);                                      \
        const __m512 vsc = _mm512_set1_ps(scale);                                          \
        __m512 uqv[W], ukv[W], qhatv[W], khatv[W], wsv[W], asv[W], bsv[W], bkv[W], abkv[W];  \
        for (int w = 0; w < W; ++w) {                                                      \
            uqv[w] = _mm512_mul_ps(qrv[w], vuq);                                           \
            ukv[w] = _mm512_mul_ps(krv[w], vuk);                                           \
            qhatv[w] = _mm512_mul_ps(uqv[w], vsc);                                         \
            khatv[w] = ukv[w];                                                             \
            bsv[w] = kerna_gdn2_sigmoid512(_mm512_loadu_ps(eb + roff + w * 16));           \
            wsv[w] = kerna_gdn2_sigmoid512(_mm512_loadu_ps(ww + roff + w * 16));           \
            asv[w] = kerna_gdn2_sigmoid512(_mm512_loadu_ps(wd + roff + w * 16));           \
            bkv[w] = _mm512_mul_ps(bsv[w], khatv[w]);                                      \
            abkv[w] = _mm512_mul_ps(asv[w], bkv[w]);                                       \
        }                                                                                  \
        __m512 qkacc = _mm512_setzero_ps(), deacc = _mm512_setzero_ps();                   \
        for (int w = 0; w < W; ++w) {                                                      \
            qkacc = _mm512_fmadd_ps(qhatv[w], khatv[w], qkacc);                            \
            deacc = _mm512_fmadd_ps(dov[w], errv[w], deacc);                               \
        }                                                                                  \
        float qk, do_err;                                                                  \
        kerna_red2_512(qkacc, deacc, &qk, &do_err);                                        \
        /* scalar arrays for broadcast (j-indexed): do, err, derr */                       \
        float doS[DH], errS[DH], derrS[DH];                                                \
        for (int w = 0; w < W; ++w) {                                                      \
            _mm512_storeu_ps(doS + w * 16, dov[w]);                                        \
            _mm512_storeu_ps(errS + w * 16, errv[w]);                                      \
        }                                                                                  \
        /* pass DA: derr_jj = <khat, carry[jj]> (+qk do_jj), dqh_i, dkh_i */               \
        {                                                                                  \
            __m512 dqhA[W], dkhA[W];                                                       \
            for (int w = 0; w < W; ++w) {                                                  \
                dqhA[w] = _mm512_setzero_ps();                                             \
                dkhA[w] = _mm512_setzero_ps();                                             \
            }                                                                              \
            for (int jj = 0; jj < DH; jj += 2) {                                           \
                __m512 ra = _mm512_setzero_ps(), rb = _mm512_setzero_ps();                 \
                const __m512 doa = _mm512_set1_ps(doS[jj]);                                \
                const __m512 dob = _mm512_set1_ps(doS[jj + 1]);                            \
                const __m512 era = _mm512_set1_ps(errS[jj]);                               \
                const __m512 erb = _mm512_set1_ps(errS[jj + 1]);                           \
                for (int w = 0; w < W; ++w) {                                              \
                    const __m512 kw = khatv[w];                                            \
                    __m512 ca = carry[jj * W + w];                                         \
                    __m512 cb = carry[(jj + 1) * W + w];                                   \
                    ra = _mm512_fmadd_ps(kw, ca, ra);                                      \
                    rb = _mm512_fmadd_ps(kw, cb, rb);                                      \
                    dqhA[w] = _mm512_fmadd_ps(doa,                                          \
                        _mm512_loadu_ps(St + (size_t)jj * DH + w * 16), dqhA[w]);          \
                    dqhA[w] = _mm512_fmadd_ps(dob,                                          \
                        _mm512_loadu_ps(St + (size_t)(jj + 1) * DH + w * 16), dqhA[w]);    \
                    dkhA[w] = _mm512_fmadd_ps(era, ca, dkhA[w]);                           \
                    dkhA[w] = _mm512_fmadd_ps(erb, cb, dkhA[w]);                           \
                }                                                                          \
                float da_, db_;                                                            \
                kerna_red2_512(ra, rb, &da_, &db_);                                        \
                derrS[jj] = da_ + qk * doS[jj];                                            \
                derrS[jj + 1] = db_ + qk * doS[jj + 1];                                    \
            }                                                                              \
            /* pass B: dS = carry + qhat (x) do ; da_i, dbk_i accum ; carry update */      \
            __m512 daA[W], dbkA[W];                                                        \
            for (int w = 0; w < W; ++w) {                                                  \
                daA[w] = _mm512_setzero_ps();                                              \
                dbkA[w] = _mm512_setzero_ps();                                             \
            }                                                                              \
            for (int jj = 0; jj < DH; ++jj) {                                              \
                const __m512 doj = _mm512_set1_ps(doS[jj]);                                \
                const __m512 drj = _mm512_set1_ps(derrS[jj]);                              \
                for (int w = 0; w < W; ++w) {                                              \
                    __m512 dS = _mm512_fmadd_ps(qhatv[w], doj, carry[jj * W + w]);         \
                    __m512 spc = Sprev ? _mm512_loadu_ps(Sprev + (size_t)jj * DH + w * 16) \
                                       : _mm512_setzero_ps();                              \
                    daA[w] = _mm512_fmadd_ps(dS, spc, daA[w]);                             \
                    dbkA[w] = _mm512_fmadd_ps(drj, spc, dbkA[w]);                          \
                    carry[jj * W + w] = _mm512_fnmadd_ps(abkv[w], drj,                     \
                                                            _mm512_mul_ps(asv[w], dS));    \
                }                                                                          \
            }                                                                              \
            /* i-vector epilogue */                                                        \
            const __m512 one = _mm512_set1_ps(1.0f);                                       \
            const __m512 vdoerr = _mm512_set1_ps(do_err);                                  \
            __m512 dkhV[W];                                                                \
            __m512 dotqacc = _mm512_setzero_ps(), dotkacc = _mm512_setzero_ps();           \
            for (int w = 0; w < W; ++w) {                                                  \
                __m512 dbk = _mm512_mul_ps(_mm512_sub_ps(_mm512_setzero_ps(), asv[w]),     \
                                           dbkA[w]);                                       \
                __m512 da_ = _mm512_fnmadd_ps(bkv[w], dbkA[w], daA[w]);                    \
                dkhV[w] = _mm512_fmadd_ps(dbk, bsv[w],                                     \
                            _mm512_fmadd_ps(qhatv[w], vdoerr, dkhA[w]));                   \
                _mm512_storeu_ps(deb + roff + w * 16,                                      \
                    _mm512_fmadd_ps(_mm512_mul_ps(dbk, khatv[w]),                          \
                        _mm512_mul_ps(bsv[w], _mm512_sub_ps(one, bsv[w])),                 \
                        _mm512_loadu_ps(deb + roff + w * 16)));                            \
                _mm512_storeu_ps(dwd + roff + w * 16,                                      \
                    _mm512_fmadd_ps(da_, _mm512_mul_ps(asv[w],                             \
                        _mm512_sub_ps(one, asv[w])),                                       \
                        _mm512_loadu_ps(dwd + roff + w * 16)));                            \
                dotqacc = _mm512_fmadd_ps(dqhA[w], uqv[w], dotqacc);                       \
                dotkacc = _mm512_fmadd_ps(dkhV[w], ukv[w], dotkacc);                       \
            }                                                                              \
            float dotq, dotk;                                                              \
            kerna_red2_512(dotqacc, dotkacc, &dotq, &dotk);                                \
            for (int w = 0; w < W; ++w) {                                                  \
                __m512 dqv;                                                                \
                if (nqraw >= eps)                                                          \
                    dqv = _mm512_mul_ps(_mm512_set1_ps(scale / nq),                        \
                            _mm512_fnmadd_ps(uqv[w], _mm512_set1_ps(dotq), dqhA[w]));      \
                else                                                                       \
                    dqv = _mm512_mul_ps(_mm512_set1_ps(scale / nq), dqhA[w]);              \
                _mm512_storeu_ps(dq + roff + w * 16,                                       \
                    _mm512_add_ps(_mm512_loadu_ps(dq + roff + w * 16), dqv));              \
                __m512 dkv;                                                                \
                if (nkraw >= eps)                                                          \
                    dkv = _mm512_mul_ps(_mm512_set1_ps(1.0f / nk),                         \
                            _mm512_fnmadd_ps(ukv[w], _mm512_set1_ps(dotk), dkhV[w]));      \
                else                                                                       \
                    dkv = _mm512_mul_ps(_mm512_set1_ps(1.0f / nk), dkhV[w]);               \
                _mm512_storeu_ps(dk + roff + w * 16,                                       \
                    _mm512_add_ps(_mm512_loadu_ps(dk + roff + w * 16), dkv));              \
                /* dv += w derr ; dww += v derr w(1-w) (j-vector) */                       \
                __m512 derrv = _mm512_loadu_ps(derrS + w * 16);                            \
                _mm512_storeu_ps(dv + roff + w * 16,                                       \
                    _mm512_fmadd_ps(wsv[w], derrv, _mm512_loadu_ps(dv + roff + w * 16)));  \
                _mm512_storeu_ps(dww + roff + w * 16,                                      \
                    _mm512_add_ps(_mm512_loadu_ps(dww + roff + w * 16),                    \
                        _mm512_mul_ps(_mm512_mul_ps(vrv[w], derrv),                        \
                                      _mm512_mul_ps(wsv[w], _mm512_sub_ps(one, wsv[w])))));\
            }                                                                              \
        }                                                                                  \
    }                                                                                      \
}
KERNA_GDN2_GRAD_DEFINE_WIDE_AVX512(kerna_gdn2_grad_head32_avx512, 32, 2)
KERNA_GDN2_GRAD_DEFINE_WIDE_AVX512(kerna_gdn2_grad_head48_avx512, 48, 3)
KERNA_GDN2_GRAD_DEFINE_WIDE_AVX512(kerna_gdn2_grad_head64_avx512, 64, 4)
#endif

static void kerna_gdn2_grad_head_scalar(KernaGdn2GradJob *j, int h, float *scratch) {
    const int T = j->T, D = j->D, dh = j->dh;
    const int nn = dh * dh;
    if (nn > KERNA_GDN_STACK_MAX || dh > KERNA_GDN2_MAX_DH)
        kerna_fatal("gdn2_scan grad: head dim too large (dh <= 64 required)");
    const float *q = j->q->d, *k = j->k->d, *v = j->v->d;
    const float *eb = j->eb->d, *ww = j->ww->d, *wd = j->wd->d, *dy = j->dy->d;
    float *dq = j->dq->d, *dk = j->dk->d, *dv = j->dv->d;
    float *deb = j->deb->d, *dww = j->dww->d, *dwd = j->dwd->d;
    const float scale = 1.0f / sqrtf((float)dh);
    const float eps = KERNA_GDN_L2_EPS;
    float *Sstore = scratch;                         /* [T][nn] */
    float *ostore = Sstore + (size_t)T * nn;         /* [T][dh] */
    float *estore = ostore + (size_t)T * dh;         /* [T][dh] err */
    float *rstore = estore + (size_t)T * dh;         /* [T] */
    float S[KERNA_GDN2_MAX_DH * KERNA_GDN2_MAX_DH];
    float carry[KERNA_GDN2_MAX_DH * KERNA_GDN2_MAX_DH];
    float dS[KERNA_GDN2_MAX_DH * KERNA_GDN2_MAX_DH];
    float qhat[64], khat[64], bb[64], wwv[64], aa[64], bk[64];
    float err[64], o[64], do_[64], derr[64], dqh[64], dkh[64];

    /* ---- forward recompute, saving S_t, o_t, err_t, r_t ---- */
    memset(S, 0, (size_t)nn * sizeof(float));
    for (int t = 0; t < T; ++t) {
        const size_t roff = (size_t)t * D + (size_t)h * dh;
        const float *qr = q + roff, *kr = k + roff, *vr = v + roff;
        const float *er = eb + roff, *wr = ww + roff, *dr = wd + roff;
        float nq = 0.0f, nk = 0.0f;
        for (int i = 0; i < dh; ++i) { nq += qr[i] * qr[i]; nk += kr[i] * kr[i]; }
        nq = sqrtf(nq); nk = sqrtf(nk);
        if (nq < eps) nq = eps;
        if (nk < eps) nk = eps;
        const float qs = scale / nq, ks = 1.0f / nk;
        for (int i = 0; i < dh; ++i) {
            qhat[i] = qr[i] * qs;
            khat[i] = kr[i] * ks;
            bb[i] = kerna_gdn2_sigmoidf(er[i]);
            aa[i] = kerna_gdn2_sigmoidf(dr[i]);
            bk[i] = bb[i] * khat[i];
        }
        for (int j = 0; j < dh; ++j) wwv[j] = kerna_gdn2_sigmoidf(wr[j]) * vr[j];
        for (int i = 0; i < dh; ++i) {
            float ai = aa[i];
            float *srow = S + (size_t)i * dh;
            for (int j = 0; j < dh; ++j) srow[j] *= ai;
        }
        for (int j = 0; j < dh; ++j) {
            float pj = 0.0f;
            for (int i = 0; i < dh; ++i) pj += bk[i] * S[(size_t)i * dh + j];
            err[j] = wwv[j] - pj;
        }
        for (int i = 0; i < dh; ++i) {
            float ki = khat[i];
            float *srow = S + (size_t)i * dh;
            for (int j = 0; j < dh; ++j) srow[j] += ki * err[j];
        }
        float ms = 0.0f;
        for (int j = 0; j < dh; ++j) {
            float vj = 0.0f;
            for (int i = 0; i < dh; ++i) vj += S[(size_t)i * dh + j] * qhat[i];
            o[j] = vj;
            ms += vj * vj;
        }
        ms = ms / (float)dh + KERNA_RMS_EPS;
        rstore[t] = 1.0f / sqrtf(ms);
        memcpy(Sstore + (size_t)t * nn, S, (size_t)nn * sizeof(float));
        memcpy(ostore + (size_t)t * dh, o, (size_t)dh * sizeof(float));
        memcpy(estore + (size_t)t * dh, err, (size_t)dh * sizeof(float));
    }

    /* ---- reverse sweep ---- */
    memset(carry, 0, (size_t)nn * sizeof(float));
    for (int t = T - 1; t >= 0; --t) {
        const size_t roff = (size_t)t * D + (size_t)h * dh;
        const float *dyr = dy + roff;
        const float *St = Sstore + (size_t)t * nn;
        const float *Sprev = (t > 0) ? (Sstore + (size_t)(t - 1) * nn) : NULL;
        const float *ot = ostore + (size_t)t * dh;
        const float *errt = estore + (size_t)t * dh;
        const float r = rstore[t];
        /* RMSNorm backward: y = r o -> do = r dy - (r^2/dh)(dy . y) o */
        float doty = 0.0f;
        for (int j = 0; j < dh; ++j) doty += dyr[j] * (r * ot[j]);
        for (int j = 0; j < dh; ++j)
            do_[j] = r * dyr[j] - (r * r * ot[j] / (float)dh) * doty;
        /* recompute qhat, khat, gates */
        const float *qr = q + roff, *kr = k + roff, *vr = v + roff;
        const float *er = eb + roff, *wr = ww + roff, *dr = wd + roff;
        float nqraw = 0.0f, nkraw = 0.0f;
        for (int i = 0; i < dh; ++i) { nqraw += qr[i] * qr[i]; nkraw += kr[i] * kr[i]; }
        nqraw = sqrtf(nqraw); nkraw = sqrtf(nkraw);
        const float nq = nqraw < eps ? eps : nqraw;
        const float nk = nkraw < eps ? eps : nkraw;
        const float qs = scale / nq, ks = 1.0f / nk;
        for (int i = 0; i < dh; ++i) {
            qhat[i] = qr[i] * qs;
            khat[i] = kr[i] * ks;
            bb[i] = kerna_gdn2_sigmoidf(er[i]);
            aa[i] = kerna_gdn2_sigmoidf(dr[i]);
            bk[i] = bb[i] * khat[i];
        }
        for (int j = 0; j < dh; ++j) wwv[j] = kerna_gdn2_sigmoidf(wr[j]); /* w (no v) */
        /* dqh = S_t @ do ;  dS = carry + qhat (x) do */
        for (int i = 0; i < dh; ++i) {
            const float *srow = St + (size_t)i * dh;
            float acc = 0.0f;
            const float qi = qhat[i];
            for (int j = 0; j < dh; ++j) {
                acc += srow[j] * do_[j];
                dS[(size_t)i * dh + j] = carry[(size_t)i * dh + j] + qi * do_[j];
            }
            dqh[i] = acc;
        }
        /* derr = dS^T khat ;  dkhat = dS err */
        for (int j = 0; j < dh; ++j) {
            float sj = 0.0f;
            for (int i = 0; i < dh; ++i) sj += dS[(size_t)i * dh + j] * khat[i];
            derr[j] = sj;
        }
        for (int i = 0; i < dh; ++i) {
            const float *srow = dS + (size_t)i * dh;
            float acc = 0.0f;
            for (int j = 0; j < dh; ++j) acc += srow[j] * errt[j];
            dkh[i] = acc;
        }
        /* dA = dS - bk (x) derr ; dbk = -A derr ; da = <dA, Sprev> ;
           next carry = a * dA ; db = dbk * khat ; dkhat += dbk * b */
        for (int i = 0; i < dh; ++i) {
            const float ai = aa[i], bki = bk[i];
            const float *sprow = Sprev ? (Sprev + (size_t)i * dh) : NULL;
            float *srow = dS + (size_t)i * dh;
            float accp = 0.0f, d_ai = 0.0f;
            for (int j = 0; j < dh; ++j) {
                float sp = sprow ? sprow[j] : 0.0f;
                accp += (ai * sp) * derr[j];
                float dpij = srow[j] - bki * derr[j];
                d_ai += dpij * sp;
                srow[j] = ai * dpij;
            }
            float dbk = -accp;
            float dbi = dbk * khat[i];
            dkh[i] += dbk * bb[i];
            deb[roff + i] += dbi * bb[i] * (1.0f - bb[i]);
            dwd[roff + i] += d_ai * ai * (1.0f - ai);
        }
        memcpy(carry, dS, (size_t)nn * sizeof(float));
        /* dv, dww */
        for (int j = 0; j < dh; ++j) {
            float wj = wwv[j];
            float dj = derr[j];
            dv[roff + j] += wj * dj;
            dww[roff + j] += vr[j] * dj * wj * (1.0f - wj);
        }
        /* q/k L2-normalize chain rule */
        if (nqraw >= eps) {
            float dotq = 0.0f;
            for (int i = 0; i < dh; ++i) dotq += dqh[i] * (qr[i] / nq);
            for (int i = 0; i < dh; ++i) {
                float u = qr[i] / nq;
                dq[roff + i] += (scale / nq) * (dqh[i] - u * dotq);
            }
        } else {
            for (int i = 0; i < dh; ++i) dq[roff + i] += (scale / nq) * dqh[i];
        }
        if (nkraw >= eps) {
            float dotk = 0.0f;
            for (int i = 0; i < dh; ++i) dotk += dkh[i] * (kr[i] / nk);
            for (int i = 0; i < dh; ++i) {
                float u = kr[i] / nk;
                dk[roff + i] += (1.0f / nk) * (dkh[i] - u * dotk);
            }
        } else {
            for (int i = 0; i < dh; ++i) dk[roff + i] += (1.0f / nk) * dkh[i];
        }
    }
}

static void kerna_gdn2_grad_head(KernaGdn2GradJob *j, int h, float *scratch) {
#if KERNA_HAS_AVX512
    if (kerna_simd_enabled()) {
        if (j->dh == 16) { kerna_gdn2_grad_head16_avx512(j, h, scratch); return; }
        if (j->dh == 32) { kerna_gdn2_grad_head32_avx512(j, h, scratch); return; }
        if (j->dh == 48) { kerna_gdn2_grad_head48_avx512(j, h, scratch); return; }
        if (j->dh == 64) { kerna_gdn2_grad_head64_avx512(j, h, scratch); return; }
    }
#endif
    kerna_gdn2_grad_head_scalar(j, h, scratch);
}

static void kerna_gdn2_grad_worker(void *argp, int tid, int nth) {
    KernaGdn2GradJob *j = (KernaGdn2GradJob *)argp;
    float *scratch = j->scratch + (size_t)tid * j->per;
    for (int h = tid; h < j->H; h += nth) kerna_gdn2_grad_head(j, h, scratch);
}

static void kerna_grad_gdn2_scan(KernaCtx *ctx, KernaTensor *dq, KernaTensor *dk, KernaTensor *dv,
                                 KernaTensor *deb, KernaTensor *dww, KernaTensor *dwd,
                                 const KernaTensor *dy, const KernaTensor *q, const KernaTensor *k,
                                 const KernaTensor *v, const KernaTensor *eb, const KernaTensor *ww,
                                 const KernaTensor *wd, int H) {
    int T = q->rows, D = q->cols, dh = D / H;
    size_t per = (size_t)T * ((size_t)dh * dh + 2 * (size_t)dh + 1);
    long long work = (long long)T * H * dh * dh;
    int use_pool = (ctx->pool && H > 1 && work >= 200000LL);
    int nth = use_pool ? ctx->threads : 1;
    if (nth < 1) nth = 1;
    float *scratch = kerna_v5_scratch_floats((size_t)nth * per, "could not allocate GDN2 gradient scratch");
    KernaGdn2GradJob j;
    j.dq = dq; j.dk = dk; j.dv = dv; j.deb = deb; j.dww = dww; j.dwd = dwd;
    j.dy = dy; j.q = q; j.k = k; j.v = v; j.eb = eb; j.ww = ww; j.wd = wd;
    j.T = T; j.D = D; j.H = H; j.dh = dh;
    j.scratch = scratch;
    j.per = per;
    if (use_pool) kerna_pool_run(ctx->pool, kerna_gdn2_grad_worker, &j);
    else kerna_gdn2_grad_worker(&j, 0, 1);
}

/* ------------------------------------------------------------------------- */
/* v1.35.0: cfdn_scan static reverse-mode AD kernel                          */
/* v1.36.0: AVX-512 double hot loops + vectorised sigmoid + gate cache       */
/*                                                                           */
/*   cfdn_scan(q, k, v, eb, ww, wd, theta, u, H) -> [T, H*dh]  (forward)      */
/*   reverse: dy [T, H*dh] -> dq, dk, dv, deb, dww, dwd, dtheta, du           */
/*                                                                           */
/*   One head: double forward recompute (paper recurrence, clamped theta so  */
/*   the FP64 model matches the FP32 kernel's sigmoid clamp), saving double  */
/*   S_t [dh*dh], o_t [dh], r_t, delta_t [dh], drem_t [dh], m_t [dh] and the */
/*   three gate sigmoids b/a/w [3*dh] per token in heap scratch (same policy */
/*   as gdn2_scan grad; arena untouched).  v1.36.0 stores the forward state  */
/*   directly in the per-token double log (the state update writes S_t from  */
/*   S_{t-1} in one fused pass, no S stack buffer + memcpy), caches the gate */
/*   sigmoids from the forward pass so the reverse sweep never recomputes    */
/*   them, and evaluates sigmoid 8-wide in AVX-512 double (Cody-Waite range  */
/*   reduction + degree-10 Taylor + vscalefpd, max abs err vs libm <= 1e-13).*/
/*   Reverse sweep in double: RMSNorm -> o (oa, rc, cs, mnew) -> mnew (cinv, */
/*   delta) -> drem (fr, delta) -> delta (wv, pred, cb m) -> state update    */
/*   (a_i S, upd_i drem) -> oa/pred (qr_i / bk_i vs S_{t-1}) -> bk (b, adr,  */
/*   a) / qr (sr, a, qd) / upd (adr, invk) / adr (sr, khat, mu) / qd (qhat,  */
/*   mu) -> scalar chain beta, km, kappa, invk, aqd, mu2, rho, sr, cs ->     */
/*   theta = rho (1 - 8 rho) drho, u -> mu = u/(8 sqrt(1+|u|^2)) Jacobian -> */
/*   q/k per-head L2-normalise chain rule and sigmoid gate derivatives.      */
/*   Adjoint tensors are float and accumulated with += (zeroed by codegen).  */
/*   The O(dh^2) state matvec / state update / state-adjoint / outer-product */
/*   loops and the state log stores use explicit AVX-512 double (8 lanes)    */
/*   when dh % 8 == 0, with the original scalar double loops as fallback;    */
/*   the state-adjoint carry ping-pongs two buffers (no per-token memcpy).   */
/* ------------------------------------------------------------------------- */
typedef struct {
    KernaTensor *dq, *dk, *dv, *deb, *dww, *dwd, *dtheta, *du;
    const KernaTensor *dy, *q, *k, *v, *eb, *ww, *wd, *theta, *u;
    int T, D, H, dh;
    float *scratch;
    size_t per;
} KernaCfdnGradJob;

#if KERNA_HAS_AVX512
/* v1.36.0: 8-lane double sigmoid for the grad recompute:
 *   sigmoid(x) = 1 / (1 + exp(-x))
 *   exp(z): n = round(z log2 e), r = z - n ln2 (hi+lo), exp(r) = degree-10
 *   Taylor on |r| <= ln2/2 (error ~6e-14), 2^n via _mm512_scalef_pd. */
static inline __m512 kerna_cfdn_sig_pd8(__m512 x)
{
    const __m512 one = _mm512_set1_pd(1.0);
    const __m512 negx = _mm512_sub_pd(_mm512_setzero_pd(), x);
    const __m512 t = _mm512_mul_pd(negx, _mm512_set1_pd(1.4426950408889634073599246810018921));
    const __m512 n = _mm512_roundscale_pd(t, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m512 r = _mm512_fnmadd_pd(n, _mm512_set1_pd(6.93147180369123816490e-01), negx);
    r = _mm512_fnmadd_pd(n, _mm512_set1_pd(1.90821492927058770002e-10), r);
    __m512 p = _mm512_set1_pd(1.0 / 3628800.0);
    p = _mm512_fmadd_pd(p, r, _mm512_set1_pd(1.0 / 362880.0));
    p = _mm512_fmadd_pd(p, r, _mm512_set1_pd(1.0 / 40320.0));
    p = _mm512_fmadd_pd(p, r, _mm512_set1_pd(1.0 / 5040.0));
    p = _mm512_fmadd_pd(p, r, _mm512_set1_pd(1.0 / 720.0));
    p = _mm512_fmadd_pd(p, r, _mm512_set1_pd(1.0 / 120.0));
    p = _mm512_fmadd_pd(p, r, _mm512_set1_pd(1.0 / 24.0));
    p = _mm512_fmadd_pd(p, r, _mm512_set1_pd(1.0 / 6.0));
    p = _mm512_fmadd_pd(p, r, _mm512_set1_pd(0.5));
    p = _mm512_fmadd_pd(p, r, one);
    p = _mm512_fmadd_pd(p, r, one);
    const __m512 e = _mm512_scalef_pd(p, n);
    return _mm512_div_pd(one, _mm512_add_pd(one, e));
}
#endif

/* dst[i] = sigmoid(src[i]) in double; src is float (the gate tensors). */
static void kerna_cfdn_sig_row(const float *src, int n, double *dst)
{
    int i = 0;
#if KERNA_HAS_AVX512
    for (; i + 8 <= n; i += 8) {
        const __m512 x = _mm512_cvtps_pd(_mm256_loadu_ps(src + i));
        _mm512_storeu_pd(dst + i, kerna_cfdn_sig_pd8(x));
    }
#endif
    for (; i < n; i++) dst[i] = kerna_gdn_dsig((double)src[i]);
}

/* forward: pred[j] = sum_i bk[i] S[i][j];  oa[j] = sum_i qr[i] S[i][j] */
static void kerna_cfdn_grad_fwd_mv2(const double *S, const double *bk,
                                    const double *qr, int dh, double *pred, double *oa)
{
#if KERNA_HAS_AVX512
    if ((dh & 7) == 0) {
        for (int j0 = 0; j0 < dh; j0 += 8) {
            __m512 ap = _mm512_setzero_pd(), ao = _mm512_setzero_pd();
            for (int i = 0; i < dh; ++i) {
                const __m512 s = _mm512_loadu_pd(S + (size_t)i * dh + j0);
                ap = _mm512_fmadd_pd(_mm512_set1_pd(bk[i]), s, ap);
                ao = _mm512_fmadd_pd(_mm512_set1_pd(qr[i]), s, ao);
            }
            _mm512_storeu_pd(pred + j0, ap);
            _mm512_storeu_pd(oa + j0, ao);
        }
        return;
    }
#endif
    for (int j = 0; j < dh; ++j) { pred[j] = 0.0; oa[j] = 0.0; }
    for (int i = 0; i < dh; ++i) {
        const double bi = bk[i], qi = qr[i];
        const double *srow = S + (size_t)i * dh;
        for (int j = 0; j < dh; ++j) {
            pred[j] += bi * srow[j];
            oa[j] += qi * srow[j];
        }
    }
}

/* forward state update: dst[i][j] = a[i] * prev[i][j] + upd[i] * drem[j]
 * (prev may be NULL = zero state; dst may equal prev) */
static void kerna_cfdn_grad_fwd_state(double *dst, const double *prev, const double *a,
                                      const double *upd, const double *drem, int dh)
{
#if KERNA_HAS_AVX512
    if ((dh & 7) == 0 && prev != NULL && prev != dst) {
        for (int i = 0; i < dh; ++i) {
            const __m512 ai = _mm512_set1_pd(a[i]);
            const __m512 ui = _mm512_set1_pd(upd[i]);
            const double *pr = prev + (size_t)i * dh;
            double *dr = dst + (size_t)i * dh;
            for (int j = 0; j < dh; j += 8) {
                const __m512 pv = _mm512_loadu_pd(pr + j);
                _mm512_storeu_pd(dr + j, _mm512_fmadd_pd(ui, _mm512_loadu_pd(drem + j),
                                                         _mm512_mul_pd(ai, pv)));
            }
        }
        return;
    }
#endif
    for (int i = 0; i < dh; ++i) {
        const double ai = a[i], ui = upd[i];
        double *dr = dst + (size_t)i * dh;
        if (prev) {
            const double *pr = prev + (size_t)i * dh;
            for (int j = 0; j < dh; ++j) dr[j] = ai * pr[j] + ui * drem[j];
        } else {
            for (int j = 0; j < dh; ++j) dr[j] = ui * drem[j];
        }
    }
}

/* reverse state-adjoint pass:
 *   da[i] = sum_j carryS[i][j] Sprev[i][j]
 *   dupd[i] = sum_j carryS[i][j] drt[j]
 *   ddrem_state[j] += sum_i upd[i] carryS[i][j]
 *   dSprev[i][j] = aa[i] carryS[i][j] */
static void kerna_cfdn_grad_rev_state(const double *carryS, const double *Sprev,
                                      const double *drt, const double *upd,
                                      const double *aa, double *dSprev,
                                      double *ddrem_state, double *da, double *dupd, int dh)
{
    for (int j = 0; j < dh; ++j) ddrem_state[j] = 0.0;
#if KERNA_HAS_AVX512
    if ((dh & 7) == 0) {
        for (int i = 0; i < dh; ++i) {
            const double *csr = carryS + (size_t)i * dh;
            const double *sp = Sprev + (size_t)i * dh;
            double *dsp = dSprev + (size_t)i * dh;
            const __m512 aa_i = _mm512_set1_pd(aa[i]);
            const __m512 upd_i = _mm512_set1_pd(upd[i]);
            __m512 adai = _mm512_setzero_pd(), adup = _mm512_setzero_pd();
            for (int j = 0; j < dh; j += 8) {
                const __m512 st = _mm512_loadu_pd(csr + j);
                adai = _mm512_fmadd_pd(st, _mm512_loadu_pd(sp + j), adai);
                adup = _mm512_fmadd_pd(st, _mm512_loadu_pd(drt + j), adup);
                const __m512 dd = _mm512_fmadd_pd(upd_i, st, _mm512_loadu_pd(ddrem_state + j));
                _mm512_storeu_pd(ddrem_state + j, dd);
                _mm512_storeu_pd(dsp + j, _mm512_mul_pd(aa_i, st));
            }
            da[i] = _mm512_reduce_add_pd(adai);
            dupd[i] = _mm512_reduce_add_pd(adup);
        }
        return;
    }
#endif
    for (int i = 0; i < dh; ++i) {
        const double *csr = carryS + (size_t)i * dh;
        const double *sp = Sprev + (size_t)i * dh;
        double *dsp = dSprev + (size_t)i * dh;
        double dai = 0.0, dup = 0.0;
        const double ai = aa[i], ui = upd[i];
        for (int j = 0; j < dh; ++j) {
            const double st = csr[j];
            dai += st * sp[j];
            dup += st * drt[j];
            ddrem_state[j] += ui * st;
            dsp[j] = ai * st;
        }
        da[i] = dai;
        dupd[i] = dup;
    }
}

/* reverse step 5: dSprev[i][j] += qr[i]*g[j] - bk[i]*ddelta[j] (row-major,
 * i outer so the j loop is contiguous);
 *   dqr[i] = sum_j g[j] Sprev[i][j];  dbk[i] = -sum_j ddelta[j] Sprev[i][j] */
static void kerna_cfdn_grad_rev_outer(double *dSprev, const double *Sprev,
                                      const double *qr, const double *bk,
                                      const double *g, const double *ddelta,
                                      int dh, double *dqr, double *dbk)
{
#if KERNA_HAS_AVX512
    if ((dh & 7) == 0) {
        for (int i = 0; i < dh; ++i) {
            const __m512 qi = _mm512_set1_pd(qr[i]);
            const __m512 bi = _mm512_set1_pd(bk[i]);
            const double *sp = Sprev + (size_t)i * dh;
            double *dsp = dSprev + (size_t)i * dh;
            __m512 ar = _mm512_setzero_pd(), ab = _mm512_setzero_pd();
            for (int j = 0; j < dh; j += 8) {
                const __m512 gv = _mm512_loadu_pd(g + j);
                const __m512 dv = _mm512_loadu_pd(ddelta + j);
                const __m512 sv = _mm512_loadu_pd(sp + j);
                __m512 dp = _mm512_loadu_pd(dsp + j);
                dp = _mm512_fmadd_pd(qi, gv, dp);
                dp = _mm512_fnmadd_pd(bi, dv, dp);
                _mm512_storeu_pd(dsp + j, dp);
                ar = _mm512_fmadd_pd(gv, sv, ar);
                ab = _mm512_fmadd_pd(dv, sv, ab);
            }
            dqr[i] = _mm512_reduce_add_pd(ar);
            dbk[i] = -_mm512_reduce_add_pd(ab);
        }
        return;
    }
#endif
    for (int i = 0; i < dh; ++i) {
        const double *sp = Sprev + (size_t)i * dh;
        double *dsp = dSprev + (size_t)i * dh;
        const double qi = qr[i], bi = bk[i];
        double accr = 0.0, accb = 0.0;
        for (int j = 0; j < dh; ++j) {
            dsp[j] += qi * g[j] - bi * ddelta[j];
            accr += g[j] * sp[j];
            accb -= ddelta[j] * sp[j];
        }
        dqr[i] = accr;
        dbk[i] = accb;
    }
}

static void kerna_cfdn_grad_head(KernaCfdnGradJob *j, int h, float *scratch) {
    const int T = j->T, D = j->D, dh = j->dh;
    const int nn = dh * dh;
    if (dh < 1 || dh > KERNA_GDN2_MAX_DH)
        kerna_fatal("cfdn_scan grad: head dim too large (dh <= 64 required)");
    const float *q = j->q->d, *k = j->k->d, *v = j->v->d;
    const float *eb = j->eb->d, *ww = j->ww->d, *wd = j->wd->d, *dy = j->dy->d;
    const float *theta = j->theta->d, *u = j->u->d;
    float *dq = j->dq->d, *dk = j->dk->d, *dv = j->dv->d;
    float *deb = j->deb->d, *dww = j->dww->d, *dwd = j->dwd->d;
    float *dtheta = j->dtheta->d, *du = j->du->d;
    const double eps = (double)KERNA_GDN_L2_EPS;
    const double rms_eps = (double)KERNA_RMS_EPS;
    const double scale = 1.0 / sqrt((double)dh);

    /* double scratch layout (v1.36.0):
     *   Sstore [T][nn] | ostore [T][dh] | rstore [T] | dstore [T][dh] |
     *   dremstore [T][dh] | mstore [T][dh] | gstore [T][3*dh] | zeroS [nn] |
     *   zeroV [dh] | carry buffers A,B [nn] each
     * gstore holds the forward pass's gate sigmoids b/a/w (double) for one
     * token back-to-back; the reverse sweep reads them instead of calling
     * exp() again.  The two carry buffers ping-pong (no per-token memcpy). */
    double *sd = (double *)scratch;
    double *Sstore = sd;
    double *ostore = Sstore + (size_t)T * nn;
    double *rstore = ostore + (size_t)T * dh;
    double *dstore = rstore + T;
    double *dremstore = dstore + (size_t)T * dh;
    double *mstore = dremstore + (size_t)T * dh;
    double *gstore = mstore + (size_t)T * dh;
    double *zeroS = gstore + (size_t)T * 3 * dh;
    double *zeroV = zeroS + nn;
    double *bufA = zeroV + dh;
    double *bufB = bufA + nn;
    memset(zeroS, 0, (size_t)nn * sizeof(double));
    memset(zeroV, 0, (size_t)dh * sizeof(double));

    double mu0[KERNA_GDN2_MAX_DH];
    double rho, sr, cs, mu2;
    const float theta_h = theta[h];
    const float *u_h = u + (size_t)h * dh;
    kerna_cfdn_dparams(theta_h, u_h, dh, mu0, &rho, &sr, &cs, &mu2);

    double dmu_acc[KERNA_GDN2_MAX_DH];
    double dtheta_acc = 0.0;

    /* ---- double forward recompute, saving per-token state --------------- */
    {
        double m[KERNA_GDN2_MAX_DH];
        double qd[KERNA_GDN2_MAX_DH], adr[KERNA_GDN2_MAX_DH], bk[KERNA_GDN2_MAX_DH];
        double qr[KERNA_GDN2_MAX_DH], wv[KERNA_GDN2_MAX_DH], upd[KERNA_GDN2_MAX_DH];
        double pred[KERNA_GDN2_MAX_DH], oa[KERNA_GDN2_MAX_DH], drem[KERNA_GDN2_MAX_DH];
        double o[KERNA_GDN2_MAX_DH], mnew[KERNA_GDN2_MAX_DH], delta[KERNA_GDN2_MAX_DH];
        memset(m, 0, (size_t)dh * sizeof(double));
        for (int t = 0; t < T; ++t) {
            const size_t row = (size_t)t * D + (size_t)h * dh;
            double nq2 = 0.0, nk2 = 0.0, bsum = 0.0, km = 0.0, aqd = 0.0;
            for (int i = 0; i < dh; ++i) {
                nq2 += (double)q[row + i] * (double)q[row + i];
                nk2 += (double)k[row + i] * (double)k[row + i];
            }
            double nq = sqrt(nq2), nk = sqrt(nk2);
            if (nq < eps) nq = eps;
            if (nk < eps) nk = eps;
            const double qs = 1.0 / nq, ks = 1.0 / nk;
            double *gt = gstore + (size_t)t * 3 * dh;
            double *bbd = gt, *aad = gt + dh, *wwd = gt + 2 * dh;
            kerna_cfdn_sig_row(eb + row, dh, bbd);
            kerna_cfdn_sig_row(wd + row, dh, aad);
            kerna_cfdn_sig_row(ww + row, dh, wwd);
            for (int i = 0; i < dh; ++i) {
                const double qi = (double)q[row + i] * qs, ki = (double)k[row + i] * ks;
                const double b = bbd[i];
                const double a = aad[i];
                const double w = wwd[i];
                qd[i] = qi - mu0[i];
                adr[i] = sr * (ki - mu0[i]);
                bk[i] = b * adr[i] * a;
                qr[i] = sr * a * qd[i];
                wv[i] = w * (double)v[row + i];
                upd[i] = adr[i];
                bsum += b; km += ki * mu0[i]; aqd += adr[i] * qd[i];
            }
            const double beta = bsum / (double)dh;
            const double kappa = 1.0 + (1.0 - rho) * (mu2 - 2.0 * km);
            const double invk = 1.0 / kappa;
            const double cb = cs * beta, cinv = cs * invk;
            const double rc = sr * aqd * invk;
            const double fr = 1.0 - cs * cs * beta * invk;
            for (int i = 0; i < dh; ++i) upd[i] *= invk;
            const double *Sprev = (t > 0) ? Sstore + (size_t)(t - 1) * nn : zeroS;
            double *Scur = Sstore + (size_t)t * nn;
            kerna_cfdn_grad_fwd_mv2(Sprev, bk, qr, dh, pred, oa);
            double ms = 0.0;
            for (int j = 0; j < dh; ++j) {
                const double dj = wv[j] - pred[j] - cb * m[j];
                const double mj = m[j] + cinv * dj;
                const double drj = fr * dj;
                const double oj = scale * (oa[j] + rc * drj + cs * mj);
                delta[j] = dj; drem[j] = drj; mnew[j] = mj; o[j] = oj;
                ms += oj * oj;
            }
            ms = ms / (double)dh + rms_eps;
            const double r = 1.0 / sqrt(ms);
            kerna_cfdn_grad_fwd_state(Scur, (t > 0) ? Sprev : NULL, aad, upd, drem, dh);
            for (int j = 0; j < dh; ++j) m[j] = mnew[j];
            for (int j = 0; j < dh; ++j) {
                ostore[(size_t)t * dh + j] = o[j];
                dstore[(size_t)t * dh + j] = delta[j];
                dremstore[(size_t)t * dh + j] = drem[j];
                mstore[(size_t)t * dh + j] = mnew[j];
            }
            rstore[t] = r;
        }
    }

    /* ---- reverse sweep (double) ----------------------------------------- */
    {
        double *carryS = bufA, *dSprev = bufB;
        double carryM[KERNA_GDN2_MAX_DH];
        memset(carryS, 0, (size_t)nn * sizeof(double));
        memset(carryM, 0, (size_t)dh * sizeof(double));
        memset(dmu_acc, 0, (size_t)dh * sizeof(double));
        for (int t = T - 1; t >= 0; --t) {
            const size_t row = (size_t)t * D + (size_t)h * dh;
            double qhat[KERNA_GDN2_MAX_DH], khat[KERNA_GDN2_MAX_DH];
            double qd[KERNA_GDN2_MAX_DH], adr[KERNA_GDN2_MAX_DH], bk[KERNA_GDN2_MAX_DH];
            double qr[KERNA_GDN2_MAX_DH], upd[KERNA_GDN2_MAX_DH];
            double db[64], da[64], dw[64], dbk[64], dqr[64], dupd[64], dadr[64], dqd[64];
            double dqhat[64], dkhat[64], dmu[64];
            double g[64], ddelta[64], ddrem[64], dmnew[64];
            const double *Sprev = (t > 0) ? Sstore + (size_t)(t - 1) * nn : zeroS;
            const double *mprev = (t > 0) ? mstore + (size_t)(t - 1) * dh : zeroV;
            const double *mnew = mstore + (size_t)t * dh;
            const double *ot = ostore + (size_t)t * dh;
            const double *dt = dstore + (size_t)t * dh;
            const double *drt = dremstore + (size_t)t * dh;
            const double *gt = gstore + (size_t)t * 3 * dh;
            const double *bb = gt, *aa = gt + dh, *wwv = gt + 2 * dh;
            double nqraw = 0.0, nkraw = 0.0;
            for (int i = 0; i < dh; ++i) {
                nqraw += (double)q[row + i] * (double)q[row + i];
                nkraw += (double)k[row + i] * (double)k[row + i];
            }
            nqraw = sqrt(nqraw); nkraw = sqrt(nkraw);
            const double nq = (nqraw < eps) ? eps : nqraw;
            const double nk = (nkraw < eps) ? eps : nkraw;
            const double qs = 1.0 / nq, ks = 1.0 / nk;
            double bsum = 0.0, km = 0.0, aqd = 0.0;
            for (int i = 0; i < dh; ++i) {
                qhat[i] = (double)q[row + i] * qs;
                khat[i] = (double)k[row + i] * ks;
                qd[i] = qhat[i] - mu0[i];
                adr[i] = sr * (khat[i] - mu0[i]);
                bk[i] = bb[i] * adr[i] * aa[i];
                qr[i] = sr * aa[i] * qd[i];
                bsum += bb[i]; km += khat[i] * mu0[i]; aqd += adr[i] * qd[i];
            }
            const double beta = bsum / (double)dh;
            const double kappa = 1.0 + (1.0 - rho) * (mu2 - 2.0 * km);
            const double invk = 1.0 / kappa;
            const double cb = cs * beta, cinv = cs * invk;
            const double rc = sr * aqd * invk;
            const double fr = 1.0 - cs * cs * beta * invk;
            for (int i = 0; i < dh; ++i) upd[i] = adr[i] * invk;
            const double rt = rstore[t];
            /* 1) RMSNorm backward: y = r o, r = rstore */
            double doty = 0.0;
            for (int j = 0; j < dh; ++j) doty += (double)dy[row + j] * (rt * ot[j]);
            for (int j = 0; j < dh; ++j)
                g[j] = scale * (rt * (double)dy[row + j] - (rt * rt * ot[j] / (double)dh) * doty);

            /* 2) state-update adjoints (dSt = carryS) */
            double drc = 0.0, dcs = 0.0, dcb = 0.0, dcinv = 0.0, dfr = 0.0;
            double dinvk = 0.0, dsr = 0.0;
            double ddrem_state[64];
            kerna_cfdn_grad_rev_state(carryS, Sprev, drt, upd, aa, dSprev,
                                      ddrem_state, da, dupd, dh);
            /* 3) output o = scale (oa + rc drem + cs mnew) */
            for (int j = 0; j < dh; ++j) {
                drc += g[j] * drt[j];
                dcs += g[j] * mnew[j];
                ddrem[j] = g[j] * rc + ddrem_state[j];
                dmnew[j] = carryM[j] + g[j] * cs;
            }
            /* 4) mnew = m + cinv delta ; delta = wv - pred - cb mprev ; drem = fr delta */
            for (int j = 0; j < dh; ++j) {
                ddelta[j] = cinv * dmnew[j];
                dcinv += dmnew[j] * dt[j];
                dfr += ddrem[j] * dt[j];
                ddelta[j] += fr * ddrem[j];
                dw[j] = ddelta[j] * (double)v[row + j];
                dcb -= ddelta[j] * mprev[j];
                /* carryM for token t-1 */
                carryM[j] = dmnew[j] - cb * ddelta[j];
            }
            /* 5) oa / pred adjoints through Sprev + dSprev update */
            kerna_cfdn_grad_rev_outer(dSprev, Sprev, qr, bk, g, ddelta, dh, dqr, dbk);
            { double *tmp = carryS; carryS = dSprev; dSprev = tmp; }

            /* 6) per-channel adjoints bk, qr, upd, adr, qd */
            for (int i = 0; i < dh; ++i) {
                db[i] = dbk[i] * adr[i] * aa[i];
                dadr[i] = dbk[i] * bb[i] * aa[i] + dupd[i] * invk;
                da[i] += dbk[i] * bb[i] * adr[i] + dqr[i] * sr * qd[i];
                dqd[i] = dqr[i] * sr * aa[i];
                dsr += dqr[i] * aa[i] * qd[i];
                dinvk += dupd[i] * adr[i];
            }
            /* 7) scalar chain */
            /* cb = cs beta: dcs += dcb beta ; dbeta = dcb cs */
            dcs += dcb * beta;
            double dbeta = dcb * cs;
            /* cinv = cs invk */
            dcs += dcinv * invk;
            dinvk += dcinv * cs;
            /* fr = 1 - cs^2 beta invk */
            dcs += dfr * (-2.0 * cs * beta * invk);
            dbeta += dfr * (-cs * cs * invk);
            dinvk += dfr * (-cs * cs * beta);
            /* rc = sr aqd invk */
            double daqd = drc * sr * invk;
            dsr += drc * aqd * invk;
            dinvk += drc * sr * aqd;
            /* invk -> kappa = 1 + (1-rho)(mu2 - 2 km) */
            const double dkappa = -dinvk * invk * invk;
            double drho = -dkappa * (mu2 - 2.0 * km);
            const double dmu2 = dkappa * (1.0 - rho);
            const double dkm = -2.0 * dkappa * (1.0 - rho);
            for (int i = 0; i < dh; ++i)
                db[i] += dbeta / (double)dh;
            /* adr -> sr*(khat-mu), qd = qhat-mu, km = khat.mu, aqd = adr.qd */
            for (int i = 0; i < dh; ++i) {
                dadr[i] += daqd * qd[i];
                dqd[i] += daqd * adr[i];
            }
            for (int i = 0; i < dh; ++i) {
                dsr += dadr[i] * (khat[i] - mu0[i]);
                dkhat[i] = dadr[i] * sr + dkm * mu0[i];
                dmu[i] = -dadr[i] * sr - dqd[i] + dkm * khat[i] + 2.0 * dmu2 * mu0[i];
                dqhat[i] = dqd[i];
                dmu_acc[i] += dmu[i];
            }
            /* rho from sr = sqrt(1-rho), cs = sqrt(rho):
             * dsr/drho = -1/(2 sr), dcs/drho = 1/(2 cs) */
            drho += -dsr / (2.0 * sr);
            drho += dcs / (2.0 * cs);
            if (theta_h >= -88.0f && theta_h <= 88.0f)
                dtheta_acc += drho * rho * (1.0 - 8.0 * rho);
            /* dense gradient outputs */
            for (int i = 0; i < dh; ++i) {
                deb[row + i] += (float)(db[i] * bb[i] * (1.0 - bb[i]));
                dwd[row + i] += (float)(da[i] * aa[i] * (1.0 - aa[i]));
                dww[row + i] += (float)(dw[i] * wwv[i] * (1.0 - wwv[i]));
                dv[row + i] += (float)(ddelta[i] * wwv[i]);
            }
            /* q/k L2-normalise chain rule */
            if (nqraw >= eps) {
                double dotq = 0.0;
                for (int i = 0; i < dh; ++i) dotq += dqhat[i] * qhat[i];
                for (int i = 0; i < dh; ++i)
                    dq[row + i] += (float)((dqhat[i] - qhat[i] * dotq) / nq);
            } else {
                for (int i = 0; i < dh; ++i) dq[row + i] += (float)(dqhat[i] / eps);
            }
            if (nkraw >= eps) {
                double dotk = 0.0;
                for (int i = 0; i < dh; ++i) dotk += dkhat[i] * khat[i];
                for (int i = 0; i < dh; ++i)
                    dk[row + i] += (float)((dkhat[i] - khat[i] * dotk) / nk);
            } else {
                for (int i = 0; i < dh; ++i) dk[row + i] += (float)(dkhat[i] / eps);
            }
        }
    }
    /* ---- theta and u gradients ------------------------------------------ */
    dtheta[h] += (float)dtheta_acc;
    {
        double uu = 0.0, dot = 0.0;
        for (int i = 0; i < dh; ++i) uu += (double)u_h[i] * (double)u_h[i];
        for (int i = 0; i < dh; ++i) dot += dmu_acc[i] * (double)u_h[i];
        const double invd = 1.0 / (8.0 * sqrt(1.0 + uu));
        const double coef = -(1.0 / 8.0) * pow(1.0 + uu, -1.5);
        for (int i = 0; i < dh; ++i)
            du[(size_t)h * dh + i] += (float)(invd * dmu_acc[i] + coef * (double)u_h[i] * dot);
    }
}

static void kerna_cfdn_grad_worker(void *argp, int tid, int nth) {
    KernaCfdnGradJob *j = (KernaCfdnGradJob *)argp;
    float *scratch = j->scratch + (size_t)tid * j->per;
    for (int h = tid; h < j->H; h += nth) kerna_cfdn_grad_head(j, h, scratch);
}

static void kerna_grad_cfdn_scan(KernaCtx *ctx,
                                 KernaTensor *dq, KernaTensor *dk, KernaTensor *dv,
                                 KernaTensor *deb, KernaTensor *dww, KernaTensor *dwd,
                                 KernaTensor *dtheta, KernaTensor *du,
                                 const KernaTensor *dy, const KernaTensor *q, const KernaTensor *k,
                                 const KernaTensor *v, const KernaTensor *eb, const KernaTensor *ww,
                                 const KernaTensor *wd, const KernaTensor *theta, const KernaTensor *u,
                                 int H) {
    int T = q->rows, D = q->cols, dh = D / H;
    if (H < 1 || D % H != 0 || dh < 1 || dh > KERNA_GDN2_MAX_DH)
        kerna_fatal("cfdn_scan grad: invalid head geometry");
    /* v1.36.0: double log + gate cache + zero buffers (see head scratch map);
     * per is in FLOATS (even -> 16-byte aligned per-thread slice). */
    size_t per = ((size_t)T * ((size_t)dh * dh + 7 * (size_t)dh + 1)
                  + 3 * (size_t)dh * dh + (size_t)dh) * 2;
    long long work = (long long)T * H * dh * dh;
    int use_pool = (ctx->pool && H > 1 && work >= 200000LL);
    int nth = use_pool ? ctx->threads : 1;
    if (nth < 1) nth = 1;
    float *scratch = kerna_v5_scratch_floats((size_t)nth * per, "could not allocate CFDN gradient scratch");
    KernaCfdnGradJob j;
    j.dq = dq; j.dk = dk; j.dv = dv; j.deb = deb; j.dww = dww; j.dwd = dwd;
    j.dtheta = dtheta; j.du = du;
    j.dy = dy; j.q = q; j.k = k; j.v = v; j.eb = eb; j.ww = ww; j.wd = wd;
    j.theta = theta; j.u = u;
    j.T = T; j.D = D; j.H = H; j.dh = dh;
    j.scratch = scratch;
    j.per = per;
    if (use_pool) kerna_pool_run(ctx->pool, kerna_cfdn_grad_worker, &j);
    else kerna_cfdn_grad_worker(&j, 0, 1);
}

/* ------------------------------------------------------------------------- */
/* v0.5.0: PRH cosine-Gram geometric alignment loss (gram_cos_loss)          */
/*                                                                           */
/*   student [N, Ds], teacher [N, Dt] (dims may differ). Each input is column- */
/*   centered (mean over the N rows subtracted per dim), rows are L2-         */
/*   normalized, and the loss is the mean squared difference of the two N x N */
/*   cosine-Gram matrices:  L = mean_{i,j} (Gs_ij - Gt_ij)^2.                 */
/*   This is the relational (cosine-Gram) term of the PRH distillation loss.  */
/* ------------------------------------------------------------------------- */

static void kerna_gram_prep(const float *x, int N, int D, float *xc, float *xn, float *norms) {
    for (int k = 0; k < D; ++k) {
        double m = 0.0;
        for (int i = 0; i < N; ++i) m += (double)x[(size_t)i * D + k];
        float mean = (float)(m / (double)N);
        for (int i = 0; i < N; ++i) xc[(size_t)i * D + k] = x[(size_t)i * D + k] - mean;
    }
    for (int i = 0; i < N; ++i) {
        const float *r = xc + (size_t)i * D;
        float n2 = 0.0f;
        for (int k = 0; k < D; ++k) n2 += r[k] * r[k];
        float n = sqrtf(n2);
        float denom = (n > KERNA_GDN_L2_EPS) ? n : KERNA_GDN_L2_EPS;
        norms[i] = denom;
        float *d = xn + (size_t)i * D;
        for (int k = 0; k < D; ++k) d[k] = r[k] / denom;
    }
}

static void kerna_gram_cos_loss(KernaCtx *ctx, KernaTensor *out, const KernaTensor *s, const KernaTensor *t) {
    (void)ctx;
    int N = s->rows, Ds = s->cols, Dt = t->cols;
    size_t need = (size_t)N * (2 * Ds + 2 * Dt) + 2 * (size_t)N;
    float *buf = kerna_v5_scratch_floats(need, "could not allocate gram_cos_loss scratch");
    float *sc = buf, *sn = sc + (size_t)N * Ds;
    float *tc = sn + (size_t)N * Ds, *tn = tc + (size_t)N * Dt;
    float *ns = tn + (size_t)N * Dt, *nt = ns + N;
    kerna_gram_prep(s->d, N, Ds, sc, sn, ns);
    kerna_gram_prep(t->d, N, Dt, tc, tn, nt);
    double sum = 0.0;
    for (int i = 0; i < N; ++i) {
        const float *si = sn + (size_t)i * Ds;
        const float *ti = tn + (size_t)i * Dt;
        for (int j = 0; j < N; ++j) {
            const float *sj = sn + (size_t)j * Ds;
            const float *tj = tn + (size_t)j * Dt;
            float gs = 0.0f, gt = 0.0f;
            for (int k = 0; k < Ds; ++k) gs += si[k] * sj[k];
            for (int k = 0; k < Dt; ++k) gt += ti[k] * tj[k];
            double d = (double)gs - (double)gt;
            sum += d * d;
        }
    }
    out->d[0] = (float)(sum / ((double)N * (double)N));
}

static void kerna_grad_gram_cos(KernaCtx *ctx, KernaTensor *ds, KernaTensor *dt,
                                const KernaTensor *dout, const KernaTensor *s, const KernaTensor *t) {
    (void)ctx;
    int N = s->rows, Ds = s->cols, Dt = t->cols;
    size_t need = (size_t)N * (2 * Ds + 2 * Dt) + 2 * (size_t)N + (size_t)N * N
                + (size_t)N * (Ds + Dt) + (size_t)N; /* + dsc/dtc buffers + dots */
    float *buf = kerna_v5_scratch_floats(need, "could not allocate gram_cos_loss gradient scratch");
    float *sc = buf, *sn = sc + (size_t)N * Ds;
    float *tc = sn + (size_t)N * Ds, *tn = tc + (size_t)N * Dt;
    float *ns = tn + (size_t)N * Dt, *nt = ns + N;
    float *E = nt + N;                         /* [N][N] */
    float *dsc = E + (size_t)N * N;            /* [N][Ds] */
    float *dtc = dsc + (size_t)N * Ds;         /* [N][Dt] */
    float *dots = dtc + (size_t)N * Dt;        /* [N] */
    kerna_gram_prep(s->d, N, Ds, sc, sn, ns);
    kerna_gram_prep(t->d, N, Dt, tc, tn, nt);
    double g = (double)dout->d[0];
    double coef = 2.0 * g / ((double)N * (double)N);
    /* E_ij = coef * (Gs_ij - Gt_ij) (symmetric) */
    for (int i = 0; i < N; ++i) {
        const float *si = sn + (size_t)i * Ds;
        const float *ti = tn + (size_t)i * Dt;
        for (int j = i; j < N; ++j) {
            const float *sj = sn + (size_t)j * Ds;
            const float *tj = tn + (size_t)j * Dt;
            float gs = 0.0f, gt = 0.0f;
            for (int k = 0; k < Ds; ++k) gs += si[k] * sj[k];
            for (int k = 0; k < Dt; ++k) gt += ti[k] * tj[k];
            float e = (float)(coef * ((double)gs - (double)gt));
            E[(size_t)i * N + j] = e;
            E[(size_t)j * N + i] = e;
        }
    }
    /* dsn_i = 2 sum_j E_ij sn_j ; dtn_i = -2 sum_j E_ij tn_j */
    for (int i = 0; i < N; ++i) {
        float *dsn = dsc + (size_t)i * Ds;
        float *dtn = dtc + (size_t)i * Dt;
        for (int k = 0; k < Ds; ++k) dsn[k] = 0.0f;
        for (int k = 0; k < Dt; ++k) dtn[k] = 0.0f;
        for (int j = 0; j < N; ++j) {
            float e = E[(size_t)i * N + j];
            if (e == 0.0f) continue;
            const float *sj = sn + (size_t)j * Ds;
            const float *tj = tn + (size_t)j * Dt;
            for (int k = 0; k < Ds; ++k) dsn[k] += 2.0f * e * sj[k];
            for (int k = 0; k < Dt; ++k) dtn[k] -= 2.0f * e * tj[k];
        }
    }
    /* L2-normalize chain rule, then undo column centering; accumulate into ds/dt */
    for (int i = 0; i < N; ++i) {
        const float *un = sn + (size_t)i * Ds;
        float *dn = dsc + (size_t)i * Ds;
        float dot = 0.0f;
        for (int q = 0; q < Ds; ++q) dot += dn[q] * un[q];
        dots[i] = dot;
        for (int k = 0; k < Ds; ++k) dn[k] = (dn[k] - un[k] * dot) / ns[i];
    }
    for (int k = 0; k < Ds; ++k) {
        double col = 0.0;
        for (int i = 0; i < N; ++i) col += (double)dsc[(size_t)i * Ds + k];
        float cm = (float)(col / (double)N);
        for (int i = 0; i < N; ++i) ds->d[(size_t)i * Ds + k] += dsc[(size_t)i * Ds + k] - cm;
    }
    for (int i = 0; i < N; ++i) {
        const float *un = tn + (size_t)i * Dt;
        float *dn = dtc + (size_t)i * Dt;
        float dot = 0.0f;
        for (int q = 0; q < Dt; ++q) dot += dn[q] * un[q];
        dots[i] = dot;
        for (int k = 0; k < Dt; ++k) dn[k] = (dn[k] - un[k] * dot) / nt[i];
    }
    for (int k = 0; k < Dt; ++k) {
        double col = 0.0;
        for (int i = 0; i < N; ++i) col += (double)dtc[(size_t)i * Dt + k];
        float cm = (float)(col / (double)N);
        for (int i = 0; i < N; ++i) dt->d[(size_t)i * Dt + k] += dtc[(size_t)i * Dt + k] - cm;
    }
    (void)dots;
}

/* ------------------------------------------------------------------------- */
/* v1.9.0: BF16 activation path with F32 islands — bf16 utilities            */
/*   (uses AVX512_BF16 when compiled in, software RNE fallback otherwise)    */
/* ------------------------------------------------------------------------- */
/*
 * Activation-path BF16 inspired by llama.cpp PR #33975 (`--act-type bf16`):
 * linear / matmul / residual compute runs with BF16 activation values
 * (1 sign + 8 exponent + 7 mantissa bits = the top 16 bits of IEEE f32) and
 * F32 accumulation, while precision-sensitive islands (GDN gates a/b, the
 * recurrent GDN state, output projection / head norm, router softmax, and
 * Q / position keys) stay on the F32 path (the normal f32 builtins).
 *
 * bf16 conversion is IEEE round-to-nearest-even (RNE):
 *   finite: u = bits(f); u += 0x7FFF + ((u >> 16) & 1); bf = u >> 16
 *   NaN:    quiet NaN preserved ((u >> 16) | 0x0040)
 * On an AVX512_BF16 host (__AVX512BF16__, e.g. Zen4/Zen5 or Sapphire Rapids)
 * the bulk path uses `_mm512_cvtne2ps_pbh` (32 f32 -> 32 bf16 in one
 * instruction) and `_mm512_dpbf16_ps` (bf16 pair dot product into f32 lanes,
 * 64 FLOPs per instruction = 2x the f32 FMA peak).  KERNA_BF16=0|off|scalar|sw
 * forces the software converter + f32-FMA loop at runtime for a same-binary
 * A/B.  The software rounder is bit-identical to the hardware converter for
 * every finite value (the same property v1.6.0 verified for F16C).
 *
 * Semantics: every bf16 op rounds its operands to bf16 and rounds the result
 * to bf16 (activations are stored as bf16); accumulation is always f32.
 */

static inline uint16_t kerna_f32_to_bf16_bits(float f) {
    uint32_t u;
    memcpy(&u, &f, sizeof(u));
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (uint16_t)((u >> 16) | 0x0040u);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

static inline float kerna_bf16_bits_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static inline float kerna_bf16_round_f32(float f) {
    return kerna_bf16_bits_to_f32(kerna_f32_to_bf16_bits(f));
}

static inline float kerna_bf16_word_m(uint32_t w) {
    return kerna_bf16_bits_to_f32((uint16_t)(w & 0xFFFFu));
}
static inline float kerna_bf16_word_s(uint32_t w) {
    return kerna_bf16_bits_to_f32((uint16_t)(w >> 16));
}
static inline uint32_t kerna_bf16_pack_ms(float m, float s) {
    return (uint32_t)kerna_f32_to_bf16_bits(m) | ((uint32_t)kerna_f32_to_bf16_bits(s) << 16);
}

/* runtime switch: 1 = hardware AVX512_BF16 path (default when compiled in),
 * 0 = software rounder + f32 FMA. KERNA_BF16=0|off|scalar|sw|false -> 0. */
static int g_kerna_bf16_hw = -1;
static int kerna_bf16_hw_enabled(void) {
#if KERNA_HAS_AVX512_BF16
    if (g_kerna_bf16_hw < 0) {
        const char *env = getenv("KERNA_BF16");
        int on = 1;
        if (env && (env[0] == '0' || env[0] == 'o' || env[0] == 's' || env[0] == 'f' || env[0] == 'n'))
            on = 0;
        g_kerna_bf16_hw = on;
    }
    return g_kerna_bf16_hw;
#else
    return 0;
#endif
}

static int kerna_bf16_path_avx512(void) {
#if KERNA_HAS_AVX512_BF16
    return kerna_simd_enabled() && kerna_bf16_hw_enabled();
#else
    return 0;
#endif
}

/* heap scratch for the bf16 pack buffers + software B-round buffer (freed in
 * kerna_ctx_free, outside arena_peak(), the same convention as the v0.4 GEMM
 * pack scratch). */
static uint8_t *g_kerna_bf16_bpack = NULL;
static size_t g_kerna_bf16_bcap = 0;
static uint8_t *g_kerna_bf16_apack = NULL;
static size_t g_kerna_bf16_acap = 0;
static float *g_kerna_bf16_sb = NULL;
static size_t g_kerna_bf16_sbcap = 0;

static void kerna_v19_cleanup_all(void) {
    free(g_kerna_bf16_bpack); g_kerna_bf16_bpack = NULL; g_kerna_bf16_bcap = 0;
    free(g_kerna_bf16_apack); g_kerna_bf16_apack = NULL; g_kerna_bf16_acap = 0;
    free(g_kerna_bf16_sb); g_kerna_bf16_sb = NULL; g_kerna_bf16_sbcap = 0;
    g_kerna_bf16_hw = -1;
}

static uint8_t *kerna_bf16_scratch_bytes(uint8_t **buf, size_t *cap, size_t need, const char *what) {
    if (need > *cap) {
        uint8_t *p = (uint8_t *)realloc(*buf, need);
        if (!p) kerna_fatal(what);
        *buf = p;
        *cap = need;
    }
    return *buf;
}

#if KERNA_HAS_AVX512_BF16
/* round 32 f32 -> bf16 -> f32 through the hardware converter (RNE) */
static inline void kerna_bf16_round32_hw(const float *src, float *dst) {
    __m512 a0 = _mm512_loadu_ps(src);
    __m512 a1 = _mm512_loadu_ps(src + 16);
    __m512i p = (__m512i)_mm512_cvtne2ps_pbh(a1, a0); /* low 16 = a0, high 16 = a1 */
    __m256i lo = _mm512_castsi512_si256(p);
    __m256i hi = _mm512_extracti64x4_epi64(p, 1);
    _mm512_storeu_ps(dst, _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(lo), 16)));
    _mm512_storeu_ps(dst + 16, _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(hi), 16)));
}

static inline __m512bh kerna_bf16_load32(const uint16_t *p) {
    return (__m512bh)_mm512_loadu_si512((const void *)p);
}

static inline float kerna_bf16_hsum512(__m512 v) {
    __m256 lo = _mm512_castps512_ps256(v);
    __m256 hi = _mm512_extractf32x8_ps(v, 1);
    __m256 s = _mm256_add_ps(lo, hi);
    __m128 l = _mm256_castps256_ps128(s);
    __m128 h = _mm256_extractf128_ps(s, 1);
    __m128 s4 = _mm_add_ps(l, h);
    s4 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
    s4 = _mm_add_ss(s4, _mm_shuffle_ps(s4, s4, 1));
    return _mm_cvtss_f32(s4);
}
#endif

static void kerna_cast_bf16(KernaCtx *ctx, KernaTensor *out, const KernaTensor *a) {
    (void)ctx;
    int n = a->size;
    if (out->size != n) kerna_fatal("cast_bf16: shape mismatch");
#if KERNA_HAS_AVX512_BF16
    if (kerna_bf16_path_avx512()) {
        int i = 0;
        for (; i + 32 <= n; i += 32) kerna_bf16_round32_hw(a->d + i, out->d + i);
        for (; i < n; ++i) out->d[i] = kerna_bf16_round_f32(a->d[i]);
        return;
    }
#endif
    for (int i = 0; i < n; ++i) out->d[i] = kerna_bf16_round_f32(a->d[i]);
}

/* residual add in bf16: out = round_bf16(round_bf16(a) + round_bf16(b)) with
 * the same broadcast rules as add (1-dim broadcast over rows / cols). */
typedef struct {
    KernaTensor *out;
    const KernaTensor *a;
    const KernaTensor *b;
} KernaBf16AddJob;

static void kerna_add_bf16_task(void *argp, int tid, int nth) {
    KernaBf16AddJob *job = (KernaBf16AddJob *)argp;
    KernaTensor *out = job->out;
    int rows = out->rows, cols = out->cols;
    int r0, r1;
    kerna_split_range(rows, tid, nth, &r0, &r1);
    for (int i = r0; i < r1; ++i) {
        for (int j = 0; j < cols; ++j) {
            float av = kerna_bf16_round_f32(kerna_bcast_at(job->a, i, j));
            float bv = kerna_bf16_round_f32(kerna_bcast_at(job->b, i, j));
            out->d[(size_t)i * cols + j] = kerna_bf16_round_f32(av + bv);
        }
    }
}

static void kerna_add_bf16(KernaCtx *ctx, KernaTensor *out, const KernaTensor *a, const KernaTensor *b) {
    KernaBf16AddJob job;
    job.out = out; job.a = a; job.b = b;
    long long work = (long long)out->size * 4;
    if (ctx->pool && out->rows > 1 && work >= kerna_par_min_work()) {
        kerna_pool_run(ctx->pool, kerna_add_bf16_task, &job);
    } else {
        kerna_add_bf16_task(&job, 0, 1);
    }
}

/* ------------------------------------------------------------------------- */
/* v1.9.0: matmul_bf16 — BF16 activation x BF16 weight, f32 accumulate      */
/* ------------------------------------------------------------------------- */
/*
 * C[M,N] = round_bf16( round_bf16(A[M,K]) @ round_bf16(B[K,N]) )
 *
 * Hardware path (AVX512_BF16, KERNA_BF16 not off, work >= KERNA_BF16_MIN_WORK):
 *   - B is packed cooperatively into VNNI-style 16-column panels
 *     [jb][kp][16 cols] uint32: word (kp, col) = bf16(B[2kp][col]) in the low
 *     16 bits and bf16(B[2kp+1][col]) in the high 16 bits (k pairs inside a
 *     32-bit lane; out-of-range k / col are 0).
 *   - A is packed per thread per MC=64 row block into [mc][kp] uint32: one
 *     32-bit word per k pair = (bf16(A[row][2kp]), bf16(A[row][2kp+1])) —
 *     exactly the 16-word output of one `_mm512_cvtne2ps_pbh` on 32 f32.
 *   - 4-row x 64-col (4 panels of 16) microkernel: 16 zmm accumulators; per
 *     k pair one `_mm512_set1_epi32` broadcast of each row's pair + one zmm
 *     load of each panel + 16 `_mm512_dpbf16_ps`. Every accumulator lane is a
 *     different output column, so there is NO horizontal reduction: the 16
 *     accumulators are rounded to bf16 with `_mm512_cvtne2ps_pbh` and stored
 *     directly. Inner-loop arithmetic intensity is 16 dp (1024 MACs) per
 *     8 loads, and the packed A/B buffers halve the activation/weight
 *     footprint and streamed bytes vs the f32 GEMM (2 B/elem vs 4 B/elem).
 *     Measured raw instruction throughput on the authoring host: vdpbf16ps
 *     zmm = 359 GFLOP/s vs vfmadd zmm = 134 GFLOP/s (2.7x).
 * Software path (KERNA_BF16=off|scalar, no AVX512_BF16, or small work):
 *   B rounded once into a scratch f32 buffer, row loop with f32 FMA, result
 *   rounded to bf16 — the exact same numeric definition at scalar speed.
 */
#define KERNA_BF16_MC 64
#define KERNA_BF16_NCB 4            /* 4 panels of 16 cols = 64 cols per tile */
#define KERNA_BF16_KT 0             /* 0 = full K in one pass (v1.9.0 schedule) */
#ifndef KERNA_BF16_MIN_WORK
#define KERNA_BF16_MIN_WORK 16384LL
#endif

/* v1.10.0: Neo-style measured-feedback tile selection for matmul_bf16.
 * The v1.9.0 kernel used one fixed tile: mc=64 row block, ncb=4 panels
 * (4x64 microkernel), the full K in one pass, all pool threads.  A
 * KernaBf16Tile lets the autotuned table (runtime/kerna_autotune_bf16.h,
 * generated by tools/neo_autotune.py from measured runtimes) pick per-shape
 * values:
 *   mc  row block of the A pack and unit of the thread split (multiple of 4)
 *   ncb column panels of 16 cols per tile: 1 (4x16), 2 (4x32) or 4 (4x64)
 *   kt  k pairs per block (k-blocking through a 4x64 f32 tile); 0 = full K
 *   nth threads of the pool to use for the job (0 = all)
 * KERNA_BF16_TILE="mc,ncb,kt,nth" overrides the table (benchmarking). */
typedef struct {
    int mc;
    int ncb;
    int kt;
    int nth;
} KernaBf16Tile;

#include "kerna_autotune_bf16.h"

/* v1.10.0: in-process tile override for the measured-feedback tuner
 * (tools/neo_autotune.py compiles its C harness against runtime/kerna.h and
 * sweeps tiles without restarting the process; mc = 0 disables the override). */
static KernaBf16Tile g_kerna_bf16_tile_force = { 0, 0, 0, 0 };
static void kerna_bf16_set_tile(int mc, int ncb, int kt, int nth) {
    g_kerna_bf16_tile_force.mc = mc;
    g_kerna_bf16_tile_force.ncb = ncb;
    g_kerna_bf16_tile_force.kt = kt;
    g_kerna_bf16_tile_force.nth = nth;
}

static KernaBf16Tile kerna_bf16_tile_for(int M, int N, int K, int pool_threads) {
    static int env_done = 0;
    static int env_set = 0;
    static KernaBf16Tile env_tile;
    if (!env_done) {
        env_done = 1;
        const char *e = getenv("KERNA_BF16_TILE");
        if (e && *e) {
            int mc = KERNA_BF16_MC, ncb = KERNA_BF16_NCB, kt = KERNA_BF16_KT, nth = 0;
            if (sscanf(e, "%d,%d,%d,%d", &mc, &ncb, &kt, &nth) >= 1) {
                if (mc < 4) mc = 4;
                if (ncb != 1 && ncb != 2 && ncb != 4) ncb = 4;
                if (kt < 0) kt = 0;
                if (nth < 0) nth = 0;
                env_tile.mc = mc; env_tile.ncb = ncb; env_tile.kt = kt; env_tile.nth = nth;
                env_set = 1;
            }
        }
    }
    KernaBf16Tile t = { KERNA_BF16_MC, KERNA_BF16_NCB, KERNA_BF16_KT, 0 };
    if (g_kerna_bf16_tile_force.mc > 0) {
        t = g_kerna_bf16_tile_force;
    } else if (env_set) {
        t = env_tile;
    } else {
        static const int tab[][7] = { KERNA_AUTOTUNE_BF16_ENTRIES };
        int n = (int)(sizeof(tab) / sizeof(tab[0]));
        for (int i = 0; i < n; ++i) {
            if (tab[i][0] > 0 && tab[i][0] == M && tab[i][1] == N && tab[i][2] == K) {
                t.mc = tab[i][3]; t.ncb = tab[i][4]; t.kt = tab[i][5]; t.nth = tab[i][6];
                break;
            }
        }
    }
    if (t.nth < 1 || t.nth > pool_threads) t.nth = pool_threads;
    if (t.mc < 4 || (t.mc & 3) != 0) t.mc = KERNA_BF16_MC;
    if (t.ncb != 1 && t.ncb != 2 && t.ncb != 4) t.ncb = KERNA_BF16_NCB;
    return t;
}

typedef struct {
    KernaTensor *out;
    const KernaTensor *a;
    const KernaTensor *b;
    uint8_t *bpack;
    uint8_t *apack;
    int KP;        /* ceil(K / 2) k pairs */
    int n_jb;      /* ceil(N / 16) col panels */
    int n_ktile;   /* B-pack k tiles of 128 k pairs */
    int nth;
    int MC, NCB, KT;   /* v1.10.0 tile (see KernaBf16Tile) */
    int pack_done;
    int pack_ready;
    int sleepers;
    int spin_limit;
} KernaBf16Job;

#ifndef KERNA_NO_PTHREAD
static pthread_mutex_t g_kerna_bf16_bmu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t g_kerna_bf16_bcv = PTHREAD_COND_INITIALIZER;
#endif

static void kerna_bf16_barrier(KernaBf16Job *j) {
    if (j->nth <= 1) return;
#ifndef KERNA_NO_PTHREAD
    int done = __atomic_add_fetch(&j->pack_done, 1, __ATOMIC_ACQ_REL);
    if (done >= j->nth) {
        __atomic_store_n(&j->pack_ready, 1, __ATOMIC_RELEASE);
        __atomic_thread_fence(__ATOMIC_SEQ_CST);
        if (__atomic_load_n(&j->sleepers, __ATOMIC_ACQUIRE) > 0) {
            pthread_mutex_lock(&g_kerna_bf16_bmu);
            pthread_cond_broadcast(&g_kerna_bf16_bcv);
            pthread_mutex_unlock(&g_kerna_bf16_bmu);
        }
        return;
    }
    int spins = 0;
    while (!__atomic_load_n(&j->pack_ready, __ATOMIC_ACQUIRE)) {
        if (spins < j->spin_limit) {
            kerna_cpu_pause();
            ++spins;
            continue;
        }
        pthread_mutex_lock(&g_kerna_bf16_bmu);
        __atomic_fetch_add(&j->sleepers, 1, __ATOMIC_SEQ_CST);
        while (!__atomic_load_n(&j->pack_ready, __ATOMIC_ACQUIRE)) {
            pthread_cond_wait(&g_kerna_bf16_bcv, &g_kerna_bf16_bmu);
        }
        __atomic_fetch_sub(&j->sleepers, 1, __ATOMIC_RELAXED);
        pthread_mutex_unlock(&g_kerna_bf16_bmu);
        break;
    }
#endif
}

#if KERNA_HAS_AVX512_BF16
#define KERNA_BF16_KTILE 128 /* k pairs per B-pack work tile */

static inline __m512 kerna_bf16_round_zmm(__m512 v) {
    __m512i p = (__m512i)_mm512_cvtne2ps_pbh(v, v); /* low 16 bf16 = v */
    __m256i lo = _mm512_castsi512_si256(p);
    return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(lo), 16));
}

/* Pack B panels: word (kp, c) = bf16(B[2kp][j]) | bf16(B[2kp+1][j]) << 16. */
static void kerna_bf16_pack_b_slice(const KernaBf16Job *j, int tid, int nth) {
    const float *B = j->b->d;
    const int K = j->a->cols;
    const int N = j->b->cols;
    const int KP = j->KP;
    const int total = j->n_jb * j->n_ktile;
    for (int tile = tid; tile < total; tile += nth) {
        int jb = tile / j->n_ktile;
        int kt = tile % j->n_ktile;
        int kp0 = kt * KERNA_BF16_KTILE;
        int kp1 = kp0 + KERNA_BF16_KTILE;
        if (kp1 > KP) kp1 = KP;
        uint32_t *panel = (uint32_t *)(j->bpack + ((size_t)jb * KP + kp0) * 64);
        for (int kp = kp0; kp < kp1; ++kp) {
            int k0 = 2 * kp, k1 = k0 + 1;
            uint32_t *dst = panel + (size_t)(kp - kp0) * 16;
            const float *r0 = (k0 < K) ? (B + (size_t)k0 * N) : NULL;
            const float *r1 = (k1 < K) ? (B + (size_t)k1 * N) : NULL;
            for (int c = 0; c < 16; ++c) {
                int jj = jb * 16 + c;
                if (jj < N) {
                    uint32_t lo = r0 ? (uint32_t)kerna_f32_to_bf16_bits(r0[jj]) : 0u;
                    uint32_t hi = r1 ? (uint32_t)kerna_f32_to_bf16_bits(r1[jj]) : 0u;
                    dst[c] = lo | (hi << 16);
                } else {
                    dst[c] = 0u;
                }
            }
        }
    }
}

/* Fast 4-row x 4-panel (64-col) microkernel over the full K (KP k pairs). */
static inline void kerna_bf16_ukernel_avx512(const uint32_t *restrict ap, int astride,
                                         const uint32_t *restrict bp, int bstride,
                                         float *restrict c, int ldc, int KP,
                                         const uint32_t *mask) {
    /* ap: row r at ap + r*astride (uint32 per kp); bp: panel cb at bp + cb*bstride */
    __m512 c00 = _mm512_setzero_ps(), c01 = _mm512_setzero_ps(), c02 = _mm512_setzero_ps(), c03 = _mm512_setzero_ps();
    __m512 c10 = _mm512_setzero_ps(), c11 = _mm512_setzero_ps(), c12 = _mm512_setzero_ps(), c13 = _mm512_setzero_ps();
    __m512 c20 = _mm512_setzero_ps(), c21 = _mm512_setzero_ps(), c22 = _mm512_setzero_ps(), c23 = _mm512_setzero_ps();
    __m512 c30 = _mm512_setzero_ps(), c31 = _mm512_setzero_ps(), c32 = _mm512_setzero_ps(), c33 = _mm512_setzero_ps();
    const uint32_t *a0 = ap, *a1 = ap + astride, *a2 = ap + 2 * (size_t)astride, *a3 = ap + 3 * (size_t)astride;
    const uint32_t *b0p = bp, *b1p = bp + bstride, *b2p = bp + 2 * (size_t)bstride, *b3p = bp + 3 * (size_t)bstride;
    for (int kp = 0; kp < KP; ++kp) {
        __m512bh va0 = (__m512bh)_mm512_set1_epi32((int)a0[kp]);
        __m512bh va1 = (__m512bh)_mm512_set1_epi32((int)a1[kp]);
        __m512bh va2 = (__m512bh)_mm512_set1_epi32((int)a2[kp]);
        __m512bh va3 = (__m512bh)_mm512_set1_epi32((int)a3[kp]);
        __m512bh vb0 = (__m512bh)_mm512_loadu_si512((const void *)(b0p + (size_t)kp * 16));
        __m512bh vb1 = (__m512bh)_mm512_loadu_si512((const void *)(b1p + (size_t)kp * 16));
        __m512bh vb2 = (__m512bh)_mm512_loadu_si512((const void *)(b2p + (size_t)kp * 16));
        __m512bh vb3 = (__m512bh)_mm512_loadu_si512((const void *)(b3p + (size_t)kp * 16));
        c00 = _mm512_dpbf16_ps(c00, va0, vb0); c01 = _mm512_dpbf16_ps(c01, va0, vb1);
        c02 = _mm512_dpbf16_ps(c02, va0, vb2); c03 = _mm512_dpbf16_ps(c03, va0, vb3);
        c10 = _mm512_dpbf16_ps(c10, va1, vb0); c11 = _mm512_dpbf16_ps(c11, va1, vb1);
        c12 = _mm512_dpbf16_ps(c12, va1, vb2); c13 = _mm512_dpbf16_ps(c13, va1, vb3);
        c20 = _mm512_dpbf16_ps(c20, va2, vb0); c21 = _mm512_dpbf16_ps(c21, va2, vb1);
        c22 = _mm512_dpbf16_ps(c22, va2, vb2); c23 = _mm512_dpbf16_ps(c23, va2, vb3);
        c30 = _mm512_dpbf16_ps(c30, va3, vb0); c31 = _mm512_dpbf16_ps(c31, va3, vb1);
        c32 = _mm512_dpbf16_ps(c32, va3, vb2); c33 = _mm512_dpbf16_ps(c33, va3, vb3);
    }
    __m512 r00 = kerna_bf16_round_zmm(c00), r01 = kerna_bf16_round_zmm(c01), r02 = kerna_bf16_round_zmm(c02), r03 = kerna_bf16_round_zmm(c03);
    __m512 r10 = kerna_bf16_round_zmm(c10), r11 = kerna_bf16_round_zmm(c11), r12 = kerna_bf16_round_zmm(c12), r13 = kerna_bf16_round_zmm(c13);
    __m512 r20 = kerna_bf16_round_zmm(c20), r21 = kerna_bf16_round_zmm(c21), r22 = kerna_bf16_round_zmm(c22), r23 = kerna_bf16_round_zmm(c23);
    __m512 r30 = kerna_bf16_round_zmm(c30), r31 = kerna_bf16_round_zmm(c31), r32 = kerna_bf16_round_zmm(c32), r33 = kerna_bf16_round_zmm(c33);
    __mmask16 m0 = (__mmask16)mask[0], m1 = (__mmask16)mask[1], m2 = (__mmask16)mask[2], m3 = (__mmask16)mask[3];
    _mm512_mask_storeu_ps(c + 0 * (size_t)ldc, m0, r00); _mm512_mask_storeu_ps(c + 0 * (size_t)ldc + 16, m1, r01);
    _mm512_mask_storeu_ps(c + 0 * (size_t)ldc + 32, m2, r02); _mm512_mask_storeu_ps(c + 0 * (size_t)ldc + 48, m3, r03);
    _mm512_mask_storeu_ps(c + 1 * (size_t)ldc, m0, r10); _mm512_mask_storeu_ps(c + 1 * (size_t)ldc + 16, m1, r11);
    _mm512_mask_storeu_ps(c + 1 * (size_t)ldc + 32, m2, r12); _mm512_mask_storeu_ps(c + 1 * (size_t)ldc + 48, m3, r13);
    _mm512_mask_storeu_ps(c + 2 * (size_t)ldc, m0, r20); _mm512_mask_storeu_ps(c + 2 * (size_t)ldc + 16, m1, r21);
    _mm512_mask_storeu_ps(c + 2 * (size_t)ldc + 32, m2, r22); _mm512_mask_storeu_ps(c + 2 * (size_t)ldc + 48, m3, r23);
    _mm512_mask_storeu_ps(c + 3 * (size_t)ldc, m0, r30); _mm512_mask_storeu_ps(c + 3 * (size_t)ldc + 16, m1, r31);
    _mm512_mask_storeu_ps(c + 3 * (size_t)ldc + 32, m2, r32); _mm512_mask_storeu_ps(c + 3 * (size_t)ldc + 48, m3, r33);
}

/* v1.10.0: generalized 4 x (16*NCB) microkernels with optional k-blocking.
 *   mode 0: first k block  -> zero accumulators, store the unrounded f32 tile
 *           to ctmp (4 rows x NB*16 floats, row stride NB*16)
 *   mode 1: middle k block -> load ctmp, accumulate, store back
 *   mode 2: last k block   -> accumulate (from zero when ctmp == NULL) and
 *           store the bf16-rounded result to C through the column masks
 * Rows >= nr borrow row 0 and are never stored.  Numerically identical to the
 * v1.9.0 full-K kernel: every output still accumulates k pairs in increasing
 * kp order in f32, so the result is bit-identical for every (mc, ncb, kt, nth). */
#define KERNA_DEF_BF16_UK(NAME, NCB) \
static inline void NAME(const uint32_t *restrict ap, int astride, \
                        const uint32_t *restrict bp, int bstride, int nr, \
                        int kp0, int kp1, float *restrict c, int ldc, \
                        const uint32_t *mask, float *ctmp, int mode) { \
    enum { NB = (NCB) }; \
    __m512 acc[4][NB]; \
    for (int r = 0; r < 4; ++r) \
        for (int cb = 0; cb < NB; ++cb) acc[r][cb] = _mm512_setzero_ps(); \
    if (ctmp && mode != 0) { \
        for (int r = 0; r < 4; ++r) \
            for (int cb = 0; cb < NB; ++cb) \
                acc[r][cb] = _mm512_loadu_ps(ctmp + (size_t)r * (NB * 16) + cb * 16); \
    } \
    const uint32_t *a0 = ap; \
    const uint32_t *a1 = ap + (size_t)(nr > 1 ? 1 : 0) * astride; \
    const uint32_t *a2 = ap + (size_t)(nr > 2 ? 2 : 0) * astride; \
    const uint32_t *a3 = ap + (size_t)(nr > 3 ? 3 : 0) * astride; \
    for (int kp = kp0; kp < kp1; ++kp) { \
        __m512bh vb[NB]; \
        for (int cb = 0; cb < NB; ++cb) \
            vb[cb] = (__m512bh)_mm512_loadu_si512((const void *)(bp + (size_t)cb * bstride + (size_t)kp * 16)); \
        __m512bh va0 = (__m512bh)_mm512_set1_epi32((int)a0[kp]); \
        __m512bh va1 = (__m512bh)_mm512_set1_epi32((int)a1[kp]); \
        __m512bh va2 = (__m512bh)_mm512_set1_epi32((int)a2[kp]); \
        __m512bh va3 = (__m512bh)_mm512_set1_epi32((int)a3[kp]); \
        for (int cb = 0; cb < NB; ++cb) { \
            acc[0][cb] = _mm512_dpbf16_ps(acc[0][cb], va0, vb[cb]); \
            acc[1][cb] = _mm512_dpbf16_ps(acc[1][cb], va1, vb[cb]); \
            acc[2][cb] = _mm512_dpbf16_ps(acc[2][cb], va2, vb[cb]); \
            acc[3][cb] = _mm512_dpbf16_ps(acc[3][cb], va3, vb[cb]); \
        } \
    } \
    if (ctmp && mode != 2) { \
        for (int r = 0; r < 4; ++r) \
            for (int cb = 0; cb < NB; ++cb) \
                _mm512_storeu_ps(ctmp + (size_t)r * (NB * 16) + cb * 16, acc[r][cb]); \
        return; \
    } \
    for (int r = 0; r < nr; ++r) \
        for (int cb = 0; cb < NB; ++cb) \
            _mm512_mask_storeu_ps(c + (size_t)r * ldc + 16 * cb, (__mmask16)mask[cb], \
                                  kerna_bf16_round_zmm(acc[r][cb])); \
}
KERNA_DEF_BF16_UK(kerna_bf16_uk_4x16, 1)
KERNA_DEF_BF16_UK(kerna_bf16_uk_4x32, 2)
KERNA_DEF_BF16_UK(kerna_bf16_uk_4x64, 4)

static void kerna_matmul_bf16_worker(KernaBf16Job *j, int tid, int nth) {
    kerna_bf16_pack_b_slice(j, tid, nth);
    kerna_bf16_barrier(j);
    const float *A = j->a->d;
    float *C = j->out->d;
    const int M = j->out->rows, N = j->out->cols, K = j->a->cols;
    const int KP = j->KP;
    const int MC = j->MC, NCB = j->NCB;
    int n_mb = (M + MC - 1) / MC;
    int b0, b1;
    kerna_split_range(n_mb, tid, nth, &b0, &b1);
    int r0 = b0 * MC;
    int r1 = b1 * MC;
    if (r0 > M) r0 = M;
    if (r1 > M) r1 = M;
    if (r0 >= r1) return;
    uint32_t *apack = (uint32_t *)(j->apack + (size_t)tid * ((size_t)MC * KP * 4));
    for (int ic = r0; ic < r1; ic += MC) {
        int mc = r1 - ic;
        if (mc > MC) mc = MC;
        /* pack A block: apack[row][kp] = pair (bf16(A[row][2kp]), bf16(A[row][2kp+1])) */
        for (int rr = 0; rr < mc; ++rr) {
            const float *arow = A + (size_t)(ic + rr) * K;
            uint32_t *dst = apack + (size_t)rr * KP;
            int kp = 0;
            for (; kp + 16 <= KP && 2 * kp + 32 <= K; kp += 16) {
                __m512 v0 = _mm512_loadu_ps(arow + 2 * kp);
                __m512 v1 = _mm512_loadu_ps(arow + 2 * kp + 16);
                __m512i p = (__m512i)_mm512_cvtne2ps_pbh(v1, v0);
                _mm512_storeu_si512((void *)(dst + kp), p);
            }
            for (; kp < KP; ++kp) {
                int k0 = 2 * kp, k1 = k0 + 1;
                uint32_t lo = (k0 < K) ? (uint32_t)kerna_f32_to_bf16_bits(arow[k0]) : 0u;
                uint32_t hi = (k1 < K) ? (uint32_t)kerna_f32_to_bf16_bits(arow[k1]) : 0u;
                dst[kp] = lo | (hi << 16);
            }
        }
        int n_mrb = (mc + 3) / 4;
        for (int jb0 = 0; jb0 < j->n_jb; jb0 += NCB) {
            int ncb = j->n_jb - jb0;
            if (ncb > NCB) ncb = NCB;
            uint32_t mask[4];
            int cols_full = 1;
            for (int cb = 0; cb < 4; ++cb) {
                if (cb >= ncb) { mask[cb] = 0; continue; }
                int j0 = (jb0 + cb) * 16;
                int ncol = N - j0;
                if (ncol > 16) ncol = 16;
                if (ncol < 0) ncol = 0;
                mask[cb] = (ncol >= 16) ? 0xFFFFu : ((1u << ncol) - 1u);
                if (ncol < 16) cols_full = 0;
            }
            (void)cols_full;
            int kt = j->KT;
            if (kt <= 0 || kt >= KP) kt = 0;   /* 0 = full K in one pass */
            for (int mrb = 0; mrb < n_mrb; ++mrb) {
                int row0 = ic + mrb * 4;
                int mrows = mc - mrb * 4;
                if (mrows > 4) mrows = 4;
                const uint32_t *ap = apack + (size_t)(mrb * 4) * KP;
                const uint32_t *bp = (const uint32_t *)(j->bpack + (size_t)jb0 * KP * 64);
                float *cp = C + (size_t)row0 * N + (size_t)jb0 * 16;
                if (kt == 0) {
                    if (mrows == 4 && ncb == 4) {
                        /* v1.9.0 fixed-tile fast path (unchanged) */
                        kerna_bf16_ukernel_avx512(ap, KP, bp, KP * 16, cp, N, KP, mask);
                    } else if (ncb == 4) {
                        kerna_bf16_uk_4x64(ap, KP, bp, KP * 16, mrows, 0, KP, cp, N, mask, NULL, 2);
                    } else if (ncb == 2) {
                        kerna_bf16_uk_4x32(ap, KP, bp, KP * 16, mrows, 0, KP, cp, N, mask, NULL, 2);
                    } else {
                        kerna_bf16_uk_4x16(ap, KP, bp, KP * 16, mrows, 0, KP, cp, N, mask, NULL, 2);
                    }
                } else {
                    float ctmp[4 * 64];
                    for (int kp0 = 0; kp0 < KP; kp0 += kt) {
                        int kp1 = kp0 + kt;
                        if (kp1 > KP) kp1 = KP;
                        int mode = (kp0 == 0) ? 0 : 1;
                        if (kp1 >= KP) mode = 2;
                        if (ncb == 4)
                            kerna_bf16_uk_4x64(ap, KP, bp, KP * 16, mrows, kp0, kp1, cp, N, mask, ctmp, mode);
                        else if (ncb == 2)
                            kerna_bf16_uk_4x32(ap, KP, bp, KP * 16, mrows, kp0, kp1, cp, N, mask, ctmp, mode);
                        else
                            kerna_bf16_uk_4x16(ap, KP, bp, KP * 16, mrows, kp0, kp1, cp, N, mask, ctmp, mode);
                    }
                }
            }
        }
    }
}
#endif /* KERNA_HAS_AVX512_BF16 */

static void kerna_matmul_bf16_task(void *argp, int tid, int nth) {
#if KERNA_HAS_AVX512_BF16
    kerna_matmul_bf16_worker((KernaBf16Job *)argp, tid, nth);
#else
    (void)argp; (void)tid; (void)nth;
#endif
}

static void kerna_matmul_bf16_soft_worker(KernaCtx *ctx, KernaTensor *out, const KernaTensor *A, const KernaTensor *B,
                                          const float *bround, int r0, int r1) {
    (void)ctx;
    int M = out->rows, N = out->cols, K = A->cols;
    (void)M;
    for (int i = r0; i < r1; ++i) {
        float *crow = out->d + (size_t)i * N;
        for (int j = 0; j < N; ++j) crow[j] = 0.0f;
        const float *arow = A->d + (size_t)i * K;
        for (int k = 0; k < K; ++k) {
            float av = kerna_bf16_round_f32(arow[k]);
            const float *brow = bround + (size_t)k * N;
            for (int j = 0; j < N; ++j) crow[j] += av * brow[j];
        }
        for (int j = 0; j < N; ++j) crow[j] = kerna_bf16_round_f32(crow[j]);
    }
}

static void kerna_matmul_bf16(KernaCtx *ctx, KernaTensor *out, const KernaTensor *A, const KernaTensor *B) {
    int M = out->rows, N = out->cols, K = A->cols;
    if (A->rows != M || B->rows != K || B->cols != N)
        kerna_fatal("matmul_bf16: shape mismatch");
    long long work = (long long)M * N * K;
    int use_pool = (ctx->pool && out->rows > 1 && work >= kerna_par_min_work());
    int nth = use_pool ? ctx->threads : 1;
    if (nth < 1) nth = 1;
    if (nth > KERNA_MAX_THREADS) nth = KERNA_MAX_THREADS;
#if KERNA_HAS_AVX512_BF16
    if (kerna_bf16_path_avx512() && work >= KERNA_BF16_MIN_WORK) {
        int pool_threads = use_pool ? nth : 1;
        KernaBf16Tile tile = kerna_bf16_tile_for(M, N, K, pool_threads);
        int nth_use = tile.nth;
        if (nth_use < 1) nth_use = 1;
        if (nth_use > pool_threads) nth_use = pool_threads;
        KernaBf16Job j;
        j.out = out; j.a = A; j.b = B;
        j.KP = (K + 1) / 2;
        j.n_jb = (N + 15) / 16;
        j.n_ktile = (j.KP + KERNA_BF16_KTILE - 1) / KERNA_BF16_KTILE;
        j.nth = nth_use;
        j.MC = tile.mc; j.NCB = tile.ncb; j.KT = tile.kt;
        j.pack_done = 0; j.pack_ready = 0; j.sleepers = 0;
        j.spin_limit = ctx->pool ? ctx->pool->spin_limit : 0;
        size_t need_b = (size_t)j.n_jb * j.KP * 64;
        size_t need_a = (size_t)nth_use * tile.mc * j.KP * 4;
        j.bpack = kerna_bf16_scratch_bytes(&g_kerna_bf16_bpack, &g_kerna_bf16_bcap, need_b,
                                           "could not allocate bf16 B-pack scratch");
        j.apack = kerna_bf16_scratch_bytes(&g_kerna_bf16_apack, &g_kerna_bf16_acap, need_a,
                                           "could not allocate bf16 A-pack scratch");
        if (nth_use <= 1) {
            kerna_matmul_bf16_worker(&j, 0, 1);
        } else {
            kerna_pool_run_n(ctx->pool, kerna_matmul_bf16_task, &j, nth_use);
        }
        return;
    }
#endif
    /* software path: round B once, f32 FMA rows, round result */
    size_t need_b = (size_t)K * N;
    if (need_b > g_kerna_bf16_sbcap) {
        float *p = (float *)realloc(g_kerna_bf16_sb, need_b * sizeof(float));
        if (!p) kerna_fatal("could not allocate bf16 software B-round scratch");
        g_kerna_bf16_sb = p;
        g_kerna_bf16_sbcap = need_b;
    }
    for (size_t t = 0; t < need_b; ++t) g_kerna_bf16_sb[t] = kerna_bf16_round_f32(B->d[t]);
    if (use_pool) {
        for (int tid = 0; tid < nth; ++tid) {
            int r0, r1;
            kerna_split_range(M, tid, nth, &r0, &r1);
            if (r0 < r1) kerna_matmul_bf16_soft_worker(ctx, out, A, B, g_kerna_bf16_sb, r0, r1);
        }
    } else {
        kerna_matmul_bf16_soft_worker(ctx, out, A, B, g_kerna_bf16_sb, 0, M);
    }
}

/* ------------------------------------------------------------------------- */
/* v1.9.0: K-axis study — naive per-token vs grouped per-channel Key         */
/* quantization with K8V4 / K4V8 split (flash_attn_decode_kaxis)             */
/* ------------------------------------------------------------------------- */
/*
 * flash_attn_decode_kaxis(q_t, k_t, v_t, kcache, vcache, kaux, kstage, pos
 *                         [, period [, scale [, hq [, k_bits [, v_bits [, key_group]]]]])
 *
 * Same streaming single-token decode contract as flash_attn_decode_i8 (RoPE on
 * q/k, causal score over 0..pos, softmax, value accumulation), but with the
 * Key quantizer *geometry* and the K/V bit split as explicit literals:
 *
 *   k_bits  in {8, 4}   key code width
 *   v_bits  in {8, 4}   value code width
 *   key_group = 0       naive PER-TOKEN symmetric keys (one f32 amax scale per
 *                       (row, kv head)) — the paper's "simple" baseline
 *   key_group = g > 0   GROUPED PER-CHANNEL affine keys (KIVI geometry): one
 *                       scale + zero point per (kv head, channel, group of g
 *                       tokens); the group is re-quantized exactly as tokens
 *                       arrive (the in-flight group's exact f32 keys live in
 *                       kstage, so no value is ever re-quantized twice)
 *
 * Values are always per-token symmetric (per (row, kv head)), as in KIVI and in
 * arXiv:2611.20565.  This makes K8V4 vs K4V8 an equal-payload comparison:
 * both arms store the same number of code bits per element, only the split
 * between keys and values changes.
 *
 * Cache layout (f32 words; 4 code bytes per word, little-endian):
 *   KW = DKV*k_bits/32 words of key codes (byte/nibble d = channel d,
 *        head-major: hk*DH + d)
 *   VW = DKV*v_bits/32 words of value codes
 *   kcache : [CAP, KW + (key_group ? 0 : HKV)]   (per-token key scales last)
 *   vcache : [CAP, VW + HKV]                     (per-head value scale last)
 *   kaux   : [CAP/key_group, 2*HKV*DH] f32 when key_group > 0 — row gi holds
 *            the per-channel key scales [0, HKV*DH) then zero points
 *            [HKV*DH, 2*HKV*DH); [1, 1] when key_group == 0 (unused)
 *   kstage : [key_group, DKV] f32 when key_group > 0 — the in-flight group's
 *            exact post-RoPE keys; [1, 1] when key_group == 0 (unused)
 *
 * Fusion (the answer to arXiv:2611.20565 Table 8's unfused batch=1 slowdown):
 * for a grouped per-channel key, score = sum_d q[d]*s[d]*code[d] +
 * sum_d q[d]*z[d].  q*s and sum_d q[d]*z[d] depend only on (query head, group),
 * not on the key row, so they are computed once per group per head; the
 * per-row inner loop is then the SAME dot product as the per-token arm plus
 * one scalar add.  Grouped per-channel keys therefore add no per-row work.
 *
 * Inference-only (no @grad rule).
 */

static inline int kerna_kaxis_bits_words(int dkv, int bits) {
    return (dkv * bits + 31) / 32;
}

static inline int kerna_kaxis_max_code(int bits) { return bits == 8 ? 127 : 7; }

/* unsigned 16-nibble unpack (0..15), for affine 4-bit codes */
#if KERNA_HAS_AVX512
static inline __m128i kerna_i4_unpack16_u(const uint8_t *p) {
    __m128i x = _mm_loadl_epi64((const __m128i *)(const void *)p);
    __m128i lo = _mm_and_si128(x, _mm_set1_epi8(0x0F));
    __m128i hi = _mm_and_si128(_mm_srli_epi16(x, 4), _mm_set1_epi8(0x0F));
    return _mm_unpacklo_epi8(lo, hi);
}
#endif

/* round half away from zero, clamped to +-maxc (bits=8 -> 127, bits=4 -> 7) */
static inline int kerna_kaxis_round_sym(float v, int maxc) {
    int r = (int)(v >= 0.0f ? (v + 0.5f) : (v - 0.5f));
    if (r > maxc) r = maxc;
    if (r < -maxc) r = -maxc;
    return r;
}

/* round half away from zero, clamped to [0, 2^bits-1] (affine codes) */
static inline int kerna_kaxis_round_aff(float v, int maxc) {
    int r = (int)(v >= 0.0f ? (v + 0.5f) : (v - 0.5f));
    if (r > maxc) r = maxc;
    if (r < 0) r = 0;
    return r;
}

/* write code c (signed or unsigned per call) at channel index d of a packed row */
static inline void kerna_kaxis_put(uint8_t *codes, int bits, int d, int c) {
    if (bits == 8) {
        codes[d] = (uint8_t)(c & 0xFF);
    } else {
        uint8_t *p = codes + (d >> 1);
        if ((d & 1) == 0) *p = (uint8_t)((*p & 0xF0u) | (uint8_t)(c & 0x0F));
        else *p = (uint8_t)((*p & 0x0Fu) | (uint8_t)((c & 0x0F) << 4));
    }
}

/* symmetric codes are signed: 8-bit int8, 4-bit two's complement (-7..7) */
static inline int kerna_kaxis_get(const uint8_t *codes, int bits, int d) {
    if (bits == 8) return (int)(int8_t)codes[d];
    uint8_t b = codes[d >> 1];
    int nib = (d & 1) ? (int)(b >> 4) : (int)(b & 0x0F);
    return (nib & 8) ? nib - 16 : nib;
}

/* affine (grouped per-channel) codes are unsigned: 0..255 at 8 bits, 0..15 at 4 */
static inline int kerna_kaxis_get_u(const uint8_t *codes, int bits, int d) {
    if (bits == 8) return (int)codes[d];
    uint8_t b = codes[d >> 1];
    return (d & 1) ? (int)(b >> 4) : (int)(b & 0x0F);
}

/* symmetric per-(row, head) quantization of DH values -> codes + one scale */
static float kerna_kaxis_quant_sym(const float *src, int DH, int bits, uint8_t *codes) {
    int maxc = kerna_kaxis_max_code(bits);
    float amax = 0.0f;
    for (int d = 0; d < DH; ++d) {
        float a = src[d] < 0.0f ? -src[d] : src[d];
        if (a > amax) amax = a;
    }
    float s = amax / (float)maxc;
    float inv = (s > 0.0f) ? (1.0f / s) : 0.0f;
    for (int d = 0; d < DH; ++d) kerna_kaxis_put(codes, bits, d, kerna_kaxis_round_sym(src[d] * inv, maxc));
    return s;
}

/* per-channel dot of one key row's codes against a 16-lane chunk of qs */
#if KERNA_HAS_AVX512
static inline float kerna_kaxis_dot16_avx512(const uint8_t *codes, int bits, int unsigned_codes,
                                             const float *qs, int d0) {
    __m128i b;
    if (bits == 8) {
        b = _mm_loadu_si128((const __m128i *)(const void *)(codes + d0));
    } else {
        b = unsigned_codes ? kerna_i4_unpack16_u(codes + (d0 >> 1))
                           : kerna_i4_unpack16(codes + (d0 >> 1));
    }
    __m512 vf = unsigned_codes ? _mm512_cvtepu8_epi32(b) : _mm512_cvtepi8_epi32(b);
    __m512 p = _mm512_mul_ps(_mm512_cvtepi32_ps(vf), _mm512_loadu_ps(qs + d0));
    return _mm512_reduce_add_ps(p);
}

/* dh = 8 helpers (256-bit, no overrun into the neighbouring head) */
static inline float kerna_kaxis_dot8_avx512(const uint8_t *codes, int bits, int unsigned_codes,
                                            const float *qs) {
    __m128i b = (bits == 8) ? _mm_loadl_epi64((const __m128i *)(const void *)codes)
                            : (unsigned_codes ? kerna_i4_unpack16_u((const uint8_t *)codes)
                                              : kerna_i4_unpack16((const uint8_t *)codes));
    __m256 vf = unsigned_codes ? _mm256_cvtepu8_epi32(b) : _mm256_cvtepi8_epi32(b);
    __m256 p = _mm256_mul_ps(_mm256_cvtepi32_ps(vf), _mm256_loadu_ps(qs));
    __m128 s4 = _mm_add_ps(_mm256_castps256_ps128(p), _mm256_extractf128_ps(p, 1));
    s4 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
    s4 = _mm_add_ss(s4, _mm_shuffle_ps(s4, s4, 1));
    return _mm_cvtss_f32(s4);
}

static inline void kerna_kaxis_vacc8_avx512(float *orow, const uint8_t *codes, int bits,
                                            int unsigned_codes, float w) {
    __m128i b = (bits == 8) ? _mm_loadl_epi64((const __m128i *)(const void *)codes)
                            : (unsigned_codes ? kerna_i4_unpack16_u((const uint8_t *)codes)
                                              : kerna_i4_unpack16((const uint8_t *)codes));
    __m256 vf = unsigned_codes ? _mm256_cvtepu8_epi32(b) : _mm256_cvtepi8_epi32(b);
    __m256 acc = _mm256_fmadd_ps(_mm256_set1_ps(w), _mm256_cvtepi32_ps(vf), _mm256_loadu_ps(orow));
    _mm256_storeu_ps(orow, acc);
}

static inline void kerna_kaxis_vacc16_avx512(float *orow, const uint8_t *codes, int bits,
                                             int unsigned_codes, int d0, float w) {
    __m128i b;
    if (bits == 8) {
        b = _mm_loadu_si128((const __m128i *)(const void *)(codes + d0));
    } else {
        b = unsigned_codes ? kerna_i4_unpack16_u(codes + (d0 >> 1))
                           : kerna_i4_unpack16(codes + (d0 >> 1));
    }
    __m512 vf = unsigned_codes ? _mm512_cvtepu8_epi32(b) : _mm512_cvtepi8_epi32(b);
    __m512 acc = _mm512_fmadd_ps(_mm512_set1_ps(w), _mm512_cvtepi32_ps(vf), _mm512_loadu_ps(orow + d0));
    _mm512_storeu_ps(orow + d0, acc);
}
#endif

static void kerna_flash_attn_decode_kaxis(KernaCtx *ctx, KernaTensor *out,
                                          const KernaTensor *q, const KernaTensor *k,
                                          const KernaTensor *v,
                                          KernaTensor *kcache, KernaTensor *vcache,
                                          KernaTensor *kaux, KernaTensor *kstage,
                                          int32_t pos, int32_t period, float scale,
                                          int32_t hq, int32_t k_bits, int32_t v_bits,
                                          int32_t key_group) {
    (void)ctx;
    int DQ = q->cols;
    int HQ = hq > 0 ? (int)hq : 1;
    if (HQ < 1 || DQ % HQ != 0 || (DQ & 1) != 0)
        kerna_fatal("flash_attn_decode_kaxis: invalid query shape / head count");
    int DH = DQ / HQ;
    int DKV = k->cols;
    int CAP = kcache->rows;
    if (q->rows != 1 || k->rows != 1 || v->rows != 1 || v->cols != DKV ||
        vcache->rows != CAP || (DH & 1) != 0 || DKV % DH != 0)
        kerna_fatal("flash_attn_decode_kaxis: invalid shapes");
    int HKV = DKV / DH;
    if (HKV < 1 || HQ % HKV != 0)
        kerna_fatal("flash_attn_decode_kaxis: query head count must be a multiple of kv head count");
    int KB = (int)k_bits, VB = (int)v_bits, G = (int)key_group;
    if (!(KB == 8 || KB == 4) || !(VB == 8 || VB == 4))
        kerna_fatal("flash_attn_decode_kaxis: k_bits / v_bits must be 8 or 4");
    if (G < 0) kerna_fatal("flash_attn_decode_kaxis: key_group must be >= 0");
    if (G > 0 && G > CAP) kerna_fatal("flash_attn_decode_kaxis: key_group exceeds the cache capacity");
    if ((KB == 4 || VB == 4) && (DKV & 7) != 0)
        kerna_fatal("flash_attn_decode_kaxis: 4-bit codes require k/v width divisible by 8");
    if ((KB == 8 || VB == 8) && (DKV & 3) != 0)
        kerna_fatal("flash_attn_decode_kaxis: 8-bit codes require k/v width divisible by 4");
    int KW = kerna_kaxis_bits_words(DKV, KB);
    int VW = kerna_kaxis_bits_words(DKV, VB);
    int RK = KW + (G > 0 ? 0 : HKV);
    int RV = VW + HKV;
    if (kcache->cols != RK || vcache->cols != RV)
        kerna_fatal("flash_attn_decode_kaxis: cache width must be K: Dkv*k_bits/32 (+HKV per-token scales), "
                    "V: Dkv*v_bits/32 + HKV");
    if (G > 0) {
        int groups = (CAP + G - 1) / G;
        if (kaux->rows < groups || kaux->cols != 2 * HKV * DH)
            kerna_fatal("flash_attn_decode_kaxis: kaux must be [ceil(CAP/key_group), 2*HKV*dh]");
        if (kstage->rows < G || kstage->cols != DKV)
            kerna_fatal("flash_attn_decode_kaxis: kstage must be [key_group, Dkv]");
    }
    int HG = HQ / HKV;
    if (pos < 0 || pos >= CAP) kerna_fatal("flash_attn_decode_kaxis: pos out of cache range");
    if (period <= 0) period = CAP;
    if (!(scale > 0.0f)) scale = 1.0f / sqrtf((float)DH);
    int L = (int)pos + 1;
    /* scratch: scores[L], qrot[HQ*DH], krot[HKV*DH], qs[HQ*DH], qz[HQ] */
    size_t off = KERNA_FA_ALIGN16((size_t)L);
    float *scr = kerna_v9_reserve(off + (size_t)HQ * DH * 2 + (size_t)HKV * DH + (size_t)HQ,
                                  "could not allocate kaxis decode scratch");
    float *scores = scr;
    float *qrot = scr + off;
    float *krot = qrot + (size_t)HQ * DH;
    float *qs = krot + (size_t)HKV * DH;
    float *qz = qs + (size_t)HQ * DH;
    KernaRopeCache *tab = kerna_rope_get_table(period, DH);
    int ppos = (int)pos % period;
    const float *cf = tab->fc + (size_t)ppos * DH;
    const float *sf = tab->fs + (size_t)ppos * DH;
    for (int h = 0; h < HQ; ++h) {
        const float *xr = q->d + (size_t)h * DH;
        float *yr = qrot + (size_t)h * DH;
        for (int kk = 0; kk < DH; kk += 2) {
            float x0 = xr[kk], x1 = xr[kk + 1];
            yr[kk] = x0 * cf[kk] + x1 * sf[kk];
            yr[kk + 1] = x0 * cf[kk + 1] + x1 * sf[kk + 1];
        }
    }
    for (int h = 0; h < HKV; ++h) {
        const float *xr = k->d + (size_t)h * DH;
        float *yr = krot + (size_t)h * DH;
        for (int kk = 0; kk < DH; kk += 2) {
            float x0 = xr[kk], x1 = xr[kk + 1];
            yr[kk] = x0 * cf[kk] + x1 * sf[kk];
            yr[kk + 1] = x0 * cf[kk + 1] + x1 * sf[kk + 1];
        }
    }
    /* ---- append: quantize K (post-RoPE) and V at row `pos` ---- */
    {
        uint8_t *krow = (uint8_t *)(kcache->d + (size_t)pos * RK);
        uint8_t *vrow = (uint8_t *)(vcache->d + (size_t)pos * RV);
        if (G == 0) {
            float *ksc = kcache->d + (size_t)pos * RK + KW;
            for (int h = 0; h < HKV; ++h)
                ksc[h] = kerna_kaxis_quant_sym(krot + (size_t)h * DH, DH, KB, krow + (size_t)h * DH * KB / 8);
        } else {
            int gi = (int)pos / G;
            int r0 = gi * G;
            int nrow = (int)pos - r0 + 1;
            float *sc = kaux->d + (size_t)gi * (2 * HKV * DH);
            float *zp = sc + HKV * DH;
            /* stage the exact post-RoPE key row */
            memcpy(kstage->d + (size_t)(nrow - 1) * DKV, krot, (size_t)DKV * sizeof(float));
            /* per-channel affine range over the group so far (exact values) */
            float *scales = sc, *zps = zp;
            for (int d = 0; d < DKV; ++d) {
                float mn = 1.0e30f, mx = -1.0e30f;
                for (int r = 0; r < nrow; ++r) {
                    float x = kstage->d[(size_t)r * DKV + d];
                    if (x < mn) mn = x;
                    if (x > mx) mx = x;
                }
                float rng = mx - mn;
                float s = rng / (float)((1 << KB) - 1);
                if (!(s > 0.0f)) s = 0.0f;
                scales[d] = s;
                zps[d] = mn;
            }
            /* re-quantize every row of the group with the current range */
            for (int r = 0; r < nrow; ++r) {
                const float *src = kstage->d + (size_t)r * DKV;
                uint8_t *dst = (uint8_t *)(kcache->d + (size_t)(r0 + r) * RK);
                for (int d = 0; d < DKV; ++d) {
                    float s = scales[d];
                    int c = (s > 0.0f) ? kerna_kaxis_round_aff((src[d] - zps[d]) / s, (1 << KB) - 1) : 0;
                    kerna_kaxis_put(dst, KB, d, c);
                }
            }
        }
        float *vsc = vcache->d + (size_t)pos * RV + VW;
        for (int h = 0; h < HKV; ++h)
            vsc[h] = kerna_kaxis_quant_sym(v->d + (size_t)h * DH, DH, VB, vrow + (size_t)h * DH * VB / 8);
    }
    /* ---- scores + softmax + value accumulation ---- */
    int use_avx = KERNA_HAS_AVX512 && kerna_simd_enabled();
    int chunk16 = (DH % 16) == 0;
    int chunk8 = (DH == 8);
    for (int h = 0; h < HQ; ++h) {
        int hk = h / HG;
        const float *qh = qrot + (size_t)h * DH;
        if (G > 0) {
            /* (re)prepare q*s and sum q*z lazily per group below */
        }
        float m = -1.0e30f;
        int cur_gi = -1;
        for (int j = 0; j < L; ++j) {
            const uint8_t *kcode = (const uint8_t *)(kcache->d + (size_t)j * RK) + (size_t)(hk * DH * KB) / 8;
            float s;
            if (G == 0) {
                float ksc = kcache->d[(size_t)j * RK + KW + hk];
                float acc = 0.0f;
#if KERNA_HAS_AVX512
                if (use_avx && chunk16) {
                    for (int d0 = 0; d0 < DH; d0 += 16)
                        acc += kerna_kaxis_dot16_avx512(kcode, KB, 0, qh, d0);
                } else if (use_avx && chunk8) {
                    acc = kerna_kaxis_dot8_avx512(kcode, KB, 0, qh);
                } else
#endif
                {
                    for (int d = 0; d < DH; ++d) acc += qh[d] * (float)kerna_kaxis_get(kcode, KB, d);
                }
                s = acc * ksc * scale;
            } else {
                int gi = j / G;
                if (gi != cur_gi) {
                    cur_gi = gi;
                    const float *ksc = kaux->d + (size_t)gi * (2 * HKV * DH);
                    const float *kzp = ksc + HKV * DH;
                    float accz = 0.0f;
                    for (int d = 0; d < DH; ++d) {
                        int cd = hk * DH + d;
                        qs[(size_t)h * DH + d] = qh[d] * ksc[cd];
                        accz += qh[d] * kzp[cd];
                    }
                    qz[h] = accz;
                }
                float acc = 0.0f;
                const float *qsh = qs + (size_t)h * DH;
#if KERNA_HAS_AVX512
                if (use_avx && chunk16) {
                    for (int d0 = 0; d0 < DH; d0 += 16)
                        acc += kerna_kaxis_dot16_avx512(kcode, KB, 1, qsh, d0);
                } else if (use_avx && chunk8) {
                    acc = kerna_kaxis_dot8_avx512(kcode, KB, 1, qsh);
                } else
#endif
                {
                    for (int d = 0; d < DH; ++d) acc += qsh[d] * (float)kerna_kaxis_get_u(kcode, KB, d);
                }
                s = (acc + qz[h]) * scale;
            }
            scores[j] = s;
            if (s > m) m = s;
        }
        double sum = 0.0;
        float *orow = out->d + (size_t)h * DH;
        for (int d = 0; d < DH; ++d) orow[d] = 0.0f;
        for (int j = 0; j < L; ++j) {
            float x = scores[j] - m;
            float e = (x < -88.0f) ? 0.0f : expf(x);
            sum += (double)e;
            const uint8_t *vcode = (const uint8_t *)(vcache->d + (size_t)j * RV) + (size_t)(hk * DH * VB) / 8;
            float w = e * vcache->d[(size_t)j * RV + VW + hk];
#if KERNA_HAS_AVX512
            if (use_avx && chunk16) {
                for (int d0 = 0; d0 < DH; d0 += 16)
                    kerna_kaxis_vacc16_avx512(orow, vcode, VB, 0, d0, w);
            } else if (use_avx && chunk8) {
                kerna_kaxis_vacc8_avx512(orow, vcode, VB, 0, w);
            } else
#endif
            {
                for (int d = 0; d < DH; ++d) orow[d] += w * (float)kerna_kaxis_get(vcode, VB, d);
            }
        }
        float inv = (float)(1.0 / sum);
        for (int d = 0; d < DH; ++d) orow[d] *= inv;
    }
}

/* ------------------------------------------------------------------------- */
/* v1.10.0: flash_attn_decode_gala_pc4 — per-channel affine 4-bit KV decode   */
/* ------------------------------------------------------------------------- */
/*
 * flash_attn_decode_gala_pc4(q_t, k_t, v_t, kcache, vcache, kaux, vaux,
 *                            kstage, vstage, pos
 *                            [, period [, scale [, hq [, group]]]])
 *
 * Kernel-level implementation of the Track B "pc_all22_4bit" format
 * (per-channel affine 4-bit, one (scale, zero point) per (channel, group)):
 * every key and value channel is an unsigned 4-bit affine code 0..15 inside
 * a group of `group` tokens (default 128 — the group size used by
 * pc_all22_4bit); no channel keeps a higher-precision exemption (all channels
 * are 4-bit, like the 22-channel latent arm = 16 base + 6 stage channels).
 *
 *   kcache : [CAP, DKV/8] f32 words; vcache : [CAP, DKV/8] f32 words
 *            per row DKV/2 bytes, 2 channels per byte, little-endian:
 *            channel d -> byte d>>1, low nibble if d is even else high nibble.
 *   kaux   : [ceil(CAP/group), DKV] f32 words; vaux : same shape
 *            one word per (channel, group): low 16 bits = IEEE binary16
 *            scale, high 16 bits = IEEE binary16 zero point (group minimum).
 *   kstage : [group, DKV] f32 (exact in-flight post-RoPE keys)
 *   vstage : [group, DKV] f32 (exact in-flight values)
 *
 * Streaming rule (exact in-flight group): the row at `pos` is written to the
 * stage buffer of its group.  When the group's last row arrives
 * (pos % group == group - 1) the whole group is quantized once:
 *   mn = min over the group, mx = max over the group
 *   s  = round_f16(max((mx - mn) / 15, 1e-8))   (saturated to 65504)
 *   z  = round_f16(mn)
 *   c  = (s > 0) ? clamp(round_half_away((x - z) / s), 0, 15) : 0
 *   deq = s * c + z
 * with the f16-rounded s and z used for BOTH the encoder and the decoder, so
 * the stored metadata is exactly the scale the codes were computed against.
 * Completed groups are decoded from the 4-bit cache; the rows of the still
 * open group (at most group - 1) are decoded directly from the exact stage
 * buffer.  A decode at pos = k*group - 1 reads every row from the cache.
 *
 * Fused in-place decode (no per-row dequantization buffer):
 *   key score = sum_d q[d]*(s_k[d]*code[d] + z_k[d])
 *             = sum_d (q[d]*s_k[d])*code[d] + sum_d q[d]*z_k[d]
 *     q*s and sum q*z depend on (head, group) only and are computed once per
 *     group; the per-row loop is one unsigned 4-bit dot product.
 *   value out[d] = sum_j e_j * (s_v[d]*code_j[d] + z_v[d])
 *                = sum_g ( s_v[d] * sum_{j in g} e_j*code_j[d]
 *                          + z_v[d] * sum_{j in g} e_j )
 *     the zero-point term is folded once per group with the group's softmax
 *     weight sum, so no row is ever reconstructed into a temporary row.
 *
 * Head dims: dh = 16, 32, ... (multiples of 16) use AVX-512 16-dim chunk
 * kernels, dh = 8 the 256-bit path, every other head dim the scalar path.
 * Inference-only (no @grad rule).
 */

static inline float kerna_pc4_f16_round(float v, int hw) {
    if (v > 65504.0f) v = 65504.0f;
    if (v < -65504.0f) v = -65504.0f;
    return kerna_f16_bits_to_f32_hw(kerna_f32_to_f16_bits_hw(v, hw), hw);
}

static inline void kerna_pc4_meta_decode(uint32_t w, int hw, float *s, float *z) {
    *s = kerna_f16_bits_to_f32_hw((uint16_t)(w & 0xFFFFu), hw);
    *z = kerna_f16_bits_to_f32_hw((uint16_t)(w >> 16), hw);
}

#if KERNA_HAS_AVX512
/* unpack exactly 8 nibbles (4 bytes) of a DH=8 head -> 8 unsigned bytes */
static inline __m128i kerna_pc4_unpack8_u(const uint8_t *p) {
    uint32_t w;
    memcpy(&w, p, sizeof(w));
    __m128i x = _mm_cvtsi32_si128((int)w);
    __m128i lo = _mm_and_si128(x, _mm_set1_epi8(0x0F));
    __m128i hi = _mm_and_si128(_mm_srli_epi16(x, 4), _mm_set1_epi8(0x0F));
    return _mm_unpacklo_epi8(lo, hi);
}
#endif

/* Quantize `nrow` staged rows ([nrow, DKV] f32, row stride DKV) into packed
 * 4-bit affine codes (row r at codes_base + r*RW f32 words) and one metadata
 * row (DKV f32 words: low16 f16 scale, high16 f16 zero point). */
static void kerna_pc4_quant_group(const float *stage, int nrow, int DKV, int RW,
                                  uint8_t *codes_base, float *aux_row) {
    int hw = kerna_f16c_enabled();
    for (int d = 0; d < DKV; ++d) {
        float mn = stage[d], mx = stage[d];
        for (int r = 1; r < nrow; ++r) {
            float x = stage[(size_t)r * DKV + d];
            if (x < mn) mn = x;
            if (x > mx) mx = x;
        }
        float s = (mx - mn) / 15.0f;
        if (!(s >= 1.0e-8f)) s = 1.0e-8f;
        s = kerna_pc4_f16_round(s, hw);
        float z = kerna_pc4_f16_round(mn, hw);
        uint16_t hs = kerna_f32_to_f16_bits_hw(s, hw);
        uint16_t hz = kerna_f32_to_f16_bits_hw(z, hw);
        uint32_t w = (uint32_t)hs | ((uint32_t)hz << 16);
        memcpy(&aux_row[d], &w, sizeof(w));
        float inv = (s > 0.0f) ? (1.0f / s) : 0.0f;
        for (int r = 0; r < nrow; ++r) {
            int c = 0;
            if (s > 0.0f)
                c = kerna_kaxis_round_aff((stage[(size_t)r * DKV + d] - z) * inv, 15);
            uint8_t *p = codes_base + (size_t)r * RW * 4 + (d >> 1);
            if ((d & 1) == 0) *p = (uint8_t)((*p & 0xF0u) | (uint8_t)(c & 0x0F));
            else *p = (uint8_t)((*p & 0x0Fu) | (uint8_t)((c & 0x0F) << 4));
        }
    }
}

static void kerna_flash_attn_decode_gala_pc4(KernaCtx *ctx, KernaTensor *out,
                                             const KernaTensor *q, const KernaTensor *k,
                                             const KernaTensor *v,
                                             KernaTensor *kcache, KernaTensor *vcache,
                                             KernaTensor *kaux, KernaTensor *vaux,
                                             KernaTensor *kstage, KernaTensor *vstage,
                                             int32_t pos, int32_t period, float scale,
                                             int32_t hq, int32_t group) {
    (void)ctx;
    int DQ = q->cols;
    int HQ = hq > 0 ? (int)hq : 1;
    if (HQ < 1 || DQ % HQ != 0 || (DQ & 1) != 0)
        kerna_fatal("flash_attn_decode_gala_pc4: invalid query shape / head count");
    int DH = DQ / HQ;
    int DKV = k->cols;
    int CAP = kcache->rows;
    if (q->rows != 1 || k->rows != 1 || v->rows != 1 || v->cols != DKV ||
        vcache->rows != CAP || (DH & 1) != 0 || DKV % DH != 0)
        kerna_fatal("flash_attn_decode_gala_pc4: invalid shapes");
    int HKV = DKV / DH;
    if (HKV < 1 || HQ % HKV != 0)
        kerna_fatal("flash_attn_decode_gala_pc4: query head count must be a multiple of kv head count");
    if (DKV % 8 != 0)
        kerna_fatal("flash_attn_decode_gala_pc4: 4-bit codes require k/v width divisible by 8");
    int G = (int)group;
    if (G < 1) kerna_fatal("flash_attn_decode_gala_pc4: group must be >= 1");
    if (G > CAP) kerna_fatal("flash_attn_decode_gala_pc4: group exceeds the cache capacity");
    int RW = DKV / 8;               /* f32 words per code row: DKV/2 bytes */
    if (kcache->cols != RW || vcache->cols != RW)
        kerna_fatal("flash_attn_decode_gala_pc4: cache width must be DKV/8 f32 words "
                    "(DKV nibbles, 2 per byte, little-endian)");
    int groups = (CAP + G - 1) / G;
    if (kaux->rows < groups || kaux->cols != DKV || vaux->rows < groups || vaux->cols != DKV)
        kerna_fatal("flash_attn_decode_gala_pc4: kaux/vaux must be [ceil(CAP/group), Dkv] "
                    "(one f32 word per (channel, group): low16 f16 scale, high16 f16 zero)");
    if (kstage->rows < G || kstage->cols != DKV || vstage->rows < G || vstage->cols != DKV)
        kerna_fatal("flash_attn_decode_gala_pc4: kstage/vstage must be [group, Dkv] "
                    "(exact in-flight group rows)");
    int HG = HQ / HKV;
    if (pos < 0 || pos >= CAP) kerna_fatal("flash_attn_decode_gala_pc4: pos out of cache range");
    if (period <= 0) period = CAP;
    if (!(scale > 0.0f)) scale = 1.0f / sqrtf((float)DH);
    int L = (int)pos + 1;
    /* scratch: scores[L], qrot[HQ*DH], krot[HKV*DH], qs/vs/vz/acc[DH] */
    size_t off = KERNA_FA_ALIGN16((size_t)L);
    float *scr = kerna_v9_reserve(off + (size_t)HQ * DH + (size_t)HKV * DH + 4 * (size_t)DH,
                                  "could not allocate pc4 decode scratch");
    float *scores = scr;
    float *qrot = scr + off;
    float *krot = qrot + (size_t)HQ * DH;
    float *qs = krot + (size_t)HKV * DH;
    float *vs = qs + DH;
    float *vz = vs + DH;
    float *vacc = vz + DH;
    KernaRopeCache *tab = kerna_rope_get_table(period, DH);
    int ppos = (int)pos % period;
    const float *cf = tab->fc + (size_t)ppos * DH;
    const float *sf = tab->fs + (size_t)ppos * DH;
    for (int h = 0; h < HQ; ++h) {
        const float *xr = q->d + (size_t)h * DH;
        float *yr = qrot + (size_t)h * DH;
        for (int kk = 0; kk < DH; kk += 2) {
            float x0 = xr[kk], x1 = xr[kk + 1];
            yr[kk] = x0 * cf[kk] + x1 * sf[kk];
            yr[kk + 1] = x0 * cf[kk + 1] + x1 * sf[kk + 1];
        }
    }
    for (int h = 0; h < HKV; ++h) {
        const float *xr = k->d + (size_t)h * DH;
        float *yr = krot + (size_t)h * DH;
        for (int kk = 0; kk < DH; kk += 2) {
            float x0 = xr[kk], x1 = xr[kk + 1];
            yr[kk] = x0 * cf[kk] + x1 * sf[kk];
            yr[kk + 1] = x0 * cf[kk + 1] + x1 * sf[kk + 1];
        }
    }
    /* ---- append: stage the exact row; quantize once the group completes ---- */
    int gi = (int)pos / G;
    int r = (int)pos - gi * G;
    memcpy(kstage->d + (size_t)r * DKV, krot, (size_t)DKV * sizeof(float));
    memcpy(vstage->d + (size_t)r * DKV, v->d, (size_t)DKV * sizeof(float));
    int qgroups = gi;                 /* completed groups already in the cache */
    if (r + 1 == G) {
        kerna_pc4_quant_group(kstage->d, G, DKV, RW,
                              (uint8_t *)(kcache->d + (size_t)gi * G * RW),
                              kaux->d + (size_t)gi * DKV);
        kerna_pc4_quant_group(vstage->d, G, DKV, RW,
                              (uint8_t *)(vcache->d + (size_t)gi * G * RW),
                              vaux->d + (size_t)gi * DKV);
        qgroups = gi + 1;
    }
    int qrows = qgroups * G;          /* rows [0, qrows) live in the 4-bit cache */
    int use_avx = KERNA_HAS_AVX512 && kerna_simd_enabled();
    int chunk16 = (DH % 16) == 0;
    int HW = kerna_f16c_enabled();
    for (int h = 0; h < HQ; ++h) {
        int hk = h / HG;
        const float *qh = qrot + (size_t)h * DH;
        float m = -1.0e30f;
        /* ---- pass 1: scores (completed groups fused, open group exact) ---- */
        for (int g = 0; g < qgroups; ++g) {
            const float *aux = kaux->d + (size_t)g * DKV + (size_t)hk * DH;
            float qz = 0.0f;
            for (int d = 0; d < DH; ++d) {
                uint32_t w;
                memcpy(&w, &aux[d], sizeof(w));
                float s, z;
                kerna_pc4_meta_decode(w, HW, &s, &z);
                qs[d] = qh[d] * s;
                qz += qh[d] * z;
            }
            int j0 = g * G, j1 = j0 + G;
            for (int j = j0; j < j1; ++j) {
                const uint8_t *codes = (const uint8_t *)(kcache->d + (size_t)j * RW) + (size_t)(hk * DH) / 2;
                float acc = 0.0f;
#if KERNA_HAS_AVX512
                if (use_avx && chunk16) {
                    for (int d0 = 0; d0 < DH; d0 += 16)
                        acc += kerna_kaxis_dot16_avx512(codes, 4, 1, qs, d0);
                } else if (use_avx && DH == 8) {
                    __m128i b = kerna_pc4_unpack8_u(codes);
                    __m256 p = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(b)), _mm256_loadu_ps(qs));
                    __m128 s4 = _mm_add_ps(_mm256_castps256_ps128(p), _mm256_extractf128_ps(p, 1));
                    s4 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
                    s4 = _mm_add_ss(s4, _mm_shuffle_ps(s4, s4, 1));
                    acc = _mm_cvtss_f32(s4);
                } else
#endif
                {
                    for (int d = 0; d < DH; ++d) acc += qs[d] * (float)kerna_kaxis_get_u(codes, 4, d);
                }
                float s = (acc + qz) * scale;
                scores[j] = s;
                if (s > m) m = s;
            }
        }
        for (int j = qrows; j < L; ++j) {
            const float *kr = kstage->d + (size_t)(j - qrows) * DKV + (size_t)hk * DH;
            float acc = 0.0f;
            for (int d = 0; d < DH; ++d) acc += qh[d] * kr[d];
            float s = acc * scale;
            scores[j] = s;
            if (s > m) m = s;
        }
        /* ---- pass 2: softmax + fused value accumulation ---- */
        float *orow = out->d + (size_t)h * DH;
        for (int d = 0; d < DH; ++d) orow[d] = 0.0f;
        double sum = 0.0;
#if KERNA_HAS_AVX512
        if (use_avx && chunk16) {
            /* one register accumulator per 16-dim chunk, kept across the group
             * (no per-row scratch round-trip); the zero-point term is folded
             * once per group with the group's softmax weight sum esum. */
            int nch = DH / 16;
            for (int g = 0; g < qgroups; ++g) {
                const float *aux = vaux->d + (size_t)g * DKV + (size_t)hk * DH;
                for (int d = 0; d < DH; ++d) {
                    uint32_t w;
                    memcpy(&w, &aux[d], sizeof(w));
                    kerna_pc4_meta_decode(w, HW, &vs[d], &vz[d]);
                }
                __m512 accv[16];
                for (int c = 0; c < nch; ++c) accv[c] = _mm512_setzero_ps();
                float esum = 0.0f;
                int j0 = g * G, j1 = j0 + G;
                for (int j = j0; j < j1; ++j) {
                    float x = scores[j] - m;
                    float e = (x < -88.0f) ? 0.0f : expf(x);
                    sum += (double)e;
                    esum += e;
                    const uint8_t *codes = (const uint8_t *)(vcache->d + (size_t)j * RW) + (size_t)(hk * DH) / 2;
                    __m512 ve = _mm512_set1_ps(e);
                    for (int c = 0; c < nch; ++c) {
                        __m128i b = kerna_i4_unpack16_u(codes + (size_t)c * 8);
                        __m512 vf = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(b));
                        accv[c] = _mm512_fmadd_ps(ve, vf, accv[c]);
                    }
                }
                __m512 ves = _mm512_set1_ps(esum);
                for (int c = 0; c < nch; ++c) {
                    __m512 o = _mm512_loadu_ps(orow + c * 16);
                    o = _mm512_fmadd_ps(_mm512_loadu_ps(vz + c * 16), ves, o);
                    o = _mm512_fmadd_ps(_mm512_loadu_ps(vs + c * 16), accv[c], o);
                    _mm512_storeu_ps(orow + c * 16, o);
                }
            }
        } else if (use_avx && DH == 8) {
            for (int g = 0; g < qgroups; ++g) {
                const float *aux = vaux->d + (size_t)g * DKV + (size_t)hk * DH;
                for (int d = 0; d < DH; ++d) {
                    uint32_t w;
                    memcpy(&w, &aux[d], sizeof(w));
                    kerna_pc4_meta_decode(w, HW, &vs[d], &vz[d]);
                }
                __m256 accv = _mm256_setzero_ps();
                float esum = 0.0f;
                int j0 = g * G, j1 = j0 + G;
                for (int j = j0; j < j1; ++j) {
                    float x = scores[j] - m;
                    float e = (x < -88.0f) ? 0.0f : expf(x);
                    sum += (double)e;
                    esum += e;
                    const uint8_t *codes = (const uint8_t *)(vcache->d + (size_t)j * RW) + (size_t)(hk * DH) / 2;
                    __m128i b = kerna_pc4_unpack8_u(codes);
                    __m256 vf = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(b));
                    accv = _mm256_fmadd_ps(_mm256_set1_ps(e), vf, accv);
                }
                __m256 o = _mm256_loadu_ps(orow);
                o = _mm256_fmadd_ps(_mm256_loadu_ps(vz), _mm256_set1_ps(esum), o);
                o = _mm256_fmadd_ps(_mm256_loadu_ps(vs), accv, o);
                _mm256_storeu_ps(orow, o);
            }
        } else
#endif
        {
            for (int g = 0; g < qgroups; ++g) {
                const float *aux = vaux->d + (size_t)g * DKV + (size_t)hk * DH;
                for (int d = 0; d < DH; ++d) {
                    uint32_t w;
                    memcpy(&w, &aux[d], sizeof(w));
                    kerna_pc4_meta_decode(w, HW, &vs[d], &vz[d]);
                    vacc[d] = 0.0f;
                }
                float esum = 0.0f;
                int j0 = g * G, j1 = j0 + G;
                for (int j = j0; j < j1; ++j) {
                    float x = scores[j] - m;
                    float e = (x < -88.0f) ? 0.0f : expf(x);
                    sum += (double)e;
                    esum += e;
                    const uint8_t *codes = (const uint8_t *)(vcache->d + (size_t)j * RW) + (size_t)(hk * DH) / 2;
                    for (int d = 0; d < DH; ++d) vacc[d] += e * (float)kerna_kaxis_get_u(codes, 4, d);
                }
                for (int d = 0; d < DH; ++d) orow[d] += vs[d] * vacc[d] + vz[d] * esum;
            }
        }
        for (int j = qrows; j < L; ++j) {
            float x = scores[j] - m;
            float e = (x < -88.0f) ? 0.0f : expf(x);
            sum += (double)e;
            const float *vr = vstage->d + (size_t)(j - qrows) * DKV + (size_t)hk * DH;
            for (int d = 0; d < DH; ++d) orow[d] += e * vr[d];
        }
        float inv = (float)(1.0 / sum);
        for (int d = 0; d < DH; ++d) orow[d] *= inv;
    }
}


/* ========================================================================= */
/* v1.11.0: ReBasis online low-rank GDN recurrent state (inference only)     */
/* ========================================================================= */
/*
 * Track B round 7 (arXiv:2612.27979, ReBasis) showed the GDN recurrent state
 * is extremely low-rank: an online expand-read-truncate rank-r factorization
 *
 *     S_t ~ U_t M_t ,  U_t [dh x r] orthonormal columns, M_t [r x dh]
 *
 * tracks the dense state at r=4 with lossless model loss (1,584 B/seq at
 * r=4 + int8 factors vs 6,144 B/seq dense fp16).  This block ports the
 * algorithm to C11 streaming decode kernels (state lives in arena tensors so
 * the caller can persist it across single-token calls):
 *
 *   gdn_step_rebasis     (q, k, v, wb, wa, U, M, r, pos)        f32 factors
 *   gdn_step_rebasis_i8  (q, k, v, wb, wa, Uw, Mw, sc, r, pos)  int8 factors
 *   gdn_scan_i8          (q, k, v, wb, wa, Sw, sc)              dense-int8
 *                        baseline (whole-sequence scan, per-head int8 state)
 *   gdn_final_state      (q, k, v, wb, wa)                      dense f32 final
 *                        state [H, dh*dh] (test / diagnostic)
 *   gdn_rebasis_i8_unpack(Uw, Mw, sc, r, dh)                    dequantize +
 *                        QR re-orthonormalize the i8 factor state -> [H, dh*r + r*dh]
 *   gdn_dense_i8_unpack  (Sw, sc)                               dequantize dense
 *                        int8 state -> [H, dh*dh]
 *
 * Algorithm (one token, one head; same math as gdn_scan after the L2 norm of
 * q/k, q scale 1/sqrt(dh), alpha/beta = sigmoid(gate logits) and the output
 * head RMSNorm):
 *   rc = min(pos, r)                         (rank grows 0 -> r, then truncates)
 *   c     = U^T khat                         (rc)
 *   pred  = M^T c                            (dh)   (= (U M)^T khat)
 *   delta = beta * (v - alpha * pred)        (dh)
 *   resid = khat - U c ;  rho = ||resid|| ;  u = resid / max(rho, 1e-12)
 *   U' = [U, u]              (dh x (rc+1))
 *   M' = [[alpha M + c delta^T], [rho delta^T]]   ((rc+1) x dh)
 *   o_t = M'^T (U'^T qhat)   -- readout from the EXPANDED state, before truncation
 *   if rc+1 > r (rc == r):
 *       G = M' M'^T ((r+1)x(r+1)); w = smallest eigenvector (cyclic Jacobi, f64)
 *       Q = Householder complement of w ((r+1) x r, columns span w^perp)
 *       U_new = U' Q ; M_new = Q^T M'      (rank-r Frobenius optimum)
 *   else: U_new = [U', 0], M_new = [M'; 0]
 *
 * Storage modes:
 *   f32  : U [H, dh*r] row-major (U[h][i*r + j]), M [H, r*dh] (M[h][j*dh + l]).
 *          No QR on the f32 path (same as the lab's store="none").
 *   int8 : per-head symmetric int8, one f16 scale per matrix:
 *          amax = max(max|x|, 1e-8); s = round_f16(amax / 127);
 *          code = clamp(q8_round(x / s), -127, 127); x_dq = code * s.
 *          U codes packed 4 per f32 word in memory byte order: Uw [H, ceil(dh*r/4)],
 *          Mw [H, ceil(dh*dh/4)] = [H, ceil(r*dh/4)], sc [H, 1] word with
 *          low16 = f16 U scale, high16 = f16 M scale.
 *          The stored codes are the quantized pre-QR factors of the last step;
 *          at the START of every step (rc > 0) the dequantized factors are
 *          re-orthonormalized by modified Gram-Schmidt QR on U with R absorbed
 *          into M (U <- Q, M <- R M_dq; the product U M is unchanged), which
 *          restores the U^T U = I invariant the algorithm assumes.  This is
 *          exactly one int8 round trip per factor per token, identical to the
 *          lab's `_store_factors` emulation.
 *
 * Dense-int8 baseline gdn_scan_i8: the v0.5 dense GDN step (bit-identical math
 * to kerna_gdn_tree_step_scalar) with the [dh x dh] state stored per head as
 * symmetric int8 (amax/127, f16 scale, round half away from zero) and rounded
 * back to int8 after every token (Sw [H, ceil(dh*dh/4)] words, sc [H, 1] low16
 * = f16 scale), i.e. the lab's `dense_int8` baseline.
 *
 * All kernels are single-threaded, inference-only (rejected inside @grad) and
 * use a fixed static workspace outside the arena (dh <= 64, r <= dh).
 */
#define KERNA_RB_MAX_DH 64
#define KERNA_RB_MAX_R 64

static float g_kerna_rb_fscratch[46000];
static double g_kerna_rb_dscratch[17000];

typedef struct {
    float *Up, *Mp, *Unew, *Mnew, *Qm, *Rm, *Udq, *Mdq, *Ucur, *Mcur, *Qf;
    float *qhat, *khat, *delta, *o, *resid, *u, *a, *pred, *vr, *c;
    double *G, *w, *ja, *jv, *vv;
} KernaRbWs;

static KernaRbWs *kerna_rb_ws(void) {
    static KernaRbWs ws;
    static int init = 0;
    if (!init) {
        float *p = g_kerna_rb_fscratch;
        ws.Up = p; p += 64 * 65;
        ws.Mp = p; p += 65 * 64;
        ws.Unew = p; p += 64 * 64;
        ws.Mnew = p; p += 64 * 64;
        ws.Qm = p; p += 64 * 64;
        ws.Rm = p; p += 64 * 64;
        ws.Udq = p; p += 64 * 64;
        ws.Mdq = p; p += 64 * 64;
        ws.Ucur = p; p += 64 * 64;
        ws.Mcur = p; p += 64 * 64;
        ws.Qf = p; p += 65 * 64;
        ws.qhat = p; p += 64;
        ws.khat = p; p += 64;
        ws.delta = p; p += 64;
        ws.o = p; p += 64;
        ws.resid = p; p += 64;
        ws.u = p; p += 64;
        ws.a = p; p += 65;
        ws.pred = p; p += 64;
        ws.vr = p; p += 64;
        ws.c = p; p += 64;
        double *d = g_kerna_rb_dscratch;
        ws.G = d; d += 65 * 65;
        ws.w = d; d += 65;
        ws.ja = d; d += 65 * 65;
        ws.jv = d; d += 65 * 65;
        ws.vv = d; d += 65;
        init = 1;
    }
    return &ws;
}

/* Smallest-eigenvector of the symmetric m x m matrix G (row-major, double)
 * via cyclic Jacobi rotations.  m <= 65; w receives the unit eigenvector. */
static void kerna_rb_jacobi_min_eigvec(const double *Gin, int m, double *w,
                                       double *a, double *v) {
#pragma clang fp reassociate(off)

    memcpy(a, Gin, sizeof(double) * (size_t)m * (size_t)m);
    for (int i = 0; i < m; ++i)
        for (int j = 0; j < m; ++j) v[i * m + j] = (i == j) ? 1.0 : 0.0;
    double norm2 = 0.0;
    for (int i = 0; i < m * m; ++i) norm2 += a[i] * a[i];
    if (norm2 <= 0.0) {
        for (int i = 0; i < m; ++i) w[i] = (i == m - 1) ? 1.0 : 0.0;
        return;
    }
    for (int sweep = 0; sweep < 60; ++sweep) {
        double off = 0.0;
        for (int p = 0; p < m - 1; ++p)
            for (int q = p + 1; q < m; ++q) {
                double x = a[p * m + q];
                off += x * x;
            }
        if (off <= 1e-30 * norm2) break;
        for (int p = 0; p < m - 1; ++p) {
            for (int q = p + 1; q < m; ++q) {
                double apq = a[p * m + q];
                if (apq == 0.0) continue;
                double app = a[p * m + p], aqq = a[q * m + q];
                double tau = (aqq - app) / (2.0 * apq);
                double t = (tau >= 0.0 ? 1.0 : -1.0) / (fabs(tau) + sqrt(1.0 + tau * tau));
                double c = 1.0 / sqrt(1.0 + t * t);
                double s = t * c;
                for (int k = 0; k < m; ++k) {
                    double akp = a[k * m + p], akq = a[k * m + q];
                    a[k * m + p] = c * akp - s * akq;
                    a[k * m + q] = s * akp + c * akq;
                }
                for (int k = 0; k < m; ++k) {
                    double apk = a[p * m + k], aqk = a[q * m + k];
                    a[p * m + k] = c * apk - s * aqk;
                    a[q * m + k] = s * apk + c * aqk;
                }
                for (int k = 0; k < m; ++k) {
                    double vkp = v[k * m + p], vkq = v[k * m + q];
                    v[k * m + p] = c * vkp - s * vkq;
                    v[k * m + q] = s * vkp + c * vkq;
                }
            }
        }
    }
    int best = 0;
    double bd = a[0];
    for (int i = 1; i < m; ++i) {
        double dii = a[i * m + i];
        if (dii < bd) { bd = dii; best = i; }
    }
    for (int i = 0; i < m; ++i) w[i] = v[i * m + best];
}

/* Householder complement: unit w (m) -> Q [m x (m-1)] row-major f32 whose
 * columns span w^perp (H = I - 2 vv vv^T, Q = H[:, 1:]). */
static void kerna_rb_householder_q(const double *w, int m, float *Q, double *vv) {
#pragma clang fp reassociate(off)

    double sign = (w[0] >= 0.0) ? 1.0 : -1.0;
    double nv2 = 0.0;
    for (int i = 0; i < m; ++i) {
        vv[i] = w[i] + ((i == 0) ? sign : 0.0);
        nv2 += vv[i] * vv[i];
    }
    double nv = sqrt(nv2);
    if (nv < 1e-12) {
        vv[0] = 1.0;
        for (int i = 1; i < m; ++i) vv[i] = 0.0;
        nv = 1.0;
    }
    for (int i = 0; i < m; ++i) vv[i] /= nv;
    for (int j = 1; j < m; ++j) {
        double vj = vv[j];
        for (int i = 0; i < m; ++i) {
            double hij = ((i == j) ? 1.0 : 0.0) - 2.0 * vv[i] * vj;
            Q[i * (m - 1) + (j - 1)] = (float)hij;
        }
    }
}

/* Modified Gram-Schmidt QR of U [dh x r] f32 (columns, in-place input copy is
 * NOT modified): Q [dh x r] (zero columns stay zero), R [r x r] upper
 * triangular, U = Q R.  Columns that are zero (or collapse) leave Q zero and
 * R[j,j] = 0, so the product Q (R M) == U M is preserved. */
static void kerna_rb_mgs_qr(const float *U, int dh, int r, float *Q, float *R) {
#pragma clang fp reassociate(off)

    for (int i = 0; i < dh * r; ++i) Q[i] = 0.0f;
    for (int i = 0; i < r * r; ++i) R[i] = 0.0f;
    for (int j = 0; j < r; ++j) {
        float v[KERNA_RB_MAX_DH];
        int nz = 0;
        for (int i = 0; i < dh; ++i) {
            v[i] = U[i * r + j];
            if (v[i] != 0.0f) nz = 1;
        }
        if (!nz) continue;
        for (int i = 0; i < j; ++i) {
            float rij = 0.0f;
            for (int d = 0; d < dh; ++d) rij = __builtin_fmaf(Q[d * r + i], v[d], rij);
            R[i * r + j] = rij;
            for (int d = 0; d < dh; ++d) v[d] = __builtin_fmaf(-rij, Q[d * r + i], v[d]);
        }
        float n2 = 0.0f;
        for (int d = 0; d < dh; ++d) n2 = __builtin_fmaf(v[d], v[d], n2);
        float n = sqrtf(n2);
        R[j * r + j] = n;
        if (n > 1e-12f) {
            float inv = kerna_rb_fdiv(1.0f, n);
            for (int d = 0; d < dh; ++d) Q[d * r + j] = v[d] * inv;
        } else {
            R[j * r + j] = 0.0f;
        }
    }
}

/* Per-head symmetric INT8 pack (round half away from zero, f16 scale):
 * returns the f16 scale bits; codes are written as int8 bytes; when deq is
 * non-NULL the dequantized f32 values are written there (may alias x). */
static uint16_t kerna_rb_pack_head_i8(const float *x, int n, uint8_t *codes, float *deq) {
    float amax = 0.0f;
    for (int i = 0; i < n; ++i) {
        float a = x[i] < 0.0f ? -x[i] : x[i];
        if (a > amax) amax = a;
    }
    if (amax < 1e-8f) amax = 1e-8f;
    uint16_t h = kerna_f32_to_f16_bits(amax / 127.0f);
    float s = kerna_f16_bits_to_f32_hw(h, kerna_f16c_enabled());
    float inv = (s > 0.0f) ? kerna_rb_fdiv(1.0f, s) : 0.0f;
    for (int i = 0; i < n; ++i) {
        int c = (int)kerna_q8_round(x[i] * inv);
        if (c > 127) c = 127;
        else if (c < -127) c = -127;
        codes[i] = (uint8_t)(int8_t)c;
        if (deq) deq[i] = (float)c * s;
    }
    return h;
}

static void kerna_rb_unpack_head_i8(const uint8_t *codes, int n, float s, float *out) {
    for (int i = 0; i < n; ++i) out[i] = (float)(int8_t)codes[i] * s;
}

/* One ReBasis token step for one head.  Uin [dh*r], Min [r*dh] are the
 * current f32 factors (not modified); Uout [dh*r], Mout [r*dh] receive the
 * updated factors (may not alias Uin/Min).  orow receives the RMSNorm'ed
 * head output. */
static void kerna_rb_step_common(const float *Uin, const float *Min,
                                 int dh, int r, int rc,
                                 const float *qr, const float *kr, const float *vr,
                                 float wb_logit, float wa_logit,
                                 float *orow, float *Uout, float *Mout) {
#pragma clang fp reassociate(off)

    KernaRbWs *ws = kerna_rb_ws();
    float *qhat = ws->qhat, *khat = ws->khat, *delta = ws->delta, *o = ws->o;
    float *resid = ws->resid, *u = ws->u, *a = ws->a, *pred = ws->pred, *c = ws->c;
    float *Up = ws->Up, *Mp = ws->Mp;
    int m = rc + 1;
    if (dh > KERNA_RB_MAX_DH || r > dh) kerna_fatal("gdn_step_rebasis: head dim / rank out of range");
    float nq = 0.0f, nk = 0.0f;
    for (int i = 0; i < dh; ++i) { nq += qr[i] * qr[i]; nk += kr[i] * kr[i]; }
    nq = sqrtf(nq); nk = sqrtf(nk);
    if (nq < KERNA_GDN_L2_EPS) nq = KERNA_GDN_L2_EPS;
    if (nk < KERNA_GDN_L2_EPS) nk = KERNA_GDN_L2_EPS;
    float qs = kerna_rb_fdiv(kerna_rb_fdiv(1.0f, sqrtf((float)dh)), nq);
    float ks = kerna_rb_fdiv(1.0f, nk);
    for (int i = 0; i < dh; ++i) { qhat[i] = qr[i] * qs; khat[i] = kr[i] * ks; }
    float beta = kerna_sigmoidf(wb_logit);
    float alpha = kerna_sigmoidf(wa_logit);
    if (rc > 0) {
        for (int j = 0; j < rc; ++j) {
            float s = 0.0f;
            for (int i = 0; i < dh; ++i) s += Uin[i * r + j] * khat[i];
            c[j] = s;
        }
        for (int l = 0; l < dh; ++l) {
            float s = 0.0f;
            for (int j = 0; j < rc; ++j) s += Min[j * dh + l] * c[j];
            pred[l] = s;
            delta[l] = beta * (vr[l] - alpha * s);
        }
        for (int i = 0; i < dh; ++i) {
            float s = 0.0f;
            for (int j = 0; j < rc; ++j) s += Uin[i * r + j] * c[j];
            resid[i] = khat[i] - s;
        }
    } else {
        for (int l = 0; l < dh; ++l) delta[l] = beta * vr[l];
        for (int i = 0; i < dh; ++i) resid[i] = khat[i];
    }
    float rho2 = 0.0f;
    for (int i = 0; i < dh; ++i) rho2 += resid[i] * resid[i];
    float rho = sqrtf(rho2);
    float invrho = kerna_rb_fdiv(1.0f, rho > 1e-12f ? rho : 1e-12f);
    for (int i = 0; i < dh; ++i) u[i] = resid[i] * invrho;
    /* expand: U' [dh x m], M' [m x dh] */
    for (int i = 0; i < dh; ++i) {
        for (int j = 0; j < rc; ++j) Up[i * m + j] = Uin[i * r + j];
        Up[i * m + rc] = u[i];
    }
    for (int j = 0; j < rc; ++j)
        for (int l = 0; l < dh; ++l)
            Mp[j * dh + l] = alpha * Min[j * dh + l] + c[j] * delta[l];
    for (int l = 0; l < dh; ++l) Mp[rc * dh + l] = rho * delta[l];
    /* readout from the expanded state (before truncation) */
    for (int j = 0; j < m; ++j) {
        float s = 0.0f;
        for (int i = 0; i < dh; ++i) s += Up[i * m + j] * qhat[i];
        a[j] = s;
    }
    for (int l = 0; l < dh; ++l) {
        float s = 0.0f;
        for (int j = 0; j < m; ++j) s += Mp[j * dh + l] * a[j];
        o[l] = s;
    }
    float ms = 0.0f;
    for (int l = 0; l < dh; ++l) ms += o[l] * o[l];
    ms = ms / (float)dh + KERNA_RMS_EPS;
    float invrms = kerna_rb_fdiv(1.0f, sqrtf(ms));
    for (int l = 0; l < dh; ++l) orow[l] = o[l] * invrms;

    if (m > r) {
        double *G = ws->G, *wv = ws->w;
        float *Qf = ws->Qf;
        for (int x = 0; x < m; ++x) {
            for (int y = x; y < m; ++y) {
                double s = 0.0;
                for (int l = 0; l < dh; ++l)
                    s += (double)Mp[x * dh + l] * (double)Mp[y * dh + l];
                G[x * m + y] = s;
                G[y * m + x] = s;
            }
        }
        kerna_rb_jacobi_min_eigvec(G, m, wv, ws->ja, ws->jv);
        kerna_rb_householder_q(wv, m, Qf, ws->vv);
        for (int i = 0; i < dh; ++i) {
            for (int j = 0; j < r; ++j) {
                float s = 0.0f;
                for (int k = 0; k < m; ++k) s += Up[i * m + k] * Qf[k * r + j];
                Uout[i * r + j] = s;
            }
        }
        for (int j = 0; j < r; ++j) {
            for (int l = 0; l < dh; ++l) {
                float s = 0.0f;
                for (int k = 0; k < m; ++k) s += Qf[k * r + j] * Mp[k * dh + l];
                Mout[j * dh + l] = s;
            }
        }
    } else {
        for (int i = 0; i < dh * r; ++i) Uout[i] = 0.0f;
        for (int i = 0; i < r * dh; ++i) Mout[i] = 0.0f;
        for (int i = 0; i < dh; ++i)
            for (int j = 0; j < m; ++j) Uout[i * r + j] = Up[i * m + j];
        for (int j = 0; j < m; ++j)
            for (int l = 0; l < dh; ++l) Mout[j * dh + l] = Mp[j * dh + l];
    }
}

/* ========================================================================= */
/* v1.12.0: AVX-512 SIMD for the GDN int8 kernels                            */
/*                                                                           */
/*  (a) elementwise per-head int8 pack / unpack (16 floats per zmm):         */
/*      used by gdn_scan_i8, gdn_step_rebasis_i8 and gdn_step_hybrid_i8.     */
/*      Elementwise -> bit-identical to the scalar helpers.                  */
/*  (b) dense-int8 single-token step (gdn_scan_i8): dh % 16 == 0 uses the    */
/*      v1.5.0 dh=16 register-resident step (kerna_gdn_tree_step16_avx512)   */
/*      when dh == 16 and a streaming zmm-row step for dh = 32/48/64.        */
/*      Accumulation order per column j is identical to the scalar step      */
/*      (i ascending, fma); only the RMS horizontal sum and the L2 norm     */
/*      use a tree reduction (observed max |out diff| ~ 1.2e-7).             */
/*  (c) ReBasis int8 step (gdn_step_rebasis_i8): 8 heads at a time are       */
/*      packed into the 8 lanes of a __m256 (float) / __m512d (double)       */
/*      SoA layout; every lane performs the same operation sequence as the   */
/*      scalar per-head code (same i/j/k loop order, same fma contraction),  */
/*      so the result is numerically identical to the scalar fallback.       */
/*      The (r+1)x(r+1) f64 cyclic Jacobi is run for 8 heads in parallel     */
/*      (lane = head), active-lane masking reproduces the scalar sweep       */
/*      exit per head exactly.  Active for r <= 8 (m <= 9); larger ranks     */
/*      and KERNA_SIMD=scalar keep the v1.11.0 scalar path.                  */
/* ========================================================================= */
#if KERNA_HAS_AVX512

static void kerna_rb_unpack_head_i8_avx512(const uint8_t *codes, int n, float s, float *out) {
#pragma clang fp reassociate(off)

    __m512 sv = _mm512_set1_ps(s);
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        __m128i b = _mm_loadu_si128((const __m128i *)(const void *)(codes + i));
        __m512 f = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(b));
        _mm512_storeu_ps(out + i, _mm512_mul_ps(f, sv));
    }
    if (i < n) {
        __mmask16 k = (__mmask16)((1u << (n - i)) - 1u);
        __m128i b = _mm_maskz_loadu_epi8(k, codes + i);
        __m512 f = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(b));
        _mm512_mask_storeu_ps(out + i, k, _mm512_mul_ps(f, sv));
    }
}

static uint16_t kerna_rb_pack_head_i8_avx512(const float *x, int n, uint8_t *codes, float *deq) {
#pragma clang fp reassociate(off)

    const __m512i absmask = _mm512_set1_epi32(0x7FFFFFFF);
    __m512 vmax = _mm512_setzero_ps();
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        __m512 v = _mm512_loadu_ps(x + i);
        __m512 a = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(v), absmask));
        vmax = _mm512_max_ps(vmax, a);
    }
    if (i < n) {
        __mmask16 k = (__mmask16)((1u << (n - i)) - 1u);
        __m512 v = _mm512_maskz_loadu_ps(k, x + i);
        __m512 a = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(v), absmask));
        vmax = _mm512_max_ps(vmax, a);
    }
    float amax = _mm512_reduce_max_ps(vmax);
    if (amax < 1e-8f) amax = 1e-8f;
    uint16_t h = kerna_f32_to_f16_bits(amax / 127.0f);
    float s = kerna_f16_bits_to_f32_hw(h, kerna_f16c_enabled());
    float inv = (s > 0.0f) ? kerna_rb_fdiv(1.0f, s) : 0.0f;
    __m512 vinv = _mm512_set1_ps(inv);
    __m512 vlo = _mm512_set1_ps(-127.0f), vhi = _mm512_set1_ps(127.0f);
    __m512 vsign = _mm512_set1_ps(-0.0f), vhalf = _mm512_set1_ps(0.5f), vs = _mm512_set1_ps(s);
    __m512i ilo = _mm512_set1_epi32(-127), ihi = _mm512_set1_epi32(127);
    i = 0;
    for (; i + 16 <= n; i += 16) {
        __m512 q = _mm512_mul_ps(_mm512_loadu_ps(x + i), vinv);
        q = _mm512_min_ps(_mm512_max_ps(q, vlo), vhi);
        __m512 r = _mm512_add_ps(q, _mm512_or_ps(_mm512_and_ps(q, vsign), vhalf));
        __m512i ci = _mm512_cvttps_epi32(r);
        ci = _mm512_min_epi32(_mm512_max_epi32(ci, ilo), ihi);
        _mm_storeu_si128((__m128i *)(void *)(codes + i), _mm512_cvtepi32_epi8(ci));
        if (deq) _mm512_storeu_ps(deq + i, _mm512_mul_ps(_mm512_cvtepi32_ps(ci), vs));
    }
    if (i < n) {
        __mmask16 k = (__mmask16)((1u << (n - i)) - 1u);
        __m512 q = _mm512_mul_ps(_mm512_maskz_loadu_ps(k, x + i), vinv);
        q = _mm512_min_ps(_mm512_max_ps(q, vlo), vhi);
        __m512 r = _mm512_add_ps(q, _mm512_or_ps(_mm512_and_ps(q, vsign), vhalf));
        __m512i ci = _mm512_cvttps_epi32(r);
        ci = _mm512_min_epi32(_mm512_max_epi32(ci, ilo), ihi);
        _mm_mask_storeu_epi8((__m128i *)(void *)(codes + i), k, _mm512_cvtepi32_epi8(ci));
        if (deq) _mm512_mask_storeu_ps(deq + i, k, _mm512_mul_ps(_mm512_cvtepi32_ps(ci), vs));
    }
    return h;
}


/* ---- head-lane SoA ReBasis int8 batch (up to 8 heads, r <= 8) ---- */
#define KERNA_RB8_LANES 8
#define KERNA_RB8_MAXR 8
#define KERNA_RB8_MAXM 9

typedef struct {
    float qw[64 * 8], kw[64 * 8], vw[64 * 8];
    float qh[64 * 8], kh[64 * 8];
    float ue[64 * 8 * 8], me[64 * 8 * 8];     /* U [dh*r] / M [r*dh] loaded   */
    float qo[64 * 8 * 8], mc[64 * 8 * 8];     /* MGS QR Q, and R * M_dq       */
    float rr[8 * 8 * 8];                      /* R [r x r]                     */
    float vt[64 * 8];                         /* QR column scratch             */
    float cc[8 * 8], aa[9 * 8];
    float pr[64 * 8], de[64 * 8], rs[64 * 8], uu[64 * 8], oo[64 * 8];
    float up[64 * 9 * 8], mp[64 * 9 * 8];     /* U' [dh x m], M' [m x dh]      */
    float uo[64 * 8 * 8], mo[64 * 8 * 8];     /* updated factors (row-major)   */
    float qf[9 * 8 * 8];                      /* Householder complement [m x r] */
    float beta[8], alpha[8];
    double g[9 * 9 * 8];
    double w[9 * 8], ja[9 * 9 * 8], jv[9 * 9 * 8], vv[9 * 8];
} KernaRb8Ws;

static KernaRb8Ws *kerna_rb8_ws(void) {
    static KernaRb8Ws ws;
    return &ws;
}

static inline __m256 kerna_rb8_ld(const float *p, int e) { return _mm256_loadu_ps(p + (size_t)e * 8); }
static inline void kerna_rb8_st(float *p, int e, __m256 v) { _mm256_storeu_ps(p + (size_t)e * 8, v); }
/* Exact IEEE division: clang's -ffast-math reciprocal-math would lower
 * _mm256_div_ps to a vrcp14 approximation (observed 1/1.0 -> 0x3f7fffff);
 * the scalar fallback divides exactly, so the vector path uses vdivps/vdivpd
 * directly through inline asm. */
static inline __m256 kerna_rb8_div(__m256 a, __m256 b) {
    __m256 r;
    __asm__("vdivps %2, %1, %0" : "=x"(r) : "x"(a), "x"(b));
    return r;
}
static inline __m512d kerna_rb8_div_pd(__m512d a, __m512d b) {
    __m512d r;
    __asm__("vdivpd %2, %1, %0" : "=v"(r) : "v"(a), "v"(b));
    return r;
}
static inline __m256 kerna_rb8_sqrt(__m256 a) {
    __m256 r;
    __asm__("vsqrtps %1, %0" : "=x"(r) : "x"(a));
    return r;
}
static inline __m512d kerna_rb8_sqrt_pd(__m512d a) {
    __m512d r;
    __asm__("vsqrtpd %1, %0" : "=v"(r) : "v"(a));
    return r;
}

/* Rounding-pinned vector op wrappers: the scalar fallback is compiled with
 * #pragma clang fp reassociate(off) (source-order accumulation); clang's
 * -ffast-math attributes would still let the optimiser reassociate the
 * intrinsic-based chains, so every lane op passes through an empty asm
 * barrier that pins one IEEE op per step (same op order as the scalar code). */
static inline __m256 kerna_rb8_fma(__m256 a, __m256 b, __m256 c) { __m256 r = _mm256_fmadd_ps(a, b, c); __asm__("" : "+x"(r)); return r; }
static inline __m256 kerna_rb8_fnma(__m256 a, __m256 b, __m256 c) { __m256 r = _mm256_fnmadd_ps(a, b, c); __asm__("" : "+x"(r)); return r; }
static inline __m256 kerna_rb8_add(__m256 a, __m256 b) { __m256 r = _mm256_add_ps(a, b); __asm__("" : "+x"(r)); return r; }
static inline __m256 kerna_rb8_sub(__m256 a, __m256 b) { __m256 r = _mm256_sub_ps(a, b); __asm__("" : "+x"(r)); return r; }
static inline __m256 kerna_rb8_mul(__m256 a, __m256 b) { __m256 r = _mm256_mul_ps(a, b); __asm__("" : "+x"(r)); return r; }
static inline __m512d kerna_rb8_fma_pd(__m512d a, __m512d b, __m512d c) { __m512d r = _mm512_fmadd_pd(a, b, c); __asm__("" : "+v"(r)); return r; }
static inline __m512d kerna_rb8_fmsub_pd(__m512d a, __m512d b, __m512d c) { __m512d r = _mm512_fmsub_pd(a, b, c); __asm__("" : "+v"(r)); return r; }
static inline __m512d kerna_rb8_fnma_pd(__m512d a, __m512d b, __m512d c) { __m512d r = _mm512_fnmadd_pd(a, b, c); __asm__("" : "+v"(r)); return r; }
static inline __m512d kerna_rb8_add_pd(__m512d a, __m512d b) { __m512d r = _mm512_add_pd(a, b); __asm__("" : "+v"(r)); return r; }
static inline __m512d kerna_rb8_sub_pd(__m512d a, __m512d b) { __m512d r = _mm512_sub_pd(a, b); __asm__("" : "+v"(r)); return r; }
static inline __m512d kerna_rb8_mul_pd(__m512d a, __m512d b) { __m512d r = _mm512_mul_pd(a, b); __asm__("" : "+v"(r)); return r; }


/* q8_round half away from zero, vectorised (matches kerna_q8_round): the
 * input is clamped to [-127, 127], 0.5 with the sign of the clamped value is
 * added and the sum is truncated toward zero. */
static inline __m128i kerna_rb8_quant(__m256 x, __m256 vinv, __m256 vlo, __m256 vhi,
                                      __m256 vsign, __m256 vhalf, __m512i ilo, __m512i ihi) {
    (void)ilo; (void)ihi;
    __m256 q = _mm256_mul_ps(x, vinv);
    q = _mm256_min_ps(_mm256_max_ps(q, vlo), vhi);
    __m256 r = _mm256_add_ps(q, _mm256_or_ps(_mm256_and_ps(q, vsign), vhalf));
    __m256i ci = _mm256_cvttps_epi32(r);
    ci = _mm256_min_epi32(_mm256_max_epi32(ci, _mm256_set1_epi32(-127)), _mm256_set1_epi32(127));
    return _mm256_cvtepi32_epi8(ci);
}

/* 8-head batched f64 cyclic Jacobi (same ops as kerna_rb_jacobi_min_eigvec).
 * Gin [m*m][8] lane layout (double); wout [m][8].  a, v are scratch [m*m][8]. */
static void kerna_rb8_jacobi_avx512(const double *Gin, int m, double *wout,
                                    double *a, double *v) {
#pragma clang fp reassociate(off)

    const __m512d zero = _mm512_setzero_pd();
    const __m512d one = _mm512_set1_pd(1.0);
    const __m512d negone = _mm512_set1_pd(-1.0);
    for (int i = 0; i < m * m; ++i) _mm512_storeu_pd(a + (size_t)i * 8, _mm512_loadu_pd(Gin + (size_t)i * 8));
    for (int i = 0; i < m; ++i)
        for (int j = 0; j < m; ++j)
            _mm512_storeu_pd(v + (size_t)(i * m + j) * 8, (i == j) ? one : zero);
    __m512d norm2 = zero;
    for (int i = 0; i < m * m; ++i) {
        __m512d x = _mm512_loadu_pd(a + (size_t)i * 8);
        norm2 = kerna_rb8_fma_pd(x, x, norm2);
    }
    __mmask8 alive = _mm512_cmp_pd_mask(norm2, zero, _CMP_GT_OQ);
    __m512d thr = kerna_rb8_mul_pd(norm2, _mm512_set1_pd(1e-30));
    for (int sweep = 0; sweep < 60; ++sweep) {
        __m512d off = zero;
        for (int p = 0; p < m - 1; ++p)
            for (int q = p + 1; q < m; ++q) {
                __m512d x = _mm512_loadu_pd(a + (size_t)(p * m + q) * 8);
                off = kerna_rb8_fma_pd(x, x, off);
            }
        __mmask8 act = _mm512_cmp_pd_mask(off, thr, _CMP_GT_OQ) & alive;
        if (!act) break;
        for (int p = 0; p < m - 1; ++p) {
            for (int q = p + 1; q < m; ++q) {
                __m512d apq = _mm512_loadu_pd(a + (size_t)(p * m + q) * 8);
                __mmask8 rot = act & _mm512_cmp_pd_mask(apq, zero, _CMP_NEQ_OQ);
                __m512d app = _mm512_loadu_pd(a + (size_t)(p * m + p) * 8);
                __m512d aqq = _mm512_loadu_pd(a + (size_t)(q * m + q) * 8);
                __m512d tau = kerna_rb8_div_pd(kerna_rb8_sub_pd(aqq, app), kerna_rb8_mul_pd(_mm512_set1_pd(2.0), apq));
                __m512d atau = _mm512_max_pd(tau, kerna_rb8_sub_pd(zero, tau));
                __m512d sq = kerna_rb8_sqrt_pd(kerna_rb8_fma_pd(tau, tau, one));
                __m512d den = kerna_rb8_add_pd(atau, sq);
                __mmask8 tge = _mm512_cmp_pd_mask(tau, zero, _CMP_GE_OQ);
                __m512d sgn = _mm512_mask_blend_pd(tge, negone, one);
                __m512d t = kerna_rb8_div_pd(sgn, den);
                __m512d c = kerna_rb8_div_pd(one, kerna_rb8_sqrt_pd(kerna_rb8_fma_pd(t, t, one)));
                __m512d s = kerna_rb8_mul_pd(t, c);
                __m512d c1 = _mm512_mask_blend_pd(rot, one, c);
                __m512d s1 = _mm512_mask_blend_pd(rot, zero, s);
                for (int k = 0; k < m; ++k) {
                    __m512d akp = _mm512_loadu_pd(a + (size_t)(k * m + p) * 8);
                    __m512d akq = _mm512_loadu_pd(a + (size_t)(k * m + q) * 8);
                    _mm512_storeu_pd(a + (size_t)(k * m + p) * 8, kerna_rb8_fmsub_pd(c1, akp, kerna_rb8_mul_pd(s1, akq)));
                    _mm512_storeu_pd(a + (size_t)(k * m + q) * 8, kerna_rb8_fma_pd(s1, akp, kerna_rb8_mul_pd(c1, akq)));
                }
                for (int k = 0; k < m; ++k) {
                    __m512d apk = _mm512_loadu_pd(a + (size_t)(p * m + k) * 8);
                    __m512d aqk = _mm512_loadu_pd(a + (size_t)(q * m + k) * 8);
                    _mm512_storeu_pd(a + (size_t)(p * m + k) * 8, kerna_rb8_fmsub_pd(c1, apk, kerna_rb8_mul_pd(s1, aqk)));
                    _mm512_storeu_pd(a + (size_t)(q * m + k) * 8, kerna_rb8_fma_pd(s1, apk, kerna_rb8_mul_pd(c1, aqk)));
                }
                for (int k = 0; k < m; ++k) {
                    __m512d vkp = _mm512_loadu_pd(v + (size_t)(k * m + p) * 8);
                    __m512d vkq = _mm512_loadu_pd(v + (size_t)(k * m + q) * 8);
                    _mm512_storeu_pd(v + (size_t)(k * m + p) * 8, kerna_rb8_fmsub_pd(c1, vkp, kerna_rb8_mul_pd(s1, vkq)));
                    _mm512_storeu_pd(v + (size_t)(k * m + q) * 8, kerna_rb8_fma_pd(s1, vkp, kerna_rb8_mul_pd(c1, vkq)));
                }
            }
        }
    }
    double diag[KERNA_RB8_MAXM][8];
    for (int i = 0; i < m; ++i) _mm512_storeu_pd(&diag[i][0], _mm512_loadu_pd(a + (size_t)(i * m + i) * 8));
    for (int l = 0; l < 8; ++l) {
        if (!(((unsigned)alive >> l) & 1u)) {
            for (int i = 0; i < m; ++i) wout[i * 8 + l] = (i == m - 1) ? 1.0 : 0.0;
            continue;
        }
        int best = 0;
        double bd = diag[0][l];
        for (int i = 1; i < m; ++i) {
            double dii = diag[i][l];
            if (dii < bd) { bd = dii; best = i; }
        }
        for (int i = 0; i < m; ++i) wout[i * 8 + l] = v[((size_t)(i * m + best)) * 8 + l];
    }
}

/* Householder complement for 8 lanes: w [m][8] double -> Qf [m*r][8] float
 * (r = m - 1), columns of Q span w^perp (Q = H[:,1:], H = I - 2 vv vv^T). */
static void kerna_rb8_householder_avx512(const double *w, int m, float *Qf, double *vv, float *tmpv)
{
#pragma clang fp reassociate(off)

    const __m512d zero = _mm512_setzero_pd();
    const __m512d one = _mm512_set1_pd(1.0);
    const __m512d negone = _mm512_set1_pd(-1.0);
    int r = m - 1;
    __m512d w0 = _mm512_loadu_pd(w);
    __mmask8 neg = _mm512_cmp_pd_mask(w0, zero, _CMP_LT_OQ);
    __m512d sgn = _mm512_mask_blend_pd(neg, one, negone);   /* w[0] >= 0 ? 1 : -1 */
    for (int i = 0; i < m; ++i) {
        __m512d wi = _mm512_loadu_pd(w + (size_t)i * 8);
        _mm512_storeu_pd(vv + (size_t)i * 8, (i == 0) ? kerna_rb8_add_pd(wi, sgn) : wi);
    }
    __m512d nv2 = zero;
    for (int i = 0; i < m; ++i) {
        __m512d x = _mm512_loadu_pd(vv + (size_t)i * 8);
        nv2 = kerna_rb8_fma_pd(x, x, nv2);
    }
    __m512d nv = kerna_rb8_sqrt_pd(nv2);
    __mmask8 small = _mm512_cmp_pd_mask(nv, _mm512_set1_pd(1e-12), _CMP_LT_OQ);
    nv = _mm512_mask_blend_pd(small, nv, one);
    for (int i = 0; i < m; ++i) {
        __m512d x = _mm512_loadu_pd(vv + (size_t)i * 8);
        __m512d fix = (i == 0) ? one : zero;
        x = _mm512_mask_blend_pd(small, x, fix);
        _mm512_storeu_pd(vv + (size_t)i * 8, kerna_rb8_div_pd(x, nv));
    }
    for (int j = 1; j < m; ++j) {
        __m512d vj = _mm512_loadu_pd(vv + (size_t)j * 8);
        for (int i = 0; i < m; ++i) {
            __m512d vi = _mm512_loadu_pd(vv + (size_t)i * 8);
            __m512d base = (i == j) ? one : zero;
            __m512d hij = kerna_rb8_fnma_pd(kerna_rb8_mul_pd(_mm512_set1_pd(2.0), vi), vj, base);
            _mm256_storeu_ps(Qf + (size_t)(i * r + (j - 1)) * 8, _mm512_cvtpd_ps(hij));
        }
    }
    (void)tmpv;
}

static void kerna_rb8_batch_avx512(
    int nb, const float *const *qr, const float *const *kr, const float *const *vr,
    const float *wblog, const float *walog,
    uint8_t *const *cu, uint8_t *const *cm, const float *su, const float *sm,
    int dh, int r, int rc, float *const *orowp, uint16_t *hu_out, uint16_t *hm_out)
{
#pragma clang fp reassociate(off)

    KernaRb8Ws *ws = kerna_rb8_ws();
    const __m256 zero = _mm256_setzero_ps();
    const __m256 one = _mm256_set1_ps(1.0f);
    int nu = dh * r, nm = r * dh, m = rc + 1;
    float t8[8];
    /* 1. transpose q, k, v into element-major 8-lane layout */
    for (int i = 0; i < dh; ++i) {
        for (int l = 0; l < 8; ++l) t8[l] = (l < nb) ? qr[l][i] : 0.0f;
        _mm256_storeu_ps(&ws->qw[i * 8], _mm256_loadu_ps(t8));
        for (int l = 0; l < 8; ++l) t8[l] = (l < nb) ? kr[l][i] : 0.0f;
        _mm256_storeu_ps(&ws->kw[i * 8], _mm256_loadu_ps(t8));
        for (int l = 0; l < 8; ++l) t8[l] = (l < nb) ? vr[l][i] : 0.0f;
        _mm256_storeu_ps(&ws->vw[i * 8], _mm256_loadu_ps(t8));
    }
    for (int l = 0; l < 8; ++l) {
        ws->beta[l] = (l < nb) ? kerna_sigmoidf(wblog[l]) : 0.0f;
        ws->alpha[l] = (l < nb) ? kerna_sigmoidf(walog[l]) : 0.0f;
    }
    const __m256 BETA = _mm256_loadu_ps(ws->beta);
    const __m256 ALPHA = _mm256_loadu_ps(ws->alpha);
    /* 2. L2 norms, q scale, qhat / khat */
    __m256 nqv = zero, nkv = zero;
    for (int i = 0; i < dh; ++i) {
        __m256 qv = _mm256_loadu_ps(&ws->qw[i * 8]);
        __m256 kv = _mm256_loadu_ps(&ws->kw[i * 8]);
        nqv = kerna_rb8_fma(qv, qv, nqv);
        nkv = kerna_rb8_fma(kv, kv, nkv);
    }
    __m256 eps = _mm256_set1_ps(KERNA_GDN_L2_EPS);
    nqv = _mm256_max_ps(kerna_rb8_sqrt(nqv), eps);
    nkv = _mm256_max_ps(kerna_rb8_sqrt(nkv), eps);
    __m256 qs = kerna_rb8_div(_mm256_set1_ps(1.0f / sqrtf((float)dh)), nqv);
    __m256 ks = kerna_rb8_div(one, nkv);
    for (int i = 0; i < dh; ++i) {
        _mm256_storeu_ps(&ws->qh[i * 8], kerna_rb8_mul(_mm256_loadu_ps(&ws->qw[i * 8]), qs));
        _mm256_storeu_ps(&ws->kh[i * 8], kerna_rb8_mul(_mm256_loadu_ps(&ws->kw[i * 8]), ks));
    }
    /* 3. unpack U, M (per-head int8 codes -> dequantised float lanes) */
    for (int e = 0; e < nu; ++e) {
        for (int l = 0; l < 8; ++l) t8[l] = (l < nb) ? (float)(int8_t)cu[l][e] * su[l] : 0.0f;
        _mm256_storeu_ps(&ws->ue[e * 8], _mm256_loadu_ps(t8));
    }
    for (int e = 0; e < nm; ++e) {
        for (int l = 0; l < 8; ++l) t8[l] = (l < nb) ? (float)(int8_t)cm[l][e] * sm[l] : 0.0f;
        _mm256_storeu_ps(&ws->me[e * 8], _mm256_loadu_ps(t8));
    }
    /* 4. load-time MGS QR of U (rc > 0) and M <- R * M_dq */
    if (rc > 0) {
        for (int j = 0; j < r; ++j) {
            for (int i = 0; i < dh; ++i) _mm256_storeu_ps(&ws->vt[i * 8], kerna_rb8_ld(ws->ue, i * r + j));
            for (int i = 0; i < j; ++i) {
                __m256 s = zero;
                for (int d = 0; d < dh; ++d)
                    s = kerna_rb8_fma(kerna_rb8_ld(ws->qo, d * r + i), _mm256_loadu_ps(&ws->vt[d * 8]), s);
                kerna_rb8_st(ws->rr, i * r + j, s);
                for (int d = 0; d < dh; ++d)
                    _mm256_storeu_ps(&ws->vt[d * 8], kerna_rb8_fnma(s, kerna_rb8_ld(ws->qo, d * r + i),
                                                                     _mm256_loadu_ps(&ws->vt[d * 8])));
            }
            __m256 n2 = zero;
            for (int d = 0; d < dh; ++d) {
                __m256 v = _mm256_loadu_ps(&ws->vt[d * 8]);
                n2 = kerna_rb8_fma(v, v, n2);
            }
            __m256 n = kerna_rb8_sqrt(n2);
            __mmask8 mk = _mm256_cmp_ps_mask(n, _mm256_set1_ps(1e-12f), _CMP_GT_OQ);
            __m256 nn = _mm256_mask_mov_ps(zero, mk, n);
            __m256 npos = _mm256_mask_mov_ps(one, mk, nn);
            __m256 inv = _mm256_mask_mov_ps(zero, mk, kerna_rb8_div(one, npos));
            kerna_rb8_st(ws->rr, j * r + j, nn);
            for (int d = 0; d < dh; ++d)
                kerna_rb8_st(ws->qo, d * r + j, kerna_rb8_mul(_mm256_loadu_ps(&ws->vt[d * 8]), inv));
        }
        for (int l = 0; l < dh; ++l) {
            for (int j = 0; j < r; ++j) {
                __m256 s = zero;
                for (int i = j; i < r; ++i)
                    s = kerna_rb8_fma(kerna_rb8_ld(ws->rr, j * r + i), kerna_rb8_ld(ws->me, i * dh + l), s);
                kerna_rb8_st(ws->mc, j * dh + l, s);
            }
        }
    }
    const float *Uin = (rc > 0) ? ws->qo : ws->ue;
    const float *Min = (rc > 0) ? ws->mc : ws->me;
    /* 5. ReBasis step */
    if (rc > 0) {
        for (int j = 0; j < rc; ++j) {
            __m256 s = zero;
            for (int i = 0; i < dh; ++i)
                s = kerna_rb8_fma(kerna_rb8_ld(Uin, i * r + j), _mm256_loadu_ps(&ws->kh[i * 8]), s);
            kerna_rb8_st(ws->cc, j, s);
        }
        for (int l = 0; l < dh; ++l) {
            __m256 s = zero;
            for (int j = 0; j < rc; ++j)
                s = kerna_rb8_fma(kerna_rb8_ld(Min, j * dh + l), kerna_rb8_ld(ws->cc, j), s);
            _mm256_storeu_ps(&ws->pr[l * 8], s);
            __m256 vv = _mm256_loadu_ps(&ws->vw[l * 8]);
            __m256 dl = kerna_rb8_mul(BETA, kerna_rb8_fnma(ALPHA, s, vv));
            _mm256_storeu_ps(&ws->de[l * 8], dl);
        }
        for (int i = 0; i < dh; ++i) {
            __m256 s = zero;
            for (int j = 0; j < rc; ++j)
                s = kerna_rb8_fma(kerna_rb8_ld(Uin, i * r + j), kerna_rb8_ld(ws->cc, j), s);
            _mm256_storeu_ps(&ws->rs[i * 8], kerna_rb8_sub(_mm256_loadu_ps(&ws->kh[i * 8]), s));
        }
    } else {
        for (int l = 0; l < dh; ++l) {
            _mm256_storeu_ps(&ws->de[l * 8], kerna_rb8_mul(BETA, _mm256_loadu_ps(&ws->vw[l * 8])));
            _mm256_storeu_ps(&ws->rs[l * 8], _mm256_loadu_ps(&ws->kh[l * 8]));
        }
    }
    __m256 rho2 = zero;
    for (int i = 0; i < dh; ++i) {
        __m256 x = _mm256_loadu_ps(&ws->rs[i * 8]);
        rho2 = kerna_rb8_fma(x, x, rho2);
    }
    __m256 rho = kerna_rb8_sqrt(rho2);
    __m256 invrho = kerna_rb8_div(one, _mm256_max_ps(rho, _mm256_set1_ps(1e-12f)));
    for (int i = 0; i < dh; ++i)
        _mm256_storeu_ps(&ws->uu[i * 8], kerna_rb8_mul(_mm256_loadu_ps(&ws->rs[i * 8]), invrho));
    /* expand: U' [dh x m], M' [m x dh] */
    for (int i = 0; i < dh; ++i) {
        for (int j = 0; j < rc; ++j) kerna_rb8_st(ws->up, i * m + j, kerna_rb8_ld(Uin, i * r + j));
        kerna_rb8_st(ws->up, i * m + rc, _mm256_loadu_ps(&ws->uu[i * 8]));
    }
    for (int j = 0; j < rc; ++j)
        for (int l = 0; l < dh; ++l) {
            __m256 cd = kerna_rb8_mul(kerna_rb8_ld(ws->cc, j), _mm256_loadu_ps(&ws->de[l * 8]));
            kerna_rb8_st(ws->mp, j * dh + l, kerna_rb8_fma(ALPHA, kerna_rb8_ld(Min, j * dh + l), cd));
        }
    for (int l = 0; l < dh; ++l)
        kerna_rb8_st(ws->mp, rc * dh + l, kerna_rb8_mul(rho, _mm256_loadu_ps(&ws->de[l * 8])));
    /* readout from the expanded state */
    for (int j = 0; j < m; ++j) {
        __m256 s = zero;
        for (int i = 0; i < dh; ++i)
            s = kerna_rb8_fma(kerna_rb8_ld(ws->up, i * m + j), _mm256_loadu_ps(&ws->qh[i * 8]), s);
        kerna_rb8_st(ws->aa, j, s);
    }
    for (int l = 0; l < dh; ++l) {
        __m256 s = zero;
        for (int j = 0; j < m; ++j)
            s = kerna_rb8_fma(kerna_rb8_ld(ws->mp, j * dh + l), kerna_rb8_ld(ws->aa, j), s);
        _mm256_storeu_ps(&ws->oo[l * 8], s);
    }
    __m256 msv = zero;
    for (int l = 0; l < dh; ++l) {
        __m256 x = _mm256_loadu_ps(&ws->oo[l * 8]);
        msv = kerna_rb8_fma(x, x, msv);
    }
    msv = kerna_rb8_add(kerna_rb8_div(msv, _mm256_set1_ps((float)dh)), _mm256_set1_ps(KERNA_RMS_EPS));
    __m256 invrms = kerna_rb8_div(one, kerna_rb8_sqrt(msv));
    for (int l = 0; l < dh; ++l)
        _mm256_storeu_ps(&ws->oo[l * 8], kerna_rb8_mul(_mm256_loadu_ps(&ws->oo[l * 8]), invrms));
    for (int l = 0; l < dh; ++l) _mm256_storeu_ps(&ws->pr[l * 8], _mm256_loadu_ps(&ws->oo[l * 8]));
    for (int l = 0; l < nb; ++l)
        for (int i = 0; i < dh; ++i) orowp[l][i] = ws->pr[i * 8 + l];
    /* 6. truncation: G = M' M'^T (f64), batched Jacobi, Householder */
    if (m > r) {
        for (int x = 0; x < m; ++x) {
            for (int y = x; y < m; ++y) {
                __m512d s = _mm512_setzero_pd();
                for (int l = 0; l < dh; ++l) {
                    __m512d mx = _mm512_cvtps_pd(kerna_rb8_ld(ws->mp, x * dh + l));
                    __m512d my = _mm512_cvtps_pd(kerna_rb8_ld(ws->mp, y * dh + l));
                    s = kerna_rb8_add_pd(s, kerna_rb8_mul_pd(mx, my));
                }
                _mm512_storeu_pd(ws->g + (size_t)(x * m + y) * 8, s);
                _mm512_storeu_pd(ws->g + (size_t)(y * m + x) * 8, s);
            }
        }
        kerna_rb8_jacobi_avx512(ws->g, m, ws->w, ws->ja, ws->jv);
        kerna_rb8_householder_avx512(ws->w, m, ws->qf, ws->vv, ws->vt);
        for (int j = 0; j < r; ++j)
            for (int i = 0; i < dh; ++i) {
                __m256 s = zero;
                for (int k = 0; k < m; ++k)
                    s = kerna_rb8_fma(kerna_rb8_ld(ws->up, i * m + k), kerna_rb8_ld(ws->qf, k * r + j), s);
                kerna_rb8_st(ws->uo, i * r + j, s);
            }
        for (int j = 0; j < r; ++j)
            for (int l = 0; l < dh; ++l) {
                __m256 s = zero;
                for (int k = 0; k < m; ++k)
                    s = kerna_rb8_fma(kerna_rb8_ld(ws->qf, k * r + j), kerna_rb8_ld(ws->mp, k * dh + l), s);
                kerna_rb8_st(ws->mo, j * dh + l, s);
            }
    } else {
        for (int e = 0; e < nu; ++e) kerna_rb8_st(ws->uo, e, zero);
        for (int e = 0; e < nm; ++e) kerna_rb8_st(ws->mo, e, zero);
        for (int i = 0; i < dh; ++i)
            for (int j = 0; j < m; ++j) kerna_rb8_st(ws->uo, i * r + j, kerna_rb8_ld(ws->up, i * m + j));
        for (int j = 0; j < m; ++j)
            for (int l = 0; l < dh; ++l) kerna_rb8_st(ws->mo, j * dh + l, kerna_rb8_ld(ws->mp, j * dh + l));
    }
    /* 7. quantise Uout and Mout back to per-head int8 codes */
    const __m256 vlo = _mm256_set1_ps(-127.0f), vhi = _mm256_set1_ps(127.0f);
    const __m256 vsign = _mm256_set1_ps(-0.0f), vhalf = _mm256_set1_ps(0.5f);
    const __m512i iz = _mm512_setzero_si512();
    for (int mat = 0; mat < 2; ++mat) {
        const float *src = (mat == 0) ? ws->uo : ws->mo;
        int n = (mat == 0) ? nu : nm;
        uint8_t *const *dst = (mat == 0) ? cu : cm;
        uint16_t *hout = (mat == 0) ? hu_out : hm_out;
        __m256 amaxv = zero;
        for (int e = 0; e < n; ++e) {
            __m256 x = kerna_rb8_ld(src, e);
            __m256 ax = _mm256_and_ps(x, _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF)));
            amaxv = _mm256_max_ps(amaxv, ax);
        }
        _mm256_storeu_ps(t8, amaxv);
        float invf[8];
        int hw = kerna_f16c_enabled();
        for (int l = 0; l < 8; ++l) {
            float am = t8[l];
            if (am < 1e-8f) am = 1e-8f;
            uint16_t h = kerna_f32_to_f16_bits(am / 127.0f);
            float s = kerna_f16_bits_to_f32_hw(h, hw);
            invf[l] = (s > 0.0f) ? kerna_rb_fdiv(1.0f, s) : 0.0f;
            if (l < nb) hout[l] = h;
        }
        __m256 vinv = _mm256_loadu_ps(invf);
        for (int e = 0; e < n; ++e) {
            __m128i b = kerna_rb8_quant(kerna_rb8_ld(src, e), vinv, vlo, vhi, vsign, vhalf, iz, iz);
            uint8_t tb[8];
            _mm_storel_epi64((__m128i *)(void *)tb, b);
            for (int l = 0; l < nb; ++l) dst[l][e] = tb[l];
        }
    }
}

#endif /* KERNA_HAS_AVX512 */

static void kerna_gdn_step_rebasis(KernaCtx *ctx, KernaTensor *out,
                                   const KernaTensor *q, const KernaTensor *k, const KernaTensor *v,
                                   const KernaTensor *wb, const KernaTensor *wa,
                                   KernaTensor *U, KernaTensor *M, int32_t r, int32_t pos) {
    (void)ctx;
    int D = q->cols, H = wb->cols;
    if (q->rows != 1 || k->rows != 1 || v->rows != 1 || wb->rows != 1 || wa->rows != 1)
        kerna_fatal("gdn_step_rebasis: q/k/v/wb/wa must be single-token [1, *] tensors");
    if (H < 1 || D % H != 0) kerna_fatal("gdn_step_rebasis: q width must be divisible by head count");
    int dh = D / H;
    if (dh < 1 || dh > KERNA_RB_MAX_DH) kerna_fatal("gdn_step_rebasis: head dim out of range (1..64)");
    if (r < 1 || r > dh) kerna_fatal("gdn_step_rebasis: rank r out of range (1..dh)");
    if (U->rows != H || U->cols != dh * r || M->rows != H || M->cols != r * dh)
        kerna_fatal("gdn_step_rebasis: U must be [H, dh*r] and M [H, r*dh]");
    int rc = pos < 0 ? 0 : (pos < r ? (int)pos : (int)r);
    KernaRbWs *ws = kerna_rb_ws();
    for (int h = 0; h < H; ++h) {
        const float *qr = q->d + (size_t)h * dh;
        const float *kr = k->d + (size_t)h * dh;
        const float *vr = v->d + (size_t)h * dh;
        float *orow = out->d + (size_t)h * dh;
        float *Uh = U->d + (size_t)h * dh * r;
        float *Mh = M->d + (size_t)h * r * dh;
        kerna_rb_step_common(Uh, Mh, dh, (int)r, rc, qr, kr, vr, wb->d[h], wa->d[h],
                             orow, ws->Unew, ws->Mnew);
        memcpy(Uh, ws->Unew, sizeof(float) * (size_t)dh * (size_t)r);
        memcpy(Mh, ws->Mnew, sizeof(float) * (size_t)r * (size_t)dh);
    }
}

/* One ReBasis int8 head step, scalar (v1.11.0 math; KERNA_SIMD=scalar path).
 * cu: ceil(dh*r/4) words of U codes (row-major dh x r), cm: ceil(r*dh/4)
 * words of M codes (r x dh), scword: one f32 word (low16 f16 U scale, high16
 * f16 M scale) updated in place, orow: RMSNorm'ed head output [dh]. */
static void kerna_rb_head_i8_scalar(const float *qr, const float *kr, const float *vr,
                                    float wblog, float walog, uint8_t *cu, uint8_t *cm,
                                    float *scword, int dh, int r, int rc, float *orow) {
#pragma clang fp reassociate(off)

    KernaRbWs *ws = kerna_rb_ws();
    int nu = dh * r, nm = r * dh;
    uint32_t w;
    memcpy(&w, scword, sizeof(w));
    int hw = kerna_f16c_enabled();
    float su = kerna_f16_bits_to_f32_hw((uint16_t)(w & 0xFFFFu), hw);
    float sm = kerna_f16_bits_to_f32_hw((uint16_t)(w >> 16), hw);
    kerna_rb_unpack_head_i8(cu, nu, su, ws->Udq);
    kerna_rb_unpack_head_i8(cm, nm, sm, ws->Mdq);
    const float *Uin;
    const float *Min;
    if (rc > 0) {
        /* load-time re-orthonormalization: U <- Q, M <- R M_dq */
        kerna_rb_mgs_qr(ws->Udq, dh, r, ws->Qm, ws->Rm);
        for (int j = 0; j < r; ++j) {
            for (int l = 0; l < dh; ++l) {
                float s = 0.0f;
                for (int i = j; i < r; ++i) s += ws->Rm[j * r + i] * ws->Mdq[i * dh + l];
                ws->Mcur[j * dh + l] = s;
            }
        }
        Uin = ws->Qm;
        Min = ws->Mcur;
    } else {
        Uin = ws->Udq;
        Min = ws->Mdq;
    }
    kerna_rb_step_common(Uin, Min, dh, r, rc, qr, kr, vr, wblog, walog, orow,
                         ws->Unew, ws->Mnew);
    uint16_t hu = kerna_rb_pack_head_i8(ws->Unew, nu, cu, NULL);
    uint16_t hm = kerna_rb_pack_head_i8(ws->Mnew, nm, cm, NULL);
    w = (uint32_t)hu | ((uint32_t)hm << 16);
    memcpy(scword, &w, sizeof(w));
}

static void kerna_gdn_step_rebasis_i8(KernaCtx *ctx, KernaTensor *out,
                                      const KernaTensor *q, const KernaTensor *k, const KernaTensor *v,
                                      const KernaTensor *wb, const KernaTensor *wa,
                                      KernaTensor *Uw, KernaTensor *Mw, KernaTensor *sc,
                                      int32_t r, int32_t pos) {
    (void)ctx;
    int D = q->cols, H = wb->cols;
    if (q->rows != 1 || k->rows != 1 || v->rows != 1 || wb->rows != 1 || wa->rows != 1)
        kerna_fatal("gdn_step_rebasis_i8: q/k/v/wb/wa must be single-token [1, *] tensors");
    if (H < 1 || D % H != 0) kerna_fatal("gdn_step_rebasis_i8: q width must be divisible by head count");
    int dh = D / H;
    if (dh < 1 || dh > KERNA_RB_MAX_DH) kerna_fatal("gdn_step_rebasis_i8: head dim out of range (1..64)");
    if (r < 1 || r > dh) kerna_fatal("gdn_step_rebasis_i8: rank r out of range (1..dh)");
    int nu = dh * (int)r, nm = (int)r * dh;
    int WU = (nu + 3) / 4, WM = (nm + 3) / 4;
    if (Uw->rows != H || Uw->cols != WU || Mw->rows != H || Mw->cols != WM ||
        sc->rows != H || sc->cols != 1)
        kerna_fatal("gdn_step_rebasis_i8: state shapes must be Uw [H, ceil(dh*r/4)], Mw [H, ceil(r*dh/4)], sc [H, 1]");
    int rc = pos < 0 ? 0 : (pos < r ? (int)pos : (int)r);
#if KERNA_HAS_AVX512
    if (kerna_simd_enabled() && r <= KERNA_RB8_MAXR) {
        for (int hb = 0; hb < H; hb += KERNA_RB8_LANES) {
            int nb = H - hb < KERNA_RB8_LANES ? H - hb : KERNA_RB8_LANES;
            const float *qr[8], *kr[8], *vr[8];
            float *orp[8], wbl[8], wal[8], su[8], sm[8];
            uint8_t *cu[8], *cm[8];
            uint16_t hu[8], hm[8];
            int hw = kerna_f16c_enabled();
            for (int l = 0; l < nb; ++l) {
                int h = hb + l;
                qr[l] = q->d + (size_t)h * dh;
                kr[l] = k->d + (size_t)h * dh;
                vr[l] = v->d + (size_t)h * dh;
                orp[l] = out->d + (size_t)h * dh;
                wbl[l] = wb->d[h];
                wal[l] = wa->d[h];
                uint32_t ww;
                memcpy(&ww, &sc->d[h], sizeof(ww));
                su[l] = kerna_f16_bits_to_f32_hw((uint16_t)(ww & 0xFFFFu), hw);
                sm[l] = kerna_f16_bits_to_f32_hw((uint16_t)(ww >> 16), hw);
                cu[l] = (uint8_t *)(Uw->d + (size_t)h * WU);
                cm[l] = (uint8_t *)(Mw->d + (size_t)h * WM);
            }
            kerna_rb8_batch_avx512(nb, qr, kr, vr, wbl, wal, cu, cm, su, sm, dh, (int)r, rc, orp, hu, hm);
            for (int l = 0; l < nb; ++l) {
                uint32_t ww = (uint32_t)hu[l] | ((uint32_t)hm[l] << 16);
                memcpy(&sc->d[hb + l], &ww, sizeof(ww));
            }
        }
        return;
    }
#endif
    for (int h = 0; h < H; ++h) {
        kerna_rb_head_i8_scalar(q->d + (size_t)h * dh, k->d + (size_t)h * dh,
                                v->d + (size_t)h * dh, wb->d[h], wa->d[h],
                                (uint8_t *)(Uw->d + (size_t)h * WU),
                                (uint8_t *)(Mw->d + (size_t)h * WM),
                                &sc->d[h], dh, (int)r, rc, out->d + (size_t)h * dh);
    }
}

/* Single-token dense int8 head step (gdn_scan_i8 token body; also the mode-0
 * head of gdn_step_hybrid_i8): unpack [dh x dh] int8 state, dense GDN step,
 * re-quantise.  `codes` holds ceil(dh*dh/4) words of codes, `scword` the
 * low16-f16-scale word; both updated in place. */
/* v1.12.0: dense int8 token step used by gdn_scan_i8 / the dense mode-0
 * heads of gdn_step_hybrid_i8.  Same math as kerna_gdn_tree_step_scalar /
 * kerna_gdn_tree_step16_avx512 (v1.5.0) but with every reduction pinned to
 * an explicit sequential fma and exact divss/sqrtss, so that the scalar
 * fallback and the AVX-512 step round bit for bit (the v1.4-v1.8 tree
 * verification kernels keep their original functions untouched). */
static void kerna_gdn_dense_i8_step_scalar(float *S, const float *qr, const float *kr,
                                           const float *vr, float beta, float alpha,
                                           float *orow, int dh) {
    float khat[128], qhat[128], err[128], o[128];
    int nn = dh * dh;
    const float scale = kerna_rb_fdiv(1.0f, sqrtf((float)dh));
    float nq = 0.0f, nk = 0.0f;
    for (int i = 0; i < dh; ++i) {
        nq = __builtin_fmaf(qr[i], qr[i], nq);
        nk = __builtin_fmaf(kr[i], kr[i], nk);
    }
    nq = sqrtf(nq); nk = sqrtf(nk);
    if (nq < KERNA_GDN_L2_EPS) nq = KERNA_GDN_L2_EPS;
    if (nk < KERNA_GDN_L2_EPS) nk = KERNA_GDN_L2_EPS;
    float qs = kerna_rb_fdiv(scale, nq), ks = kerna_rb_fdiv(1.0f, nk);
    for (int i = 0; i < dh; ++i) { qhat[i] = qr[i] * qs; khat[i] = kr[i] * ks; }
    for (int i = 0; i < nn; ++i) S[i] *= alpha;
    for (int j = 0; j < dh; ++j) {
        float pj = 0.0f;
        for (int i = 0; i < dh; ++i) pj = __builtin_fmaf(S[i * dh + j], khat[i], pj);
        err[j] = vr[j] - pj;
    }
    for (int i = 0; i < dh; ++i) {
        float bk = beta * khat[i];
        float *srow = S + i * dh;
        for (int j = 0; j < dh; ++j) srow[j] = __builtin_fmaf(bk, err[j], srow[j]);
    }
    float ms = 0.0f;
    for (int j = 0; j < dh; ++j) {
        float vj = 0.0f;
        for (int i = 0; i < dh; ++i) vj = __builtin_fmaf(S[i * dh + j], qhat[i], vj);
        o[j] = vj;
        ms = __builtin_fmaf(vj, vj, ms);
    }
    ms = ms / (float)dh + KERNA_RMS_EPS;
    float r = kerna_rb_fdiv(1.0f, sqrtf(ms));
    for (int j = 0; j < dh; ++j) orow[j] = o[j] * r;
}

#if KERNA_HAS_AVX512
static void kerna_gdn_dense_i8_step16_avx512(float *S, const float *qr, const float *kr,
                                             const float *vr, float beta, float alpha,
                                             float *orow) {
    __m512 ss[16];
    for (int i = 0; i < 16; ++i) ss[i] = _mm512_loadu_ps(S + i * 16);
    const float scale = 0.25f; /* 1/sqrt(16) */
    float ka[16], qa[16];
    __m512 qv = _mm512_loadu_ps(qr);
    __m512 kv = _mm512_loadu_ps(kr);
    __m512 vv = _mm512_loadu_ps(vr);
    float nq = 0.0f, nk = 0.0f;
    for (int i = 0; i < 16; ++i) {
        nq = __builtin_fmaf(qr[i], qr[i], nq);
        nk = __builtin_fmaf(kr[i], kr[i], nk);
    }
    nq = sqrtf(nq); nk = sqrtf(nk);
    if (nq < KERNA_GDN_L2_EPS) nq = KERNA_GDN_L2_EPS;
    if (nk < KERNA_GDN_L2_EPS) nk = KERNA_GDN_L2_EPS;
    qv = _mm512_mul_ps(qv, _mm512_set1_ps(kerna_rb_fdiv(scale, nq)));
    kv = _mm512_mul_ps(kv, _mm512_set1_ps(kerna_rb_fdiv(1.0f, nk)));
    __m512 va = _mm512_set1_ps(alpha);
    for (int i = 0; i < 16; ++i) ss[i] = _mm512_mul_ps(ss[i], va);
    _mm512_storeu_ps(ka, kv);
    _mm512_storeu_ps(qa, qv);
    __m512 pred = _mm512_setzero_ps();
    for (int i = 0; i < 16; ++i)
        pred = _mm512_fmadd_ps(_mm512_set1_ps(ka[i]), ss[i], pred);
    __m512 err = _mm512_sub_ps(vv, pred);
    for (int i = 0; i < 16; ++i)
        ss[i] = _mm512_fmadd_ps(_mm512_set1_ps(beta * ka[i]), err, ss[i]);
    __m512 o = _mm512_setzero_ps();
    for (int i = 0; i < 16; ++i)
        o = _mm512_fmadd_ps(_mm512_set1_ps(qa[i]), ss[i], o);
    float ov[16];
    _mm512_storeu_ps(ov, o);
    float ms = 0.0f;
    for (int j = 0; j < 16; ++j) ms = __builtin_fmaf(ov[j], ov[j], ms);
    ms = ms * (1.0f / 16.0f) + KERNA_RMS_EPS;
    __m512 y = _mm512_mul_ps(o, _mm512_set1_ps(kerna_rb_fdiv(1.0f, sqrtf(ms))));
    _mm512_storeu_ps(orow, y);
    for (int i = 0; i < 16; ++i) _mm512_storeu_ps(S + i * 16, ss[i]);
}

/* Streaming zmm-row dense step for dh = 32 / 48 / 64 (dh % 16 == 0), same
 * pinned accumulation order as kerna_gdn_dense_i8_step_scalar. */
static void kerna_gdn_dense_i8_step_avx512(float *S, const float *qr, const float *kr,
                                           const float *vr, float beta, float alpha,
                                           float *orow, int dh) {
    float khat[64], qhat[64];
    float nq = 0.0f, nk = 0.0f;
    for (int i = 0; i < dh; ++i) {
        nq = __builtin_fmaf(qr[i], qr[i], nq);
        nk = __builtin_fmaf(kr[i], kr[i], nk);
    }
    nq = sqrtf(nq); nk = sqrtf(nk);
    if (nq < KERNA_GDN_L2_EPS) nq = KERNA_GDN_L2_EPS;
    if (nk < KERNA_GDN_L2_EPS) nk = KERNA_GDN_L2_EPS;
    const float scale = kerna_rb_fdiv(1.0f, sqrtf((float)dh));
    float qs = kerna_rb_fdiv(scale, nq), ks = kerna_rb_fdiv(1.0f, nk);
    for (int i = 0; i < dh; ++i) { qhat[i] = qr[i] * qs; khat[i] = kr[i] * ks; }
    int nc = dh / 16;
    __m512 va = _mm512_set1_ps(alpha);
    __m512 pred[4], o[4], err[4];
    for (int c = 0; c < nc; ++c) pred[c] = _mm512_setzero_ps();
    for (int i = 0; i < dh; ++i) {
        float *row = S + (size_t)i * dh;
        __m512 kv = _mm512_set1_ps(khat[i]);
        for (int c = 0; c < nc; ++c) {
            __m512 sv = _mm512_mul_ps(_mm512_loadu_ps(row + 16 * c), va);
            _mm512_storeu_ps(row + 16 * c, sv);
            pred[c] = _mm512_fmadd_ps(kv, sv, pred[c]);
        }
    }
    for (int c = 0; c < nc; ++c)
        err[c] = _mm512_sub_ps(_mm512_loadu_ps(vr + 16 * c), pred[c]);
    for (int i = 0; i < dh; ++i) {
        float *row = S + (size_t)i * dh;
        __m512 bk = _mm512_set1_ps(beta * khat[i]);
        for (int c = 0; c < nc; ++c)
            _mm512_storeu_ps(row + 16 * c, _mm512_fmadd_ps(bk, err[c], _mm512_loadu_ps(row + 16 * c)));
    }
    for (int c = 0; c < nc; ++c) o[c] = _mm512_setzero_ps();
    for (int i = 0; i < dh; ++i) {
        const float *row = S + (size_t)i * dh;
        __m512 qv = _mm512_set1_ps(qhat[i]);
        for (int c = 0; c < nc; ++c)
            o[c] = _mm512_fmadd_ps(qv, _mm512_loadu_ps(row + 16 * c), o[c]);
    }
    float ov[64];
    for (int c = 0; c < nc; ++c) _mm512_storeu_ps(ov + 16 * c, o[c]);
    float ms = 0.0f;
    for (int j = 0; j < dh; ++j) ms = __builtin_fmaf(ov[j], ov[j], ms);
    ms = ms / (float)dh + KERNA_RMS_EPS;
    __m512 inv = _mm512_set1_ps(kerna_rb_fdiv(1.0f, sqrtf(ms)));
    for (int c = 0; c < nc; ++c) _mm512_storeu_ps(orow + 16 * c, _mm512_mul_ps(o[c], inv));
}
#endif

static void kerna_gdn_dense_head_i8_step(const float *qr, const float *kr, const float *vr,
                                         float wblog, float walog, uint8_t *codes,
                                         float *scword, int dh, float *orow) {
    KernaRbWs *ws = kerna_rb_ws();
    int nn = dh * dh;
    int hw = kerna_f16c_enabled();
    uint32_t w;
    memcpy(&w, scword, sizeof(w));
    float s = kerna_f16_bits_to_f32_hw((uint16_t)(w & 0xFFFFu), hw);
    float *S = ws->Udq;
    float beta = kerna_sigmoidf(wblog);
    float alpha = kerna_sigmoidf(walog);
#if KERNA_HAS_AVX512
    if (kerna_simd_enabled() && (dh & 15) == 0) {
        kerna_rb_unpack_head_i8_avx512(codes, nn, s, S);
        if (dh == 16) kerna_gdn_dense_i8_step16_avx512(S, qr, kr, vr, beta, alpha, orow);
        else kerna_gdn_dense_i8_step_avx512(S, qr, kr, vr, beta, alpha, orow, dh);
        uint16_t hbits = kerna_rb_pack_head_i8_avx512(S, nn, codes, S);
        w = (uint32_t)hbits;
        memcpy(scword, &w, sizeof(w));
        return;
    }
#endif
    kerna_rb_unpack_head_i8(codes, nn, s, S);
    kerna_gdn_dense_i8_step_scalar(S, qr, kr, vr, beta, alpha, orow, dh);
    uint16_t hbits = kerna_rb_pack_head_i8(S, nn, codes, S);
    w = (uint32_t)hbits;
    memcpy(scword, &w, sizeof(w));
}

/* v1.12.0: Per-Head Hybrid GDN (int8).  Each head is routed by a static
 * 2-bit field in `modes` (head h: (modes >> 2h) & 3):
 *   0 = dense_i8     [dh x dh] symmetric int8 state (gdn_scan_i8 math)
 *   1 = rebasis r    ReBasis int8 factors of rank r (gdn_step_rebasis_i8 math)
 *   2 = rebasis r/2  ReBasis int8 factors of rank r/2 (r even, r >= 2)
 * All heads share one flat f32 word tensor Hst [1, Wt]; heads are packed in
 * order, each head occupying its own exact word count (no padding):
 *   dense  : ceil(dh*dh/4) code words + 1 scale word (low16 f16)
 *   rebasis: ceil(dh*rr/4) U words + ceil(rr*dh/4) M words + 1 word
 *            (low16 f16 U scale, high16 f16 M scale), rr = r or r/2
 * so Wt = sum_h words(mode_h) and the state bytes are 4 * Wt. */
static int kerna_hybrid_head_words(int dh, int mode, int r) {
    if (mode == 0) return (dh * dh + 3) / 4 + 1;
    if (mode == 1) return (dh * r + 3) / 4 + (r * dh + 3) / 4 + 1;
    if (mode == 2) {
        int rr = r / 2;
        return (dh * rr + 3) / 4 + (rr * dh + 3) / 4 + 1;
    }
    return -1;
}

static int kerna_hybrid_total_words(int H, int dh, int mode_mask, int r) {
    int tot = 0;
    for (int h = 0; h < H; ++h) {
        int md = ((uint32_t)mode_mask >> (2 * h)) & 3u;
        int wd = kerna_hybrid_head_words(dh, md, r);
        if (wd < 0) return -1;
        tot += wd;
    }
    return tot;
}

/* v1.13.0: Orbit r >= d-1 safety guard (Track B round 10, arXiv:2612.47027).
 * Tracking the running product of a non-commutative finite group S_d with a
 * low-rank recurrent state collapses below rank d-1 (the error grows as
 * 1/(d-r)!), and a decay alpha < 1 does not lower that rank requirement.
 * `min_rank` is the tracked-group dimension bound (d-1); a head whose
 * effective ReBasis rank (r for mode 1, r/2 for mode 2) is below min_rank is
 * routed to dense_i8 regardless of its decay gate.  min_rank <= 0 returns
 * `modes` unchanged (v1.12.0 behaviour, bit-identical). */
static int32_t kerna_hybrid_select_mode(int32_t modes, int32_t H, int32_t r, int32_t min_rank) {
    if (min_rank <= 0 || H < 1 || H > 16) return modes;
    uint32_t eff = 0;
    for (int h = 0; h < H; ++h) {
        uint32_t md = ((uint32_t)modes >> (2 * h)) & 3u;
        int rr = (md == 1) ? r : (md == 2 ? (r / 2) : 0);
        if (md != 0 && rr < min_rank) md = 0;
        eff |= md << (2 * h);
    }
    return (int32_t)eff;
}

static void kerna_gdn_step_hybrid_i8(KernaCtx *ctx, KernaTensor *out,
                                     const KernaTensor *q, const KernaTensor *k, const KernaTensor *v,
                                     const KernaTensor *wb, const KernaTensor *wa,
                                     KernaTensor *Hst, int32_t modes, int32_t r, int32_t pos,
                                     int32_t min_rank) {
    (void)ctx;
    int D = q->cols, H = wb->cols;
    if (q->rows != 1 || k->rows != 1 || v->rows != 1 || wb->rows != 1 || wa->rows != 1)
        kerna_fatal("gdn_step_hybrid_i8: q/k/v/wb/wa must be single-token [1, *] tensors");
    if (H < 1 || D % H != 0) kerna_fatal("gdn_step_hybrid_i8: q width must be divisible by head count");
    if (H > 16) kerna_fatal("gdn_step_hybrid_i8: at most 16 heads (2-bit mode field per head)");
    int dh = D / H;
    if (dh < 1 || dh > KERNA_RB_MAX_DH) kerna_fatal("gdn_step_hybrid_i8: head dim out of range (1..64)");
    if (r < 1 || r > KERNA_RB_MAX_R) kerna_fatal("gdn_step_hybrid_i8: rank r out of range (1..64)");
    /* Orbit guard: heads below min_rank fall back to dense_i8 (min_rank <= 0
     * leaves `modes` untouched).  The state layout follows effective modes. */
    int32_t eff_modes = kerna_hybrid_select_mode(modes, H, r, min_rank);
    int Wt = 0;
    for (int h = 0; h < H; ++h) {
        int md = ((uint32_t)eff_modes >> (2 * h)) & 3u;
        if (md == 3) kerna_fatal("gdn_step_hybrid_i8: invalid head mode 3");
        if (md == 1 && r > dh) kerna_fatal("gdn_step_hybrid_i8: rank r out of range (1..dh)");
        if (md == 2 && ((r & 1) || r < 2 || (r / 2) > dh))
            kerna_fatal("gdn_step_hybrid_i8: mode 2 needs even r >= 2 with r/2 <= dh");
        Wt += kerna_hybrid_head_words(dh, md, r);
    }
    if (Hst->rows != 1 || Hst->cols != Wt)
        kerna_fatal("gdn_step_hybrid_i8: state tensor must be [1, Wt] = sum of per-head words");
    int offs[16], mds[16];
    {
        int off = 0;
        for (int h = 0; h < H; ++h) {
            mds[h] = (int)(((uint32_t)eff_modes >> (2 * h)) & 3u);
            offs[h] = off;
            off += kerna_hybrid_head_words(dh, mds[h], r);
        }
    }
#if KERNA_HAS_AVX512
    if (kerna_simd_enabled()) {
        /* dense_i8 heads: one token step each */
        for (int h = 0; h < H; ++h) {
            if (mds[h] != 0) continue;
            float *cell = Hst->d + offs[h];
            int Wd = (dh * dh + 3) / 4;
            kerna_gdn_dense_head_i8_step(q->d + (size_t)h * dh, k->d + (size_t)h * dh,
                                         v->d + (size_t)h * dh, wb->d[h], wa->d[h],
                                         (uint8_t *)cell, cell + Wd, dh,
                                         out->d + (size_t)h * dh);
        }
        /* ReBasis heads: grouped by rank class (1: rank r, 2: rank r/2), batched 8 lanes */
        int hw = kerna_f16c_enabled();
        for (int cls = 1; cls <= 2; ++cls) {
            int rr = (cls == 1) ? r : r / 2;
            if (cls == 2 && (r < 2 || (r & 1))) continue;
            if (rr > KERNA_RB8_MAXR) continue;      /* large ranks: scalar below */
            int rc = pos < 0 ? 0 : (pos < rr ? (int)pos : (int)rr);
            int nu = dh * rr, nm = rr * dh;
            int WU = (nu + 3) / 4, WM = (nm + 3) / 4;
            int idx[16], nb_tot = 0;
            for (int h = 0; h < H; ++h) if (mds[h] == cls) idx[nb_tot++] = h;
            for (int b = 0; b < nb_tot; b += KERNA_RB8_LANES) {
                int nb = nb_tot - b < KERNA_RB8_LANES ? nb_tot - b : KERNA_RB8_LANES;
                const float *qr[8], *kr[8], *vr[8];
                float *orp[8], wbl[8], wal[8], sup[8], smp[8];
                uint8_t *cup[8], *cmp_[8];
                uint16_t huo[8], hmo[8];
                for (int l = 0; l < nb; ++l) {
                    int h = idx[b + l];
                    const float *cell = Hst->d + offs[h];
                    uint32_t ww;
                    memcpy(&ww, cell + WU + WM, 4);
                    qr[l] = q->d + (size_t)h * dh;
                    kr[l] = k->d + (size_t)h * dh;
                    vr[l] = v->d + (size_t)h * dh;
                    orp[l] = out->d + (size_t)h * dh;
                    wbl[l] = wb->d[h];
                    wal[l] = wa->d[h];
                    sup[l] = kerna_f16_bits_to_f32_hw((uint16_t)(ww & 0xFFFFu), hw);
                    smp[l] = kerna_f16_bits_to_f32_hw((uint16_t)(ww >> 16), hw);
                    cup[l] = (uint8_t *)cell;
                    cmp_[l] = (uint8_t *)(cell + WU);
                }
                kerna_rb8_batch_avx512(nb, qr, kr, vr, wbl, wal, cup, cmp_, sup, smp,
                                       dh, rr, rc, orp, huo, hmo);
                for (int l = 0; l < nb; ++l) {
                    int h = idx[b + l];
                    float *scw = Hst->d + offs[h] + WU + WM;
                    uint32_t nw = (uint32_t)huo[l] | ((uint32_t)hmo[l] << 16);
                    memcpy(scw, &nw, 4);
                }
            }
        }
        /* any ReBasis head with rank above the SIMD lane limit is done scalar */
        for (int h = 0; h < H; ++h) {
            if (mds[h] == 0) continue;
            int rr = (mds[h] == 1) ? r : r / 2;
            if (rr <= KERNA_RB8_MAXR) continue;
            float *cell = Hst->d + offs[h];
            int nu = dh * rr, nm = rr * dh;
            int WU = (nu + 3) / 4, WM = (nm + 3) / 4;
            int rc = pos < 0 ? 0 : (pos < rr ? (int)pos : (int)rr);
            kerna_rb_head_i8_scalar(q->d + (size_t)h * dh, k->d + (size_t)h * dh,
                                    v->d + (size_t)h * dh, wb->d[h], wa->d[h],
                                    (uint8_t *)cell, (uint8_t *)(cell + WU), cell + WU + WM,
                                    dh, rr, rc, out->d + (size_t)h * dh);
        }
        return;
    }
#endif
    for (int h = 0; h < H; ++h) {
        float *cell = Hst->d + offs[h];
        const float *qr = q->d + (size_t)h * dh;
        const float *kr = k->d + (size_t)h * dh;
        const float *vr = v->d + (size_t)h * dh;
        float *orow = out->d + (size_t)h * dh;
        if (mds[h] == 0) {
            int Wd = (dh * dh + 3) / 4;
            kerna_gdn_dense_head_i8_step(qr, kr, vr, wb->d[h], wa->d[h],
                                         (uint8_t *)cell, cell + Wd, dh, orow);
        } else {
            int rr = (mds[h] == 1) ? r : r / 2;
            int WU = (dh * rr + 3) / 4, WM = (rr * dh + 3) / 4;
            int rc = pos < 0 ? 0 : (pos < rr ? (int)pos : (int)rr);
            kerna_rb_head_i8_scalar(qr, kr, vr, wb->d[h], wa->d[h], (uint8_t *)cell,
                                    (uint8_t *)(cell + WU), cell + WU + WM, dh, rr, rc, orow);
        }
    }
}

/* Materialise the hybrid state as dense f32 [H, dh*dh]: dense heads are
 * dequantised; ReBasis heads are dequantised, MGS-QR re-orthonormalised
 * (R absorbed into M) and reconstructed as Q * M. */
static void kerna_gdn_hybrid_i8_dense(KernaCtx *ctx, KernaTensor *out,
                                      const KernaTensor *Hst, int32_t modes,
                                      int32_t r, int32_t dh, int32_t H, int32_t min_rank) {
    (void)ctx;
    if (H < 1 || H > 16) kerna_fatal("gdn_hybrid_i8_dense: H out of range (1..16)");
    if (dh < 1 || dh > KERNA_RB_MAX_DH) kerna_fatal("gdn_hybrid_i8_dense: dh out of range (1..64)");
    if (r < 1 || r > KERNA_RB_MAX_R) kerna_fatal("gdn_hybrid_i8_dense: rank r out of range (1..64)");
    /* v1.13.0: the Orbit guard applies the same r -> dense_i8 fallback here so
     * the state layout matches the guarded gdn_step_hybrid_i8. */
    modes = kerna_hybrid_select_mode(modes, H, r, min_rank);
    int Wt = 0;
    for (int h = 0; h < H; ++h) {
        int md = ((uint32_t)modes >> (2 * h)) & 3u;
        if (md == 3) kerna_fatal("gdn_hybrid_i8_dense: invalid head mode 3");
        if (md == 1 && r > dh) kerna_fatal("gdn_hybrid_i8_dense: rank r out of range (1..dh)");
        if (md == 2 && ((r & 1) || r < 2 || (r / 2) > dh))
            kerna_fatal("gdn_hybrid_i8_dense: mode 2 needs even r >= 2 with r/2 <= dh");
        Wt += kerna_hybrid_head_words(dh, md, r);
    }
    if (Hst->rows != 1 || Hst->cols != Wt)
        kerna_fatal("gdn_hybrid_i8_dense: state shape must be [1, Wt]");
    int nn = (int)dh * (int)dh;
    if (out->rows != H || out->cols != nn) kerna_fatal("gdn_hybrid_i8_dense: out must be [H, dh*dh]");
    KernaRbWs *ws = kerna_rb_ws();
    int hw = kerna_f16c_enabled();
    int off = 0;
    for (int h = 0; h < H; ++h) {
        int md = ((uint32_t)modes >> (2 * h)) & 3u;
        float *orow = out->d + (size_t)h * nn;
        const float *cell = Hst->d + off;
        if (md == 0) {
            int Wd = (nn + 3) / 4;
            uint32_t ww;
            memcpy(&ww, cell + Wd, 4);
            float s = kerna_f16_bits_to_f32_hw((uint16_t)(ww & 0xFFFFu), hw);
            kerna_rb_unpack_head_i8((const uint8_t *)cell, nn, s, orow);
        } else {
            int rr = (md == 1) ? r : r / 2;
            int nu = (int)dh * rr, nm = rr * (int)dh;
            int WU = (nu + 3) / 4, WM = (nm + 3) / 4;
            uint32_t ww;
            memcpy(&ww, cell + WU + WM, 4);
            float su = kerna_f16_bits_to_f32_hw((uint16_t)(ww & 0xFFFFu), hw);
            float sm = kerna_f16_bits_to_f32_hw((uint16_t)(ww >> 16), hw);
            kerna_rb_unpack_head_i8((const uint8_t *)cell, nu, su, ws->Udq);
            kerna_rb_unpack_head_i8((const uint8_t *)(cell + WU), nm, sm, ws->Mdq);
            kerna_rb_mgs_qr(ws->Udq, (int)dh, rr, ws->Qm, ws->Rm);
            for (int j = 0; j < rr; ++j)
                for (int l = 0; l < dh; ++l) {
                    float s = 0.0f;
                    for (int i = j; i < rr; ++i) s += ws->Rm[j * rr + i] * ws->Mdq[i * dh + l];
                    ws->Mcur[j * dh + l] = s;
                }
            for (int i = 0; i < dh; ++i)
                for (int l = 0; l < dh; ++l) {
                    float s = 0.0f;
                    for (int j = 0; j < rr; ++j) s += ws->Qm[i * rr + j] * ws->Mcur[j * dh + l];
                    orow[i * dh + l] = s;
                }
        }
        off += kerna_hybrid_head_words(dh, md, r);
    }
}

/* v1.13.0: truncated-SVD factorisation of one [dh x dh] dense state S into an
 * orthonormal U [dh x rr] and M [rr x dh] (best rank-rr Frobenius
 * approximation): f64 cyclic Jacobi eigendecomposition of G = S^T S, top-rr
 * singular triplets (u_j = S v_j / sigma_j, m_j = sigma_j v_j^T). */
static void kerna_hyb_trunc_svd(const float *S, int m, int rr, float *Uf, float *Mf) {
#pragma clang fp reassociate(off)

    double *a = (double *)malloc(sizeof(double) * (size_t)m * (size_t)m);
    double *v = (double *)malloc(sizeof(double) * (size_t)m * (size_t)m);
    double *ev = (double *)malloc(sizeof(double) * (size_t)m);
    if (!a || !v || !ev) kerna_fatal("gdn_hybrid_i8_from_dense: out of memory");
    for (int p = 0; p < m; ++p)
        for (int q = 0; q < m; ++q) {
            double s = 0.0;
            for (int i = 0; i < m; ++i) s += (double)S[i * m + p] * (double)S[i * m + q];
            a[p * m + q] = s;
        }
    for (int i = 0; i < m * m; ++i) v[i] = 0.0;
    for (int i = 0; i < m; ++i) v[i * m + i] = 1.0;
    double norm2 = 0.0;
    for (int i = 0; i < m * m; ++i) norm2 += a[i] * a[i];
    if (norm2 > 0.0) {
        for (int sweep = 0; sweep < 60; ++sweep) {
            double off = 0.0;
            for (int p = 0; p < m - 1; ++p)
                for (int q = p + 1; q < m; ++q) { double x = a[p * m + q]; off += x * x; }
            if (off <= 1e-30 * norm2) break;
            for (int p = 0; p < m - 1; ++p) {
                for (int q = p + 1; q < m; ++q) {
                    double apq = a[p * m + q];
                    if (apq == 0.0) continue;
                    double app = a[p * m + p], aqq = a[q * m + q];
                    double tau = (aqq - app) / (2.0 * apq);
                    double t = (tau >= 0.0 ? 1.0 : -1.0) / (fabs(tau) + sqrt(1.0 + tau * tau));
                    double c = 1.0 / sqrt(1.0 + t * t);
                    double s = t * c;
                    for (int k = 0; k < m; ++k) {
                        double akp = a[k * m + p], akq = a[k * m + q];
                        a[k * m + p] = c * akp - s * akq;
                        a[k * m + q] = s * akp + c * akq;
                    }
                    for (int k = 0; k < m; ++k) {
                        double apk = a[p * m + k], aqk = a[q * m + k];
                        a[p * m + k] = c * apk - s * aqk;
                        a[q * m + k] = s * apk + c * aqk;
                    }
                    for (int k = 0; k < m; ++k) {
                        double vkp = v[k * m + p], vkq = v[k * m + q];
                        v[k * m + p] = c * vkp - s * vkq;
                        v[k * m + q] = s * vkp + c * vkq;
                    }
                }
            }
        }
    }
    for (int i = 0; i < m; ++i) ev[i] = a[i * m + i];
    int idx[64];
    for (int i = 0; i < m; ++i) idx[i] = i;
    for (int i = 0; i < m - 1; ++i) {
        int best = i;
        for (int j = i + 1; j < m; ++j) if (ev[idx[j]] > ev[idx[best]]) best = j;
        int t = idx[i]; idx[i] = idx[best]; idx[best] = t;
    }
    for (int j = 0; j < rr; ++j) {
        int c = idx[j];
        double lam = ev[c];
        double sg = lam > 1e-24 ? sqrt(lam) : 0.0;
        for (int i = 0; i < m; ++i) Mf[j * m + i] = (float)(sg * v[i * m + c]);
        double inv = sg > 1e-12 ? 1.0 / sg : 0.0;
        for (int i = 0; i < m; ++i) {
            double s = 0.0;
            for (int l = 0; l < m; ++l) s += (double)S[i * m + l] * v[l * m + c];
            Uf[i * rr + j] = (float)(s * inv);
        }
    }
    free(a); free(v); free(ev);
}

/* v1.13.0: pack a dense f32 [H, dh*dh] GDN state into the per-head hybrid int8
 * word layout of gdn_step_hybrid_i8 (companion of gdn_hybrid_i8_dense): dense
 * heads use the kernel's per-head symmetric int8 rule; ReBasis heads are
 * factorised by truncated SVD to their effective rank (r or r/2) and the f32
 * factors are packed as the per-head int8 U / M codes + f16 scale word. */
static void kerna_gdn_hybrid_i8_from_dense(KernaCtx *ctx, KernaTensor *out,
                                           const KernaTensor *Sd, int32_t modes,
                                           int32_t r, int32_t dh, int32_t H) {
    (void)ctx;
    if (H < 1 || H > 16) kerna_fatal("gdn_hybrid_i8_from_dense: H out of range (1..16)");
    if (dh < 1 || dh > KERNA_RB_MAX_DH) kerna_fatal("gdn_hybrid_i8_from_dense: dh out of range (1..64)");
    if (r < 1 || r > KERNA_RB_MAX_R) kerna_fatal("gdn_hybrid_i8_from_dense: rank r out of range (1..64)");
    int Wt = 0;
    for (int h = 0; h < H; ++h) {
        int md = ((uint32_t)modes >> (2 * h)) & 3u;
        if (md == 3) kerna_fatal("gdn_hybrid_i8_from_dense: invalid head mode 3");
        if (md == 1 && r > dh) kerna_fatal("gdn_hybrid_i8_from_dense: rank r out of range (1..dh)");
        if (md == 2 && ((r & 1) || r < 2 || (r / 2) > dh))
            kerna_fatal("gdn_hybrid_i8_from_dense: mode 2 needs even r >= 2 with r/2 <= dh");
        Wt += kerna_hybrid_head_words(dh, md, r);
    }
    int nn = (int)dh * (int)dh;
    if (Sd->rows != H || Sd->cols != nn)
        kerna_fatal("gdn_hybrid_i8_from_dense: dense state must be [H, dh*dh]");
    if (out->rows != 1 || out->cols != Wt)
        kerna_fatal("gdn_hybrid_i8_from_dense: out must be [1, Wt]");
    static float Uf[64 * 64], Mf[64 * 64];
    int off = 0;
    for (int h = 0; h < H; ++h) {
        int md = ((uint32_t)modes >> (2 * h)) & 3u;
        float *cell = out->d + off;
        const float *Srow = Sd->d + (size_t)h * nn;
        if (md == 0) {
            int Wd = (nn + 3) / 4;
            uint16_t hb = kerna_rb_pack_head_i8(Srow, nn, (uint8_t *)cell, NULL);
            uint32_t w = (uint32_t)hb;
            memcpy(cell + Wd, &w, 4);
        } else {
            int rr = (md == 1) ? r : r / 2;
            int nu = (int)dh * rr, nm = rr * (int)dh;
            int WU = (nu + 3) / 4, WM = (nm + 3) / 4;
            kerna_hyb_trunc_svd(Srow, (int)dh, rr, Uf, Mf);
            uint16_t hu = kerna_rb_pack_head_i8(Uf, nu, (uint8_t *)cell, NULL);
            uint16_t hm = kerna_rb_pack_head_i8(Mf, nm, (uint8_t *)(cell + WU), NULL);
            uint32_t w = (uint32_t)hu | ((uint32_t)hm << 16);
            memcpy(cell + WU + WM, &w, 4);
        }
        off += kerna_hybrid_head_words(dh, md, r);
    }
}

/* Dense GDN scan with per-head symmetric int8 state storage (lab
 * `dense_int8` baseline): same math as gdn_scan; the [dh x dh] state of each
 * head is rounded to int8 (amax/127, f16 scale) after every token and read
 * back dequantized.  Sw [H, ceil(dh*dh/4)] words, sc [H, 1] low16 f16 scale. */
static void kerna_gdn_scan_i8(KernaCtx *ctx, KernaTensor *out,
                              const KernaTensor *q, const KernaTensor *k, const KernaTensor *v,
                              const KernaTensor *wb, const KernaTensor *wa,
                              KernaTensor *Sw, KernaTensor *sc) {
    (void)ctx;
    int T = q->rows, D = q->cols, H = wb->cols;
    if (T < 1) kerna_fatal("gdn_scan_i8: empty sequence");
    if (H < 1 || D % H != 0) kerna_fatal("gdn_scan_i8: q width must be divisible by head count");
    int dh = D / H;
    if (dh < 1 || dh > KERNA_RB_MAX_DH) kerna_fatal("gdn_scan_i8: head dim out of range (1..64)");
    int nn = dh * dh;
    int W = (nn + 3) / 4;
    if (Sw->rows != H || Sw->cols != W || sc->rows != H || sc->cols != 1)
        kerna_fatal("gdn_scan_i8: state shapes must be Sw [H, ceil(dh*dh/4)], sc [H, 1]");
    for (int h = 0; h < H; ++h) {
        uint8_t *cw = (uint8_t *)(Sw->d + (size_t)h * W);
        float *scw = &sc->d[h];
        for (int t = 0; t < T; ++t) {
            const float *qr = q->d + (size_t)t * D + (size_t)h * dh;
            const float *kr = k->d + (size_t)t * D + (size_t)h * dh;
            const float *vr = v->d + (size_t)t * D + (size_t)h * dh;
            float *orow = out->d + (size_t)t * D + (size_t)h * dh;
            kerna_gdn_dense_head_i8_step(qr, kr, vr, wb->d[(size_t)t * H + h],
                                         wa->d[(size_t)t * H + h], cw, scw, dh, orow);
        }
    }
}

/* Dense f32 final state of gdn_scan: [H, dh*dh] (row h: S[i*dh + j] after the
 * last token of the sequence; zero-initialized state). */
static void kerna_gdn_final_state(KernaCtx *ctx, KernaTensor *out,
                                  const KernaTensor *q, const KernaTensor *k, const KernaTensor *v,
                                  const KernaTensor *wb, const KernaTensor *wa) {
    (void)ctx;
    int T = q->rows, D = q->cols, H = wb->cols;
    if (T < 1) kerna_fatal("gdn_final_state: empty sequence");
    if (H < 1 || D % H != 0) kerna_fatal("gdn_final_state: q width must be divisible by head count");
    int dh = D / H;
    if (dh < 1 || dh > KERNA_RB_MAX_DH) kerna_fatal("gdn_final_state: head dim out of range (1..64)");
    int nn = dh * dh;
    if (out->rows != H || out->cols != nn) kerna_fatal("gdn_final_state: out must be [H, dh*dh]");
    KernaRbWs *ws = kerna_rb_ws();
    float *S = ws->Udq;
    float *orow = ws->o;
    for (int h = 0; h < H; ++h) {
        for (int i = 0; i < nn; ++i) S[i] = 0.0f;
        for (int t = 0; t < T; ++t) {
            const float *qr = q->d + (size_t)t * D + (size_t)h * dh;
            const float *kr = k->d + (size_t)t * D + (size_t)h * dh;
            const float *vr = v->d + (size_t)t * D + (size_t)h * dh;
            float beta = kerna_sigmoidf(wb->d[(size_t)t * H + h]);
            float alpha = kerna_sigmoidf(wa->d[(size_t)t * H + h]);
            kerna_gdn_tree_step_scalar(S, qr, kr, vr, beta, alpha, orow, dh);
        }
        memcpy(out->d + (size_t)h * nn, S, sizeof(float) * (size_t)nn);
    }
}

/* Materialize the int8 ReBasis factor state exactly as the next
 * gdn_step_rebasis_i8 call would load it: dequantize, then (rc = min(pos,r),
 * here pos >= r assumed -> always) MGS QR re-orthonormalize U with R absorbed
 * into M.  Returns [H, dh*r + r*dh]: per head, U [dh x r] row-major followed
 * by M [r x dh] row-major. */
static void kerna_gdn_rebasis_i8_unpack(KernaCtx *ctx, KernaTensor *out,
                                        const KernaTensor *Uw, const KernaTensor *Mw,
                                        const KernaTensor *sc, int32_t r, int32_t dh) {
    (void)ctx;
    int H = Uw->rows;
    if (dh < 1 || dh > KERNA_RB_MAX_DH || r < 1 || r > dh)
        kerna_fatal("gdn_rebasis_i8_unpack: requires 1 <= r <= dh <= 64");
    int nu = (int)dh * (int)r, nm = (int)r * (int)dh;
    int WU = (nu + 3) / 4, WM = (nm + 3) / 4;
    if (Uw->cols != WU || Mw->rows != H || Mw->cols != WM || sc->rows != H || sc->cols != 1)
        kerna_fatal("gdn_rebasis_i8_unpack: state shapes must be Uw [H, ceil(dh*r/4)], Mw [H, ceil(r*dh/4)], sc [H, 1]");
    if (out->rows != H || out->cols != nu + nm)
        kerna_fatal("gdn_rebasis_i8_unpack: out must be [H, dh*r + r*dh]");
    KernaRbWs *ws = kerna_rb_ws();
    int hw = kerna_f16c_enabled();
    for (int h = 0; h < H; ++h) {
        uint32_t w;
        memcpy(&w, &sc->d[h], sizeof(w));
        float su = kerna_f16_bits_to_f32_hw((uint16_t)(w & 0xFFFFu), hw);
        float sm = kerna_f16_bits_to_f32_hw((uint16_t)(w >> 16), hw);
        kerna_rb_unpack_head_i8((const uint8_t *)(Uw->d + (size_t)h * WU), nu, su, ws->Udq);
        kerna_rb_unpack_head_i8((const uint8_t *)(Mw->d + (size_t)h * WM), nm, sm, ws->Mdq);
        kerna_rb_mgs_qr(ws->Udq, (int)dh, (int)r, ws->Qm, ws->Rm);
        for (int j = 0; j < r; ++j)
            for (int l = 0; l < dh; ++l) {
                float s = 0.0f;
                for (int i = j; i < r; ++i) s += ws->Rm[j * r + i] * ws->Mdq[i * dh + l];
                ws->Mcur[j * dh + l] = s;
            }
        float *orow = out->d + (size_t)h * (size_t)(nu + nm);
        memcpy(orow, ws->Qm, sizeof(float) * (size_t)nu);
        memcpy(orow + nu, ws->Mcur, sizeof(float) * (size_t)nm);
    }
}

/* Dequantize the dense int8 state of gdn_scan_i8 -> [H, dh*dh] f32. */
static void kerna_gdn_dense_i8_unpack(KernaCtx *ctx, KernaTensor *out,
                                      const KernaTensor *Sw, const KernaTensor *sc, int32_t dh) {
    (void)ctx;
    int H = Sw->rows;
    if (dh < 1 || dh > KERNA_RB_MAX_DH) kerna_fatal("gdn_dense_i8_unpack: dh out of range (1..64)");
    int nn = (int)dh * (int)dh;
    int W = (nn + 3) / 4;
    if (Sw->cols != W) kerna_fatal("gdn_dense_i8_unpack: Sw must be [H, ceil(dh*dh/4)]");
    if (sc->rows != H || sc->cols != 1) kerna_fatal("gdn_dense_i8_unpack: sc must be [H, 1]");
    if (out->rows != H || out->cols != nn) kerna_fatal("gdn_dense_i8_unpack: out must be [H, dh*dh]");
    int hw = kerna_f16c_enabled();
    for (int h = 0; h < H; ++h) {
        uint32_t w;
        memcpy(&w, &sc->d[h], sizeof(w));
        float s = kerna_f16_bits_to_f32_hw((uint16_t)(w & 0xFFFFu), hw);
        kerna_rb_unpack_head_i8((const uint8_t *)(Sw->d + (size_t)h * W), nn, s,
                                out->d + (size_t)h * (size_t)nn);
    }
}


/* ========================================================================= */
/* v1.15.0: KVarN — tile variance-normalized asymmetric KV decode            */
/* ========================================================================= */
/*
 * flash_attn_decode_kvarn(q_t, k_t, v_t, kcache, vcache, kaux, vaux,
 *                         kstage, vstage, pos
 *                         [, period [, scale [, hq [, tile [, k_bits [, v_bits
 *                         [, rotate]]]]]]]])
 *
 * Clean-room C11 implementation of the KVarN principle (Huawei CSL, KVarN:
 * "Variance-Normalized KV-Cache Quantization Mitigates Error Accumulation in
 * Reasoning Tasks", arXiv:2606.03458; preset kvarn_k4v2_g128 = 4-bit keys /
 * 2-bit values on 128-token tiles).  Same streaming single-token decode
 * contract as flash_attn_decode_gala_pc4 (RoPE on q/k, causal score over
 * 0..pos, softmax, value accumulation) with a new cache format:
 *
 * 1. Hadamard rotation (incoherence) along the channel dimension, per head,
 *    applied ONCE to the post-RoPE keys and to the values: H is the
 *    orthonormal Walsh-Hadamard matrix (1/sqrt(DH) * FWHT) for power-of-two
 *    DH >= 2 (identity for other DH, or when the optional literal
 *    rotate=0 is passed — an ablation switch, default 1).  Decode rotates q
 *    by the same H (so q' . k' = q . k exactly) and rotates the accumulated
 *    value output back.
 * 2. Tile variance normalization (VarN, log-domain alternating dual scaling,
 *    KERNA_KVARN_VARN_ITERS iterations, clamps [-0.3, 10] on the log scales,
 *    per-axis variance clamped to [1e-8, 1e8], best-imbalance snapshot kept):
 *    for a tile of R tokens x C channels it balances per-channel and
 *    per-token standard deviations, C = T / Sc[channel] / Sr[token].
 * 3. Asymmetric round-to-nearest low-bit codes:
 *      keys   (KIVI geometry)  per CHANNEL over the tile's rows, k_bits
 *      values (KIVI geometry)  per TOKEN   over the channels,   v_bits
 *    The two VarN scales are folded into the RTN metadata where possible:
 *      K_dq[r][d] = kr[r] * (ks[d] * code[r][d] + kz[d])
 *          ks,kz already absorb Sc (one f16 scale + f16 zero per channel
 *          per tile); kr = round_f16(Sr[r]) is one residual f16 per token.
 *      V_dq[r][d] = vc[d] * (vs[r] * code[r][d] + vz[r])
 *          vs,vz absorb Sr (one f16 scale + f16 zero per token per tile);
 *          vc = round_f16(Sc[d]) is one residual f16 per channel.
 *    Codes are computed against the f16-rounded stored metadata (identical to
 *    pc4's convention), so the stored metadata is exactly what the decoder
 *    multiplies.
 *
 * Layout (f32 tensors; codes little-endian packed: 8-bit 1/byte, 4-bit 2/byte
 * low nibble first, 2-bit 4/byte low bits first; channel d of kv head hk is
 * code index hk*DH + d):
 *   kcache : [CAP, DKV*k_bits/32] words   (packed K codes)
 *   vcache : [CAP, DKV*v_bits/32] words   (packed V codes)
 *   kaux   : [ceil(CAP/tile), HKV*(DH + ceil(tile/2))] words, per kv head:
 *            DH words  low16 = ks f16, high16 = kz f16   (per channel)
 *            ceil(tile/2) words  two kr f16 per word     (per token)
 *   vaux   : [ceil(CAP/tile), HKV*(tile + ceil(DH/2))] words, per kv head:
 *            tile words  low16 = vs f16, high16 = vz f16 (per token)
 *            ceil(DH/2) words  two vc f16 per word       (per channel)
 *   kstage : [tile, DKV] f32  exact in-flight Hadamard-rotated post-RoPE keys
 *   vstage : [tile, DKV] f32  exact in-flight Hadamard-rotated values
 *
 * Tail rule: a tile is quantized when its last row arrives (pos % tile ==
 * tile - 1) OR when the cache is full (pos == CAP - 1) — the final partial
 * tile is then quantized as a tile of its true row count (nrow = pos % tile
 * + 1), never padded.  Rows of the still-open tile are decoded exactly from
 * the stage buffers.
 *
 * Fused in-place decode (no per-row dequantization buffer):
 *   score_j = kr[j] * ( sum_d (q'[d]*ks[d]) * code_j[d] + sum_d q'[d]*kz[d] )
 *   out'[d] = sum_g vc[d] * ( sum_{j in g} (e_j*vs[j]) * code_j[d]
 *                             + sum_{j in g} e_j*vz[j] )
 *
 * Head dims: DH multiple of 16 -> AVX-512 16-dim chunks; DH == 8 -> 256-bit
 * path; every other head dim -> scalar.  Inference-only (no @grad rule).
 */

#define KERNA_KVARN_VARN_ITERS 4

static inline void kerna_kvarn_put(uint8_t *codes, int bits, int d, int c) {
    if (bits == 8) {
        codes[d] = (uint8_t)(c & 0xFF);
    } else if (bits == 4) {
        uint8_t *p = codes + (d >> 1);
        if ((d & 1) == 0) *p = (uint8_t)((*p & 0xF0u) | (uint8_t)(c & 0x0F));
        else *p = (uint8_t)((*p & 0x0Fu) | (uint8_t)((c & 0x0F) << 4));
    } else { /* 2-bit: 4 codes per byte, low bits first */
        uint8_t *p = codes + (d >> 2);
        int sh = (d & 3) * 2;
        *p = (uint8_t)((*p & (uint8_t)~(3u << sh)) | (uint8_t)((c & 3) << sh));
    }
}

static inline int kerna_kvarn_get(const uint8_t *codes, int bits, int d) {
    if (bits == 8) return (int)codes[d];
    if (bits == 4) {
        uint8_t b = codes[d >> 1];
        return (d & 1) ? (int)(b >> 4) : (int)(b & 0x0F);
    }
    return (int)((codes[d >> 2] >> ((d & 3) * 2)) & 3);
}

/* orthonormal Walsh-Hadamard transform in place (n a power of two) */
static void kerna_kvarn_fwht(float *v, int n) {
    for (int len = 1; len < n; len <<= 1) {
        for (int i = 0; i < n; i += (len << 1)) {
            for (int j = 0; j < len; ++j) {
                float a = v[i + j], b = v[i + j + len];
                v[i + j] = a + b;
                v[i + j + len] = a - b;
            }
        }
    }
    float inv = 1.0f / sqrtf((float)n);
    for (int i = 0; i < n; ++i) v[i] *= inv;
}

/* column (per-channel, across rows) population variances of T*ec[c]*er[r] */
static void kerna_kvarn_var_col(const float *T, int R, int C, const float *ec,
                                const float *er, float *vcol) {
    for (int c = 0; c < C; ++c) {
        double mean = 0.0;
        for (int r = 0; r < R; ++r)
            mean += (double)T[(size_t)r * C + c] * (double)ec[c] * (double)er[r];
        mean /= (double)R;
        double var = 0.0;
        for (int r = 0; r < R; ++r) {
            double x = (double)T[(size_t)r * C + c] * (double)ec[c] * (double)er[r] - mean;
            var += x * x;
        }
        vcol[c] = (float)(var / (double)R);
    }
}

/* row (per-token, across channels) population variances of T*ec[c]*er[r] */
static void kerna_kvarn_var_row(const float *T, int R, int C, const float *ec,
                                const float *er, float *vrow) {
    for (int r = 0; r < R; ++r) {
        double mean = 0.0;
        for (int c = 0; c < C; ++c)
            mean += (double)T[(size_t)r * C + c] * (double)ec[c] * (double)er[r];
        mean /= (double)C;
        double var = 0.0;
        for (int c = 0; c < C; ++c) {
            double x = (double)T[(size_t)r * C + c] * (double)ec[c] * (double)er[r] - mean;
            var += x * x;
        }
        vrow[r] = (float)(var / (double)C);
    }
}

static double kerna_kvarn_imbalance(const float *vcol, int C, const float *vrow, int R) {
    double cmin = 1.0e300, cmax = 0.0, rmin = 1.0e300, rmax = 0.0;
    for (int c = 0; c < C; ++c) {
        double x = (double)vcol[c];
        if (x < cmin) cmin = x;
        if (x > cmax) cmax = x;
    }
    for (int r = 0; r < R; ++r) {
        double x = (double)vrow[r];
        if (x < rmin) rmin = x;
        if (x > rmax) rmax = x;
    }
    if (!(cmin > 1.0e-8)) cmin = 1.0e-8;
    if (!(rmin > 1.0e-8)) rmin = 1.0e-8;
    return cmax / cmin + rmax / rmin;
}

/* VarN: alternating log-domain variance normalization (best snapshot kept).
 * Outputs the inverse scales ec[c] = 1/Sc[c] -> written to ScB (as 1/Sc)
 * ... the caller needs Sc and Sr (the multipliers), so ScB/SrB store exp(L)
 * directly.  The log-domain recurrence (Lc, Lr, log/exp, clamps) runs in
 * double and only its exp(-L) multipliers are rounded to f32, so the
 * quantizer's discrete choices are stable w.r.t. the floor/fast-math codegen. */
static void kerna_kvarn_varn(const float *T, int R, int C, int iters,
                             float *ScB, float *SrB, double *Lc, double *Lr,
                             float *vcol, float *vrow, float *ec, float *er) {
    for (int c = 0; c < C; ++c) { Lc[c] = 0.0; ScB[c] = 1.0f; ec[c] = 1.0f; }
    for (int r = 0; r < R; ++r) { Lr[r] = 0.0; SrB[r] = 1.0f; er[r] = 1.0f; }
    kerna_kvarn_var_col(T, R, C, ec, er, vcol);
    kerna_kvarn_var_row(T, R, C, ec, er, vrow);
    double best = kerna_kvarn_imbalance(vcol, C, vrow, R);
    for (int it = 0; it < iters; ++it) {
        for (int c = 0; c < C; ++c) {
            double v = (double)vcol[c];
            if (!(v > 1.0e-8)) v = 1.0e-8;
            if (v > 1.0e8) v = 1.0e8;
            double ln = Lc[c] + 0.5 * log(v);
            if (ln < -0.3) ln = -0.3;
            if (ln > 10.0) ln = 10.0;
            Lc[c] = ln;
            ec[c] = (float)exp(-ln);
        }
        kerna_kvarn_var_row(T, R, C, ec, er, vrow);
        for (int r = 0; r < R; ++r) {
            double v = (double)vrow[r];
            if (!(v > 1.0e-8)) v = 1.0e-8;
            if (v > 1.0e8) v = 1.0e8;
            double ln = Lr[r] + 0.5 * log(v);
            if (ln < -0.3) ln = -0.3;
            if (ln > 10.0) ln = 10.0;
            Lr[r] = ln;
            er[r] = (float)exp(-ln);
        }
        kerna_kvarn_var_col(T, R, C, ec, er, vcol);
        kerna_kvarn_var_row(T, R, C, ec, er, vrow);
        double cur = kerna_kvarn_imbalance(vcol, C, vrow, R);
        if (cur <= best) {
            best = cur;
            for (int c = 0; c < C; ++c) ScB[c] = ec[c];
            for (int r = 0; r < R; ++r) SrB[r] = er[r];
        }
    }
}

/* Quantize one KV head's K tile (rotated keys in kstage rows [0, nrow)) into
 * per-channel asymmetric kb-bit codes + kaux row gi. */
static void kerna_kvarn_quant_k(const KernaTensor *kstage,
                                KernaTensor *kcache, KernaTensor *kaux,
                                int gi, int nrow, int G, int DKV, int DH, int hk,
                                int RWK, int RKA, int kb, int maxkb, int nkrw,
                                float *Tmat, double *Lc, double *Lr, float *Sc, float *Sr,
                                float *vcol, float *vrow, float *ec, float *er, float *krf) {
    int hw = kerna_f16c_enabled();
    for (int r = 0; r < nrow; ++r)
        for (int d = 0; d < DH; ++d)
            Tmat[(size_t)r * DH + d] = kstage->d[(size_t)r * DKV + (size_t)hk * DH + d];
    kerna_kvarn_varn(Tmat, nrow, DH, KERNA_KVARN_VARN_ITERS, Sc, Sr, Lc, Lr, vcol, vrow, ec, er);
    int kw_w = DH + nkrw;
    float *kw = kaux->d + (size_t)gi * RKA + (size_t)hk * kw_w;
    float *krw = kw + DH;
    for (int r = 0; r < nrow; ++r) krf[r] = kerna_pc4_f16_round(Sr[r], hw);
    for (int k = 0; k < nkrw; ++k) {
        uint16_t lo = (2 * k < nrow) ? kerna_f32_to_f16_bits_hw(krf[2 * k], hw) : (uint16_t)0;
        uint16_t hi = (2 * k + 1 < nrow) ? kerna_f32_to_f16_bits_hw(krf[2 * k + 1], hw) : (uint16_t)0;
        uint32_t w = (uint32_t)lo | ((uint32_t)hi << 16);
        memcpy(&krw[k], &w, sizeof(w));
    }
    for (int d = 0; d < DH; ++d) {
        float mn = 0.0f, mx = 0.0f;
        for (int r = 0; r < nrow; ++r) {
            float x = (krf[r] != 0.0f) ? Tmat[(size_t)r * DH + d] / krf[r] : 0.0f;
            if (r == 0 || x < mn) mn = x;
            if (r == 0 || x > mx) mx = x;
        }
        float sk = (mx - mn) / (float)maxkb;
        if (!(sk > 0.0f)) sk = 0.0f;
        float ks = kerna_pc4_f16_round(sk, hw);
        float kz = kerna_pc4_f16_round(mn, hw);
        uint32_t w = (uint32_t)kerna_f32_to_f16_bits_hw(ks, hw) |
                     ((uint32_t)kerna_f32_to_f16_bits_hw(kz, hw) << 16);
        memcpy(&kw[d], &w, sizeof(w));
        float invks = (ks > 0.0f) ? (1.0f / ks) : 0.0f;
        for (int r = 0; r < nrow; ++r) {
            int c = 0;
            if (ks > 0.0f) {
                float x = (krf[r] != 0.0f) ? Tmat[(size_t)r * DH + d] / krf[r] : 0.0f;
                c = kerna_kaxis_round_aff((x - kz) * invks, maxkb);
            }
            uint8_t *row = (uint8_t *)(kcache->d + (size_t)(gi * G + r) * RWK) +
                           (size_t)(hk * DH * kb) / 8;
            kerna_kvarn_put(row, kb, d, c);
        }
    }
}

/* Quantize one KV head's V tile (rotated values in vstage rows [0, nrow)) into
 * per-token asymmetric vb-bit codes + vaux row gi. */
static void kerna_kvarn_quant_v(const KernaTensor *vstage,
                                KernaTensor *vcache, KernaTensor *vaux,
                                int gi, int nrow, int G, int DKV, int DH, int hk,
                                int RWV, int RVA, int vb, int maxvb, int nvcw,
                                float *Tmat, double *Lc, double *Lr, float *Sc, float *Sr,
                                float *vcol, float *vrow, float *ec, float *er, float *vcf) {
    int hw = kerna_f16c_enabled();
    for (int r = 0; r < nrow; ++r)
        for (int d = 0; d < DH; ++d)
            Tmat[(size_t)r * DH + d] = vstage->d[(size_t)r * DKV + (size_t)hk * DH + d];
    kerna_kvarn_varn(Tmat, nrow, DH, KERNA_KVARN_VARN_ITERS, Sc, Sr, Lc, Lr, vcol, vrow, ec, er);
    int vw_w = G + nvcw;
    float *vw = vaux->d + (size_t)gi * RVA + (size_t)hk * vw_w;
    float *vcw = vw + G;
    for (int d = 0; d < DH; ++d) vcf[d] = kerna_pc4_f16_round(Sc[d], hw);
    for (int k = 0; k < nvcw; ++k) {
        uint16_t lo = kerna_f32_to_f16_bits_hw(vcf[2 * k], hw);
        uint16_t hi = (2 * k + 1 < DH) ? kerna_f32_to_f16_bits_hw(vcf[2 * k + 1], hw) : (uint16_t)0;
        uint32_t w = (uint32_t)lo | ((uint32_t)hi << 16);
        memcpy(&vcw[k], &w, sizeof(w));
    }
    for (int r = 0; r < nrow; ++r) {
        float mn = 0.0f, mx = 0.0f;
        for (int d = 0; d < DH; ++d) {
            float x = (vcf[d] != 0.0f) ? Tmat[(size_t)r * DH + d] / vcf[d] : 0.0f;
            if (d == 0 || x < mn) mn = x;
            if (d == 0 || x > mx) mx = x;
        }
        float sv = (mx - mn) / (float)maxvb;
        if (!(sv > 0.0f)) sv = 0.0f;
        float vsf = kerna_pc4_f16_round(sv, hw);
        float vzf = kerna_pc4_f16_round(mn, hw);
        uint32_t w = (uint32_t)kerna_f32_to_f16_bits_hw(vsf, hw) |
                     ((uint32_t)kerna_f32_to_f16_bits_hw(vzf, hw) << 16);
        memcpy(&vw[r], &w, sizeof(w));
        float invvs = (vsf > 0.0f) ? (1.0f / vsf) : 0.0f;
        uint8_t *row = (uint8_t *)(vcache->d + (size_t)(gi * G + r) * RWV) +
                       (size_t)(hk * DH * vb) / 8;
        for (int d = 0; d < DH; ++d) {
            int c = 0;
            if (vsf > 0.0f) {
                float x = (vcf[d] != 0.0f) ? Tmat[(size_t)r * DH + d] / vcf[d] : 0.0f;
                c = kerna_kaxis_round_aff((x - vzf) * invvs, maxvb);
            }
            kerna_kvarn_put(row, vb, d, c);
        }
    }
}

#if KERNA_HAS_AVX512
/* unpack 16 unsigned codes (bits = 2, 4 or 8) into 16 bytes */
static inline __m128i kerna_kvarn_unpack16(const uint8_t *p, int bits) {
    if (bits == 8) return _mm_loadu_si128((const __m128i *)(const void *)p);
    if (bits == 4) return kerna_i4_unpack16_u(p);
    uint32_t w;
    memcpy(&w, p, 4);
    __m128i x = _mm_cvtsi32_si128((int)w);
    __m128i m = _mm_set1_epi8(3);
    __m128i a = _mm_and_si128(x, m);
    __m128i b = _mm_and_si128(_mm_srli_epi16(x, 2), m);
    __m128i c = _mm_and_si128(_mm_srli_epi16(x, 4), m);
    __m128i d = _mm_and_si128(_mm_srli_epi16(x, 6), m);
    __m128i ab = _mm_unpacklo_epi8(a, b);
    __m128i cd = _mm_unpacklo_epi8(c, d);
    return _mm_unpacklo_epi16(ab, cd);
}

/* unpack 8 unsigned codes (bits = 2, 4 or 8) into the low 8 bytes */
static inline __m128i kerna_kvarn_unpack8(const uint8_t *p, int bits) {
    if (bits == 8) return _mm_loadl_epi64((const __m128i *)(const void *)p);
    if (bits == 4) return kerna_pc4_unpack8_u(p);
    uint16_t w16;
    memcpy(&w16, p, 2);
    __m128i x = _mm_cvtsi32_si128((int)w16);
    __m128i m = _mm_set1_epi8(3);
    __m128i a = _mm_and_si128(x, m);
    __m128i b = _mm_and_si128(_mm_srli_epi16(x, 2), m);
    __m128i c = _mm_and_si128(_mm_srli_epi16(x, 4), m);
    __m128i d = _mm_and_si128(_mm_srli_epi16(x, 6), m);
    __m128i ab = _mm_unpacklo_epi8(a, b);
    __m128i cd = _mm_unpacklo_epi8(c, d);
    return _mm_unpacklo_epi16(ab, cd);
}

static inline float kerna_kvarn_dot16_avx512(const uint8_t *codes, int bits,
                                             const float *qs, int d0) {
    __m128i b = kerna_kvarn_unpack16(codes + ((size_t)d0 * bits) / 8, bits);
    __m512 vf = _mm512_cvtepu8_epi32(b);
    __m512 p = _mm512_mul_ps(_mm512_cvtepi32_ps(vf), _mm512_loadu_ps(qs + d0));
    return _mm512_reduce_add_ps(p);
}

static inline float kerna_kvarn_dot8_avx512(const uint8_t *codes, int bits, const float *qs) {
    __m128i b = kerna_kvarn_unpack8(codes, bits);
    __m256 vf = _mm256_cvtepu8_epi32(b);
    __m256 p = _mm256_mul_ps(_mm256_cvtepi32_ps(vf), _mm256_loadu_ps(qs));
    __m128 s4 = _mm_add_ps(_mm256_castps256_ps128(p), _mm256_extractf128_ps(p, 1));
    s4 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
    s4 = _mm_add_ss(s4, _mm_shuffle_ps(s4, s4, 1));
    return _mm_cvtss_f32(s4);
}
#endif

static void kerna_flash_attn_decode_kvarn(KernaCtx *ctx, KernaTensor *out,
                                          const KernaTensor *q, const KernaTensor *k,
                                          const KernaTensor *v,
                                          KernaTensor *kcache, KernaTensor *vcache,
                                          KernaTensor *kaux, KernaTensor *vaux,
                                          KernaTensor *kstage, KernaTensor *vstage,
                                          int32_t pos, int32_t period, float scale,
                                          int32_t hq, int32_t tile,
                                          int32_t k_bits, int32_t v_bits,
                                          int32_t rotate) {
    (void)ctx;
    int DQ = q->cols;
    int HQ = hq > 0 ? (int)hq : 1;
    if (HQ < 1 || DQ % HQ != 0 || (DQ & 1) != 0)
        kerna_fatal("flash_attn_decode_kvarn: invalid query shape / head count");
    int DH = DQ / HQ;
    int DKV = k->cols;
    int CAP = kcache->rows;
    if (q->rows != 1 || k->rows != 1 || v->rows != 1 || v->cols != DKV ||
        vcache->rows != CAP || (DH & 1) != 0 || DKV % DH != 0)
        kerna_fatal("flash_attn_decode_kvarn: invalid shapes");
    int HKV = DKV / DH;
    if (HKV < 1 || HQ % HKV != 0)
        kerna_fatal("flash_attn_decode_kvarn: query head count must be a multiple of kv head count");
    int G = (int)tile;
    if (G < 1) kerna_fatal("flash_attn_decode_kvarn: tile must be >= 1");
    if (G > CAP) kerna_fatal("flash_attn_decode_kvarn: tile exceeds the cache capacity");
    int kb = (int)k_bits, vb = (int)v_bits;
    if (!(kb == 2 || kb == 4 || kb == 8) || !(vb == 2 || vb == 4 || vb == 8))
        kerna_fatal("flash_attn_decode_kvarn: k_bits / v_bits must be 2, 4 or 8");
    if (((DH * kb) & 7) != 0 || ((DKV * kb) & 31) != 0 ||
        ((DH * vb) & 7) != 0 || ((DKV * vb) & 31) != 0)
        kerna_fatal("flash_attn_decode_kvarn: bit packing requires dh*bits and Dkv*bits "
                    "byte/f32-word aligned");
    int RWK = DKV * kb / 32;
    int RWV = DKV * vb / 32;
    if (kcache->cols != RWK || vcache->cols != RWV)
        kerna_fatal("flash_attn_decode_kvarn: cache width must be K: Dkv*k_bits/32 words, "
                    "V: Dkv*v_bits/32 words");
    int nkrw = (G + 1) / 2, nvcw = (DH + 1) / 2;
    int RKA = HKV * (DH + nkrw);
    int RVA = HKV * (G + nvcw);
    int groups = (CAP + G - 1) / G;
    if (kaux->rows < groups || kaux->cols != RKA)
        kerna_fatal("flash_attn_decode_kvarn: kaux must be [ceil(CAP/tile), "
                    "Hkv*(dh + ceil(tile/2))]");
    if (vaux->rows < groups || vaux->cols != RVA)
        kerna_fatal("flash_attn_decode_kvarn: vaux must be [ceil(CAP/tile), "
                    "Hkv*(tile + ceil(dh/2))]");
    if (kstage->rows < G || kstage->cols != DKV || vstage->rows < G || vstage->cols != DKV)
        kerna_fatal("flash_attn_decode_kvarn: kstage/vstage must be [tile, Dkv]");
    int HG = HQ / HKV;
    if (pos < 0 || pos >= CAP) kerna_fatal("flash_attn_decode_kvarn: pos out of cache range");
    if (period <= 0) period = CAP;
    if (!(scale > 0.0f)) scale = 1.0f / sqrtf((float)DH);
    int L = (int)pos + 1;
    int hw = kerna_f16c_enabled();
    int use_avx = KERNA_HAS_AVX512 && kerna_simd_enabled();
    int had = (rotate != 0) && (DH >= 2) && ((DH & (DH - 1)) == 0);
    int chunk16 = (DH % 16) == 0;
    int maxkb = (1 << kb) - 1, maxvb = (1 << vb) - 1;

    /* scratch (in floats): Lc[DH] Lr[G] as doubles first (2*(DH+G) floats) |
     * scores[L] | qrot[HQ*DH] | krot[HKV*DH] | Tmat[G*DH] |
     * Sc[DH] Sr[G] vcol[DH] vrow[G] ec[DH] er[G] krf[G] vcf[DH] vs[DH] vz[DH] */
    size_t off = KERNA_FA_ALIGN16((size_t)L);
    size_t n_q = (size_t)HQ * DH, n_k = (size_t)HKV * DH;
    size_t nd_f = 2 * ((size_t)DH + (size_t)G);
    float *scr0 = kerna_v9_reserve(nd_f + off + n_q + n_k + (size_t)G * DH +
                                       7 * (size_t)DH + 5 * (size_t)G + 16,
                                   "could not allocate kvarn decode scratch");
    double *Lc = (double *)(void *)scr0;
    double *Lr = Lc + DH;
    float *scr = scr0 + nd_f;
    float *scores = scr;
    float *qrot = scr + off;
    float *krot = qrot + n_q;
    float *Tmat = krot + n_k;
    float *Sc = Tmat + (size_t)G * DH;
    float *Sr = Sc + DH;
    float *vcol = Sr + G;
    float *vrow = vcol + DH;
    float *ec = vrow + G;
    float *er = ec + DH;
    float *krf = er + G;
    float *vcf = krf + G;
    float *vs = vcf + DH;
    float *vz = vs + DH;

    /* ---- RoPE on q and k (+ Hadamard rotation), stage exact tile rows ---- */
    KernaRopeCache *tab = kerna_rope_get_table(period, DH);
    int ppos = (int)pos % period;
    const float *cf = tab->fc + (size_t)ppos * DH;
    const float *sf = tab->fs + (size_t)ppos * DH;
    for (int h = 0; h < HQ; ++h) {
        const float *xr = q->d + (size_t)h * DH;
        float *yr = qrot + (size_t)h * DH;
        for (int kk = 0; kk < DH; kk += 2) {
            float x0 = xr[kk], x1 = xr[kk + 1];
            yr[kk] = x0 * cf[kk] + x1 * sf[kk];
            yr[kk + 1] = x0 * cf[kk + 1] + x1 * sf[kk + 1];
        }
        if (had) kerna_kvarn_fwht(yr, DH);
    }
    for (int h = 0; h < HKV; ++h) {
        const float *xr = k->d + (size_t)h * DH;
        float *yr = krot + (size_t)h * DH;
        for (int kk = 0; kk < DH; kk += 2) {
            float x0 = xr[kk], x1 = xr[kk + 1];
            yr[kk] = x0 * cf[kk] + x1 * sf[kk];
            yr[kk + 1] = x0 * cf[kk + 1] + x1 * sf[kk + 1];
        }
        if (had) kerna_kvarn_fwht(yr, DH);
    }
    int gi = (int)pos / G;
    int rp = (int)pos - gi * G;
    {
        float *ksrow = kstage->d + (size_t)rp * DKV;
        for (int h = 0; h < HKV; ++h)
            for (int d = 0; d < DH; ++d)
                ksrow[(size_t)h * DH + d] = krot[(size_t)h * DH + d];
        float *vsrow = vstage->d + (size_t)rp * DKV;
        for (int h = 0; h < HKV; ++h) {
            const float *xr = v->d + (size_t)h * DH;
            float *yr = vsrow + (size_t)h * DH;
            for (int d = 0; d < DH; ++d) yr[d] = xr[d];
            if (had) kerna_kvarn_fwht(yr, DH);
        }
    }
    int qgroups = gi;
    int qrows = gi * G;
    if ((rp + 1 == G) || ((int)pos == CAP - 1)) {
        int nrow = rp + 1;
        for (int hk = 0; hk < HKV; ++hk) {
            kerna_kvarn_quant_k(kstage, kcache, kaux, gi, nrow, G, DKV, DH, hk,
                                RWK, RKA, kb, maxkb, nkrw, Tmat, Lc, Lr, Sc, Sr,
                                vcol, vrow, ec, er, krf);
            kerna_kvarn_quant_v(vstage, vcache, vaux, gi, nrow, G, DKV, DH, hk,
                                RWV, RVA, vb, maxvb, nvcw, Tmat, Lc, Lr, Sc, Sr,
                                vcol, vrow, ec, er, vcf);
        }
        qgroups = gi + 1;
        qrows = L;
    }

    for (int h = 0; h < HQ; ++h) {
        int hk = h / HG;
        const float *qh = qrot + (size_t)h * DH;
        float m = -1.0e30f;
        /* ---- pass 1: scores (completed tiles fused, open tile exact) ---- */
        for (int g = 0; g < qgroups; ++g) {
            const float *kw = kaux->d + (size_t)g * RKA + (size_t)hk * (DH + nkrw);
            const float *krw = kw + DH;
            float qkz = 0.0f;
            for (int d = 0; d < DH; ++d) {
                uint32_t w;
                memcpy(&w, &kw[d], sizeof(w));
                float ks, kz;
                kerna_pc4_meta_decode(w, hw, &ks, &kz);
                vs[d] = qh[d] * ks;
                qkz += qh[d] * kz;
            }
            int j0 = g * G, j1 = j0 + G;
            if (j1 > qrows) j1 = qrows;
            for (int j = j0; j < j1; ++j) {
                int rr = j - j0;
                uint32_t w;
                memcpy(&w, &krw[rr >> 1], sizeof(w));
                float kr = kerna_f16_bits_to_f32_hw(
                    (uint16_t)((rr & 1) ? (w >> 16) : (w & 0xFFFFu)), hw);
                const uint8_t *codes =
                    (const uint8_t *)(kcache->d + (size_t)j * RWK) +
                    (size_t)(hk * DH * kb) / 8;
                float acc = 0.0f;
#if KERNA_HAS_AVX512
                if (use_avx && chunk16) {
                    for (int d0 = 0; d0 < DH; d0 += 16)
                        acc += kerna_kvarn_dot16_avx512(codes, kb, vs, d0);
                } else if (use_avx && DH == 8) {
                    acc = kerna_kvarn_dot8_avx512(codes, kb, vs);
                } else
#endif
                {
                    for (int d = 0; d < DH; ++d)
                        acc += vs[d] * (float)kerna_kvarn_get(codes, kb, d);
                }
                float s = kr * ((acc + qkz) * scale);
                scores[j] = s;
                if (s > m) m = s;
            }
        }
        for (int j = qrows; j < L; ++j) {
            const float *kr = kstage->d + (size_t)(j - qrows) * DKV + (size_t)hk * DH;
            float acc = 0.0f;
            for (int d = 0; d < DH; ++d) acc += qh[d] * kr[d];
            float s = acc * scale;
            scores[j] = s;
            if (s > m) m = s;
        }
        /* ---- pass 2: softmax + fused value accumulation (rotated basis) ---- */
        float *orow = out->d + (size_t)h * DH;
        for (int d = 0; d < DH; ++d) orow[d] = 0.0f;
        double sum = 0.0;
#if KERNA_HAS_AVX512
        if (use_avx && chunk16) {
            int nch = DH / 16;
            for (int g = 0; g < qgroups; ++g) {
                const float *vw = vaux->d + (size_t)g * RVA + (size_t)hk * (G + nvcw);
                const float *vcw = vw + G;
                for (int d = 0; d < DH; ++d) {
                    uint32_t w;
                    memcpy(&w, &vcw[d >> 1], sizeof(w));
                    vs[d] = kerna_f16_bits_to_f32_hw(
                        (uint16_t)((d & 1) ? (w >> 16) : (w & 0xFFFFu)), hw);
                }
                __m512 accv[16];
                for (int c = 0; c < nch; ++c) accv[c] = _mm512_setzero_ps();
                float esumz = 0.0f;
                int j0 = g * G, j1 = j0 + G;
                if (j1 > qrows) j1 = qrows;
                for (int j = j0; j < j1; ++j) {
                    uint32_t w;
                    memcpy(&w, &vw[j - j0], sizeof(w));
                    float vsj = kerna_f16_bits_to_f32_hw((uint16_t)(w & 0xFFFFu), hw);
                    float vzj = kerna_f16_bits_to_f32_hw((uint16_t)(w >> 16), hw);
                    float x = scores[j] - m;
                    float e = (x < -88.0f) ? 0.0f : expf(x);
                    sum += (double)e;
                    esumz += e * vzj;
                    const uint8_t *codes =
                        (const uint8_t *)(vcache->d + (size_t)j * RWV) +
                        (size_t)(hk * DH * vb) / 8;
                    __m512 ve = _mm512_set1_ps(e * vsj);
                    for (int c = 0; c < nch; ++c) {
                        __m128i b = kerna_kvarn_unpack16(
                            codes + ((size_t)c * 16 * vb) / 8, vb);
                        __m512 vf = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(b));
                        accv[c] = _mm512_fmadd_ps(ve, vf, accv[c]);
                    }
                }
                __m512 zsum = _mm512_set1_ps(esumz);
                for (int c = 0; c < nch; ++c) {
                    __m512 vc = _mm512_loadu_ps(vs + c * 16);
                    __m512 o = _mm512_loadu_ps(orow + c * 16);
                    o = _mm512_fmadd_ps(vc, _mm512_add_ps(accv[c], zsum), o);
                    _mm512_storeu_ps(orow + c * 16, o);
                }
            }
        } else if (use_avx && DH == 8) {
            for (int g = 0; g < qgroups; ++g) {
                const float *vw = vaux->d + (size_t)g * RVA + (size_t)hk * (G + nvcw);
                const float *vcw = vw + G;
                uint32_t w0;
                memcpy(&w0, &vcw[0], sizeof(w0));
                for (int d = 0; d < DH; ++d)
                    vs[d] = kerna_f16_bits_to_f32_hw(
                        (uint16_t)((d & 1) ? (w0 >> 16) : (w0 & 0xFFFFu)), hw);
                __m256 accv = _mm256_setzero_ps();
                float esumz = 0.0f;
                int j0 = g * G, j1 = j0 + G;
                if (j1 > qrows) j1 = qrows;
                for (int j = j0; j < j1; ++j) {
                    uint32_t w;
                    memcpy(&w, &vw[j - j0], sizeof(w));
                    float vsj = kerna_f16_bits_to_f32_hw((uint16_t)(w & 0xFFFFu), hw);
                    float vzj = kerna_f16_bits_to_f32_hw((uint16_t)(w >> 16), hw);
                    float x = scores[j] - m;
                    float e = (x < -88.0f) ? 0.0f : expf(x);
                    sum += (double)e;
                    esumz += e * vzj;
                    const uint8_t *codes =
                        (const uint8_t *)(vcache->d + (size_t)j * RWV) +
                        (size_t)(hk * DH * vb) / 8;
                    __m128i b = kerna_kvarn_unpack8(codes, vb);
                    __m256 vf = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(b));
                    accv = _mm256_fmadd_ps(_mm256_set1_ps(e * vsj), vf, accv);
                }
                __m256 accz = _mm256_add_ps(accv, _mm256_set1_ps(esumz));
                __m256 o = _mm256_loadu_ps(orow);
                o = _mm256_fmadd_ps(_mm256_loadu_ps(vs), accz, o);
                _mm256_storeu_ps(orow, o);
            }
        } else
#endif
        {
            for (int g = 0; g < qgroups; ++g) {
                const float *vw = vaux->d + (size_t)g * RVA + (size_t)hk * (G + nvcw);
                const float *vcw = vw + G;
                for (int d = 0; d < DH; ++d) {
                    uint32_t w;
                    memcpy(&w, &vcw[d >> 1], sizeof(w));
                    vcf[d] = kerna_f16_bits_to_f32_hw(
                        (uint16_t)((d & 1) ? (w >> 16) : (w & 0xFFFFu)), hw);
                    vs[d] = 0.0f; /* accumulator over codes */
                }
                float esumz = 0.0f;
                int j0 = g * G, j1 = j0 + G;
                if (j1 > qrows) j1 = qrows;
                for (int j = j0; j < j1; ++j) {
                    uint32_t w;
                    memcpy(&w, &vw[j - j0], sizeof(w));
                    float vsj = kerna_f16_bits_to_f32_hw((uint16_t)(w & 0xFFFFu), hw);
                    float vzj = kerna_f16_bits_to_f32_hw((uint16_t)(w >> 16), hw);
                    float x = scores[j] - m;
                    float e = (x < -88.0f) ? 0.0f : expf(x);
                    sum += (double)e;
                    esumz += e * vzj;
                    float we = e * vsj;
                    const uint8_t *codes =
                        (const uint8_t *)(vcache->d + (size_t)j * RWV) +
                        (size_t)(hk * DH * vb) / 8;
                    for (int d = 0; d < DH; ++d)
                        vs[d] += we * (float)kerna_kvarn_get(codes, vb, d);
                }
                for (int d = 0; d < DH; ++d)
                    orow[d] += vcf[d] * (vs[d] + esumz);
            }
        }
        for (int j = qrows; j < L; ++j) {
            float x = scores[j] - m;
            float e = (x < -88.0f) ? 0.0f : expf(x);
            sum += (double)e;
            const float *vr = vstage->d + (size_t)(j - qrows) * DKV + (size_t)hk * DH;
            for (int d = 0; d < DH; ++d) orow[d] += e * vr[d];
        }
        if (had) kerna_kvarn_fwht(orow, DH);
        float inv = (float)(1.0 / sum);
        for (int d = 0; d < DH; ++d) orow[d] *= inv;
    }
}


/* ------------------------------------------------------------------------- */
/* Utilities used by generated code                                          */
/* ------------------------------------------------------------------------- */

static double kerna_now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1.0e6;
}

/* v1.10.0: CPU time consumed so far by the calling thread plus every pool
 * worker (ns-resolution CLOCK_THREAD_CPUTIME_ID per thread; the process-wide
 * CLOCK_PROCESS_CPUTIME_ID is tick-coarse on Linux).  Used by the measured-
 * feedback tile tuner (tools/neo_autotune.py) so that a shared host's wall-
 * clock interference does not distort the measurement. */
#ifndef KERNA_NO_PTHREAD
extern int pthread_getcpuclockid(pthread_t thread, clockid_t *clock_id);
#endif
static double kerna_cpu_ms(KernaCtx *ctx) {
    struct timespec ts;
    double s = 0.0;
    if (clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts) == 0)
        s += (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1.0e6;
#ifndef KERNA_NO_PTHREAD
    if (ctx && ctx->pool) {
        for (int i = 1; i < ctx->pool->nthreads; ++i) {
            clockid_t cid;
            if (pthread_getcpuclockid(ctx->pool->workers[i], &cid) == 0 &&
                clock_gettime(cid, &ts) == 0)
                s += (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1.0e6;
        }
    }
#else
    (void)ctx;
#endif
    return s;
}

static float kerna_tensor_sum(const KernaTensor *t) {
    double s = 0.0;
    for (int i = 0; i < t->size; ++i) s += (double)t->d[i];
    return (float)s;
}

static float kerna_tensor_at(const KernaTensor *t, int32_t idx) {
    if (idx < 0 || idx >= t->size) kerna_fatal("tensor_at index out of bounds");
    return t->d[idx];
}

static void kerna_print_i32(int32_t v) { printf("%d", (int)v); }
static void kerna_print_i64(int64_t v) { printf("%lld", (long long)v); }
static void kerna_print_f32(float v) { printf("%.9g", (double)v); }
static void kerna_print_f64(double v) { printf("%.12g", v); }
static void kerna_print_bool(bool v) { fputs(v ? "true" : "false", stdout); }
static void kerna_print_str(const char *s) { fputs(s, stdout); }
static void kerna_print_tensor_n(const KernaTensor *t, int32_t n) {
    if (n < 0) n = 0;
    printf("Tensor[%d, %d]{", t->rows, t->cols);
    int lim = t->size < (int)n ? t->size : (int)n;
    for (int i = 0; i < lim; ++i) {
        if (i) printf(", ");
        printf("%.6g", (double)t->d[i]);
    }
    if (t->size > lim) printf(", ...");
    printf("}");
}

static void kerna_print_tensor(const KernaTensor *t) {
    kerna_print_tensor_n(t, 8);
}

static void kerna_assert(bool cond, const char *msg) {
    if (!cond) {
        fprintf(stderr, "kerna assertion failed: %s\n", msg);
        exit(1);
    }
}

/* ------------------------------------------------------------------------- */
/* v1.19.0: KV block hash with an explicit speculative lookahead window.     */
/*                                                                           */
/*   kerna_kv_block_hash(tokens, n, lookahead_tokens) -> uint64_t            */
/*                                                                           */
/*   The KV block tokens[0..n-1] is keyed together with the lookahead_tokens  */
/*   tokens that immediately follow the block (tokens[n..n+lookahead-1]).     */
/*   MTP / EAGLE speculative decoding verifies a draft window of              */
/*   lookahead_tokens=1 extra token per step, so the block boundary - and the  */
/*   KV the block produces - moves by that window.  Both the window length    */
/*   and the window tokens are folded into the key (domain separated):        */
/*   prefixes cached under lookahead_tokens=0 and lookahead_tokens=1 never    */
/*   share a key at a block boundary, so a convention mismatch is explicit    */
/*   (hit rate drops to 0%) instead of silently reusing another convention's  */
/*   blocks.  Caller provides n + lookahead_tokens tokens (a negative        */
/*   lookahead is clamped to 0; lookahead tokens are only read for i >= n     */
/*   when lookahead_tokens > 0).  Deterministic and stateless: FNV-1a offset   */
/*   basis -> kerna_splitmix64 per slot with position + window-marker mixing. */
/* ------------------------------------------------------------------------- */
static inline uint64_t kerna_kv_block_hash(const int32_t *tokens, int n, int lookahead_tokens) {
    if (n < 0) n = 0;
    if (lookahead_tokens < 0) lookahead_tokens = 0;
    uint64_t h = 0xCBF29CE484222325ULL;
    h = kerna_splitmix64(h ^ ((uint64_t)(uint32_t)lookahead_tokens + 0x9E3779B97F4A7C15ULL));
    h = kerna_splitmix64(h ^ ((uint64_t)(uint32_t)n + 0xBF58476D1CE4E5B9ULL));
    for (int i = 0; i < n + lookahead_tokens; ++i) {
        uint64_t slot = (uint64_t)(uint32_t)i << 32;
        uint64_t win = (i >= n) ? 0x94D049BB133111EBULL : 0ULL; /* lookahead window marker */
        h = kerna_splitmix64(h ^ ((uint64_t)(uint32_t)tokens[i] + slot + win));
    }
    return h;
}

/* ------------------------------------------------------------------------- */
/* v1.23.0: TreeWY snapshot-free GDN tree verification (kerna_treewy.h).      */
/* Included last: it uses KernaTensor, kerna_sigmoidf and the v1.4.0          */
/* gdn_verify_tree snapshot fallback defined above.  Every entry point is     */
/* static; KERNA_TREEWY=0|off forces the snapshot path, 1|on forces TreeWY.   */
/* ------------------------------------------------------------------------- */
#include "kerna_treewy.h"

/* ------------------------------------------------------------------------- */
/* v1.26.0: GDN Tape-and-Fold speculative verification rollback + row-        */
/* invariant fixed-K-split reductions + position-keyed sampling              */
/* (kerna_tape_fold.h; clean-room C11 of the GGUFlash arXiv:2612.48743 idea). */
/* ------------------------------------------------------------------------- */
#include "kerna_tape_fold.h"

/* ------------------------------------------------------------------------- */
/* v1.28.0: WaveFit-style mixed-length KV-decode split scheduler + split-KV  */
/* pc4 (INT4) decode attention (kerna_wavefit.h; clean-room C11 of the       */
/* WaveFit arXiv:2612.48034 principles).  Included last: it uses the pc4     */
/* quant/dequant helpers (kerna_pc4_*, kerna_kaxis_*) and the Kerna pool.    */
/* ------------------------------------------------------------------------- */
#include "kerna_wavefit.h"

/* ------------------------------------------------------------------------- */
/* v1.41.0: Sapience-style versioned K-Cartridge runtime helper               */
/* (kerna_vcart_* — is_current/superseded versions, generation epochs,       */
/*  zero-step upsert, per-query fact gate conditional routing, optional      */
/*  is_current replay filter; clean-room C11, heap only -> arena delta 0).   */
/* ------------------------------------------------------------------------- */
#include "kerna_sapience.h"

/* ------------------------------------------------------------------------- */
/* v1.42.0: BTc-SSM multiscale shift-add recurrence runtime operator          */
/* (kerna_btc_ssm_* — Q12 fixed point, 0 multiply / 0 float / 0 data branch, */
/*  1-op round-to-nearest decay, 1-bit polarity input, AVX-512/AVX2 paths    */
/*  bit-identical to the scalar fallback; 4*D state bytes, arena delta 0).   */
/* ------------------------------------------------------------------------- */
#include "kerna_btc_ssm.h"

/* ------------------------------------------------------------------------- */
/* v1.45.0: universal regime dispatch layer (kerna_dispatch_* — target-axis   */
/* runtime detection + regime-axis LUT path selector + adaptive pool_spin     */
/* hint + kerna_dispatch_summary diagnostics; pure C11, lazy 1x atomic cache, */
/* no .init_array / pre-main SIMD, env KERNA_SIMD=scalar|avx2|avx512 cap,     */
/* ARM NEON / portable scalar guarded branches). v1.46.0: included BEFORE     */
/* kerna_reglut.h so kerna_reglut_simd_path() consults kerna_dispatch_arch()   */
/* (KERNA_SIMD=avx2 caps RegLUT's VBMI worker on a native build too); its     */
/* executor section is emitted by the second include below (after             */
/* kerna_reglut.h) because it uses kerna_lut_mm_dispatch_pool /               */
/* kerna_reglut_matmul5_pool. Also before kerna_deltaprod.h (the v1.45.0/     */
/* v1.46.0 DeltaProduct fast paths consult the effective arch).               */
/* ------------------------------------------------------------------------- */
#include "kerna_dispatch.h"

/* ------------------------------------------------------------------------- */
/* v1.43.0: RegLUT register-blocked, tile-shared 5-trit / 2-bit ternary LUT   */
/* batch (prefill) kernel (kerna_reglut_* — shared L1 table per token tile,  */
/* weight reuse across tokens, register-resident partial sums, AVX-512 VBMI */
/* / AVX2 / scalar bit-identical, 4T==1T, arena delta 0; clean-room C11).    */
/* Uses lut_mat_t/i2_mat_t, the compile-time digit tables and the VBMI       */
/* radix-32 table builder from kerna_lut_mm.h (included above).              */
/* v1.46.0: kerna_reglut_simd_path() follows kerna_dispatch_arch().          */
/* ------------------------------------------------------------------------- */
#include "kerna_reglut.h"

/* v1.46.0: second include of kerna_dispatch.h — emits the executor section
 * (kerna_lut_mm_dispatch_auto) now that kerna_reglut.h is defined. */
#include "kerna_dispatch.h"

/* ------------------------------------------------------------------------- */
/* v1.44.0: DeltaProduct rank-n_h Householder-product recurrent state operator */
/* (kerna_dp_* — H_i = I - beta_i k_i k_i^T, S <- (S diag(alpha)) H_1..H_nh  */
/*  + beta_w v k_1^T, y = S q, applied as O(n_h d^2) rank-1 row operations   */
/*  (no dense d x d product matrix), AVX-512/AVX2/scalar bit-identical,      */
/*  4T head-split pool == 1T bit-exact, arena delta 0; clean-room C11).      */
/* v1.45.0: fused single-pass register-resident fast paths for d=16/32/64     */
/* (nh=1..4, bit-identical to the v1.44.0 kernels; see kerna_deltaprod.h).    */
/* Also defines the v1.44.0 two-world lut_mm 4T dispatch helper              */
/* kerna_lut_mm_dispatch_pool in kerna_reglut.h (N < workers -> RegLUT        */
/* output-row split, N >= workers -> existing lut_mm token split).            */
/* ------------------------------------------------------------------------- */
#include "kerna_deltaprod.h"

/* ------------------------------------------------------------------------- */
/* v1.46.0: Kerna-Core v2.1 selective-precision metadata helper              */
/* (kerna_corev21_* — wq/wk/wu FP32 mask / tensor-name classification, zero   */
/* weight data, pure C11; encodes R61 Part 3's verified +23.6pt A4 rule:      */
/* wq,wk,wu are never quantized to 5-trit; ROLM stays all-targets 5-trit).   */
/* ------------------------------------------------------------------------- */
#include "kerna_corev21.h"

/* ------------------------------------------------------------------------- */
/* v1.47.0: Unified LUT Signed-Digit K/V helper (kerna_sdkv_* — 2/3-plane    */
/* signed-digit K/V packing + query-derived block LUT dot + sign-add value    */
/* accumulation with NO dense FP16/FP32 K/V buffer; R59 Part 2 CONDITIONAL    */
/* ADOPT for peak memory 0.392x/0.548x fp16 and -90.6% multiplies; pure C11, */
/* static const tables in .rodata, caller buffers only -> arena delta 0).     */
/* ------------------------------------------------------------------------- */
#include "kerna_sdkv.h"

/* ------------------------------------------------------------------------- */
/* v1.47.0: LRU Temporal Expert Cache helper (kerna_ec_* — fixed-arena,      */
/* zero-malloc per-layer LRU slot table + open-addressing hash, deterministic */
/* hit/miss/evict counters, R62 Part 2 ADOPT: cap-8 LRU hit 0.666 / -66.6%   */
/* analytic expert bytes; pure C11, caller buffers only -> arena delta 0).    */
/* ------------------------------------------------------------------------- */
#include "kerna_expert_cache.h"

/* ------------------------------------------------------------------------- */
/* v1.48.0: Muon NS5 Newton-Schulz helper (kerna_muon_* — 5-step quintic     */
/* polar orthogonalisation of the R65 Muon update: AVX-512/AVX2 column-lane  */
/* fast paths bit-identical to the scalar reference, 4T pool == 1T, caller    */
/* scratch only -> arena delta 0; wd_scale shrinkage-rate matching helpers). */
/* ------------------------------------------------------------------------- */
#include "kerna_muon.h"

/* ------------------------------------------------------------------------- */
/* v1.48.0: 2DSD Shared-KV Looped-Pass Slot helper (kerna_2dsd_* — R64       */
/* Part 3 ADOPT: ONE fp16 K/V cache backing K looped passes (-(K-1)/K bytes, */
/* -75% at K=4), staged draft tail inside the same buffer, deterministic     */
/* commit/rollback indices for greedy speculative verification; caller       */
/* memory only -> arena delta 0).                                            */
/* ------------------------------------------------------------------------- */
#include "kerna_2dsd_kv.h"

/* ------------------------------------------------------------------------- */
/* v1.49.0: BLT Cue-Aware Byte Patcher helper (kerna_cue_* — R66 Part 1b      */
/* ADOPT: fixed-budget 2-byte cue-table boundary detector + entropy fallback, */
/* static const .rodata cue/entropy tables, budget cap enforcement, caller    */
/* scratch only -> arena delta 0, 4T == 1T deterministic plan).              */
/* ------------------------------------------------------------------------- */
#include "kerna_cue_patch.h"

/* ------------------------------------------------------------------------- */
/* v1.49.0: RowNorm LM-Head Optimizer helper (kerna_rownorm_* — R66 Part 2a   */
/* ADOPT: PRN(G) = P RN(P G), S_RN = -(eta/2) PRN with row diameter <= eta,   */
/* AVX-512/AVX2 fast paths bit-identical to scalar, 4T pool == 1T, caller    */
/* scratch only -> arena delta 0, R66 row-diameter / Hilbert metrics).       */
/* ------------------------------------------------------------------------- */
#include "kerna_rownorm.h"

#endif /* KERNA_H */
