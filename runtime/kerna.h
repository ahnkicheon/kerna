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
                "Increase KERNA_ARENA_BYTES or wrap loop bodies in an arena block.\n",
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
    KernaTaskFn fn;
    void *arg;
    int job_nthreads;
};

#ifndef KERNA_NO_PTHREAD
static void *kerna_worker_main(void *opaque) {
    KernaWorkerArg *wa = (KernaWorkerArg *)opaque;
    KernaPool *pool = wa->pool;
    int tid = wa->tid;
    unsigned long seen = 0;
    for (;;) {
        pthread_mutex_lock(&pool->mu);
        while (!pool->shutdown && pool->seq == seen) {
            pthread_cond_wait(&pool->cv_start, &pool->mu);
        }
        if (pool->shutdown) {
            pthread_mutex_unlock(&pool->mu);
            break;
        }
        seen = pool->seq;
        KernaTaskFn fn = pool->fn;
        void *arg = pool->arg;
        int nth = pool->job_nthreads;
        pthread_mutex_unlock(&pool->mu);

        fn(arg, tid, nth);

        pthread_mutex_lock(&pool->mu);
        pool->done += 1;
        if (pool->done == nth - 1) {
            pthread_cond_signal(&pool->cv_done);
        }
        pthread_mutex_unlock(&pool->mu);
    }
    return NULL;
}

static KernaPool *kerna_pool_create(int nthreads) {
    if (nthreads <= 1) return NULL;
    if (nthreads > KERNA_MAX_THREADS) nthreads = KERNA_MAX_THREADS;
    KernaPool *pool = (KernaPool *)calloc(1, sizeof(KernaPool));
    if (!pool) kerna_fatal("could not allocate thread pool");
    pool->nthreads = nthreads;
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
    pthread_mutex_lock(&pool->mu);
    pool->shutdown = 1;
    pool->seq += 1;
    pthread_cond_broadcast(&pool->cv_start);
    pthread_mutex_unlock(&pool->mu);
    for (int i = 1; i < pool->nthreads; ++i) {
        pthread_join(pool->workers[i], NULL);
    }
    pthread_mutex_destroy(&pool->mu);
    pthread_cond_destroy(&pool->cv_start);
    pthread_cond_destroy(&pool->cv_done);
    free(pool);
}

static void kerna_pool_run(KernaPool *pool, KernaTaskFn fn, void *arg) {
    if (!pool || pool->nthreads <= 1) {
        fn(arg, 0, 1);
        return;
    }
    int nth = pool->nthreads;
    pthread_mutex_lock(&pool->mu);
    pool->fn = fn;
    pool->arg = arg;
    pool->job_nthreads = nth;
    pool->done = 0;
    pool->seq += 1;
    pthread_cond_broadcast(&pool->cv_start);
    pthread_mutex_unlock(&pool->mu);

    fn(arg, 0, nth);

    pthread_mutex_lock(&pool->mu);
    while (pool->done < nth - 1) {
        pthread_cond_wait(&pool->cv_done, &pool->mu);
    }
    pthread_mutex_unlock(&pool->mu);
}
#else
static void *kerna_pool_create(int nthreads) { (void)nthreads; return NULL; }
static void kerna_pool_destroy(void *pool) { (void)pool; }
static void kerna_pool_run(void *pool, KernaTaskFn fn, void *arg) {
    (void)pool;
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

static void kerna_ctx_free(KernaCtx *ctx) {
    kerna_pool_destroy(ctx->pool);
    ctx->pool = NULL;
    kerna_arena_free(&ctx->arena);
    kerna_adamw_cleanup_all();
    kerna_q8_cleanup_all();
    kerna_gemm_cleanup_all();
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
    int pack_done; /* barrier counter for the B-pack phase (protected by the barrier mutex) */
} KernaGemm512Job;

#ifndef KERNA_NO_PTHREAD
/* Reusable blocking barrier (mutex + condvar) between the parallel B-pack
 * phase and the parallel compute phase. A spin barrier was tried first and
 * collapsed under host CPU oversubscription (spinning threads starve the
 * preempted packer), so waiters sleep instead. */
static pthread_mutex_t g_kerna_gemm_bmu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t g_kerna_gemm_bcv = PTHREAD_COND_INITIALIZER;
#endif

static void kerna_gemm512_barrier(KernaGemm512Job *j) {
    if (j->nth <= 1) return;
#ifndef KERNA_NO_PTHREAD
    pthread_mutex_lock(&g_kerna_gemm_bmu);
    int done = ++j->pack_done;
    if (done >= j->nth) {
        pthread_cond_broadcast(&g_kerna_gemm_bcv);
    } else {
        while (j->pack_done < j->nth) pthread_cond_wait(&g_kerna_gemm_bcv, &g_kerna_gemm_bmu);
    }
    pthread_mutex_unlock(&g_kerna_gemm_bmu);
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
            else v = av * bv;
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

typedef struct {
    KernaTensor *out;
    const KernaTensor *a;
    int op; /* 0 relu, 1 gelu */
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
    } else {
        for (int i = start; i < end; ++i) {
            float x = a->d[i];
            float cdf = 0.5f * (1.0f + erff(x * KERNA_SQRT1_2));
            o->d[i] = x * cdf;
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

static void kerna_rmsnorm(KernaCtx *ctx, KernaTensor *out, const KernaTensor *a) {
    (void)ctx;
    int D = a->cols;
    for (int i = 0; i < a->rows; ++i) {
        const float *x = a->d + (size_t)i * D;
        float *y = out->d + (size_t)i * D;
        double sum = 0.0;
        for (int j = 0; j < D; ++j) sum += (double)x[j] * (double)x[j];
        float inv = (float)(1.0 / sqrt(sum / (double)D + (double)KERNA_RMS_EPS));
        for (int j = 0; j < D; ++j) y[j] = x[j] * inv;
    }
}

static void kerna_softmax(KernaCtx *ctx, KernaTensor *out, const KernaTensor *a) {
    (void)ctx;
    int D = a->cols;
    for (int i = 0; i < a->rows; ++i) {
        const float *x = a->d + (size_t)i * D;
        float *y = out->d + (size_t)i * D;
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
}

static void kerna_transpose(KernaCtx *ctx, KernaTensor *out, const KernaTensor *a) {
    (void)ctx;
    int R = a->rows, C = a->cols;
    for (int i = 0; i < R; ++i) {
        for (int j = 0; j < C; ++j) {
            out->d[(size_t)j * R + i] = a->d[(size_t)i * C + j];
        }
    }
}

static void kerna_scale(KernaCtx *ctx, KernaTensor *out, const KernaTensor *a, float alpha) {
    (void)ctx;
    for (int i = 0; i < a->size; ++i) out->d[i] = a->d[i] * alpha;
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
    float mx = x[0];
    for (int j = 1; j < D; ++j) if (x[j] > mx) mx = x[j];
    double sum = 0.0;
    for (int j = 0; j < D; ++j) {
        float e = expf(x[j] - mx);
        p[j] = e;
        sum += (double)e;
    }
    float inv = (float)(1.0 / sum);
    for (int j = 0; j < D; ++j) p[j] *= inv;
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

static void kerna_grad_rmsnorm(KernaTensor *dx, const KernaTensor *dy, const KernaTensor *x) {
    int D = x->cols;
    for (int i = 0; i < x->rows; ++i) {
        const float *xr = x->d + (size_t)i * D;
        const float *dyr = dy->d + (size_t)i * D;
        float *dxr = dx->d + (size_t)i * D;
        double ms = 0.0, dot = 0.0;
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

static inline float kerna_sigmoidf(float x) {
    return 1.0f / (1.0f + expf(-x));
}

/* SwiGLU forward (grad-plan form): gate = x@wg, up = x@wu, out = silu(gate)*up. */
static void kerna_swiglu_fwd(KernaCtx *ctx, KernaTensor *out, KernaTensor *gate, KernaTensor *up,
                             const KernaTensor *x, const KernaTensor *wg, const KernaTensor *wu) {
    kerna_matmul(ctx, gate, x, wg);
    kerna_matmul(ctx, up, x, wu);
    int n = out->size;
    const float *restrict g = gate->d;
    const float *restrict u = up->d;
    float *restrict o = out->d;
    for (int i = 0; i < n; ++i) {
        float gv = g[i];
        o[i] = (gv * kerna_sigmoidf(gv)) * u[i];
    }
}

/* SwiGLU forward-only (no workspace): fused gate/up dot products per output. */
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
        for (int j = 0; j < N; ++j) {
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
 */
static void kerna_grad_swiglu(KernaCtx *ctx, KernaTensor *dx, KernaTensor *dWg, KernaTensor *dWu,
                              const KernaTensor *dout, const KernaTensor *x,
                              const KernaTensor *wg, const KernaTensor *wu,
                              const KernaTensor *gate, const KernaTensor *up) {
    (void)ctx;
    int M = x->rows, K = x->cols, N = gate->cols;
    float dg_stack[4096];
    float du_stack[4096];
    float *dg = dg_stack;
    float *du = du_stack;
    if (N > 4096) kerna_fatal("swiglu gradient: hidden dim > 4096 unsupported");
    for (int i = 0; i < M; ++i) {
        const float *gr = gate->d + (size_t)i * N;
        const float *ur = up->d + (size_t)i * N;
        const float *dr = dout->d + (size_t)i * N;
        for (int j = 0; j < N; ++j) {
            float g = gr[j];
            float sg = kerna_sigmoidf(g);
            float silu = g * sg;
            float dsilu = sg + silu * (1.0f - sg);
            dg[j] = dr[j] * ur[j] * dsilu;
            du[j] = dr[j] * silu;
        }
        /* dx row i: sum_j dg[j]*Wg[k,j] + du[j]*Wu[k,j] for each k. */
        const float *xrow = x->d + (size_t)i * K;
        float *dxrow = dx->d + (size_t)i * K;
        for (int k = 0; k < K; ++k) {
            const float *wgr = wg->d + (size_t)k * N;
            const float *wur = wu->d + (size_t)k * N;
            float acc = 0.0f;
            for (int j = 0; j < N; ++j) acc += dg[j] * wgr[j] + du[j] * wur[j];
            dxrow[k] += acc;
        }
        /* dWg[k,j] += x[i,k]*dg[j], dWu[k,j] += x[i,k]*du[j]. */
        for (int k = 0; k < K; ++k) {
            float xv = xrow[k];
            float *dwgr = dWg->d + (size_t)k * N;
            float *dwur = dWu->d + (size_t)k * N;
            for (int j = 0; j < N; ++j) {
                dwgr[j] += xv * dg[j];
                dwur[j] += xv * du[j];
            }
        }
    }
}

/* RoPE (interleaved pairs) over rank-2 [rows, dim]; positions = row % period. */
static void kerna_rope(KernaCtx *ctx, KernaTensor *out, const KernaTensor *x, int32_t period) {
    (void)ctx;
    int T = x->rows, D = x->cols;
    int half = D / 2;
    if (period <= 0) period = T;
    double factor = exp(-2.0 * log(10000.0) / (double)D);
    for (int i = 0; i < T; ++i) {
        int pos = i % period;
        const float *xr = x->d + (size_t)i * D;
        float *yr = out->d + (size_t)i * D;
        double invf = 1.0;
        for (int p = 0; p < half; ++p) {
            double theta = (double)pos * invf;
            double c = cos(theta), s = sin(theta);
            double x0 = (double)xr[2 * p], x1 = (double)xr[2 * p + 1];
            yr[2 * p] = (float)(x0 * c - x1 * s);
            yr[2 * p + 1] = (float)(x0 * s + x1 * c);
            invf *= factor;
        }
    }
}

static void kerna_grad_rope(KernaTensor *dx, const KernaTensor *dy, int32_t period) {
    int T = dy->rows, D = dy->cols;
    int half = D / 2;
    if (period <= 0) period = T;
    double factor = exp(-2.0 * log(10000.0) / (double)D);
    for (int i = 0; i < T; ++i) {
        int pos = i % period;
        const float *dr = dy->d + (size_t)i * D;
        float *dxr = dx->d + (size_t)i * D;
        double invf = 1.0;
        for (int p = 0; p < half; ++p) {
            double theta = (double)pos * invf;
            double c = cos(theta), s = sin(theta);
            double d0 = (double)dr[2 * p], d1 = (double)dr[2 * p + 1];
            dxr[2 * p] += (float)(d0 * c + d1 * s);
            dxr[2 * p + 1] += (float)(-d0 * s + d1 * c);
            invf *= factor;
        }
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

static KernaQ8Slot *kerna_q8_get(const KernaTensor *w) {
    for (int i = 0; i < g_kerna_q8.count; ++i) {
        if (g_kerna_q8.slots[i].src == w->d) return &g_kerna_q8.slots[i];
    }
    if (g_kerna_q8.count >= 256) kerna_fatal("too many INT8-quantized tensors (max 256)");
    KernaQ8Slot *s = &g_kerna_q8.slots[g_kerna_q8.count++];
    int K = w->rows, N = w->cols;
    s->src = w->d;
    s->rows = K;
    s->cols = N;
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
static void kerna_int8_quantize_rows_vnni(const KernaInt8Job *j, int r0, int r1) {
    const float *X = j->x->d;
    int K = j->x->cols, Kp = j->Kp;
    for (int i = r0; i < r1; ++i) {
        const float *restrict xr = X + (size_t)i * K;
        uint8_t *restrict qr = j->qx + (size_t)i * Kp;
        float sx = 1.0f;
        if (!j->raw) {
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
            sx = amax / 127.0f;
        }
        float inv = (sx > 0.0f) ? (1.0f / sx) : 0.0f;
        j->sx[i] = sx;
        const __m512 vsig = _mm512_set1_ps(-0.0f);
        const __m512 vhalf = _mm512_set1_ps(0.5f);
        const __m512 vinv = _mm512_set1_ps(inv);
        const __m512i vlo = _mm512_set1_epi32(-127);
        const __m512i vhi = _mm512_set1_epi32(127);
        const __m512i vzp = _mm512_set1_epi32(128);
        int k = 0;
        for (; k + 16 <= K; k += 16) {
            __m512 v = _mm512_mul_ps(_mm512_loadu_ps(xr + k), vinv);
            __m512 h = _mm512_or_ps(_mm512_and_ps(v, vsig), vhalf);
            __m512i q = _mm512_cvttps_epi32(_mm512_add_ps(v, h));
            q = _mm512_max_epi32(_mm512_min_epi32(q, vhi), vlo);
            q = _mm512_add_epi32(q, vzp);
            _mm_storeu_si128((__m128i *)(qr + k), _mm512_cvtepi32_epi8(q));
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
/* Utilities used by generated code                                          */
/* ------------------------------------------------------------------------- */

static double kerna_now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1.0e6;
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
static void kerna_print_tensor(const KernaTensor *t) {
    printf("Tensor[%d, %d]{", t->rows, t->cols);
    int lim = t->size < 8 ? t->size : 8;
    for (int i = 0; i < lim; ++i) {
        if (i) printf(", ");
        printf("%.6g", (double)t->d[i]);
    }
    if (t->size > lim) printf(", ...");
    printf("}");
}

static void kerna_assert(bool cond, const char *msg) {
    if (!cond) {
        fprintf(stderr, "kerna assertion failed: %s\n", msg);
        exit(1);
    }
}

#endif /* KERNA_H */
