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

static void kerna_ctx_free(KernaCtx *ctx) {
    kerna_pool_destroy(ctx->pool);
    ctx->pool = NULL;
    kerna_arena_free(&ctx->arena);
    kerna_adamw_cleanup_all();
    kerna_q8_cleanup_all();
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
/* Parallel row helper                                                       */
/* ------------------------------------------------------------------------- */

typedef struct {
    KernaTensor *out;
    const KernaTensor *a;
    const KernaTensor *b;
} KernaMatmulJob;

static void kerna_matmul_worker(void *argp, int tid, int nth) {
    KernaMatmulJob *job = (KernaMatmulJob *)argp;
    KernaTensor *C = job->out;
    const KernaTensor *A = job->a;
    const KernaTensor *B = job->b;
    int M = C->rows, N = C->cols, K = A->cols;
    int r0, r1;
    kerna_split_range(M, tid, nth, &r0, &r1);
    for (int i = r0; i < r1; ++i) {
        float *restrict crow = C->d + (size_t)i * N;
        const float *restrict arow = A->d + (size_t)i * K;
        for (int j = 0; j < N; ++j) crow[j] = 0.0f;
        for (int k = 0; k < K; ++k) {
            float aik = arow[k];
            const float *restrict brow = B->d + (size_t)k * N;
            for (int j = 0; j < N; ++j) {
                crow[j] += aik * brow[j];
            }
        }
    }
}

static void kerna_matmul(KernaCtx *ctx, KernaTensor *out, const KernaTensor *A, const KernaTensor *B) {
    KernaMatmulJob job;
    job.out = out; job.a = A; job.b = B;
    long long work = (long long)out->rows * out->cols * A->cols;
    if (ctx->pool && out->rows > 1 && work >= kerna_par_min_work()) {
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
 * is hashed). Heads 0..KERNA_ENGRAM_HEADS-1 use 1..4-token contexts ending at t.
 * out[t,:] = sigmoid(gate[:]) * mean_h table[hash(t,h) % rows, :]
 */
#define KERNA_ENGRAM_HEADS 4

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
    float inv_h = 1.0f / (float)KERNA_ENGRAM_HEADS;
    for (int t = 0; t < T; ++t) {
        int rows[KERNA_ENGRAM_HEADS];
        for (int h = 0; h < KERNA_ENGRAM_HEADS; ++h) rows[h] = kerna_engram_row(ids, t, h, R);
        float *orow = out->d + (size_t)t * De;
        for (int j = 0; j < De; ++j) {
            float acc = 0.0f;
            for (int h = 0; h < KERNA_ENGRAM_HEADS; ++h) acc += table->d[(size_t)rows[h] * De + j];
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
    float inv_h = 1.0f / (float)KERNA_ENGRAM_HEADS;
    for (int t = 0; t < T; ++t) {
        int rows[KERNA_ENGRAM_HEADS];
        for (int h = 0; h < KERNA_ENGRAM_HEADS; ++h) rows[h] = kerna_engram_row(ids, t, h, R);
        const float *dr = dout->d + (size_t)t * De;
        for (int j = 0; j < De; ++j) {
            float g = gate->d[j];
            float sg = kerna_sigmoidf(g);
            float embed = 0.0f;
            for (int h = 0; h < KERNA_ENGRAM_HEADS; ++h) embed += table->d[(size_t)rows[h] * De + j];
            embed *= inv_h;
            float dj = dr[j];
            dgate->d[j] += dj * embed * sg * (1.0f - sg);
            float contrib = dj * sg * inv_h;
            for (int h = 0; h < KERNA_ENGRAM_HEADS; ++h) {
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
} KernaQ8Slot;

typedef struct {
    KernaQ8Slot slots[256];
    int count;
} KernaQ8Registry;

static KernaQ8Registry g_kerna_q8 = { { { 0, 0, 0, 0, 0, 0 } }, 0 };

static void kerna_q8_cleanup_all(void) {
    for (int i = 0; i < g_kerna_q8.count; ++i) {
        free(g_kerna_q8.slots[i].qt);
        free(g_kerna_q8.slots[i].scale);
        g_kerna_q8.slots[i].qt = NULL;
        g_kerna_q8.slots[i].scale = NULL;
    }
    g_kerna_q8.count = 0;
}

static int8_t kerna_q8_round(float v) {
    if (v >= 127.0f) return 127;
    if (v <= -127.0f) return -127;
    return (int8_t)(v >= 0.0f ? (int)(v + 0.5f) : (int)(v - 0.5f));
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
} KernaInt8Job;

static void kerna_int8_matmul_worker(void *argp, int tid, int nth) {
    KernaInt8Job *job = (KernaInt8Job *)argp;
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
        float amax = 0.0f;
        for (int k = 0; k < K; ++k) {
            float a = xr[k];
            uint32_t b;
            memcpy(&b, &a, 4); b &= 0x7FFFFFFFu;
            memcpy(&a, &b, 4);
            if (a > amax) amax = a;
        }
        float sx = amax / 127.0f;
        float inv = (sx > 0.0f) ? (1.0f / sx) : 0.0f;
        for (int k = 0; k < K; ++k) qx[k] = kerna_q8_round(xr[k] * inv);
        float *orow = O->d + (size_t)i * N;
        for (int j = 0; j < N; ++j) {
            const int8_t *wrow = W->qt + (size_t)j * K;
            int32_t acc = 0;
            for (int k = 0; k < K; ++k) acc += (int32_t)qx[k] * (int32_t)wrow[k];
            orow[j] = (float)acc * sx * W->scale[j];
        }
    }
}

static void kerna_int8_matmul(KernaCtx *ctx, KernaTensor *out, const KernaTensor *x, const KernaTensor *w) {
    KernaQ8Slot *s = kerna_q8_get(w);
    KernaInt8Job job;
    job.out = out; job.x = x; job.w = s;
    long long work = (long long)out->rows * out->cols * x->cols;
    if (ctx->pool && out->rows > 1 && work >= kerna_par_min_work()) {
        kerna_pool_run(ctx->pool, kerna_int8_matmul_worker, &job);
    } else {
        kerna_int8_matmul_worker(&job, 0, 1);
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
