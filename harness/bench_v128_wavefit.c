/* v1.28.0 WaveFit benchmark: mixed-length INT4 (pc4) KV decode with
 *   - uniform default  (every sequence 1 split; FOSCAR default when B*H > W)
 *   - uniform best     (kerna_wavefit_plan policy 0: best uniform S by the cost model)
 *   - WaveFit auto     (kerna_wavefit_plan policy 2: uniform + proportional candidates,
 *                       fewest-CTAs-within-1.5% rule)
 * on the SAME batch data, alternating the three arms inside one process.
 * Also reports rel L2 vs an f64 reference computed from the dequantized cache,
 * planned slot pages and measured per-slot busy times (thread load balance).
 *
 * Emits one JSON object on stdout.
 * argv: [reps] [threads] [calib: 0/1]
 */
#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include "kerna.h"

static uint32_t g_rs = 0x1280ABCDu;
static uint32_t u32(void) { g_rs ^= g_rs << 13; g_rs ^= g_rs >> 17; g_rs ^= g_rs << 5; return g_rs; }
static float frand(void) { return (float)((double)(u32() >> 8) / 16777216.0 * 2.0 - 1.0); }
static double now_us(void) { struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec * 1e-3; }
static double loadavg_1m(void) { FILE *f = fopen("/proc/loadavg", "r"); double a = -1.0; if (f) { if (fscanf(f, "%lf", &a) != 1) a = -1.0; fclose(f); } return a; }
static int cmp_d(const void *a, const void *b) { double x = *(const double *)a, y = *(const double *)b; return (x > y) - (x < y); }

#define WF_MAXB 48
typedef struct {
    int L, P;
    float *q;
    uint8_t *kc, *vc;
    float *ka, *va;
    double *ref;            /* f64 reference [HQ*DH] */
    float *out;             /* shared output buffer slice */
} WfSeq;

typedef struct {
    const char *name;
    int B, HQ, HKV, DH;
    int lens[WF_MAXB];
} WfBatchDef;

static void build_seq(WfSeq *s, int L, int HQ, int HKV, int DH) {
    int DKV = HKV * DH;
    s->L = L;
    s->P = kerna_wavefit_pages(L);
    s->q = (float *)calloc((size_t)HQ * DH, 4);
    for (int i = 0; i < HQ * DH; ++i) s->q[i] = frand() * 0.5f;
    int rows = s->P * KERNA_WF_PAGE;
    int row_bytes = DKV / 2;
    s->kc = (uint8_t *)calloc((size_t)rows * row_bytes, 1);
    s->vc = (uint8_t *)calloc((size_t)rows * row_bytes, 1);
    s->ka = (float *)calloc((size_t)s->P * DKV, 4);
    s->va = (float *)calloc((size_t)s->P * DKV, 4);
    float *kf = (float *)calloc((size_t)L * DKV, 4), *vf = (float *)calloc((size_t)L * DKV, 4);
    for (int i = 0; i < L * DKV; ++i) { kf[i] = frand() * 0.5f; vf[i] = frand() * 0.5f; }
    kerna_wf_quant_pages(kf, vf, L, DKV, s->kc, s->ka, s->vc, s->va);
    free(kf); free(vf);
    s->ref = (double *)calloc((size_t)HQ * DH, 8);
    {
        int DKV2 = DKV, HG = HQ / HKV;
        float *kd = (float *)malloc(sizeof(float) * (size_t)L * DKV2);
        float *vd = (float *)malloc(sizeof(float) * (size_t)L * DKV2);
        kerna_wf_dequant(s->kc, s->ka, L, DKV2, kd);
        kerna_wf_dequant(s->vc, s->va, L, DKV2, vd);
        double scale = 1.0 / sqrt((double)DH);
        double *sc = (double *)malloc(sizeof(double) * (size_t)L);
        for (int h = 0; h < HQ; ++h) {
            int g = h / HG;
            double mx = -1e300;
            for (int j = 0; j < L; ++j) {
                double acc = 0;
                for (int d = 0; d < DH; ++d) acc += (double)s->q[h * DH + d] * (double)kd[(size_t)j * DKV2 + g * DH + d];
                sc[j] = acc * scale;
                if (sc[j] > mx) mx = sc[j];
            }
            double sum = 0;
            for (int d = 0; d < DH; ++d) s->ref[h * DH + d] = 0;
            for (int j = 0; j < L; ++j) {
                double e = exp(sc[j] - mx);
                sum += e;
                for (int d = 0; d < DH; ++d) s->ref[h * DH + d] += e * (double)vd[(size_t)j * DKV2 + g * DH + d];
            }
            for (int d = 0; d < DH; ++d) s->ref[h * DH + d] /= sum;
        }
        free(kd); free(vd); free(sc);
    }
    s->out = NULL;
}
static void free_seq(WfSeq *s) { free(s->q); free(s->kc); free(s->vc); free(s->ka); free(s->va); free(s->ref); }

static double rel_l2(const float *a, const double *b, int n) {
    double num = 0, den = 0;
    for (int i = 0; i < n; ++i) { double d = (double)a[i] - b[i]; num += d * d; den += b[i] * b[i]; }
    return den > 0 ? sqrt(num / den) : sqrt(num);
}

/* one decode call: returns wall us, fills stats (optional) and out */
static double run_decode(KernaCtx *ctx, KernaWaveFitDecode *dec, const KernaWaveFitCfg *cfg,
                         const KernaWaveFitPlan *plan, const int *splits, int threads,
                         KernaWfRunStats *st, float *out) {
    KernaWfCta *ctas = (KernaWfCta *)malloc(sizeof(KernaWfCta) * KERNA_WF_MAX_CTAS);
    double sp[KERNA_WF_MAX_SLOTS];
    KernaWaveFitCfg lc = *cfg;
    lc.B = dec->B; lc.L = dec->L;
    int ncta = kerna_wavefit_build_plan(&lc, plan, splits, ctas, KERNA_WF_MAX_CTAS, sp);
    dec->out = out;
    double t0 = now_us();
    kerna_wavefit_decode(ctx, dec, ctas, ncta, threads, splits, st);
    double t1 = now_us();
    if (st) {
        st->balance_planned = 1.0;
        double mx = 0, sum = 0;
        for (int w = 0; w < threads; ++w) { sum += sp[w]; if (sp[w] > mx) mx = sp[w]; }
        st->balance_planned = mx > 0 ? (sum / threads) / mx : 1.0;
    }
    free(ctas);
    return t1 - t0;
}

int main(int argc, char **argv) {
    int reps = (argc > 1) ? atoi(argv[1]) : 21;
    int threads = (argc > 2) ? atoi(argv[2]) : 4;
    if (reps < 1) reps = 1;
    if (reps > 64) reps = 64;
    if (threads < 1) threads = 1;
    KernaCtx ctx;
    kerna_ctx_init(&ctx, (size_t)1 << 24);

    WfBatchDef defs[4];
    int ndef = 0;
    {   /* A: 8 seqs, GQA 4:1 (2 KV heads), dh=64 */
        WfBatchDef *d = &defs[ndef++];
        d->name = "A_gqa4_2kv_dh64"; d->HQ = 8; d->HKV = 2; d->DH = 64; d->B = 8;
        int L[8] = {4096, 2048, 1024, 512, 256, 192, 128, 128};
        for (int i = 0; i < 8; ++i) d->lens[i] = L[i];
    }
    {   /* B: 8 seqs, GQA 4:1 (1 KV head), dh=64 */
        WfBatchDef *d = &defs[ndef++];
        d->name = "B_gqa4_1kv_dh64"; d->HQ = 4; d->HKV = 1; d->DH = 64; d->B = 8;
        int L[8] = {4096, 2048, 1024, 512, 256, 192, 128, 128};
        for (int i = 0; i < 8; ++i) d->lens[i] = L[i];
    }
    {   /* C: 32 seqs mixed, 1 KV head, dh=32 */
        WfBatchDef *d = &defs[ndef++];
        d->name = "C_mixed32_1kv_dh32"; d->HQ = 4; d->HKV = 1; d->DH = 32; d->B = 32;
        int L[32] = {4096, 2048, 1024, 1024, 512, 512, 512, 512, 256, 256, 256, 256, 256, 256, 256, 256,
                     128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128};
        for (int i = 0; i < 32; ++i) d->lens[i] = L[i];
    }
    {   /* D: 16 seqs, 2 KV heads, dh=32 (GQA 2:1) */
        WfBatchDef *d = &defs[ndef++];
        d->name = "D_gqa2_2kv_dh32"; d->HQ = 4; d->HKV = 2; d->DH = 32; d->B = 16;
        int L[16] = {4096, 3072, 2048, 1024, 512, 512, 256, 256, 256, 192, 128, 128, 128, 128, 128, 128};
        for (int i = 0; i < 16; ++i) d->lens[i] = L[i];
    }

    double la0 = loadavg_1m();
    printf("{\"reps\":%d,\"threads\":%d,\"loadavg_start\":%.2f,\"batches\":[", reps, threads, la0);
    int first_b = 1;
    for (int bi = 0; bi < ndef; ++bi) {
        WfBatchDef *bd = &defs[bi];
        int B = bd->B, HQ = bd->HQ, HKV = bd->HKV, DH = bd->DH, DKV = HKV * DH;
        WfSeq seq[WF_MAXB];
        const float *qp[WF_MAXB]; const uint8_t *kcp[WF_MAXB], *vcp[WF_MAXB];
        const float *kap[WF_MAXB], *vap[WF_MAXB];
        int Larr[WF_MAXB];
        for (int i = 0; i < B; ++i) {
            build_seq(&seq[i], bd->lens[i], HQ, HKV, DH);
            qp[i] = seq[i].q; kcp[i] = seq[i].kc; vcp[i] = seq[i].vc; kap[i] = seq[i].ka; vap[i] = seq[i].va;
            Larr[i] = seq[i].L;
        }
        float *out = (float *)calloc((size_t)B * HQ * DH, 4);
        KernaWaveFitDecode dec;
        dec.B = B; dec.HQ = HQ; dec.HKV = HKV; dec.DH = DH; dec.DKV = DKV; dec.scale = 0.0f;
        dec.q = qp; dec.kc = kcp; dec.ka = kap; dec.vc = vcp; dec.va = vap; dec.L = Larr; dec.out = out;

        /* ---- on-machine calibration of the cost-model coefficients (same idea
         * as the paper's per-GQA-config fit): single-thread 2-point fit of a
         * decode call's wall time against CTA pages.
         *   T(1 seq, L=1024) and T(1 seq, L=4096): slope = t_page, intercept = t_fix
         *   T(512 tokens x4 splits) - T(x1 split) at 1 thread: merge + extra CTAs
         *     -> t_red = (dT - 3*HKV*t_fix) / (3*HKV) */
        KernaWaveFitCfg cal;
        cal.B = 1; cal.L = NULL; cal.H = HKV; cal.W = 1;
        cal.t_fix = 0.0; cal.t_page = 1.0; cal.t_red = 0.0; cal.max_splits = 64;
        double t_page = 4.0, t_fix = 1.0, t_red = 0.2;
        {
            WfSeq sA, sB;
            memset(&sA, 0, sizeof sA); memset(&sB, 0, sizeof sB);
            build_seq(&sA, 1024, HQ, HKV, DH);
            build_seq(&sB, 4096, HQ, HKV, DH);
            float *o1 = (float *)calloc((size_t)HQ * DH, 4);
            const float *qA[1] = {sA.q}, *kA[1] = {sA.ka}, *vA[1] = {sA.va};
            const float *qB[1] = {sB.q}, *kB[1] = {sB.ka}, *vB[1] = {sB.va};
            const uint8_t *kcA[1] = {sA.kc}, *vcA[1] = {sA.vc}, *kcB[1] = {sB.kc}, *vcB[1] = {sB.vc};
            int lA[1] = {1024}, lB[1] = {4096};
            KernaWaveFitDecode dA = dec, dB = dec;
            dA.B = 1; dA.q = qA; dA.kc = kcA; dA.ka = kA; dA.vc = vcA; dA.va = vA; dA.L = lA; dA.out = o1;
            dB.B = 1; dB.q = qB; dB.kc = kcB; dB.ka = kB; dB.vc = vcB; dB.va = vB; dB.L = lB; dB.out = o1;
            KernaWaveFitPlan pl = {0}; pl.policy = 1;
            int sp1[1] = {1};
            KernaWfRunStats st;
            double tA[15], tB[15];
            run_decode(&ctx, &dA, &cal, &pl, sp1, 1, &st, o1);
            run_decode(&ctx, &dB, &cal, &pl, sp1, 1, &st, o1);
            for (int r = 0; r < 15; ++r) {
                tA[r] = run_decode(&ctx, &dA, &cal, &pl, sp1, 1, &st, o1);
                tB[r] = run_decode(&ctx, &dB, &cal, &pl, sp1, 1, &st, o1);
            }
            qsort(tA, 15, sizeof(double), cmp_d); qsort(tB, 15, sizeof(double), cmp_d);
            /* HKV CTAs (one per KV head) run sequentially on this 1 thread */
            t_page = (tB[7] - tA[7]) / (24.0 * (double)HKV);   /* 32 - 8 pages */
            t_fix = (tA[7] - (double)HKV * t_page * 8.0) / (double)HKV;
            if (t_page < 0.05) t_page = 0.05;
            if (t_fix < 0.05) t_fix = 0.05;
            /* t_red: one 512-token sequence (4 pages) x1 vs x4 splits at 1 thread */
            int sp4[1] = {4};
            double u1[15], u4[15];
            run_decode(&ctx, &dA, &cal, &pl, sp1, 1, &st, o1);   /* warm (different L, just cache) */
            KernaWaveFitPlan pl4 = pl;
            for (int r = 0; r < 15; ++r) {
                u1[r] = run_decode(&ctx, &dA, &cal, &pl, sp1, 1, &st, o1);    /* 1024 tok = 8 pages, 1 split */
                u4[r] = run_decode(&ctx, &dA, &cal, &pl4, sp4, 1, &st, o1);   /* 8 pages, 4 splits */
            }
            qsort(u1, 15, sizeof(double), cmp_d); qsort(u4, 15, sizeof(double), cmp_d);
            double dT = u4[7] - u1[7];
            int extra_cta = 3 * HKV, extra_part = 3 * HKV;
            t_red = (dT - (double)extra_cta * t_fix) / (double)extra_part;
            if (t_red < 0.0) t_red = 0.0;
            free(o1); free_seq(&sA); free_seq(&sB);
        }

        KernaWaveFitCfg cfg;
        cfg.B = B; cfg.L = Larr; cfg.H = HKV; cfg.W = threads;
        cfg.t_fix = t_fix; cfg.t_page = t_page; cfg.t_red = t_red; cfg.max_splits = 64;

        /* plans: 0 = uniform default (S=1), 1 = uniform best, 2 = WaveFit auto */
        KernaWaveFitPlan plans[3];
        int splits[3][KERNA_WF_MAX_B];
        for (int i = 0; i < B; ++i) { splits[0][i] = 1; }
        plans[0].policy = 0; plans[0].K = 0; plans[0].Pmax = 0; plans[0].S_uniform = 1;
        plans[0].nsplit = B; plans[0].ncta = B * HKV;
        int rc1 = kerna_wavefit_plan(&cfg, 0, &plans[1], splits[1]);
        int rc2 = kerna_wavefit_plan(&cfg, 2, &plans[2], splits[2]);
        if (rc1 != 0) plans[1] = plans[0];
        if (rc2 != 0) plans[2] = plans[0];
        /* fill plan[0] cost fields via eval */
        { KernaWaveFitPlan tmp; if (kerna_wavefit_eval(&cfg, splits[0], 0, &tmp) == 0) { plans[0].ncta = tmp.ncta; plans[0].pages_max = tmp.pages_max; plans[0].pages_mean = tmp.pages_mean; plans[0].balance = tmp.balance; plans[0].t_hat = tmp.t_hat; } }

        double us[3][64], par[3][64];
        KernaWfRunStats st[3];
        double rel[3];
        for (int arm = 0; arm < 3; ++arm) { run_decode(&ctx, &dec, &cfg, &plans[arm], splits[arm], threads, &st[arm], out); }
        for (int r = 0; r < reps; ++r) {
            for (int a = 0; a < 3; ++a) {
                int arm = (r & 1) ? (2 - a) : a;   /* alternate order */
                KernaWfRunStats sr;
                us[arm][r] = run_decode(&ctx, &dec, &cfg, &plans[arm], splits[arm], threads, &sr, out);
                double mx = 0;
                for (int w = 0; w < threads; ++w) if (sr.slot_us[w] > mx) mx = sr.slot_us[w];
                par[arm][r] = mx;
                st[arm] = sr;
            }
        }
        /* recompute each arm's rel L2 from a fresh decode of that arm */
        for (int arm = 0; arm < 3; ++arm) {
            run_decode(&ctx, &dec, &cfg, &plans[arm], splits[arm], threads, NULL, out);
            double worst = 0;
            for (int i = 0; i < B; ++i) {
                double e = rel_l2(out + (size_t)i * HQ * DH, seq[i].ref, HQ * DH);
                if (e > worst) worst = e;
            }
            rel[arm] = worst;
        }
        double med[3], mn[3], pmed[3];
        for (int arm = 0; arm < 3; ++arm) {
            qsort(us[arm], reps, sizeof(double), cmp_d);
            med[arm] = us[arm][reps / 2];
            mn[arm] = us[arm][0];
            qsort(par[arm], reps, sizeof(double), cmp_d);
            pmed[arm] = par[arm][reps / 2];
        }
        if (!first_b) printf(",");
        first_b = 0;
        printf("{\"name\":\"%s\",\"B\":%d,\"HQ\":%d,\"HKV\":%d,\"DH\":%d,\"threads\":%d,", bd->name, B, HQ, HKV, DH, threads);
        printf("\"calib\":{\"t_fix\":%.4f,\"t_page\":%.4f,\"t_red\":%.4f},", t_fix, t_page, t_red);
        printf("\"arms\":[");
        for (int arm = 0; arm < 3; ++arm) {
            const char *nm = arm == 0 ? "uniform_default" : arm == 1 ? "uniform_best" : "wavefit";
            printf("%s{\"arm\":\"%s\",\"us\":%.2f,\"us_min\":%.2f,\"par_us\":%.2f,\"rel_l2\":%.3e,\"policy\":%d,\"K\":%d,\"Pmax\":%d,\"S_uniform\":%d,"
                   "\"nsplit\":%d,\"ncta\":%d,\"t_hat\":%.2f,\"pages_max\":%.0f,\"pages_mean\":%.2f,\"balance_planned\":%.3f,"
                   "\"balance_measured\":%.3f,\"slot_us\":[",
                   arm ? "," : "", nm, med[arm], mn[arm], pmed[arm], rel[arm], plans[arm].policy, plans[arm].K, plans[arm].Pmax,
                   plans[arm].S_uniform, plans[arm].nsplit, plans[arm].ncta, plans[arm].t_hat,
                   plans[arm].pages_max, plans[arm].pages_mean, st[arm].balance_planned, st[arm].balance_measured);
            for (int w = 0; w < threads; ++w) printf("%s%.0f", w ? "," : "", st[arm].slot_us[w]);
            printf("],\"splits\":[");
            for (int i = 0; i < B; ++i) printf("%s%d", i ? "," : "", splits[arm][i]);
            printf("]}");
        }
        printf("]}");
        fflush(stdout);
        for (int i = 0; i < B; ++i) free_seq(&seq[i]);
        free(out);
    }
    printf("],\"loadavg_end\":%.2f}\n", loadavg_1m());
    return 0;
}
