/* v1.28.0 C test: WaveFit-style mixed-length KV decode split scheduler +
 * split-KV pc4 (INT4 per-channel affine, page = 128 tokens) decode attention
 * (runtime/kerna_wavefit.h, included by runtime/kerna.h).
 *
 *   T1  scheduler invariants: feasibility (sum S_i <= K*floor(W/H)),
 *       proportional splits == ceil(P_i/Pmax) and Pmax minimal for its wave
 *       budget, uniform arms share one split count, ncta/nsplit/t_hat/
 *       balance accounting, auto (policy 2) never worse than uniform-only or
 *       proportional-only, the fewest-CTAs-within-1.5% selection rule,
 *       invalid input handling.
 *   T2  decode vs an f64 reference computed from the dequantized cache:
 *       GQA configs (HQ 4..8, HKV 1..4, DH 16/32/64) x tail lengths (1, 127,
 *       128, 129, 255, 256, 257, 1000, mixed batches) x forced splits
 *       {1, 2, 4, 7} and the WaveFit auto plan; rel L2 <= 1e-4.
 *   T3  split invariance: S=1 vs S=2/3/7 partial merge agree (<= 1e-5).
 *   T4  thread invariance: 1T vs 4T decode bit-identical; repeated calls
 *       deterministic.
 *   T5  edges: L=1, zero q, zero metadata (uniform attention), large logits
 *       (softmax saturation), no NaN/Inf in any output.
 *   T6  run stats: planned slot pages sum to total CTA pages, measured slot
 *       balance in (0,1], ncta/nsplit match the plan, calibration sanity.
 *
 * Prints V128W_TESTS=<n> V128W_FAILS=<n> and V128W_TESTS_PASS.
 */
#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif
#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include <stdlib.h>
#include <math.h>
#include "kerna.h"

static int g_tests = 0, g_fails = 0;
static double g_worst_rel = 0.0;
#define CHECK(cond, msg) do { ++g_tests; if (!(cond)) { ++g_fails; printf("FAIL: %s (line %d)\n", msg, __LINE__); } } while (0)

static uint32_t g_rs = 0x1280FACEu;
static uint32_t u32(void) { g_rs ^= g_rs << 13; g_rs ^= g_rs >> 17; g_rs ^= g_rs << 5; return g_rs; }
static float frand(void) { return (float)((double)(u32() >> 8) / 16777216.0 * 2.0 - 1.0); }

typedef struct {
    int L, P;
    float *q;
    uint8_t *kc, *vc;
    float *ka, *va;
    double *ref;
} TSeq;

static void tseq_build(TSeq *s, int L, int HQ, int HKV, int DH, float qscale, float kvscale) {
    int DKV = HKV * DH;
    memset(s, 0, sizeof(*s));
    s->L = L;
    s->P = kerna_wavefit_pages(L);
    s->q = (float *)calloc((size_t)HQ * DH, 4);
    for (int i = 0; i < HQ * DH; ++i) s->q[i] = frand() * qscale;
    int rows = s->P * KERNA_WF_PAGE;
    int row_bytes = DKV / 2;
    s->kc = (uint8_t *)calloc((size_t)rows * row_bytes, 1);
    s->vc = (uint8_t *)calloc((size_t)rows * row_bytes, 1);
    s->ka = (float *)calloc((size_t)s->P * DKV, 4);
    s->va = (float *)calloc((size_t)s->P * DKV, 4);
    float *kf = (float *)calloc((size_t)L * DKV, 4), *vf = (float *)calloc((size_t)L * DKV, 4);
    for (int i = 0; i < L * DKV; ++i) { kf[i] = frand() * kvscale; vf[i] = frand() * kvscale; }
    kerna_wf_quant_pages(kf, vf, L, DKV, s->kc, s->ka, s->vc, s->va);
    free(kf); free(vf);
    s->ref = (double *)calloc((size_t)HQ * DH, 8);
    float *kd = (float *)malloc(sizeof(float) * (size_t)L * DKV);
    float *vd = (float *)malloc(sizeof(float) * (size_t)L * DKV);
    kerna_wf_dequant(s->kc, s->ka, L, DKV, kd);
    kerna_wf_dequant(s->vc, s->va, L, DKV, vd);
    int HG = HQ / HKV;
    double scale = 1.0 / sqrt((double)DH);
    double *sc = (double *)malloc(sizeof(double) * (size_t)L);
    for (int h = 0; h < HQ; ++h) {
        int g = h / HG;
        double mx = -1e300;
        for (int j = 0; j < L; ++j) {
            double acc = 0;
            for (int d = 0; d < DH; ++d) acc += (double)s->q[h * DH + d] * (double)kd[(size_t)j * DKV + g * DH + d];
            sc[j] = acc * scale;
            if (sc[j] > mx) mx = sc[j];
        }
        double sum = 0;
        for (int d = 0; d < DH; ++d) s->ref[h * DH + d] = 0;
        for (int j = 0; j < L; ++j) {
            double e = exp(sc[j] - mx);
            sum += e;
            for (int d = 0; d < DH; ++d) s->ref[h * DH + d] += e * (double)vd[(size_t)j * DKV + g * DH + d];
        }
        for (int d = 0; d < DH; ++d) s->ref[h * DH + d] = sum > 0 ? s->ref[h * DH + d] / sum : 0.0;
    }
    free(kd); free(vd); free(sc);
}
static void tseq_free(TSeq *s) { free(s->q); free(s->kc); free(s->vc); free(s->ka); free(s->va); free(s->ref); }

static double rel_l2_vs_ref(const float *o, const double *ref, int n) {
    double num = 0, den = 0;
    for (int i = 0; i < n; ++i) { double d = (double)o[i] - ref[i]; num += d * d; den += ref[i] * ref[i]; }
    return den > 0 ? sqrt(num / den) : sqrt(num);
}
static float max_abs_diff(const float *a, const float *b, int n) {
    float m = 0;
    for (int i = 0; i < n; ++i) { float d = fabsf(a[i] - b[i]); if (d > m) m = d; }
    return m;
}
static int all_finite(const float *a, int n) {
    for (int i = 0; i < n; ++i) if (!(a[i] == a[i]) || a[i] > 1e30f || a[i] < -1e30f) return 0;
    return 1;
}

/* Decode a batch with an explicit split array (order policy 0 = batch order).
 * Returns 0 on success and fills st (if not NULL). */
static int decode_forced(KernaCtx *ctx, TSeq *seq, int B, int HQ, int HKV, int DH,
                         const int *splits, int threads, float *out, KernaWfRunStats *st) {
    const float *qp[KERNA_WF_MAX_B]; const uint8_t *kcp[KERNA_WF_MAX_B], *vcp[KERNA_WF_MAX_B];
    const float *kap[KERNA_WF_MAX_B], *vap[KERNA_WF_MAX_B];
    int L[KERNA_WF_MAX_B];
    for (int i = 0; i < B; ++i) {
        qp[i] = seq[i].q; kcp[i] = seq[i].kc; kap[i] = seq[i].ka; vcp[i] = seq[i].vc; vap[i] = seq[i].va; L[i] = seq[i].L;
    }
    KernaWaveFitDecode dec = {B, HQ, HKV, DH, HKV * DH, 0.0f, qp, kcp, kap, vcp, vap, L, out};
    KernaWaveFitCfg cfg;
    cfg.B = B; cfg.L = L; cfg.H = HKV; cfg.W = threads;
    cfg.t_fix = 0.5; cfg.t_page = 4.0; cfg.t_red = 0.1; cfg.max_splits = KERNA_WF_MAX_SPLITS;
    KernaWaveFitPlan pl;
    memset(&pl, 0, sizeof pl);
    pl.policy = 0;
    KernaWfCta ctas[KERNA_WF_MAX_CTAS];
    double sp[KERNA_WF_MAX_SLOTS];
    int ncta = kerna_wavefit_build_plan(&cfg, &pl, splits, ctas, KERNA_WF_MAX_CTAS, sp);
    if (ncta < 0) return -1;
    return kerna_wavefit_decode(ctx, &dec, ctas, ncta, threads, splits, st);
}

/* T1: scheduler invariants */
static void test_scheduler(void) {
    struct { int B, H, W; int L[16]; } cases[] = {
        {8, 1, 4, {4096, 2048, 1024, 512, 256, 192, 128, 128}},
        {16, 2, 4, {4096, 3072, 2048, 1024, 512, 512, 256, 256, 256, 192, 128, 128, 128, 128, 128, 128}},
        {4, 1, 4, {4096, 256, 128, 128}},
        {6, 4, 4, {1000, 600, 300, 200, 150, 130}},
        {3, 8, 4, {700, 500, 200}},              /* W < H: cap = 1 split per wave */
        {1, 1, 4, {4097}},
        {5, 1, 1, {512, 256, 128, 128, 128}},    /* single slot */
        {4, 2, 8, {2048, 1024, 512, 256}},
    };
    int ncases = (int)(sizeof(cases) / sizeof(cases[0]));
    for (int ci = 0; ci < ncases; ++ci) {
        int B = cases[ci].B, H = cases[ci].H, W = cases[ci].W;
        KernaWaveFitCfg cfg;
        cfg.B = B; cfg.L = cases[ci].L; cfg.H = H; cfg.W = W;
        cfg.t_fix = 0.5; cfg.t_page = 4.0; cfg.t_red = 0.1; cfg.max_splits = 64;
        int cap = W / H; if (cap < 1) cap = 1;
        KernaWaveFitPlan p[3];
        int sp[3][KERNA_WF_MAX_B];
        for (int pol = 0; pol < 3; ++pol) {
            memset(&p[pol], 0, sizeof p[pol]);
            int rc = kerna_wavefit_plan(&cfg, pol, &p[pol], sp[pol]);
            CHECK(rc == 0, "plan rc == 0");
            if (rc != 0) continue;
            int nsplit = 0, ncta = 0, maxP = 1;
            for (int i = 0; i < B; ++i) {
                int P = kerna_wavefit_pages(cfg.L[i]);
                if (P > maxP) maxP = P;
                CHECK(sp[pol][i] >= 1, "splits >= 1");
                CHECK(sp[pol][i] <= P, "splits <= pages");
                nsplit += sp[pol][i];
                ncta += sp[pol][i] * H;
            }
            CHECK(p[pol].nsplit == nsplit, "plan.nsplit == sum splits");
            CHECK(p[pol].ncta == ncta, "plan.ncta == sum splits * H");
            CHECK(p[pol].nwave == (ncta + W - 1) / W, "plan.nwave");
            CHECK(nsplit <= p[pol].K * cap, "feasible: sum splits <= K*floor(W/H)");
            CHECK(p[pol].t_fix == 0.0, "t_fix inside t_run");
            CHECK(fabs(p[pol].t_hat - (p[pol].t_run + p[pol].t_red)) < 1e-9, "t_hat == t_run + t_red");
            CHECK(p[pol].balance > 0.0 && p[pol].balance <= 1.0 + 1e-12, "balance in (0,1]");
            CHECK(p[pol].pages_max >= p[pol].pages_mean - 1e-9, "pages_max >= pages_mean");
            if (pol == 0) {
                CHECK(p[0].policy == 0 && p[0].S_uniform >= 1, "uniform plan fields");
                for (int i = 0; i < B; ++i) {
                    int P = kerna_wavefit_pages(cfg.L[i]);
                    int want = p[0].S_uniform > P ? P : p[0].S_uniform;
                    CHECK(sp[0][i] == want, "uniform split count (page-clamped)");
                }
            }
            if (pol == 1) {
                CHECK(p[1].policy == 1 && p[1].Pmax >= 2 || maxP < 2, "proportional plan fields");
                if (p[1].Pmax >= 2) {
                    int tot = 0;
                    for (int i = 0; i < B; ++i) {
                        int P = kerna_wavefit_pages(cfg.L[i]);
                        int want = kerna_wf_ceil_div(P, p[1].Pmax);
                        if (want < 1) want = 1;
                        if (want > P) want = P;
                        CHECK(sp[1][i] == want, "proportional split == ceil(P/Pmax)");
                        tot += want;
                    }
                    CHECK(tot <= p[1].K * cap, "proportional feasible at Pmax");
                    if (p[1].Pmax > 2) {
                        int tot_prev = 0;
                        for (int i = 0; i < B; ++i) {
                            int P = kerna_wavefit_pages(cfg.L[i]);
                            int s2 = kerna_wf_ceil_div(P, p[1].Pmax - 1);
                            if (s2 < 1) s2 = 1;
                            if (s2 > P) s2 = P;
                            if (s2 > 64) s2 = 64;
                            tot_prev += s2;
                        }
                        CHECK(tot_prev > p[1].K * cap, "Pmax is minimal for its wave budget");
                    }
                }
            }
            /* CTA build consistency */
            KernaWaveFitPlan tmp = p[pol];
            tmp.policy = pol == 1 ? 1 : 0;
            KernaWfCta ctas[KERNA_WF_MAX_CTAS];
            double spg[KERNA_WF_MAX_SLOTS];
            int n = kerna_wavefit_build_plan(&cfg, &tmp, sp[pol], ctas, KERNA_WF_MAX_CTAS, spg);
            CHECK(n == ncta, "build_plan ncta matches");
            double sum = 0, mx = 0;
            for (int w = 0; w < W; ++w) { sum += spg[w]; if (spg[w] > mx) mx = spg[w]; }
            CHECK(fabs(mx - p[pol].pages_max) < 1e-9, "build_plan pages_max == plan.pages_max");
            CHECK(sum > 0 && fabs((sum / W) / mx - p[pol].balance) < 1e-9, "build_plan balance == plan.balance");
            for (int a = 0; a < n; ++a) {
                CHECK(ctas[a].slot >= 0 && ctas[a].slot < W, "cta slot in range");
                CHECK(ctas[a].p1 > ctas[a].p0, "cta page range non-empty");
            }
        }
        /* auto never worse than either single-policy family */
        /* WaveFit choice rule: the auto plan is the fewest-CTA candidate within
         * 1.5% of the lowest predicted T_hat of the whole candidate pool, so it
         * is within 1.5% of each single-policy family's own pick. */
        CHECK(p[2].t_hat <= 1.015 * p[0].t_hat + 1e-9, "auto t_hat within 1.5% of uniform-only pick");
        CHECK(p[2].t_hat <= 1.015 * p[1].t_hat + 1e-9, "auto t_hat within 1.5% of proportional-only pick");
        CHECK(p[2].t_hat <= p[0].t_hat + 1e-9 || p[2].ncta <= p[0].ncta, "auto either better t_hat or fewer CTAs (uniform)");
        CHECK(p[2].t_hat <= p[1].t_hat + 1e-9 || p[2].ncta <= p[1].ncta, "auto either better t_hat or fewer CTAs (proportional)");
    }
    /* fewest-CTAs-within-1.5% rule: with t_red = 0, two candidates tie on t_hat
     * -> the one with fewer CTAs must be chosen */
    {
        KernaWaveFitCfg cfg;
        int L[3] = {4096, 128, 128};
        cfg.B = 3; cfg.L = L; cfg.H = 1; cfg.W = 4;
        cfg.t_fix = 0.0; cfg.t_page = 4.0; cfg.t_red = 0.0; cfg.max_splits = 64;
        KernaWaveFitPlan pl; int sp[8];
        int rc = kerna_wavefit_plan(&cfg, 2, &pl, sp);
        CHECK(rc == 0, "tie-rule plan rc == 0");
        if (rc == 0) {
            /* ideal makespan = (32+1+1)/4 = 8.5 pages -> 9 pages per slot;
             * proportional Pmax=4 gives 8 CTAs of <=4 pages (makespan 9) */
            CHECK(pl.ncta <= 12, "fewest-CTAs rule keeps CTA count small");
            CHECK(pl.pages_max <= 10.0, "tie-rule plan balances to <= 10 pages/slot");
        }
    }
    /* invalid input */
    {
        KernaWaveFitCfg cfg; int L[2] = {128, 128}; KernaWaveFitPlan pl; int sp[4];
        cfg.B = 0; cfg.L = L; cfg.H = 1; cfg.W = 4; cfg.t_fix = 0; cfg.t_page = 1; cfg.t_red = 0; cfg.max_splits = 8;
        CHECK(kerna_wavefit_plan(&cfg, 2, &pl, sp) != 0, "B=0 rejected");
        cfg.B = 2; cfg.H = 0;
        CHECK(kerna_wavefit_plan(&cfg, 2, &pl, sp) != 0, "H=0 rejected");
        cfg.H = 1; cfg.W = 64;
        CHECK(kerna_wavefit_plan(&cfg, 2, &pl, sp) != 0, "W>32 rejected");
        cfg.W = 4; cfg.B = 2;
        CHECK(kerna_wavefit_plan(&cfg, 2, &pl, sp) == 0, "valid tiny batch ok");
    }
}

/* T2/T3/T4/T5/T6: decode paths */
static void test_decode(KernaCtx *ctx) {
    struct { int HQ, HKV, DH; } cfgs[] = {
        {4, 1, 32}, {4, 1, 16}, {8, 2, 64}, {2, 1, 64}, {4, 2, 16}, {4, 4, 16}, {8, 4, 32}, {2, 1, 8},
    };
    int ncfg = (int)(sizeof(cfgs) / sizeof(cfgs[0]));
    const int lens_tail[] = {1, 2, 64, 127, 128, 129, 200, 255, 256, 257, 383, 1000};
    int ntail = (int)(sizeof(lens_tail) / sizeof(lens_tail[0]));
    float *out = (float *)calloc((size_t)KERNA_WF_MAX_B * 8 * 64, 4);
    float *out2 = (float *)calloc((size_t)KERNA_WF_MAX_B * 8 * 64, 4);

    for (int ci = 0; ci < ncfg; ++ci) {
        int HQ = cfgs[ci].HQ, HKV = cfgs[ci].HKV, DH = cfgs[ci].DH;
        for (int li = 0; li < ntail; ++li) {
            int L = lens_tail[li];
            TSeq s;
            tseq_build(&s, L, HQ, HKV, DH, 0.6f, 0.5f);
            int splits[1];
            int maxs = kerna_wavefit_pages(L);
            int slist[4] = {1, 2, 3, 7};
            for (int si = 0; si < 4; ++si) {
                int S = slist[si];
                if (S > maxs) S = maxs;
                splits[0] = S;
                memset(out, 0, sizeof(float) * (size_t)HQ * DH);
                int rc = decode_forced(ctx, &s, 1, HQ, HKV, DH, splits, 4, out, NULL);
                CHECK(rc == 0, "decode rc == 0");
                double e = rel_l2_vs_ref(out, s.ref, HQ * DH);
                if (e > g_worst_rel) g_worst_rel = e;
                CHECK(e <= 1.0e-4, "decode rel L2 vs f64 reference <= 1e-4");
                CHECK(all_finite(out, HQ * DH), "decode finite");
            }
            /* split invariance vs S=1 */
            splits[0] = 1;
            decode_forced(ctx, &s, 1, HQ, HKV, DH, splits, 4, out, NULL);
            for (int si = 1; si < 4; ++si) {
                int S = slist[si]; if (S > maxs) S = maxs;
                if (S == 1) continue;
                splits[0] = S;
                decode_forced(ctx, &s, 1, HQ, HKV, DH, splits, 4, out2, NULL);
                float md = max_abs_diff(out, out2, HQ * DH);
                double rel = 0, den = 0;
                for (int q = 0; q < HQ * DH; ++q) { double d = (double)out[q] - out2[q]; rel += d * d; den += (double)out[q] * out[q]; }
                rel = den > 0 ? sqrt(rel / den) : sqrt(rel);
                if (!(rel <= 1.0e-5)) printf("  [ctx cfg%d HQ%d HKV%d DH%d L=%d S=%d rel=%.3e]\n", ci, HQ, HKV, DH, L, S, rel);
                CHECK(rel <= 1.0e-5, "split invariance S=1 vs S>1 <= 1e-5 rel");
                CHECK(md < 1e30f, "split invariance finite");
                /* thread invariance: same S at 1 thread == 4 threads, bit-identical */
                float *out3 = (float *)calloc((size_t)HQ * DH, 4);
                splits[0] = S;
                decode_forced(ctx, &s, 1, HQ, HKV, DH, splits, 1, out3, NULL);
                if (memcmp(out2, out3, sizeof(float) * (size_t)HQ * DH) != 0) printf("  [1T4T cfg%d HQ%d HKV%d DH%d L=%d S=%d]\n", ci, HQ, HKV, DH, L, S);
                CHECK(memcmp(out2, out3, sizeof(float) * (size_t)HQ * DH) == 0, "1T vs 4T bit-identical");
                free(out3);
            }
            tseq_free(&s);
        }
    }

    /* mixed-length batch with the WaveFit auto plan (several GQA configs) */
    struct { int HQ, HKV, DH, B; int L[16]; } batches[] = {
        {4, 1, 32, 8, {4096, 2048, 1024, 512, 256, 192, 128, 128, 0, 0, 0, 0, 0, 0, 0, 0}},
        {8, 2, 64, 6, {1024, 512, 257, 200, 129, 128, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}},
        {4, 4, 16, 5, {700, 383, 256, 129, 64, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}},
        {4, 2, 32, 16, {512, 512, 384, 256, 256, 200, 129, 128, 128, 128, 100, 64, 33, 17, 8, 1}},
    };
    int nbat = (int)(sizeof(batches) / sizeof(batches[0]));
    for (int bi = 0; bi < nbat; ++bi) {
        int HQ = batches[bi].HQ, HKV = batches[bi].HKV, DH = batches[bi].DH, B = batches[bi].B;
        TSeq seq[16];
        for (int i = 0; i < B; ++i) tseq_build(&seq[i], batches[bi].L[i], HQ, HKV, DH, 0.6f, 0.5f);
        const float *qp[16]; const uint8_t *kcp[16], *vcp[16]; const float *kap[16], *vap[16]; int L[16];
        for (int i = 0; i < B; ++i) { qp[i] = seq[i].q; kcp[i] = seq[i].kc; kap[i] = seq[i].ka; vcp[i] = seq[i].vc; vap[i] = seq[i].va; L[i] = seq[i].L; }
        KernaWaveFitDecode dec = {B, HQ, HKV, DH, HKV * DH, 0.0f, qp, kcp, kap, vcp, vap, L, out};
        KernaWaveFitCfg cfg;
        cfg.B = B; cfg.L = L; cfg.H = HKV; cfg.W = 4;
        cfg.t_fix = 0.5; cfg.t_page = 4.0; cfg.t_red = 0.1; cfg.max_splits = 64;
        for (int pol = 0; pol < 3; ++pol) {
            KernaWaveFitPlan pl; int splits[KERNA_WF_MAX_B];
            int rc = kerna_wavefit_plan(&cfg, pol, &pl, splits);
            CHECK(rc == 0, "batch plan rc == 0");
            if (rc != 0) continue;
            KernaWfCta ctas[KERNA_WF_MAX_CTAS]; double spg[KERNA_WF_MAX_SLOTS];
            int ncta = kerna_wavefit_build_plan(&cfg, &pl, splits, ctas, KERNA_WF_MAX_CTAS, spg);
            CHECK(ncta == pl.ncta, "batch build ncta == plan ncta");
            KernaWfRunStats st;
            int drc = kerna_wavefit_decode(ctx, &dec, ctas, ncta, 4, splits, &st);
            CHECK(drc == 0, "batch decode rc == 0");
            double worst = 0;
            for (int i = 0; i < B; ++i) {
                double e = rel_l2_vs_ref(out + (size_t)i * HQ * DH, seq[i].ref, HQ * DH);
                if (e > worst) worst = e;
            }
            if (worst > g_worst_rel) g_worst_rel = worst;
            CHECK(worst <= 1.0e-4, "batch decode rel L2 <= 1e-4");
            /* T6 stats */
            CHECK(st.ncta == pl.ncta && st.nsplit == pl.nsplit && st.nslots == 4, "stats counts match plan");
            double sump = 0, mxp = 0;
            for (int w = 0; w < 4; ++w) { sump += spg[w]; if (spg[w] > mxp) mxp = spg[w]; }
            double totpages = 0;
            for (int i = 0; i < B; ++i) totpages += (double)kerna_wavefit_pages(L[i]) * HKV;
            CHECK(fabs(sump - totpages) < 1e-9, "planned slot pages sum to total CTA pages");
            CHECK(st.balance_measured > 0.0 && st.balance_measured <= 1.0 + 1e-9, "measured balance in (0,1]");
            CHECK(fabs(pl.balance - (sump / 4.0) / mxp) < 1e-9, "plan balance == mean/max planned pages");
            CHECK(st.wall_us > 0.0, "wall_us positive");
            /* determinism: repeat with same plan -> bit-identical */
            float *cp = (float *)malloc(sizeof(float) * (size_t)B * HQ * DH);
            memcpy(cp, out, sizeof(float) * (size_t)B * HQ * DH);
            dec.out = out2;
            kerna_wavefit_decode(ctx, &dec, ctas, ncta, 4, splits, NULL);
            CHECK(memcmp(cp, out2, sizeof(float) * (size_t)B * HQ * DH) == 0, "repeated decode bit-identical");
            /* 1-slot plan (W=1: every CTA on slot 0) bit-identical to the 4-slot run */
            {
                KernaWaveFitCfg c1 = cfg; c1.W = 1;
                KernaWaveFitPlan p1 = pl; p1.policy = pl.policy == 1 ? 1 : 0;
                KernaWfCta ctas1[KERNA_WF_MAX_CTAS];
                int n1 = kerna_wavefit_build_plan(&c1, &p1, splits, ctas1, KERNA_WF_MAX_CTAS, NULL);
                CHECK(n1 == ncta, "W=1 build has same CTA count");
                dec.out = out2;
                kerna_wavefit_decode(ctx, &dec, ctas1, n1, 1, splits, NULL);
                CHECK(memcmp(cp, out2, sizeof(float) * (size_t)B * HQ * DH) == 0, "nslots=1 decode bit-identical");
            }
            free(cp);
            dec.out = out;
        }
        for (int i = 0; i < B; ++i) tseq_free(&seq[i]);
    }

    /* T5 edges */
    {
        int HQ = 4, HKV = 1, DH = 32;
        /* zero metadata: all values decode to 0 -> out must be 0 (finite) */
        TSeq s;
        tseq_build(&s, 300, HQ, HKV, DH, 1.0f, 0.0f);
        int splits[1] = {3};
        decode_forced(ctx, &s, 1, HQ, HKV, DH, splits, 4, out, NULL);
        CHECK(all_finite(out, HQ * DH), "zero-kv output finite");
        double e0 = rel_l2_vs_ref(out, s.ref, HQ * DH);
        CHECK(e0 <= 1.0e-6, "zero-kv output matches reference");
        tseq_free(&s);
        /* large logits: softmax saturates, still finite and matches reference */
        tseq_build(&s, 700, HQ, HKV, DH, 8.0f, 2.0f);
        int sp2[1] = {4};
        decode_forced(ctx, &s, 1, HQ, HKV, DH, sp2, 4, out, NULL);
        CHECK(all_finite(out, HQ * DH), "large-logit output finite");
        double e1 = rel_l2_vs_ref(out, s.ref, HQ * DH);
        CHECK(e1 <= 1.0e-4, "large-logit rel L2 <= 1e-4");
        tseq_free(&s);
        /* zero q: uniform attention over values */
        tseq_build(&s, 513, HQ, HKV, DH, 0.0f, 0.5f);
        int sp3[1] = {2};
        decode_forced(ctx, &s, 1, HQ, HKV, DH, sp3, 4, out, NULL);
        CHECK(all_finite(out, HQ * DH), "zero-q output finite");
        double e2 = rel_l2_vs_ref(out, s.ref, HQ * DH);
        CHECK(e2 <= 1.0e-4, "zero-q rel L2 <= 1e-4");
        tseq_free(&s);
        /* DH=48 (non power of two, multiple of 16) and DH=24 (scalar path) */
        int dhx[2] = {48, 24};
        for (int k = 0; k < 2; ++k) {
            tseq_build(&s, 400, 4, 1, dhx[k], 0.6f, 0.5f);
            int spx[1] = {3};
            decode_forced(ctx, &s, 1, 4, 1, dhx[k], spx, 4, out, NULL);
            double e = rel_l2_vs_ref(out, s.ref, 4 * dhx[k]);
            if (!(e <= 1.0e-4)) printf("  [DH=%d rel=%.3e]\n", dhx[k], e);
            CHECK(e <= 1.0e-4, "DH=48/24 rel L2 <= 1e-4");
            tseq_free(&s);
        }
    }
    free(out); free(out2);
}

int main(void) {
    KernaCtx ctx;
    kerna_ctx_init(&ctx, (size_t)1 << 24);
    test_scheduler();
    test_decode(&ctx);
    kerna_ctx_free(&ctx);
    printf("V128W_MAX_REL_L2=%.3e\n", g_worst_rel);
    printf("V128W_TESTS=%d\nV128W_FAILS=%d\n", g_tests, g_fails);
    if (g_fails == 0) printf("V128W_TESTS_PASS\n");
    return g_fails == 0 ? 0 : 1;
}
