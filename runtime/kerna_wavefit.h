/*
 * Kerna runtime (kerna_wavefit.h) - v1.28.0
 * WaveFit-style mixed-length KV-decode split scheduler + split-KV pc4
 * (INT4 per-channel affine, group = 128 tokens = 1 page) decode attention.
 *
 * Clean-room pure C11 implementation of the WaveFit principles only
 * (arXiv:2612.48034, "WaveFit: Wave-Aware Split Selection for INT4 KV-Cache
 * Decode Attention", Lai & Hsu).  No external code was copied; every formula
 * below is re-derived for this runtime's own pc4 cache format
 * (kerna_flash_attn_decode_gala_pc4) and its own worker pool.
 *
 * ---------------------------------------------------------------------------
 * What is borrowed as a principle (paper sections 3.2, 4.1)
 * ---------------------------------------------------------------------------
 *   pages        P_i = ceil(L_i / 128)   (128 = pc4 group = WaveFit page)
 *   wave slots   W CTA slots; one split costs H CTAs (one per KV head), so a
 *                wave holds floor(W/H) splits
 *   budgets      K in {1,2,3,4,6,8,12,16,24,32} waves; K_min = ceil(B / floor(W/H))
 *   uniform      every sequence gets the SAME split count S (FOSCAR default)
 *   proportional S_i = ceil(P_i / Pmax) with the smallest integer page cap
 *                Pmax >= 2 such that sum_i S_i <= K * floor(W/H)
 *   cost model   T_hat = T_fix + T_run + T_red, where T_run is a deterministic
 *                list-schedule simulation over the W slots (proportional:
 *                longest split first; uniform: batch order) and T_red is the
 *                partial-output merge cost
 *   choice       fewest CTAs among the candidates within 1.5% of the lowest
 *                predicted T_hat
 *
 * ---------------------------------------------------------------------------
 * Split-KV pc4 decode kernel
 * ---------------------------------------------------------------------------
 * One CTA task = (sequence, split, kv head): it walks its page range with an
 * online softmax and writes one partial (m, l, acc[DH]) per query head of
 * that KV head.  Key scores use the pc4 fused dot
 *
 *     score_j = scale * ( sum_d (q[d]*s_k[d]) * code_j[d] + sum_d q[d]*z_k[d] )
 *
 * (s_k, z_k are the f16 per-(channel, page) metadata, codes are unsigned
 * 4-bit nibbles, d even = low nibble).  Value accumulation folds the zero
 * point once per page:
 *
 *     acc[d] = acc[d] * exp(m_old - m_new) + s_v[d] * sum_j e_j*code_j[d]
 *                                          + z_v[d] * sum_j e_j
 *
 * The reduction merges the S_i partials of a sequence with log-sum-exp:
 *
 *     m = max_s m_s,  l = sum_s l_s e^{m_s - m},  acc = sum_s acc_s e^{m_s - m}
 *     out = acc / l
 *
 * Every entry point is static (single-TU runtime).  The scheduler is pure
 * scalar; the kernel has an AVX-512 chunk path (DH % 16 == 0) and a scalar
 * fallback for any DH.
 */

#ifndef KERNA_WAVEFIT_H
#define KERNA_WAVEFIT_H

#define KERNA_WAVEFIT_V128 1
#define KERNA_WF_PAGE 128
#define KERNA_WF_MAX_B 64
#define KERNA_WF_MAX_SLOTS 32
#define KERNA_WF_MAX_SPLITS 64
#define KERNA_WF_MAX_CTAS 1024
#define KERNA_WF_MAX_CAND 128
#define KERNA_WF_MAX_BUDGETS 10

/* ========================================================================== */
/* Scheduler                                                                  */
/* ========================================================================== */

typedef struct {
    int B;              /* batch size (1..KERNA_WF_MAX_B) */
    const int *L;       /* [B] sequence lengths in tokens (>= 1) */
    int H;              /* CTAs per split = KV heads (>= 1) */
    int W;              /* CTA slots per wave = worker threads (>= 1) */
    double t_fix;       /* us per CTA task (fixed part) */
    double t_page;      /* us per page (128 tokens) inside one CTA task */
    double t_red;       /* us per extra partial merged (per sequence per KV head) */
    int max_splits;     /* per-sequence split cap (<= 0 -> KERNA_WF_MAX_SPLITS) */
} KernaWaveFitCfg;

typedef struct {
    int seq;            /* sequence index */
    int split;          /* split index within the sequence */
    int hkv;            /* KV head index */
    int p0, p1;         /* page range [p0, p1) */
    int slot;           /* assigned CTA slot 0..W-1 */
} KernaWfCta;

typedef struct {
    int policy;         /* 0 = uniform, 1 = proportional */
    int K;              /* wave budget of the chosen candidate */
    int Pmax;           /* page cap (proportional) or 0 */
    int S_uniform;      /* uniform split count (uniform) or 0 */
    int nsplit;         /* sum_i S_i */
    int ncta;           /* nsplit * H */
    int nwave;          /* ceil(ncta / W) */
    double t_fix;       /* 0 (per-CTA fixed cost is inside t_run) */
    double t_run;       /* simulated makespan over the W slots (us), per-CTA t_fix included */
    double t_red;       /* merge cost */
    double t_hat;       /* t_fix + t_run + t_red */
    double pages_mean;  /* mean CTA pages per slot */
    double pages_max;   /* max CTA pages per slot (planned makespan in pages) */
    double balance;     /* pages_mean / pages_max (1.0 = perfect) */
} KernaWaveFitPlan;

static inline int kerna_wf_ceil_div(int a, int b) { return (a + b - 1) / b; }

static double kerna_now_us_wf(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1.0e6 + (double)ts.tv_nsec * 1.0e-3;
}

/* Page count of a sequence. */
static inline int kerna_wavefit_pages(int L) { return kerna_wf_ceil_div(L <= 0 ? 1 : L, KERNA_WF_PAGE); }

/* Build the CTA list for `splits` and assign slots by greedy list scheduling
 * (the earliest-free slot keeps the makespan monotone):
 *   order_prop != 0 : tasks sorted by decreasing page count (longest first),
 *                     ties in (seq, split, hkv) order;
 *   order_prop == 0 : batch order (seq, split, hkv).
 * Returns the number of CTAs or -1 when it does not fit in max_ctas.
 * slot_load[W] = simulated us per slot (t_fix + t_page*pages),
 * slot_pages[W] = pages per slot. */
static int kerna_wavefit_build(const KernaWaveFitCfg *cfg, const int *splits, int order_prop,
                               KernaWfCta *ctas, int max_ctas, double *slot_load, double *slot_pages) {
    int B = cfg->B, H = cfg->H, W = cfg->W;
    int n = 0;
    for (int i = 0; i < B; ++i) {
        int P = kerna_wavefit_pages(cfg->L[i]);
        int S = splits[i];
        if (S < 1) S = 1;
        if (S > P) S = P;
        /* balanced carve of the P pages into exactly S non-empty splits
         * (page counts differ by at most one; S <= P is enforced above) */
        for (int s = 0; s < S; ++s) {
            int p0 = (s * P) / S;
            int p1 = ((s + 1) * P) / S;
            for (int g = 0; g < H; ++g) {
                if (n >= max_ctas) return -1;
                ctas[n].seq = i; ctas[n].split = s; ctas[n].hkv = g;
                ctas[n].p0 = p0; ctas[n].p1 = p1; ctas[n].slot = 0;
                ++n;
            }
        }
    }
    /* insertion-sort by decreasing page count when proportional */
    if (order_prop) {
        for (int a = 1; a < n; ++a) {
            KernaWfCta key = ctas[a];
            int kp = key.p1 - key.p0;
            int b = a - 1;
            while (b >= 0) {
                int bp = ctas[b].p1 - ctas[b].p0;
                int before = (kp > bp) || (kp == bp && key.seq < ctas[b].seq) ||
                             (kp == bp && key.seq == ctas[b].seq && key.split < ctas[b].split);
                if (before) { ctas[b + 1] = ctas[b]; --b; } else break;
            }
            ctas[b + 1] = key;
        }
    }
    for (int w = 0; w < W; ++w) { slot_load[w] = 0.0; slot_pages[w] = 0.0; }
    for (int a = 0; a < n; ++a) {
        int pages = ctas[a].p1 - ctas[a].p0;
        int best = 0;
        for (int w = 1; w < W; ++w)
            if (slot_load[w] < slot_load[best]) best = w;
        ctas[a].slot = best;
        slot_load[best] += cfg->t_fix + cfg->t_page * (double)pages;
        slot_pages[best] += (double)pages;
    }
    return n;
}

/* Evaluate one split assignment: fills the plan (ncta, simulated makespan,
 * reduction cost, T_hat).  Returns 0 on success, -1 if it cannot be built. */
static int kerna_wavefit_eval(const KernaWaveFitCfg *cfg, const int *splits, int order_prop,
                              KernaWaveFitPlan *out) {
    int B = cfg->B, H = cfg->H, W = cfg->W;
    KernaWfCta ctas[KERNA_WF_MAX_CTAS];
    double sl[KERNA_WF_MAX_SLOTS], sp[KERNA_WF_MAX_SLOTS];
    int n = kerna_wavefit_build(cfg, splits, order_prop, ctas, KERNA_WF_MAX_CTAS, sl, sp);
    if (n < 0) return -1;
    int nsplit = 0, extra = 0;
    for (int i = 0; i < B; ++i) {
        int P = kerna_wavefit_pages(cfg->L[i]);
        int S = splits[i] < 1 ? 1 : (splits[i] > P ? P : splits[i]);
        nsplit += S;
        if (S > 1) extra += (S - 1) * H;
    }
    double mk = 0.0, tot_p = 0.0;
    for (int w = 0; w < W; ++w) { if (sl[w] > mk) mk = sl[w]; tot_p += sp[w]; }
    double mean_p = tot_p / (double)W;
    out->nsplit = nsplit;
    out->ncta = n;
    out->nwave = (n + W - 1) / W;
    /* the per-CTA fixed cost (cfg->t_fix) is already inside the slot loads
     * that make up T_run, so the separate T_fix term of the paper's eq. (3)
     * is 0 here and T_hat = T_run + T_red. */
    out->t_fix = 0.0;
    out->t_run = mk;
    out->t_red = cfg->t_red * (double)extra;
    out->t_hat = out->t_run + out->t_red;
    out->pages_mean = mean_p;
    out->pages_max = 0.0;
    for (int w = 0; w < W; ++w) if (sp[w] > out->pages_max) out->pages_max = sp[w];
    out->balance = out->pages_max > 0.0 ? mean_p / out->pages_max : 1.0;
    return 0;
}

/* Scheduler entry point.
 *   policy 0 = uniform only (best uniform split count under the cost model)
 *   policy 1 = proportional only (WaveFit Pmax per wave budget)
 *   policy 2 = auto: both candidate families, WaveFit selection rule
 * Writes the chosen split count per sequence into splits[B] and the plan into
 * *out.  Returns 0 on success. */
static int kerna_wavefit_plan(const KernaWaveFitCfg *cfg, int policy,
                              KernaWaveFitPlan *out, int *splits) {
    int B = cfg->B, H = cfg->H, W = cfg->W;
    if (B < 1 || B > KERNA_WF_MAX_B || H < 1 || W < 1 || W > KERNA_WF_MAX_SLOTS) return -1;
    int cap = W / H;
    if (cap < 1) cap = 1;
    int max_splits = cfg->max_splits > 0 ? cfg->max_splits : KERNA_WF_MAX_SPLITS;
    if (max_splits > KERNA_WF_MAX_SPLITS) max_splits = KERNA_WF_MAX_SPLITS;
    int maxP = 1;
    for (int i = 0; i < B; ++i) {
        int P = kerna_wavefit_pages(cfg->L[i]);
        if (P > maxP) maxP = P;
    }
    int kmin = kerna_wf_ceil_div(B, cap);
    const int budgets[KERNA_WF_MAX_BUDGETS] = {1, 2, 3, 4, 6, 8, 12, 16, 24, 32};

    int have_best = 0;
    KernaWaveFitPlan cand_pool[KERNA_WF_MAX_CAND];
    int cand_splits[KERNA_WF_MAX_CAND][KERNA_WF_MAX_B];
    int ncand = 0;
    double best_t = 0.0;

#define KERNA_WF_TRY_ADD(sp_arr, policy_v, K_v, pmax_v, suni_v, order_prop)               \
    do {                                                                                  \
        int _dup = 0;                                                                     \
        for (int _c = 0; _c < ncand && !_dup; ++_c) {                                     \
            int _same = cand_pool[_c].policy == (policy_v);                               \
            for (int _i = 0; _same && _i < B; ++_i)                                       \
                if (cand_splits[_c][_i] != (sp_arr)[_i]) _same = 0;                       \
            if (_same) _dup = 1;                                                          \
        }                                                                                 \
        if (!_dup && ncand < KERNA_WF_MAX_CAND) {                                         \
            KernaWaveFitPlan _pl;                                                         \
            if (kerna_wavefit_eval(cfg, (sp_arr), (order_prop), &_pl) == 0) {             \
                _pl.policy = (policy_v); _pl.K = (K_v);                                   \
                _pl.Pmax = (pmax_v); _pl.S_uniform = (suni_v);                            \
                if (!have_best || _pl.t_hat < best_t) { best_t = _pl.t_hat; have_best = 1; } \
                cand_pool[ncand] = _pl;                                                   \
                for (int _i = 0; _i < B; ++_i) cand_splits[ncand][_i] = (sp_arr)[_i];     \
                ++ncand;                                                                  \
            }                                                                             \
        }                                                                                 \
    } while (0)

    for (int bi = 0; bi < KERNA_WF_MAX_BUDGETS; ++bi) {
        int K = budgets[bi];
        if (K < kmin) continue;
        int capK = K * cap;                        /* splits allowed in K waves */
        if (capK > B * max_splits) capK = B * max_splits;
        /* ---- uniform candidates: one S for every sequence ---- */
        if (policy != 1) {
            int smax = capK / B;
            if (smax > max_splits) smax = max_splits;
            if (smax > maxP) smax = maxP;
            for (int S = 1; S <= smax; ++S) {
                int nsplit = 0;
                int sp[KERNA_WF_MAX_B];
                for (int i = 0; i < B; ++i) {
                    int P = kerna_wavefit_pages(cfg->L[i]);
                    sp[i] = S > P ? P : S;
                    nsplit += sp[i];
                }
                if (nsplit > capK) continue;
                KERNA_WF_TRY_ADD(sp, 0, K, 0, S, 0);
            }
        }
        /* ---- proportional candidates: smallest Pmax fitting in K waves ---- */
        if (policy != 0) {
            /* feasibility is monotone in Pmax: sum ceil(P_i/Pmax) decreases */
            int lo = 2, hi = maxP, ans = -1;
            while (lo <= hi) {
                int mid = (lo + hi) / 2;
                int tot = 0;
                for (int i = 0; i < B; ++i) {
                    int P = kerna_wavefit_pages(cfg->L[i]);
                    int S = kerna_wf_ceil_div(P, mid);
                    if (S < 1) S = 1;
                    if (S > max_splits) S = max_splits;
                    tot += S;
                }
                if (tot <= capK) { ans = mid; hi = mid - 1; } else lo = mid + 1;
            }
            if (ans > 0) {
                int sp[KERNA_WF_MAX_B];
                for (int i = 0; i < B; ++i) {
                    int P = kerna_wavefit_pages(cfg->L[i]);
                    int S = kerna_wf_ceil_div(P, ans);
                    if (S < 1) S = 1;
                    if (S > max_splits) S = max_splits;
                    if (S > P) S = P;
                    sp[i] = S;
                }
                KERNA_WF_TRY_ADD(sp, 1, K, ans, 0, 1);
            }
        }
    }
    if (!have_best) return -1;
    /* WaveFit choice rule: fewest CTAs among candidates within 1.5% of best T_hat */
    int pick = -1;
    for (int c = 0; c < ncand; ++c) {
        if (cand_pool[c].t_hat > best_t * 1.015) continue;
        if (pick < 0 || cand_pool[c].ncta < cand_pool[pick].ncta ||
            (cand_pool[c].ncta == cand_pool[pick].ncta && cand_pool[c].t_hat < cand_pool[pick].t_hat))
            pick = c;
    }
    if (pick < 0) return -1;
    *out = cand_pool[pick];
    for (int i = 0; i < B; ++i) splits[i] = cand_splits[pick][i];
#undef KERNA_WF_TRY_ADD
    return 0;
}

/* Build the CTA list for a chosen plan (proportional plans are ordered
 * longest split first, uniform plans in batch order).  Fills slot_pages and
 * the predicted slot load; returns ncta or -1. */
static int kerna_wavefit_build_plan(const KernaWaveFitCfg *cfg, const KernaWaveFitPlan *plan,
                                    const int *splits, KernaWfCta *ctas, int max_ctas,
                                    double *slot_pages) {
    double sl[KERNA_WF_MAX_SLOTS], sp[KERNA_WF_MAX_SLOTS];
    int n = kerna_wavefit_build(cfg, splits, plan->policy == 1 ? 1 : 0, ctas, max_ctas, sl, sp);
    if (n < 0) return -1;
    if (slot_pages) for (int w = 0; w < cfg->W; ++w) slot_pages[w] = sp[w];
    return n;
}

/* ========================================================================== */
/* Split-KV pc4 (INT4 per-channel affine, page = 128 tokens) decode attention */
/* ========================================================================== */

typedef struct {
    int B, HQ, HKV, DH, DKV;       /* DKV == HKV*DH, HQ % HKV == 0 */
    float scale;                    /* <= 0 -> 1/sqrt(DH) */
    const float *const *q;          /* [B] -> [HQ*DH] query of the decoded token */
    const uint8_t *const *kc;       /* [B] -> [P_i*128][DKV/2 bytes] key codes */
    const float *const *ka;         /* [B] -> [P_i][DKV] f32 words: low16 f16 scale, high16 f16 zero */
    const uint8_t *const *vc;       /* [B] -> [P_i*128][DKV/2 bytes] value codes */
    const float *const *va;         /* [B] -> [P_i][DKV] */
    const int *L;                   /* [B] sequence lengths (tokens) */
    float *out;                     /* [B][HQ*DH] */
} KernaWaveFitDecode;

typedef struct {
    double wall_us;
    double slot_us[KERNA_WF_MAX_SLOTS];      /* measured busy us per slot */
    double slot_pages[KERNA_WF_MAX_SLOTS];   /* planned pages per slot */
    int ncta, nsplit, nslots;
    double balance_measured;                  /* mean busy / max busy */
    double balance_planned;                   /* mean pages / max pages */
} KernaWfRunStats;

/* ---- one query head over a page range: partial (m, l, acc) ---------------- */
static void kerna_wf_partial_head(const KernaWaveFitDecode *d, int i, int hkv, int h,
                                  int p0, int p1, float *out_m, float *out_l, float *acc) {
    const int DH = d->DH, DKV = d->DKV;
    const int HW = kerna_f16c_enabled();
    const int use_avx = KERNA_HAS_AVX512 && kerna_simd_enabled();
    const int chunk16 = (DH % 16) == 0;
    float scale = d->scale > 0.0f ? d->scale : 1.0f / sqrtf((float)DH);
    const float *qh = d->q[i] + (size_t)h * DH;
    const int L = d->L[i];
    const uint8_t *kcode_base = d->kc[i] + (size_t)(hkv * DH) / 2;
    const uint8_t *vcode_base = d->vc[i] + (size_t)(hkv * DH) / 2;
    const int row_bytes = DKV / 2;                   /* bytes per token row */
    float m = -1.0e30f, l = 0.0f;
    for (int dd = 0; dd < DH; ++dd) acc[dd] = 0.0f;
    float qs[64], vs[64], vz[64];
    float sc[KERNA_WF_PAGE];
    for (int p = p0; p < p1; ++p) {
        int j0 = p * KERNA_WF_PAGE;
        int j1 = j0 + KERNA_WF_PAGE;
        if (j1 > L) j1 = L;
        if (j0 >= j1) break;
        const float *kaux = d->ka[i] + (size_t)p * DKV + (size_t)hkv * DH;
        float qz = 0.0f;
        for (int dd = 0; dd < DH; ++dd) {
            uint32_t w;
            memcpy(&w, &kaux[dd], sizeof(w));
            float s, z;
            kerna_pc4_meta_decode(w, HW, &s, &z);
            qs[dd] = qh[dd] * s;
            qz += qh[dd] * z;
        }
        float pmax = -1.0e30f;
        for (int j = j0; j < j1; ++j) {
            const uint8_t *codes = kcode_base + (size_t)j * row_bytes;
            float dot = 0.0f;
#if KERNA_HAS_AVX512
            if (use_avx && chunk16) {
                for (int d0 = 0; d0 < DH; d0 += 16)
                    dot += kerna_kaxis_dot16_avx512(codes, 4, 1, qs, d0);
            } else
#endif
            {
                for (int dd = 0; dd < DH; ++dd)
                    dot += qs[dd] * (float)kerna_kaxis_get_u(codes, 4, dd);
            }
            float s = (dot + qz) * scale;
            sc[j - j0] = s;
            if (s > pmax) pmax = s;
        }
        /* online softmax: raise the running max if this page is higher */
        if (pmax > m) {
            float r = (l > 0.0f) ? expf(m - pmax) : 0.0f;
            l *= r;
            for (int dd = 0; dd < DH; ++dd) acc[dd] *= r;
            m = pmax;
        }
        const float *vaux = d->va[i] + (size_t)p * DKV + (size_t)hkv * DH;
        for (int dd = 0; dd < DH; ++dd) {
            uint32_t w;
            memcpy(&w, &vaux[dd], sizeof(w));
            kerna_pc4_meta_decode(w, HW, &vs[dd], &vz[dd]);
        }
        float accc[64];
        for (int dd = 0; dd < DH; ++dd) accc[dd] = 0.0f;
        float esum = 0.0f;
        for (int j = j0; j < j1; ++j) {
            float e = expf(sc[j - j0] - m);
            l += e;
            esum += e;
            const uint8_t *codes = vcode_base + (size_t)j * row_bytes;
#if KERNA_HAS_AVX512
            if (use_avx && chunk16) {
                for (int d0 = 0; d0 < DH; d0 += 16)
                    kerna_kaxis_vacc16_avx512(accc, codes, 4, 1, d0, e);
            } else
#endif
            {
                for (int dd = 0; dd < DH; ++dd)
                    accc[dd] += e * (float)kerna_kaxis_get_u(codes, 4, dd);
            }
        }
        for (int dd = 0; dd < DH; ++dd)
            acc[dd] += vs[dd] * accc[dd] + vz[dd] * esum;
    }
    *out_m = m;
    *out_l = l;
}

/* ---- pool worker: run the CTAs of this thread's slots -------------------- */
typedef struct {
    const KernaWaveFitDecode *d;
    const KernaWfCta *ctas;
    int ncta;
    int nslots;
    int HG;
    const int *soff;        /* [B] split offset (prefix sum of S_i) */
    float *pm, *pl, *pacc;  /* partials: [(soff[i]+s)*HQ + h] and *DH */
    int timing;
    double *slot_us;
} KernaWfRun;

static void kerna_wf_worker(void *argp, int tid, int nth) {
    KernaWfRun *r = (KernaWfRun *)argp;
    const KernaWaveFitDecode *d = r->d;
    const int HQ = d->HQ, DH = d->DH;
    for (int s = tid; s < r->nslots; s += nth) {
        double t0 = r->timing ? kerna_now_us_wf() : 0.0;
        for (int c = 0; c < r->ncta; ++c) {
            if (r->ctas[c].slot != s) continue;
            const KernaWfCta *t = &r->ctas[c];
            int i = t->seq;
            size_t base = (size_t)(r->soff[i] + t->split) * HQ;
            int h0 = t->hkv * r->HG;
            for (int hh = 0; hh < r->HG; ++hh) {
                int h = h0 + hh;
                float m, l;
                kerna_wf_partial_head(d, i, t->hkv, h, t->p0, t->p1, &m, &l,
                                      r->pacc + (base + (size_t)h) * DH);
                r->pm[base + h] = m;
                r->pl[base + h] = l;
            }
        }
        if (r->timing) r->slot_us[s] = kerna_now_us_wf() - t0;
    }
}

/* Merge the S_i partials of every sequence with log-sum-exp and write out. */
static void kerna_wf_merge(const KernaWaveFitDecode *d, const int *splits, const int *soff,
                           const float *pm, const float *pl, const float *pacc) {
    int B = d->B, HQ = d->HQ, DH = d->DH;
    for (int i = 0; i < B; ++i) {
        int S = splits[i];
        for (int h = 0; h < HQ; ++h) {
            float *o = d->out + (size_t)i * HQ * DH + (size_t)h * DH;
            if (S <= 1) {
                size_t idx = (size_t)soff[i] * HQ + h;
                float inv = pl[idx] > 0.0f ? 1.0f / pl[idx] : 0.0f;
                for (int dd = 0; dd < DH; ++dd) o[dd] = pacc[idx * DH + dd] * inv;
                continue;
            }
            float m = -1.0e30f;
            for (int s = 0; s < S; ++s) {
                float ms = pm[((size_t)(soff[i] + s)) * HQ + h];
                if (ms > m) m = ms;
            }
            float lsum = 0.0f;
            for (int s = 0; s < S; ++s) {
                size_t idx = (size_t)(soff[i] + s) * HQ + h;
                float w = pl[idx] * expf(pm[idx] - m);
                lsum += w;
            }
            float inv = lsum > 0.0f ? 1.0f / lsum : 0.0f;
            for (int dd = 0; dd < DH; ++dd) o[dd] = 0.0f;
            for (int s = 0; s < S; ++s) {
                size_t idx = (size_t)(soff[i] + s) * HQ + h;
                float w = expf(pm[idx] - m) * inv;
                const float *a = pacc + idx * DH;
                for (int dd = 0; dd < DH; ++dd) o[dd] += w * a[dd];
            }
        }
    }
}

/* Run the scheduled CTAs on the Kerna pool (or inline when nslots == 1 or no
 * pool), then reduce.  `splits[B]` must be the split counts the CTAs were
 * built from; `ctas` is the output of kerna_wavefit_build for those splits. */
static int kerna_wavefit_decode(KernaCtx *ctx, const KernaWaveFitDecode *d,
                                const KernaWfCta *ctas, int ncta, int nslots,
                                const int *splits, KernaWfRunStats *stats) {
    int B = d->B, HQ = d->HQ, HKV = d->HKV;
    if (B < 1 || B > KERNA_WF_MAX_B || nslots < 1 || nslots > KERNA_WF_MAX_SLOTS) return -1;
    if (HQ % HKV != 0 || d->DKV != HKV * d->DH) return -1;
    int soff[KERNA_WF_MAX_B + 1];
    soff[0] = 0;
    for (int i = 0; i < B; ++i) soff[i + 1] = soff[i] + (splits[i] < 1 ? 1 : splits[i]);
    int ntot = soff[B];
    size_t npart = (size_t)ntot * HQ;
    float *pm = (float *)malloc(sizeof(float) * npart);
    float *pl = (float *)malloc(sizeof(float) * npart);
    float *pacc = (float *)malloc(sizeof(float) * npart * (size_t)d->DH);
    if (!pm || !pl || !pacc) { free(pm); free(pl); free(pacc); return -1; }
    KernaWfRun r;
    r.d = d; r.ctas = ctas; r.ncta = ncta; r.nslots = nslots;
    r.HG = HQ / HKV; r.soff = soff; r.pm = pm; r.pl = pl; r.pacc = pacc;
    r.timing = stats != NULL ? 1 : 0;
    double slot_us[KERNA_WF_MAX_SLOTS];
    for (int s = 0; s < KERNA_WF_MAX_SLOTS; ++s) slot_us[s] = 0.0;
    r.slot_us = slot_us;
    double t0 = stats ? kerna_now_us_wf() : 0.0;
    int nth_use = nslots;
    if (ctx && ctx->pool) {
        if (nth_use > ctx->pool->nthreads) nth_use = ctx->pool->nthreads;
    } else nth_use = 1;
    if (nth_use > 1) kerna_pool_run_n(ctx->pool, kerna_wf_worker, &r, nth_use);
    else kerna_wf_worker(&r, 0, 1);
    double t1 = stats ? kerna_now_us_wf() : 0.0;
    kerna_wf_merge(d, splits, soff, pm, pl, pacc);
    if (stats) {
        double wall = kerna_now_us_wf() - t0;
        stats->wall_us = wall;
        stats->ncta = ncta; stats->nsplit = ntot; stats->nslots = nslots;
        double sum = 0.0, mx = 0.0;
        for (int s = 0; s < nslots; ++s) {
            stats->slot_us[s] = slot_us[s];
            sum += slot_us[s];
            if (slot_us[s] > mx) mx = slot_us[s];
        }
        for (int s = nslots; s < KERNA_WF_MAX_SLOTS; ++s) stats->slot_us[s] = 0.0;
        stats->balance_measured = mx > 0.0 ? (sum / (double)nslots) / mx : 1.0;
        (void)t1;
    }
    free(pm); free(pl); free(pacc);
    return 0;
}

/* ========================================================================== */
/* pc4 batch cache builder (bench/test helper): quantize random k/v pages     */
/* ========================================================================== */
/* Quantizes `rows` rows of k/v ([rows, DKV] f32, row-major) into pc4 pages of
 * 128 tokens with kerna_pc4_quant_group.  kc/vc: [pages*128, DKV/2 bytes]
 * (zero-initialised by the caller: the nibble packer read-modify-writes),
 * ka/va: [pages, DKV] f32 words.  The tail page is quantized over its own
 * (shorter) row count. */
static void kerna_wf_quant_pages(const float *kf, const float *vf, int rows, int DKV,
                                 uint8_t *kc, float *ka, uint8_t *vc, float *va) {
    int P = kerna_wf_ceil_div(rows, KERNA_WF_PAGE);
    int RW = DKV / 8;                    /* f32 words per code row */
    for (int p = 0; p < P; ++p) {
        int r0 = p * KERNA_WF_PAGE;
        int nr = rows - r0;
        if (nr > KERNA_WF_PAGE) nr = KERNA_WF_PAGE;
        kerna_pc4_quant_group(kf + (size_t)r0 * DKV, nr, DKV, RW,
                              kc + (size_t)r0 * RW * 4, ka + (size_t)p * DKV);
        kerna_pc4_quant_group(vf + (size_t)r0 * DKV, nr, DKV, RW,
                              vc + (size_t)r0 * RW * 4, va + (size_t)p * DKV);
    }
}

/* Dequantize the pc4 cache back to f32 ([rows, DKV]) - reference helper. */
static void kerna_wf_dequant(const uint8_t *codes, const float *aux, int rows, int DKV, float *out) {
    int HW = kerna_f16c_enabled();
    int row_bytes = DKV / 2;
    for (int j = 0; j < rows; ++j) {
        int p = j / KERNA_WF_PAGE;
        const float *a = aux + (size_t)p * DKV;
        const uint8_t *c = codes + (size_t)j * row_bytes;
        for (int dd = 0; dd < DKV; ++dd) {
            uint32_t w;
            memcpy(&w, &a[dd], sizeof(w));
            float s, z;
            kerna_pc4_meta_decode(w, HW, &s, &z);
            out[(size_t)j * DKV + dd] = s * (float)kerna_kaxis_get_u(c, 4, dd) + z;
        }
    }
}

#endif /* KERNA_WAVEFIT_H */
