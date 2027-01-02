/* ------------------------------------------------------------------------- */
/* Kerna v1.46.0: runtime/kerna_corev21.h                                     */
/*                                                                            */
/* Kerna-Core v2.1 selective-precision metadata helper — pure C11, static     */
/* helpers only, ZERO weight data (tensor names / masks only; no buffer is    */
/* read, no heap, KernaCtx arena delta 0).                                    */
/*                                                                            */
/* Rule encoded (R61 Part 3, ADOPT; clean-room re-derivation of the R58/R61   */
/* finding, no external code copied):                                         */
/*   Kerna-Core v2.1 = selective precision.  Keep the sequence-module key /   */
/*   Householder projections wq, wk, wu in FP32 and quantize every other      */
/*   target (wv, wb, wb2, wa, wo, fc1, fc2, head, ...) to 5-trit with the     */
/*   R54 pipeline (31-candidate active-calibrated G-search + 50-step STE QAT).*/
/*   R61 3-seed verification on the full Core-v2 stack (d=32, 2 layers,       */
/*   2 heads; a4 / parity / recall + ROLM top-2 + Sapience v2):               */
/*     overall 0.858±0.010 [worst 0.849] vs v2.0 0.811 [0.785]  (+4.7pt)      */
/*     A4      0.943 (ID 1.000 / 2x 0.989 / 4x 0.784) vs 0.707  (+23.6pt)     */
/*     weights 117,703 B + cartridge 99 B = 117,802 B  (1/3.53 of fp32       */
/*             415,771 B; 2.41x the v2.0 48,913 B)                            */
/*   R61 rejected protecting the ROLM block targets (block.wq, block.wk,      */
/*   block.wv): kv 0.9827 vs 0.9831 (gain 0) at 164,014 vs 117,703 B (1.39x)  */
/*   -> the ROLM plan keeps fp32_mask = 0 (all targets 5-trit).               */
/*                                                                            */
/* The helper classifies a tensor name by its LEAF (text after the last '.'): */
/*   wq / wk / wu  -> protected FP32 slot (seq plan mask bit 0/1/2)           */
/*   anything else -> quantizable to 5-trit                                   */
/* Only the two R61-verified plans pass kerna_corev21_plan_check():           */
/*   SEQ  + 0x7  (v2.1 selective: wq,wk,wu FP32)                              */
/*   ROLM + 0x0  (v2.1 rolm all-targets 5-trit)                               */
/* any other mask (partial protection, ROLM protection, stray bits) is        */
/* unverified -> -1.                                                          */
/*                                                                            */
/* API (all static; names are C strings; no weight data is touched):          */
/*   kerna_corev21_leaf_slot(name) -> int   0 wq, 1 wk, 2 wu, -1 other        */
/*   kerna_corev21_default_mask(module) -> uint32_t  (SEQ 0x7, ROLM 0x0)      */
/*   kerna_corev21_plan_default(module, plan*) -> int 0 ok / -1               */
/*   kerna_corev21_plan_check(module, mask) -> int 0 verified / -1            */
/*   kerna_corev21_mask_name(module, mask) -> const char*                     */
/*   kerna_corev21_fp32_required(module, mask, name) -> int 1 FP32 / 0 trit5  */
/*   kerna_corev21_check_quant_list(module, mask, names, n, &n_viol, &n_ok)   */
/*       -> 0 when the 5-trit quant list contains NO protected tensor         */
/*          (enforces the rule), -1 on violation / NULL args                  */
/*   kerna_corev21_audit_targets(module, mask, names, n, &n_fp32, &n_trit5)   */
/*       -> 0 ok / -1 (classifies a full model target list)                   */
/* ------------------------------------------------------------------------- */
#ifndef KERNA_COREV21_H
#define KERNA_COREV21_H

#include <stdint.h>
#include <stddef.h>
#include <string.h>

#define KERNA_COREV21_VERSION 14600

typedef enum {
    KERNA_COREV21_MODULE_SEQ = 0,   /* sequence / recurrent module (R61 P3)   */
    KERNA_COREV21_MODULE_ROLM = 1   /* ROLM memory module (all-targets trit5) */
} kerna_corev21_module_t;

#define KERNA_COREV21_BIT_WQ 0x1u
#define KERNA_COREV21_BIT_WK 0x2u
#define KERNA_COREV21_BIT_WU 0x4u
#define KERNA_COREV21_MASK_SEQ_V21  0x7u  /* R61 ADOPT: wq,wk,wu FP32          */
#define KERNA_COREV21_MASK_V20_FULL 0x0u  /* v2.0 baseline: all 5-trit         */

/* Metadata only — zero weights, zero data pointers (16 bytes). */
typedef struct {
    int module;         /* kerna_corev21_module_t                            */
    uint32_t fp32_mask; /* protected leaf bits (wq | wk | wu)                */
    int trit_bits;      /* 5 for every quantized target (1.600 b/w)          */
    int rule_version;   /* KERNA_COREV21_VERSION                             */
} kerna_corev21_plan_t;

static int kerna_corev21_leaf_slot(const char *name)
{
    if (!name || !*name) return -1;
    const char *dot = strrchr(name, '.');
    const char *leaf = dot ? dot + 1 : name;
    if (strcmp(leaf, "wq") == 0) return 0;
    if (strcmp(leaf, "wk") == 0) return 1;
    if (strcmp(leaf, "wu") == 0) return 2;
    return -1;
}

static uint32_t kerna_corev21_default_mask(int module)
{
    if (module == KERNA_COREV21_MODULE_SEQ) return KERNA_COREV21_MASK_SEQ_V21;
    return KERNA_COREV21_MASK_V20_FULL;
}

/* 0 verified / -1 unverified.  Only the two R61-verified plans pass:
 *   SEQ  + 0x7  (v2.1 selective, ADOPT: A4 0.943 = v2.0 +23.6pt)
 *   ROLM + 0x0  (v2.1 rolm all-targets; protecting block.wq/wk/wv was REJECT)
 * any other mask (partial protection, ROLM protection, stray bits) -> -1. */
static int kerna_corev21_plan_check(int module, uint32_t mask)
{
    if (module == KERNA_COREV21_MODULE_SEQ)
        return (mask == KERNA_COREV21_MASK_SEQ_V21) ? 0 : -1;
    if (module == KERNA_COREV21_MODULE_ROLM)
        return (mask == KERNA_COREV21_MASK_V20_FULL) ? 0 : -1;
    return -1;
}

static const char *kerna_corev21_mask_name(int module, uint32_t mask)
{
    if (module == KERNA_COREV21_MODULE_SEQ && mask == KERNA_COREV21_MASK_SEQ_V21)
        return "v2.1_selective_fp32_wq_wk_wu";
    if (module == KERNA_COREV21_MODULE_ROLM && mask == KERNA_COREV21_MASK_V20_FULL)
        return "v2.1_rolm_all_trit5";
    if (module == KERNA_COREV21_MODULE_SEQ && mask == KERNA_COREV21_MASK_V20_FULL)
        return "v2.0_full_trit5";
    return "unverified_mask";
}

static int kerna_corev21_plan_default(int module, kerna_corev21_plan_t *plan)
{
    if (!plan) return -1;
    if (module != KERNA_COREV21_MODULE_SEQ && module != KERNA_COREV21_MODULE_ROLM)
        return -1;
    memset(plan, 0, sizeof(*plan));
    plan->module = module;
    plan->fp32_mask = kerna_corev21_default_mask(module);
    plan->trit_bits = 5;
    plan->rule_version = KERNA_COREV21_VERSION;
    return 0;
}

/* 1 = this tensor must stay FP32 under (module, mask); 0 = quantize 5-trit.
 * ROLM has no protection (R61 REJECT of block.wq/wk/wv protection). */
static int kerna_corev21_fp32_required(int module, uint32_t mask, const char *name)
{
    if (module != KERNA_COREV21_MODULE_SEQ) return 0;
    const int slot = kerna_corev21_leaf_slot(name);
    if (slot < 0) return 0;
    return (mask & (1u << slot)) ? 1 : 0;
}

/* Enforce: every name in quant_names goes to 5-trit, so the list must contain
 * ZERO protected tensors.  n_viol receives the offending count, n_ok the
 * accepted count.  Returns 0 when no violation, -1 otherwise / NULL args. */
static int kerna_corev21_check_quant_list(int module, uint32_t mask,
                                          const char *const *quant_names, int n,
                                          int *n_viol, int *n_ok)
{
    if (n_viol) *n_viol = 0;
    if (n_ok) *n_ok = 0;
    if (n < 0) return -1;
    if (n == 0) return 0;
    if (!quant_names) return -1;
    int viol = 0, ok = 0;
    for (int i = 0; i < n; i++) {
        if (kerna_corev21_fp32_required(module, mask, quant_names[i])) viol++;
        else ok++;
    }
    if (n_viol) *n_viol = viol;
    if (n_ok) *n_ok = ok;
    return (viol == 0) ? 0 : -1;
}

/* Audit a full model target list: classify each name as FP32-protected or
 * 5-trit-quantizable (NULL / empty entry -> -1). */
static int kerna_corev21_audit_targets(int module, uint32_t mask,
                                       const char *const *names, int n,
                                       int *n_fp32, int *n_trit5)
{
    if (n_fp32) *n_fp32 = 0;
    if (n_trit5) *n_trit5 = 0;
    if (!names || n < 0) return -1;
    int fp = 0, t5 = 0;
    for (int i = 0; i < n; i++) {
        if (!names[i] || !*names[i]) return -1;
        if (kerna_corev21_fp32_required(module, mask, names[i])) fp++;
        else t5++;
    }
    if (n_fp32) *n_fp32 = fp;
    if (n_trit5) *n_trit5 = t5;
    return 0;
}

#endif /* KERNA_COREV21_H */
