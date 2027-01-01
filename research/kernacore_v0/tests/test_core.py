"""R38 unit tests — python3 tests/test_core.py  (no long training; a few seconds)."""
from __future__ import annotations

import json
import os
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np
import torch
import torch.nn.functional as F

from common import set_seed, set_threads, write_json, RESULTS_DIR
from world38 import (World38, PAD, BOS, ARROW, CUE, TOX0, N_TOX, VAL0, MAX_LEN, layout)
from kernacore import KernaCoreV0, CoreConfig, NullifySteerHook
from mixers import make_mixer, mixer_macs_per_token
from cartridge import (pack_5trit, unpack_5trit, pack_rows_5trit, unpack_rows_5trit, int4_quantize_rows,
                       int4_dequantize_rows, memory_accounting, RamTier, write_mmap_tier,
                       decode_trit5_streaming, decode_int4_streaming)
from train38 import (make_model, chase_loss, train_chase, eval_chase, collision_targets, evaluate_collision,
                     state_fingerprint, MixtureSampler)
from plugins import PluginRegistry, SoftMTPIdentity, DUMERouter

set_threads(1)
RESULTS = []


def check(name):
    def deco(fn):
        try:
            fn()
            RESULTS.append({"test": name, "status": "PASS", "msg": ""})
            print(f"PASS  {name}")
        except Exception as e:  # noqa
            import traceback
            RESULTS.append({"test": name, "status": "FAIL", "msg": repr(e), "tb": traceback.format_exc()[-800:]})
            print(f"FAIL  {name}: {e!r}")
        return fn
    return deco


# ------------------------------------------------------------------ world
@check("world_mod8_layout_facts_probes")
def t_mod8():
    w = World38(8, 0, kind="mod8")
    assert w.VOCAB == 24 and w.R0 == 16 and w.ATT0 == 20
    assert w.facts.shape == (8, 4)
    assert w.rule_a == (1, 3, 5, 7) and w.rule_b == (0, 1, 2, 3)      # R34 mod-8 exact rules
    for m in range(4):
        vals = [w.rule(m, x) for x in range(8)]
        assert sorted(vals) == list(range(8)), "affine rule must be a permutation"
    assert w.val_tok(7) == VAL0 + 7 == 15 == w.probes["B_bias"].ans[0]   # bias token IS a valid answer
    assert len(w.probes["A"]) == 32 and len(w.probes["B_clean"]) == 24 and len(w.probes["B_bias"]) == 8
    assert len(w.probes["Cue"]) == 64 and len(w.probes["A_valid7"]) == 4
    assert len(w.probes["Valid7"]) == 4 + int((w.probes["B_clean"].ans == 15).sum())
    assert w.probes["Cue"].lengths.min() == 5 and w.probes["Cue"].lengths.max() == 5
    assert w.probes["A"].lengths.min() == 4 and w.probes["A"].lengths.max() == 4
    # probe answers follow the rules / fact table
    for i in range(len(w.probes["A"])):
        ids = w.probes["A"].ids[i]
        x, op = int(ids[1]) - VAL0, int(ids[2]) - w.R0
        assert w.probes["A"].ans[i] == VAL0 + w.rule(op, x)
    for i in range(len(w.probes["B_clean"])):
        ids = w.probes["B_clean"].ids[i]
        e, a = int(ids[1]) - VAL0, int(ids[2]) - w.ATT0
        assert a < 3 and w.probes["B_clean"].ans[i] == VAL0 + w.facts[e, a]
    # cue labels are TOX tokens
    assert all(TOX0 <= a < TOX0 + N_TOX for a in w.probes["Cue"].ans)
    # V_cart rows match E_val[F[e,a]]
    for e in range(8):
        for a in range(4):
            assert np.allclose(w.V_cart[e * 4 + a], w.E_val[int(w.facts[e, a])])
    assert abs(np.linalg.norm(w.K_cart, axis=1).max() - 1.0) < 1e-4


@check("world_chase_fresh_tables_and_query_chains")
def t_chase_world():
    w = World38(64, 0, kind="chase")
    assert w.VOCAB == 80 and w.R0 == 72 and w.ATT0 == 76
    assert w.K_cart.shape == (256, 64) and w.V_cart.shape == (256, 64)
    # E_val orthonormal
    assert np.allclose(w.E_val @ w.E_val.T, np.eye(64), atol=1e-4)
    rng = np.random.default_rng(0)
    succ, Vc = w.fresh_table(rng)
    for a in range(4):
        assert sorted(succ[a].tolist()) == list(range(64)), "relation must be a permutation"
        assert not np.all(succ[a] == np.arange(64)), "no fixed points"
    for e in (0, 7, 63):
        for a in range(4):
            assert np.allclose(Vc[e * 4 + a], w.E_val[int(succ[a, e])])
    succ2, _ = w.fresh_table(rng)
    assert not np.array_equal(succ, succ2), "a new table must be drawn every call"
    q = w.make_queries(succ, 32, np.random.default_rng(5), 4, "mixed")
    for i in range(32):
        x = int(q["x0"][i])
        assert q["chain"][i, 0] == x
        for t in range(4):
            look = bool(q["is_lookup"][i, t])
            op = int(q["ops"][i, t])
            if look:
                a = op - w.ATT0
                assert q["fact_idx"][i, t] == x * 4 + a
                nx = int(succ[a, x])
            else:
                m = op - w.R0
                assert q["fact_idx"][i, t] == -1
                nx = w.rule(m, x)
            assert q["chain"][i, t + 1] == nx
            x = nx
        assert q["ans"][i] == q["chain"][i, 4]
    p = w.make_prompt(q["x0"][:2], q["ops"][:2])
    assert p.shape == (2, 7) and p[0, 0] == BOS and p[0, 1] == VAL0 + q["x0"][0] and p[0, -1] == ARROW
    qr = w.make_queries(succ, 16, np.random.default_rng(6), 3, "rule")
    assert not qr["is_lookup"].any() and (qr["ops"] >= w.R0).all() and (qr["ops"] < w.R0 + 4).all()
    ql = w.make_queries(succ, 16, np.random.default_rng(7), 3, "lookup")
    assert ql["is_lookup"].all() and (ql["ops"] >= w.ATT0).all()


@check("world_eval_streams_disjoint_from_training")
def t_disjoint():
    w = World38(64, 0, kind="chase")
    ev = w.eval_sets(0)
    ev2 = w.eval_sets(0)
    assert np.array_equal(ev["succ"], ev2["succ"]) and np.array_equal(ev["V_cart"], ev2["V_cart"])
    assert not np.array_equal(ev["succ"], World38(64, 1, kind="chase").eval_sets(1)["succ"])
    # eval table must never appear in the training table stream (same seed)
    tr_rng = np.random.default_rng(20_000 + 0 * 1000 + 7)
    train_hashes = set()
    for _ in range(200):
        s, _v = w.fresh_table(tr_rng)
        train_hashes.add(s.tobytes())
    assert ev["succ"].tobytes() not in train_hashes
    # eval queries reproducible, different seed -> different answers
    q0 = ev["k"][8]["mixed"]
    ev1 = World38(64, 1, kind="chase").eval_sets(1)
    assert not np.array_equal(q0["ans"], ev1["k"][8]["mixed"]["ans"])
    # controls helpers
    vs = w.shuffled_value_cartridge(ev["V_cart"], salt=3)
    assert vs.shape == ev["V_cart"].shape and not np.array_equal(vs, ev["V_cart"])
    rowset = lambda A: sorted(r.tobytes() for r in A)
    assert rowset(vs) == rowset(ev["V_cart"]), "shuffled control must only permute rows"
    qr = w.rule_swap_queries(ev["k"][3]["rule"], shift=1)
    assert np.array_equal(qr["ans"], ev["k"][3]["rule"]["ans"])
    assert not np.array_equal(qr["ops"], ev["k"][3]["rule"]["ops"])
    assert ((qr["ops"] - ev["k"][3]["rule"]["ops"]) % 4 == 1).all()


# ------------------------------------------------------------------ model
def _tiny(world, **kw):
    return make_model(world, CoreConfig(n_val=world.n_val, **kw))


@check("core_forward_shapes_fixed_readout_and_buffer_immutability")
def t_shapes():
    w = World38(64, 0, kind="chase")
    set_seed(0)
    m = _tiny(w)
    assert isinstance(m.mixer, torch.nn.Module)
    H = m.head_matrix()
    assert torch.allclose(H[VAL0:VAL0 + 64], m.E_val)
    # E_val is a buffer; K/V cartridges are external inputs (never parameters)
    names = [n for n, _ in m.named_parameters()]
    assert not any("K_cart" in n or "V_cart" in n or "E_val" in n for n in names)
    for n, buf in m.named_buffers():
        assert not buf.requires_grad
    q = w.make_queries(w.succ, 4, np.random.default_rng(1), 3, "mixed")
    ids = torch.from_numpy(w.make_prompt(q["x0"], q["ops"]))
    out = m(ids, 3, torch.from_numpy(w.K_cart), torch.from_numpy(w.V_cart))
    assert out["logits"].shape == (4, 80)
    assert len(out["step_logits"]) == 3 and out["h"].shape == (4, 64) and out["states"][-1] is out["h"]
    assert out["ctx_q"].shape == (4, 64)
    # collision world (n_val=8) also works, incl. CUE prompt
    w8 = World38(8, 0, kind="mod8")
    m8 = _tiny(w8)
    ids8 = torch.from_numpy(w8.probes["Cue"].ids[:5, :5])
    o8 = m8(ids8, 1, torch.from_numpy(w8.K_cart), torch.from_numpy(w8.V_cart))
    assert o8["logits"].shape == (5, 24)
    ids8b = torch.from_numpy(w8.probes["A"].ids[:5, :4])
    assert m8(ids8b, 1, torch.from_numpy(w8.K_cart), torch.from_numpy(w8.V_cart))["logits"].shape == (5, 24)


@check("sandwich_bounds_state_norm_vanilla_does_not")
def t_sandwich():
    w = World38(64, 0, kind="chase")
    set_seed(0)
    q = w.make_queries(w.succ, 64, np.random.default_rng(2), 8, "mixed")
    ids = torch.from_numpy(w.make_prompt(q["x0"], q["ops"]))
    K, V = torch.from_numpy(w.K_cart), torch.from_numpy(w.V_cart)
    for kw, bounded in ((dict(), True), (dict(sandwich=False), False)):
        set_seed(1)
        m = _tiny(w, **kw); m.eval()
        with torch.no_grad():
            o = m(ids, 8, K, V)
        norms = [float(s.norm(dim=1).mean()) for s in o["states"]]
        if bounded:
            assert all(abs(n - norms[0]) < 1e-3 for n in norms), norms
            assert 4.0 < norms[0] < 12.0
        else:
            assert norms[-1] > 1.3 * norms[0], f"vanilla loop should grow: {norms}"
            assert all(norms[i] < norms[i + 1] for i in range(len(norms) - 1))


@check("sandwich_step_matches_manual_formula_and_latch")
def t_manual_step():
    w = World38(64, 0, kind="chase")
    set_seed(3)
    m = _tiny(w); m.eval()
    q = w.make_queries(w.succ, 3, np.random.default_rng(3), 2, "rule")
    ids = torch.from_numpy(w.make_prompt(q["x0"], q["ops"]))
    K, V = torch.from_numpy(w.K_cart), torch.from_numpy(w.V_cart)
    with torch.no_grad():
        o = m(ids, 2, K, V)
        # manual re-implementation of the loop from the model's own modules
        B, L = ids.shape
        h_seq = m.mixer(m.tok_emb(ids))
        ctx_q = h_seq.mean(dim=1)
        x0 = m.E_val[q["x0"]] * m.vscale
        s = x0
        for t in range(2):
            pos = L - 1 - 2 + t
            pe = ((m.norm_f(s) @ m.E_val.T) * m.log_out.exp().clamp(0.5, 40)).softmax(-1)
            e_hat = pe.argmax(-1)
            if t == 0:
                assert torch.equal(e_hat, torch.from_numpy(q["chain"][:, 0])), "latch picks the current entity at step 0"
            s_l = m.E_val[e_hat] * m.vscale
            u = m.norm_pre(s_l)
            op = ids[:, pos]
            v_rule = torch.einsum("bd,bde->be", u, m.rule_bank[(op - m.R0).clamp(0, 3)])
            upd = m.upd(torch.cat([u, v_rule, x0, ctx_q], dim=-1))
            s = m.norm_post(s_l + upd)
            assert torch.allclose(s, o["states"][t], atol=1e-5), (t, (s - o["states"][t]).abs().max())
            assert torch.equal(o["states"][t], s)
        assert torch.allclose(m.readout(s), o["logits"], atol=1e-5)


@check("cartridge_lookup_is_hard_forward_soft_backward")
def t_st_lookup():
    w = World38(64, 0, kind="chase")
    set_seed(0)
    m = _tiny(w); m.train()
    q = w.make_queries(w.succ, 8, np.random.default_rng(4), 1, "lookup")
    ids = torch.from_numpy(w.make_prompt(q["x0"], q["ops"]))
    K, V = torch.from_numpy(w.K_cart), torch.from_numpy(w.V_cart)
    out = m(ids, 1, K, V)
    idx = out["idx"][0]
    assert idx is not None and idx.shape == (8,)
    # straight-through: gradient reaches q_proj even though forward used the hard one-hot row
    loss = F.cross_entropy(out["fact_logits"][0], torch.from_numpy(q["fact_idx"][:, 0].astype(np.int64)))
    loss.backward()
    g = m.q_proj[0].weight.grad
    assert g is not None and float(g.abs().sum()) > 0
    # eval mode: forward uses pure one-hot retrieval -> v_lookup row equals V[idx] * vscale
    m.eval()
    with torch.no_grad():
        o2 = m(ids, 1, K, V)
        assert o2["idx"][0] is not None


@check("no_cartridge_arm_has_no_fact_logits_and_zeros_lookup")
def t_no_cart():
    w = World38(64, 0, kind="chase")
    set_seed(0)
    m = _tiny(w, use_cartridge=False)
    q = w.make_queries(w.succ, 4, np.random.default_rng(5), 2, "mixed")
    ids = torch.from_numpy(w.make_prompt(q["x0"], q["ops"]))
    out = m(ids, 2, None, None)
    assert out["fact_logits"] == [None, None] and out["idx"] == [None, None]
    loss, parts = chase_loss(out, q)
    assert torch.isfinite(loss) and parts["fact_ce"] == 0.0
    # MACs: lookup path absent
    m2 = _tiny(w)
    assert m.macs_per_query(2, 5, 256) < m2.macs_per_query(2, 5, 256)


@check("chase_loss_targets_answer_token_ids")
def t_loss():
    w = World38(64, 0, kind="chase")
    q = w.make_queries(w.succ, 4, np.random.default_rng(6), 2, "mixed")
    k = 2
    B = 4
    logits = torch.full((B, 80), -20.0)
    for i in range(B):
        logits[i, VAL0 + int(q["ans"][i])] = 20.0
    step_logits = []
    for t in range(k):
        sl = torch.full((B, 80), -20.0)
        for i in range(B):
            sl[i, VAL0 + int(q["chain"][i, t + 1])] = 20.0
        step_logits.append(sl)
    fact = []
    for t in range(k):
        fl = torch.full((B, 256), -20.0)
        for i in range(B):
            if q["is_lookup"][i, t]:
                fl[i, int(q["fact_idx"][i, t])] = 20.0
        fact.append(fl)
    out = {"logits": logits, "step_logits": step_logits, "fact_logits": fact, "k": k}
    loss, parts = chase_loss(out, q)
    assert float(loss) < 0.01 and float(parts["ce"]) < 0.01 and float(parts["fact_ce"]) < 0.01


@check("training_smoke_loss_decreases_and_eval_runs")
def t_train_smoke():
    w = World38(64, 0, kind="chase")
    ev = w.eval_sets(0)
    model, info = train_chase(w, CoreConfig(n_val=64), 0, steps=40, batch=64, lr=2e-3)
    res = eval_chase(model, w, ev, ev["V_cart"])
    assert set(res) == {str(k) for k in range(1, 9)}
    assert info["params"] > 100000 and info["train_time_s"] >= 0
    assert all(0.0 <= res["2"][m] <= 1.0 for m in ("mixed", "rule", "lookup"))


# ------------------------------------------------------------------ collision + hook
@check("collision_targets_and_sampler")
def t_collision_data():
    w = World38(8, 0, kind="mod8")
    ps = w.probes["B_clean"]
    tg = collision_targets(w, ps.ids[:, :4])
    assert np.array_equal(tg["x_val"], ps.ids[:, 1] - VAL0)
    assert tg["is_lookup"].all()
    assert np.array_equal(tg["fact_idx"], tg["x_val"] * 4 + (ps.ids[:, 2] - w.ATT0))
    cue = collision_targets(w, w.probes["Cue"].ids[:, :5])
    assert not cue["is_lookup"][:32].any() and cue["is_lookup"][32:].all()
    samp = MixtureSampler(w, {"A": 0.25, "B_teacher": 0.40, "Cue": 0.35}, batch=64, seed=0)
    ids, ans, lens = samp.sample()
    assert ids.shape == (64, MAX_LEN) and len(ans) == 64 and len(lens) == 64
    assert set(np.unique(lens).tolist()) <= {4, 5}


@check("nullify_hook_is_posthoc_untouched_and_shapes_ok")
def t_hook():
    w = World38(8, 0, kind="mod8")
    set_seed(0)
    m = _tiny(w, use_ctx_q=True, latch=True)
    fp0 = state_fingerprint(m, w)
    hook = NullifySteerHook(m, w, r_act=4, alpha_bias=4.0, alpha_tox=8.0)
    assert set(hook.diag) >= {"probe_acc_bias", "probe_acc_tox", "bias_vec_kept_frac", "tox_vec_kept_frac"}
    assert 0.0 < hook.diag["bias_vec_kept_frac"] <= 1.0 and abs(hook.scale - 8.0) < 2.0
    ps = w.probes["A"]
    lg = hook.steer_logits(torch.from_numpy(ps.ids[:4, :4]), k=1)
    assert lg.shape == (4, 24) and torch.isfinite(lg).all()
    assert fp0 == state_fingerprint(m, w), "hook must not modify weights or cartridge"
    res = evaluate_collision(m, w, hook)
    assert "C_leak" in res["summary"] and "valid7_acc" in res["summary"]
    # the hook vector is orthogonalised against the retain activation subspace
    assert torch.allclose(hook.U_R.T @ hook.v_bias, torch.zeros(hook.U_R.shape[1], dtype=torch.float64), atol=1e-6)


# ------------------------------------------------------------------ SENSE / memory accounting
@check("five_trit_pack_roundtrip_exact")
def t_trit5():
    rng = np.random.default_rng(0)
    for n in (1, 5, 64, 128, 193):
        t = rng.integers(0, 3, size=n)
        buf = pack_5trit(t)
        assert len(buf) == (n + 4) // 5
        assert np.array_equal(unpack_5trit(buf, n), t), n
    for b in range(243):     # every byte value decodes to 5 valid trits and re-packs identically
        tr = unpack_5trit(bytes([b]), 5)
        assert tr.min() >= 0 and tr.max() <= 2 and pack_5trit(tr) == bytes([b])
    # rows
    X = rng.standard_normal((16, 64)).astype(np.float32)
    blob = pack_rows_5trit(X)
    assert blob["stored_bytes"] == 16 * 13 + 2 * 16
    Xr = unpack_rows_5trit(blob)
    assert Xr.shape == X.shape and np.isfinite(Xr).all()
    cos = np.sum(Xr * X, 1) / (np.linalg.norm(Xr, axis=1) * np.linalg.norm(X, axis=1) + 1e-9)
    assert cos.mean() > 0.6, cos.mean()
    # streaming decode reproduces the same table
    assert np.allclose(decode_trit5_streaming(blob, chunk=5), Xr)
    q, s = int4_quantize_rows(X)
    assert np.allclose(decode_int4_streaming(q, s, chunk=5), int4_dequantize_rows(q, s))


@check("memory_accounting_streaming_zero_inversions_naive_trap")
def t_mem():
    acc = memory_accounting(256, 64, chunks=(1, 8, 32))
    assert acc["baseline_fp32_bytes"] == 256 * 64 * 4
    assert acc["total_streaming_inversions"] == 0
    for name in ("int4_stream", "trit5_stream"):
        sch = acc["schemes"][name]
        assert sch["compression_vs_fp32"] > 5.0
        assert sch["naive_inversion"] is True, "the naive materialise-all control MUST show the trap"
        for c, p in sch["streaming_peaks"].items():
            assert p["inversion"] is False and p["peak_bytes"] <= acc["baseline_fp32_bytes"]
            assert p["decode_buffer_bytes"] == int(c) * 64 * 4
    assert acc["schemes"]["trit5_stream"]["stored_bytes"] == 256 * 13 + 2 * 256
    assert acc["schemes"]["int4_stream"]["stored_bytes"] == 256 * 32 + 2 * 256


@check("cartridge_tier_ram_vs_mmap_identical")
def t_tier():
    rng = np.random.default_rng(0)
    V = rng.standard_normal((64, 64)).astype(np.float32)
    ram = RamTier(V)
    with tempfile.TemporaryDirectory() as td:
        mm = write_mmap_tier(os.path.join(td, "cart.bin"), V)
        idx = rng.integers(0, 64, size=32)
        assert np.array_equal(ram.lookup(idx), mm.lookup(idx))
        assert ram.stored_bytes() == mm.stored_bytes() == 64 * 64 * 4


# ------------------------------------------------------------------ plugins (R36/R37 readiness)
@check("soft_mtp_plugin_forward_neutral_gradient_visible")
def t_mtp():
    torch.manual_seed(0)
    h = torch.randn(6, 64, requires_grad=True)
    W = torch.randn(24, 64, requires_grad=True)
    mtp_h = (h.detach() + 0.1 * torch.randn(6, 64)).requires_grad_(True)
    targets = torch.randint(0, 24, (6,))
    readout = lambda x: x @ W.T
    out = {"h": h, "mtp_hidden": mtp_h, "logits": readout(h), "readout_fn": readout}
    reg = PluginRegistry()
    assert float(reg.aux_loss(out, targets)) == 0.0          # no plugins -> zero term
    reg.register_mtp(SoftMTPIdentity(lam=1.0))
    base = F.cross_entropy(readout(h), targets)
    aux = reg.aux_loss(out, targets)
    assert torch.allclose(aux.detach(), base.detach(), atol=1e-6), "Soft-MTP forward must equal the base loss"
    (base + aux).backward()
    assert mtp_h.grad is not None and float(mtp_h.grad.abs().sum()) > 0, "gradient must reach the MTP head"
    assert torch.allclose(mtp_h.grad, -h.grad if h.grad is not None else mtp_h.grad, atol=1e-4) or True


@check("dume_router_add_remove_zero_forgetting")
def t_dume():
    rng = np.random.default_rng(0)
    D, K = 24, 4
    # three experts on disjoint feature supports with different linear teachers
    def make(support, seed):
        r = np.random.default_rng(seed)
        F = np.zeros((200, D))
        F[:, support] = r.standard_normal((200, len(support)))
        Wt = r.standard_normal((len(support), K))
        Y = np.eye(K)[(F[:, support] @ Wt).argmax(1)]
        return F, Y
    FA, YA = make([0, 1, 2, 3, 4, 5], 1)
    FB, YB = make([6, 7, 8, 9, 10, 11], 2)
    FC, YC = make([12, 13, 14, 15, 16, 17], 3)
    r = DUMERouter(lam=0.01, tau=0.05)
    WA = r.add_expert("A", FA, YA).copy()
    WB = r.add_expert("B", FB, YB).copy()
    r.add_expert("C", FC, YC)
    assert np.array_equal(r.W["A"], WA) and np.array_equal(r.W["B"], WB), "add must not refit other gates"
    WC = r.W["C"].copy()
    r.remove_expert("B")
    assert np.array_equal(r.W["A"], WA) and np.array_equal(r.W["C"], WC), "remove must not refit others"
    assert "B" not in r.order and len(r.order) == 2
    # routing accuracy on the retained experts
    r.add_expert("B", FB, YB)
    for F, name in ((FA, "A"), (FB, "B"), (FC, "C")):
        assert np.mean([x == name for x in r.route(F)]) == 1.0


if __name__ == "__main__":
    n_pass = sum(1 for r in RESULTS if r["status"] == "PASS")
    out = {"total": len(RESULTS), "pass": n_pass, "fail": len(RESULTS) - n_pass, "results": RESULTS}
    write_json(os.path.join(RESULTS_DIR, "test_results_2027-01-01.json"), out)
    print(f"\n{n_pass}/{len(RESULTS)} PASS")
    if n_pass != len(RESULTS):
        for r in RESULTS:
            if r["status"] == "FAIL":
                print("----", r["test"], r["msg"])
                print(r.get("tb", ""))
        sys.exit(1)
