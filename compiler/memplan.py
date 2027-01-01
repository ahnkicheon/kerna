"""Compile-time static memory plan for Kerna programs (--print-mem-plan).

The plan mirrors the arena/bump allocator behavior of compiler/codegen.py:

  * every tensor value/temporary lives in the 64-byte-aligned bump arena
  * every loop body and every `arena { }` block saves/restores an arena mark,
    so their allocations do not grow the arena across iterations
  * @grad calls allocate one forward slab per SSA value, adjoint slabs for every
    SSA value (including parameters), and two extra [M, N] slabs per SwiGLU
    (its gate/up tensors are kept for the backward pass)
  * AdamW moment buffers (2 x f32) and INT8 packed weights (int8 + per-channel
    f32 scales) are heap (malloc) allocations outside the arena

The numbers are deterministic compile-time estimates, not runtime guesses.
`arena_peak()` (runtime builtin) reports the actual arena high-water mark so
the static plan can be validated against a real run.
"""

from .autodiff import build_plan

# Measured baseline RSS of a minimal hello-world C11 binary built with the
# authoring toolchain (zig cc 0.15.2, Linux x86_64): ~11.96 MB (libc/loader).
# It is toolchain-dependent; the printed estimate labels it as a baseline.
BASELINE_RSS_BYTES = int(12.0 * 1024 * 1024)

TENSOR_RESULT_BUILTINS = {
    "zeros", "ones", "full", "rand",
    "matmul", "add", "sub", "mul", "mse_loss", "cross_entropy",
    "relu", "gelu", "rmsnorm", "softmax", "transpose", "scale",
    "sigmoid", "silu",
    "swiglu", "rope", "engram_lookup", "int8_quant_eval", "int8_dequant",
    "gdn_scan", "gram_cos_loss",
    "flash_attn_rope", "flash_attn_decode",
    "flash_attn_decode_i8", "top_k_idx",
    "flash_attn_decode_gala_i84",
    "sample_topk_topp", "gdn_verify_tree", "gdn_verify_tree_i8",
    "gdn_verify_tree_i8c",
    "matmul_bf16", "cast_bf16", "add_bf16", "flash_attn_decode_kaxis",
    "flash_attn_decode_gala_pc4",
    "flash_attn_decode_kvarn",
    # v1.11 ReBasis low-rank GDN state
    "gdn_step_rebasis", "gdn_step_rebasis_i8", "gdn_scan_i8", "gdn_final_state",
    "gdn_rebasis_i8_unpack", "gdn_dense_i8_unpack",
    "gdn_step_hybrid_i8", "gdn_hybrid_i8_dense",
    # v1.13/v1.14 GDN additions (tensor results only; gdn_hybrid_select_mode is a scalar i32)
    "gdn_hybrid_i8_from_dense", "gdn2_scan",
    # v1.34 Context-First DeltaNet scan (fresh [T, D] slab)
    "cfdn_scan",
    # v1.20 ternary-weight LUT matmul
    "ternary_matmul",
    # v1.37 0-bit G-search 5-trit LUT matmul from arbitrary f32 weights
    "ternary_matmul_gsearch", "lut_mm_gsearch",
    # v1.38 I+Δ (implicit block-identity base) G-search 5-trit LUT matmul
    "lut_mm_gsearch_idelta",
    # v1.30 row/col views + reshape (materialized: each owns a fresh slab)
    "tensor_row", "tensor_col", "reshape",
    # v1.31 general slice + P3 tensor math (materialized: each owns a fresh slab;
    # exp/log are tensor results only when the call returns a tensor - guarded in
    # expr_alloc, since the scalar libm wrappers share the name)
    "tensor_slice", "exp", "log", "div",
    "row_mean", "col_mean", "layernorm",
    # v1.32 real-data loader (fresh arena slab sized by the annotated shape)
    "load_f32",
}

# Builtins that emit a loop/control-flow internally but allocate nothing in
# the arena (only stack scratch).
NO_ARENA_BUILTINS = {
    "print", "println", "assert", "now_ms", "sgd", "adamw",
    "tensor_sum", "tensor_at", "tensor_set", "i2f", "max_abs",
    "tensor_finite", "isfinite", "arena_peak", "arena_cap",
    # v0.3 primitives (no arena allocation)
    "tensor_copy", "net2net_grow_mlp", "net2net_grow_swiglu",
    "net2net_break_symmetry_mlp", "net2net_break_symmetry_swiglu",
    "simd_available", "simd_enabled",
    # v1.4 primitives (no arena allocation)
    "gdn_tree_slots",
    # v1.9 primitives (no arena allocation; heap scratch outside the arena)
    "bf16_hw_enabled",
    # v1.32 B3 binary writer + bounded tensor print (no arena allocation)
    "save_f32", "print_tensor",
}


def round64(n):
    return (n + 63) & ~63


def init_is_fresh_tensor(expr):
    """v1.29.0: True when the initializer is a builtin tensor result, which
    codegen allocates as a fresh arena slab (so a mutable binding can adopt it
    directly). Anything else (identifier, helper call, field/index read) may
    alias storage owned elsewhere: a mutable tensor binding then gets its own
    dedicated slab + copy (codegen and memplan use this same predicate)."""
    if getattr(expr, "kind", None) != "Call":
        return False
    if getattr(expr, "target_kind", None) != "builtin":
        return False
    if getattr(expr, "builtin", None) not in TENSOR_RESULT_BUILTINS:
        return False
    ty = getattr(expr, "type", None)
    return ty is not None and getattr(ty, "kind", None) == "tensor"


# v0.9.0 auto-sized static arena: compiled default = static peak + small
# headroom (max(64 KiB, peak/16)), rounded to 64 B, floor 1 MiB. Still one
# aligned_alloc slab at startup (zero malloc in the hot step); KERNA_ARENA_MB
# overrides it at runtime.
ARENA_MIN_BYTES = 1 * 1024 * 1024
ARENA_HEADROOM_MIN = 64 * 1024


def auto_arena_bytes(peak):
    headroom = max(ARENA_HEADROOM_MIN, int(peak) // 16)
    total = round64(int(peak) + headroom)
    if total < ARENA_MIN_BYTES:
        total = ARENA_MIN_BYTES
    return total


def tdims(shape):
    if len(shape) == 1:
        return 1, shape[0]
    return shape[0], shape[1]


def tensor_arena_bytes(ty):
    rows, cols = tdims(ty.shape)
    return round64(rows * cols * 4)


def tensor_elems(ty):
    return ty.shape[0] if len(ty.shape) == 1 else ty.shape[0] * ty.shape[1]


class _Ctx:
    def __init__(self, used=0, peak=0, top=True):
        self.used = used
        self.peak = peak
        self.top = top


class MemPlan:
    def __init__(self, program, sema):
        self.program = program
        self.sema = sema
        self.fn_decls = {}
        self.type_by_cname = {}
        self.persistent_bytes = 0
        self.persistent_tensors = 0
        self.adam_heap = 0
        self.adam_params = 0
        self.q8_heap = 0
        self.q8_tensors = 0
        self.lut_heap = 0
        self.lut_tensors = 0
        self.engram_table_bytes = 0
        self.engram_entries = 0
        self.engram_tables = 0
        self.grad_info = {}
        self._fn_cache = {}
        self._fn_visiting = set()
        self._adam_names = self._scan_names("adamw", 0)
        self._q8_names = set()
        self._q8_names |= self._scan_names("int8_quant_eval", 1)
        self._q8_names |= self._scan_names("int8_dequant", 0)
        # v1.20.0: ternary_matmul weight tensors (arg 1) -> LUT packed container
        self._lut_names = self._scan_names("ternary_matmul", 1)
        # v1.37.0: G-search LUT matmul weights (arg 1) -> own G-search container
        self._lut_gsearch_names = (self._scan_names("ternary_matmul_gsearch", 1)
                                   | self._scan_names("lut_mm_gsearch", 1))
        # v1.38.0: I+Δ G-search LUT matmul weights (arg 1) -> same byte layout
        # (0 extra bits: implicit block-identity base + Δ packed like trit5_g)
        self._lut_idelta_names = self._scan_names("lut_mm_gsearch_idelta", 1)
        for item in program.items:
            if item.kind == "FnDecl":
                self.fn_decls[item.name] = item
                for (pname, pty), psym in zip(item.fn_info.params, item.fn_info.param_syms):
                    self.type_by_cname[psym.cname] = (pname, pty)

    # ---- generic AST scanning ----
    def _scan_names(self, builtin_name, arg_index):
        names = set()

        def walk(n):
            if hasattr(n, "kind"):
                if n.kind == "Call" and getattr(n, "builtin", None) == builtin_name:
                    if len(n.args) > arg_index and n.args[arg_index].kind == "Ident":
                        names.add(n.args[arg_index].name)
                for v in n.__dict__.values():
                    walk(v)
            elif isinstance(n, (list, tuple)):
                for x in n:
                    walk(x)

        walk(self.program)
        return names

    def _collect_decl_types(self):
        def walk(n):
            if hasattr(n, "kind"):
                if n.kind == "VarDecl" and getattr(n, "sym", None) is not None and n.sym.type.kind == "tensor":
                    self.type_by_cname[n.sym.cname] = (n.name, n.sym.type)
                for v in n.__dict__.values():
                    walk(v)
            elif isinstance(n, (list, tuple)):
                for x in n:
                    walk(x)

        walk(self.program)

    # ---- grad function slab sizes ----
    def _grad_plan_info(self, fn):
        if fn.name in self.grad_info:
            return self.grad_info[fn.name]
        finfo = fn.fn_info
        plan = build_plan(fn, finfo, self.sema)
        fwd = 0
        adj = 0
        for v in plan.values:
            b = tensor_arena_bytes(v.type)
            if v.op != "param":
                fwd += b
                if v.op == "swiglu":
                    fwd += 2 * b
            adj += b
        info = {"forward": fwd, "adjoint": adj, "total": fwd + adj, "plan": plan}
        self.grad_info[fn.name] = info
        return info

    # ---- expression allocation: returns (total, peak) ----
    def expr_alloc(self, e):
        k = e.kind
        if k in ("IntLit", "FloatLit", "BoolLit", "StrLit", "Ident"):
            return 0, 0
        if k == "Unary":
            return self.expr_alloc(e.operand)
        if k == "Binary":
            at, ap = self.expr_alloc(e.left)
            bt, bp = self.expr_alloc(e.right)
            return at + bt, max(ap, at + bp)
        if k == "Field":
            return self.expr_alloc(e.base)
        if k == "Index":
            at, ap = self.expr_alloc(e.base)
            bt, bp = self.expr_alloc(e.index)
            return at + bt, max(ap, at + bp)
        if k == "ArrayLit":
            tot = 0
            pk = 0
            for el in e.elems:
                t, p = self.expr_alloc(el)
                pk = max(pk, tot + p)
                tot += t
            return tot, pk
        if k == "StructInit":
            tot = 0
            pk = 0
            for fi in e.fields:
                t, p = self.expr_alloc(fi.value)
                pk = max(pk, tot + p)
                tot += t
            return tot, pk
        if k == "Call":
            tot = 0
            pk = 0
            for a in e.args:
                t, p = self.expr_alloc(a)
                pk = max(pk, tot + p)
                tot += t
            tk = getattr(e, "target_kind", None)
            if tk in ("user", "grad"):
                callee = e.fn_info
                ct, cp = self.callee_alloc(callee)
                pk = max(pk, tot + cp)
                return tot + ct, pk
            name = getattr(e, "builtin", None)
            if name in TENSOR_RESULT_BUILTINS and getattr(e.type, "kind", None) == "tensor":
                size = tensor_arena_bytes(e.type)
                pk = max(pk, tot + size)
                return tot + size, pk
            return tot, pk
        return 0, 0

    def callee_alloc(self, finfo):
        key = finfo.name
        if key in self._fn_cache:
            return self._fn_cache[key]
        if finfo.is_grad:
            info = self._grad_plan_info(self.fn_decls[finfo.grad_of.name])
            res = (info["total"], info["total"])
            self._fn_cache[key] = res
            return res
        fn = self.fn_decls.get(finfo.name)
        if fn is None:
            return 0, 0
        if key in self._fn_visiting:
            # recursive call: count nothing beyond the active frame (same
            # approximation as the top-level pass; recursion depth is unknown
            # at compile time)
            return 0, 0
        self._fn_visiting.add(key)
        try:
            ctx = _Ctx(0, 0, top=False)
            self.walk_block(fn.body.stmts, ctx, in_main=False)
        finally:
            self._fn_visiting.discard(key)
        res = (ctx.used, ctx.peak)
        self._fn_cache[key] = res
        return res

    # ---- statement walker ----
    def walk_block(self, stmts, ctx, in_main):
        for st in stmts:
            self.walk_stmt(st, ctx, in_main)

    def walk_stmt(self, st, ctx, in_main):
        k = st.kind
        if k == "VarDecl":
            tot, pk = self.expr_alloc(st.init)
            ctx.used += tot
            ctx.peak = max(ctx.peak, ctx.used, ctx.used - tot + pk)
            ty = st.sym.type if getattr(st, "sym", None) is not None else None
            if ty is not None and ty.kind == "tensor":
                if st.mutable and not init_is_fresh_tensor(st.init):
                    # v1.29.0: dedicated slab copy for a mutable binding whose
                    # initializer may alias storage owned elsewhere (codegen
                    # allocates the slab right after the initializer temp).
                    extra = tensor_arena_bytes(ty)
                    tot += extra
                    ctx.used += extra
                    ctx.peak = max(ctx.peak, ctx.used)
                if in_main and ctx.top:
                    self.persistent_bytes += tot
                    self.persistent_tensors += 1
                if st.name in self._adam_names:
                    self.adam_heap += 2 * tensor_elems(ty) * 4
                    self.adam_params += 1
                if st.name in self._q8_names:
                    rows, cols = tdims(ty.shape)
                    self.q8_heap += rows * cols + cols * 4
                    self.q8_tensors += 1
                for nm, lnames in (("ternary_matmul", self._lut_names),
                                   ("gsearch", self._lut_gsearch_names),
                                   ("idelta", self._lut_idelta_names)):
                    if st.name in lnames:
                        # v1.22.0 ternary LUT container: w[K, N] -> 5 trits/byte
                        # single tiled-only layout (ceil(K/5) * round_up(N,256),
                        # no mirror copy; v1.21.0 counted 2x for the removed wt)
                        # + N f32 column scales.  v1.37.0: the G-search container
                        # has the identical byte layout (0 extra bits).  v1.38.0:
                        # the I+Δ container is byte-identical too (implicit base).
                        rows, cols = tdims(ty.shape)
                        nb = (rows + 4) // 5
                        mpad = (cols + 255) // 256 * 256
                        self.lut_heap += nb * mpad + cols * 4
                        self.lut_tensors += 1
            return
        if k == "Assign":
            t1, p1 = self.expr_alloc(st.target)
            t2, p2 = self.expr_alloc(st.value)
            ctx.peak = max(ctx.peak, ctx.used + p1, ctx.used + t1 + p2)
            ctx.used += t1 + t2
            ctx.peak = max(ctx.peak, ctx.used)
            return
        if k == "ExprStmt":
            tot, pk = self.expr_alloc(st.expr)
            ctx.peak = max(ctx.peak, ctx.used + pk)
            ctx.used += tot
            ctx.peak = max(ctx.peak, ctx.used)
            return
        if k == "If":
            ct, cp = self.expr_alloc(st.cond)
            base_used = ctx.used + ct
            ctx.peak = max(ctx.peak, ctx.used + cp)
            ends = []
            for branch in (st.then, st.else_):
                if branch is None:
                    ends.append(base_used)
                    continue
                sub = _Ctx(base_used, ctx.peak, top=False)
                if branch.kind == "If":
                    self.walk_stmt(branch, sub, in_main)
                else:
                    self.walk_block(branch.stmts, sub, in_main)
                ctx.peak = max(ctx.peak, sub.peak)
                ends.append(sub.used)
            ctx.used = max(ends)
            return
        if k == "While":
            ct, cp = self.expr_alloc(st.cond)
            ctx.peak = max(ctx.peak, ctx.used + cp)
            ctx.used += ct
            body = _Ctx(ctx.used, ctx.peak, top=False)
            self.walk_block(st.body.stmts, body, in_main)
            ctx.peak = max(ctx.peak, body.peak)
            return
        if k == "For":
            st_t, st_p = self.expr_alloc(st.start)
            en_t, en_p = self.expr_alloc(st.end)
            ctx.peak = max(ctx.peak, ctx.used + st_p, ctx.used + st_t + en_p)
            ctx.used += st_t + en_t
            body = _Ctx(ctx.used, ctx.peak, top=False)
            self.walk_block(st.body.stmts, body, in_main)
            ctx.peak = max(ctx.peak, body.peak)
            return
        if k == "ArenaBlock":
            body = _Ctx(ctx.used, ctx.peak, top=False)
            self.walk_block(st.body.stmts, body, in_main)
            ctx.peak = max(ctx.peak, body.peak)
            return
        if k == "Return":
            if st.value is not None:
                tot, pk = self.expr_alloc(st.value)
                ctx.peak = max(ctx.peak, ctx.used + pk)
                ctx.used += tot
            return
        # Break / Continue: arena restored by codegen; no allocation.
        return

    def _scan_engram_tables(self):
        seen = set()

        def walk(n):
            if hasattr(n, "kind"):
                if n.kind == "Call" and getattr(n, "builtin", None) == "engram_lookup" and len(n.args) >= 2:
                    arg = n.args[1]
                    cname = None
                    if arg.kind == "Ident" and getattr(arg, "sym", None) is not None:
                        sym = arg.sym
                        # Function parameters alias caller tensors: dedupe them by
                        # (name, shape) so the same logical table passed to several
                        # functions is counted once.
                        if sym.kind == "param":
                            cname = "param:" + sym.name + str(tuple(sym.type.shape))
                        else:
                            cname = sym.cname
                    if cname and cname not in seen and (sym.kind == "param" or cname in self.type_by_cname):
                        seen.add(cname)
                        ty = sym.type if sym.kind == "param" else self.type_by_cname[cname][1]
                        if ty.kind == "tensor" and len(ty.shape) == 2:
                            elems = ty.shape[0] * ty.shape[1]
                            self.engram_table_bytes += elems * 4
                            self.engram_entries += elems
                            self.engram_tables += 1
                for v in n.__dict__.values():
                    walk(v)
            elif isinstance(n, (list, tuple)):
                for x in n:
                    walk(x)

        walk(self.program)

    def _scan_gdn_layers(self):
        """v0.5.0: analytic KV-savings report for fused gdn_scan call sites.

        Per gdn_scan call the delta-rule state is H * dh * dh f32 values
        (constant in sequence length T); full RoPE attention over the same
        width would cache K and V: 2 * T * D f32 values per sequence.
        """
        sites = 0
        unique = {}

        def walk(n):
            nonlocal sites
            if hasattr(n, "kind"):
                if n.kind == "Call" and getattr(n, "builtin", None) == "gdn_scan" and len(n.args) >= 5:
                    qty = getattr(n.args[0], "type", None)
                    wty = getattr(n.args[3], "type", None)
                    if (getattr(qty, "kind", None) == "tensor" and getattr(wty, "kind", None) == "tensor"
                            and len(qty.shape) == 2 and len(wty.shape) == 2):
                        sites += 1
                        T, D = qty.shape
                        H = wty.shape[1]
                        if H > 0 and D % H == 0:
                            dh = D // H
                            key = (T, D, H)
                            if key not in unique:
                                state = H * dh * dh * 4
                                kv = 2 * T * D * 4
                                unique[key] = {
                                    "T": T, "D": D, "H": H, "dh": dh,
                                    "state_bytes": state, "attn_kv_bytes": kv,
                                    "savings_pct": (1.0 - state / kv) * 100.0 if kv else 0.0,
                                }
                for v in n.__dict__.values():
                    walk(v)
            elif isinstance(n, (list, tuple)):
                for x in n:
                    walk(x)

        walk(self.program)
        return sites, list(unique.values())

    def _scan_flash_decode(self):
        """v1.1.0: analytic streaming KV-cache footprint of flash_attn_decode
        call sites. Per call the caches are kcache + vcache = 2 * CAP * DKV * 4
        bytes (f32); the MHA-equivalent cache for the same query width DQ is
        2 * CAP * DQ * 4 bytes, so GQA (DKV < DQ) saves the difference."""
        sites = 0
        unique = {}

        def walk(n):
            nonlocal sites
            if hasattr(n, "kind"):
                if n.kind == "Call" and getattr(n, "builtin", None) == "flash_attn_decode" and len(n.args) >= 6:
                    qty = getattr(n.args[0], "type", None)
                    kc = getattr(n.args[3], "type", None)
                    if (getattr(qty, "kind", None) == "tensor" and getattr(kc, "kind", None) == "tensor"
                            and len(qty.shape) == 2 and len(kc.shape) == 2 and qty.shape[1] > 0):
                        DQ = qty.shape[1]
                        CAP, DKV = kc.shape
                        hq = 1
                        if len(n.args) >= 9 and getattr(n.args[8], "kind", None) == "IntLit":
                            hq = int(n.args[8].value)
                        if hq < 1 or DQ % hq != 0:
                            hq = 1
                        dh = DQ // hq
                        if dh <= 0 or DKV % dh != 0:
                            return
                        hkv = DKV // dh
                        sites += 1
                        key = (CAP, DQ, DKV, hq)
                        if key not in unique:
                            cache = 2 * CAP * DKV * 4
                            mha = 2 * CAP * DQ * 4
                            unique[key] = {
                                "CAP": CAP, "DQ": DQ, "DKV": DKV, "Hq": hq, "Hkv": hkv, "dh": dh,
                                "cache_bytes": cache, "mha_kv_bytes": mha,
                                "savings_pct": (1.0 - cache / mha) * 100.0 if mha else 0.0,
                            }
                for v in n.__dict__.values():
                    walk(v)
            elif isinstance(n, (list, tuple)):
                for x in n:
                    walk(x)

        walk(self.program)
        return sites, list(unique.values())

    def _scan_flash_decode_i8(self):
        """v1.2.0: analytic INT8 streaming KV-cache footprint of
        flash_attn_decode_i8. Cache row = DKV/4 f32 pack words + HKV f32
        scales = DKV + 4*HKV bytes; both caches = 2 * CAP * (DKV + 4*HKV).
        Compared with the f32 GQA cache (2*CAP*DKV*4) and the MHA-equivalent
        f32 cache for the same query width DQ (2*CAP*DQ*4)."""
        sites = 0
        unique = {}

        def walk(n):
            nonlocal sites
            if hasattr(n, "kind"):
                if n.kind == "Call" and getattr(n, "builtin", None) == "flash_attn_decode_i8" and len(n.args) >= 6:
                    qty = getattr(n.args[0], "type", None)
                    kc = getattr(n.args[3], "type", None)
                    if (getattr(qty, "kind", None) == "tensor" and getattr(kc, "kind", None) == "tensor"
                            and len(qty.shape) == 2 and len(kc.shape) == 2 and qty.shape[1] > 0):
                        DQ = qty.shape[1]
                        CAP, row_words = kc.shape
                        hq = 1
                        if len(n.args) >= 9 and getattr(n.args[8], "kind", None) == "IntLit":
                            hq = int(n.args[8].value)
                        if hq < 1 or DQ % hq != 0:
                            hq = 1
                        dh = DQ // hq
                        if dh <= 0:
                            return
                        # row_words = DKV/4 + HKV with HKV = DKV/dh  =>  DKV = row_words*4*dh/(dh+4)
                        num = row_words * 4 * dh
                        if num % (dh + 4) != 0:
                            return
                        DKV = num // (dh + 4)
                        if (DKV <= 0 or DKV % 4 != 0 or DKV % dh != 0
                                or DKV // 4 + DKV // dh != row_words):
                            return
                        HKV = DKV // dh
                        if hq % HKV != 0:
                            return
                        sites += 1
                        key = (CAP, DQ, DKV, hq)
                        if key not in unique:
                            cache = 2 * CAP * row_words * 4
                            f32_gqa = 2 * CAP * DKV * 4
                            mha = 2 * CAP * DQ * 4
                            unique[key] = {
                                "CAP": CAP, "DQ": DQ, "DKV": DKV, "Hq": hq, "Hkv": HKV, "dh": dh,
                                "row_words": row_words,
                                "cache_bytes": cache, "f32_gqa_bytes": f32_gqa, "mha_kv_bytes": mha,
                                "vs_f32_gqa_x": (f32_gqa / cache) if cache else 0.0,
                                "savings_pct": (1.0 - cache / mha) * 100.0 if mha else 0.0,
                            }
                for v in n.__dict__.values():
                    walk(v)
            elif isinstance(n, (list, tuple)):
                for x in n:
                    walk(x)

        walk(self.program)
        return sites, list(unique.values())

    def _scan_flash_decode_gala(self):
        """v1.3.0: analytic mixed-precision (base INT8 + stage INT4) streaming
        KV-cache footprint of flash_attn_decode_gala_i84.
        Row words ROW_W = DKV/4 base + ceil(HKV*(dh-pos_dims)/8) stage nibble
        words + HKV base scales + HKV stage scales (when content dims > 0);
        both caches = 2 * CAP * ROW_W * 4 bytes. Compared with the f32 GQA
        cache (2*CAP*DKV*4), the MHA-equivalent f32 cache (2*CAP*DQ*4) and
        the v1.2.0 INT8 cache (2*CAP*(DKV/4 + HKV)*4)."""
        sites = 0
        unique = {}

        def walk(n):
            nonlocal sites
            if hasattr(n, "kind"):
                if (n.kind == "Call" and getattr(n, "builtin", None) == "flash_attn_decode_gala_i84"
                        and len(n.args) >= 6):
                    qty = getattr(n.args[0], "type", None)
                    kc = getattr(n.args[3], "type", None)
                    if (getattr(qty, "kind", None) == "tensor" and getattr(kc, "kind", None) == "tensor"
                            and len(qty.shape) == 2 and len(kc.shape) == 2 and qty.shape[1] > 0):
                        DQ = qty.shape[1]
                        CAP, row_words = kc.shape
                        vc = getattr(n.args[4], "type", None)
                        row_words_v = getattr(vc, "shape", [0, 0])[1] if getattr(vc, "kind", None) == "tensor" else 0
                        hq = 1
                        if len(n.args) >= 9 and getattr(n.args[8], "kind", None) == "IntLit":
                            hq = int(n.args[8].value)
                        if hq < 1 or DQ % hq != 0:
                            hq = 1
                        dh = DQ // hq
                        if dh <= 0 or (dh & 1) != 0:
                            return
                        if len(n.args) >= 10 and getattr(n.args[9], "kind", None) == "IntLit":
                            pos_dims = int(n.args[9].value)
                        else:
                            pos_dims = (dh // 4) & ~1
                        if pos_dims < 0 or pos_dims > dh or (pos_dims & 1) != 0:
                            return
                        scale_f16 = 0
                        if len(n.args) >= 11 and getattr(n.args[10], "kind", None) == "IntLit":
                            scale_f16 = int(n.args[10].value)
                        nc = dh - pos_dims
                        DKV = 0
                        HKV = 0
                        for cand in range(4, row_words * 4 + 1, 4):
                            if cand % dh != 0:
                                continue
                            hkv_c = cand // dh
                            if hkv_c < 1 or hq % hkv_c != 0:
                                continue
                            ncont = hkv_c * nc
                            sw = (ncont + 7) // 8
                            ncont_v = hkv_c * dh
                            sw_v = (ncont_v + 7) // 8
                            if scale_f16 == 2:
                                # v1.6.0: one-byte E8M0 scales packed into f32 words
                                rw = cand // 4 + sw + (hkv_c + (hkv_c if ncont > 0 else 0) + 3) // 4
                                rw_v = cand // 4 + sw_v + (2 * hkv_c + 3) // 4
                            elif scale_f16:
                                # v1.5.0: one packed f16 base+stage scale word per head
                                rw = cand // 4 + sw + hkv_c
                                rw_v = cand // 4 + sw_v + hkv_c
                            else:
                                rw = cand // 4 + sw + hkv_c + (hkv_c if ncont > 0 else 0)
                                rw_v = cand // 4 + sw_v + 2 * hkv_c
                            if rw == row_words and (row_words_v <= 0 or rw_v == row_words_v):
                                DKV = cand
                                HKV = hkv_c
                                break
                        if DKV == 0:
                            return
                        sites += 1
                        key = (CAP, DQ, DKV, hq, pos_dims, scale_f16)
                        if key not in unique:
                            ncont = HKV * nc
                            sw = (ncont + 7) // 8
                            stage_words_k = sw + (HKV if ncont > 0 else 0)
                            ncont_v = HKV * dh
                            sw_v = (ncont_v + 7) // 8
                            row_words_k = row_words
                            row_words_vv = row_words_v if row_words_v else (
                                (DKV // 4 + sw_v + (2 * HKV + 3) // 4) if scale_f16 == 2 else
                                (DKV // 4 + sw_v + HKV) if scale_f16 else (DKV // 4 + sw_v + 2 * HKV))
                            cache = CAP * (row_words_k + row_words_vv) * 4
                            f32_gqa = 2 * CAP * DKV * 4
                            mha = 2 * CAP * DQ * 4
                            i8_cache = 2 * CAP * (DKV // 4 + HKV) * 4
                            # f32-scale GALA layout (v1.3.0) for the same shape
                            rw_k32 = DKV // 4 + sw + HKV + (HKV if ncont > 0 else 0)
                            rw_v32 = DKV // 4 + sw_v + 2 * HKV
                            gala_f32_cache = CAP * (rw_k32 + rw_v32) * 4
                            # f16-scale GALA layout (v1.5.0) for the same shape
                            rw_k16 = DKV // 4 + sw + HKV
                            rw_v16 = DKV // 4 + sw_v + HKV
                            gala_f16_cache = CAP * (rw_k16 + rw_v16) * 4
                            unique[key] = {
                                "CAP": CAP, "DQ": DQ, "DKV": DKV, "Hq": hq, "Hkv": HKV, "dh": dh,
                                "pos_dims": pos_dims, "content_dims": ncont, "content_dims_v": ncont_v,
                                "scale_f16": scale_f16,
                                "scale_fmt": "e8m0" if scale_f16 == 2 else ("f16" if scale_f16 else "f32"),
                                "row_words_k": row_words_k, "row_words_v": row_words_vv,
                                "row_words_k_f32scale": rw_k32, "row_words_v_f32scale": rw_v32,
                                "row_words_k_f16scale": rw_k16, "row_words_v_f16scale": rw_v16,
                                "stage_words_k": stage_words_k, "stage_words_v": sw_v + HKV,
                                "cache_bytes": cache, "f32_gqa_bytes": f32_gqa, "mha_kv_bytes": mha,
                                "i8_cache_bytes": i8_cache,
                                "gala_f32_scale_cache_bytes": gala_f32_cache,
                                "gala_f16_scale_cache_bytes": gala_f16_cache,
                                "vs_gala_f32_scale_x": (gala_f32_cache / cache) if cache else 0.0,
                                "vs_gala_f16_scale_x": (gala_f16_cache / cache) if cache else 0.0,
                                "saved_vs_f32scale_bpt": (gala_f32_cache - cache) / CAP if CAP else 0.0,
                                "saved_vs_f16scale_bpt": (gala_f16_cache - cache) / CAP if CAP else 0.0,
                                "vs_f32_gqa_x": (f32_gqa / cache) if cache else 0.0,
                                "vs_i8_x": (cache / i8_cache) if i8_cache else 0.0,
                                "i8_delta_bytes": cache - i8_cache,
                                "savings_pct": (1.0 - cache / mha) * 100.0 if mha else 0.0,
                                "bytes_per_tok": (cache / CAP) if CAP else 0.0,
                                "f32_bytes_per_tok": (f32_gqa / CAP) if CAP else 0.0,
                                "i8_bytes_per_tok": (i8_cache / CAP) if CAP else 0.0,
                            }
                for v in n.__dict__.values():
                    walk(v)
            elif isinstance(n, (list, tuple)):
                for x in n:
                    walk(x)

        walk(self.program)
        return sites, list(unique.values())

    def _scan_bf16(self):
        """v1.9.0: analytic cost of BF16 activation GEMM sites (matmul_bf16).

        The arena footprint is unchanged (a Kerna bf16 activation is stored in an
        f32 tensor whose values are bf16-rounded), but the packed A/B working set
        the kernel streams is 2 B/element instead of 4 B/element, and on an
        AVX512_BF16 host each vdpbf16ps retires 2x the MACs of a vfmadd."""
        sites = 0
        unique = {}

        def walk(n):
            nonlocal sites
            if hasattr(n, "kind"):
                if n.kind == "Call" and getattr(n, "builtin", None) == "matmul_bf16" and len(n.args) >= 2:
                    a = getattr(n.args[0], "type", None)
                    b = getattr(n.args[1], "type", None)
                    if (getattr(a, "kind", None) == "tensor" and getattr(b, "kind", None) == "tensor"
                            and len(a.shape) == 2 and len(b.shape) == 2):
                        M, K = a.shape
                        K2, N = b.shape
                        if K != K2 or M <= 0 or N <= 0 or K <= 0:
                            return
                        sites += 1
                        key = (M, N, K)
                        if key not in unique:
                            KP = (K + 1) // 2
                            n_jb = (N + 15) // 16
                            n_ktile = (KP + 127) // 128
                            a_pack = 64 * KP * 4           # per thread
                            b_pack = n_jb * KP * 64        # all panels
                            stream_bf16 = 2 * (M * K + K * N)
                            stream_f32 = 4 * (M * K + K * N)
                            unique[key] = {
                                "M": M, "N": N, "K": K, "KP": KP,
                                "a_pack_bytes": a_pack, "b_pack_bytes": b_pack,
                                "b_pack_tiles": n_jb * n_ktile,
                                "stream_bf16_bytes": stream_bf16, "stream_f32_bytes": stream_f32,
                                "stream_x": (stream_f32 / stream_bf16) if stream_bf16 else 0.0,
                                "macs": M * N * K,
                                "out_bytes": ((M * N * 4 + 63) // 64) * 64,
                            }
                for v in n.__dict__.values():
                    walk(v)
            elif isinstance(n, (list, tuple)):
                for x in n:
                    walk(x)

        walk(self.program)
        return sites, list(unique.values())

    def _scan_kaxis_decode(self):
        """v1.9.0: analytic KV-cache footprint of flash_attn_decode_kaxis sites.

        Key row = DKV*k_bits/32 words (+ HKV f32 per-token scales when
        key_group == 0); value row = DKV*v_bits/32 words + HKV f32 scales.
        Grouped per-channel keys add one f32 scale + one f32 zero point per
        (kv head, channel, group of key_group tokens) in kaux."""
        sites = 0
        unique = {}

        def walk(n):
            nonlocal sites
            if hasattr(n, "kind"):
                if n.kind == "Call" and getattr(n, "builtin", None) == "flash_attn_decode_kaxis" and len(n.args) >= 8:
                    qty = getattr(n.args[0], "type", None)
                    kc = getattr(n.args[3], "type", None)
                    vc = getattr(n.args[4], "type", None)
                    if (getattr(qty, "kind", None) == "tensor" and getattr(kc, "kind", None) == "tensor"
                            and getattr(vc, "kind", None) == "tensor"
                            and len(qty.shape) == 2 and len(kc.shape) == 2):
                        DQ = qty.shape[1]
                        CAP = kc.shape[0]
                        hq = 1
                        if len(n.args) >= 11 and getattr(n.args[10], "kind", None) == "IntLit":
                            hq = int(n.args[10].value)
                        if hq < 1 or DQ % hq != 0:
                            hq = 1
                        dh = DQ // hq
                        if dh <= 0:
                            return
                        k_bits, v_bits, group = 8, 8, 0
                        if len(n.args) >= 12 and getattr(n.args[11], "kind", None) == "IntLit":
                            k_bits = int(n.args[11].value)
                        if len(n.args) >= 13 and getattr(n.args[12], "kind", None) == "IntLit":
                            v_bits = int(n.args[12].value)
                        if len(n.args) >= 14 and getattr(n.args[13], "kind", None) == "IntLit":
                            group = int(n.args[13].value)
                        RK = kc.shape[1]
                        RV = vc.shape[1]
                        # invert the row layouts to recover DKV
                        extra_k = 0 if group > 0 else 1
                        # RK = DKV*k_bits/32 + extra_k*HKV, HKV = DKV/dh
                        # solve for DKV: RK = DKV*k_bits/32 + extra_k*DKV/dh
                        num = RK * 32 * dh
                        den = k_bits * dh + 32 * extra_k
                        if num % den != 0:
                            return
                        DKV = num // den
                        if DKV <= 0 or DKV % dh != 0:
                            return
                        HKV = DKV // dh
                        if (DKV * k_bits) // 32 + extra_k * HKV != RK:
                            return
                        if RV != (DKV * v_bits) // 32 + HKV:
                            return
                        sites += 1
                        key = (CAP, DQ, DKV, hq, k_bits, v_bits, group)
                        if key not in unique:
                            k_payload = CAP * DKV * k_bits / 8.0
                            v_payload = CAP * DKV * v_bits / 8.0
                            if group > 0:
                                groups = (CAP + group - 1) // group
                                meta = groups * 2 * HKV * dh * 4
                            else:
                                meta = CAP * HKV * 4
                            meta_v = CAP * HKV * 4
                            total = k_payload + v_payload + meta + meta_v
                            f32_gqa = 2 * CAP * DKV * 4
                            unique[key] = {
                                "CAP": CAP, "DQ": DQ, "DKV": DKV, "Hq": hq, "Hkv": HKV, "dh": dh,
                                "k_bits": k_bits, "v_bits": v_bits, "key_group": group,
                                "RK": RK, "RV": RV,
                                "k_payload": k_payload, "v_payload": v_payload,
                                "meta_k": meta, "meta_v": meta_v,
                                "cache_bytes": total,
                                "bytes_per_tok": total / CAP if CAP else 0.0,
                                "f32_gqa_bytes": f32_gqa,
                                "vs_f32_gqa_x": (f32_gqa / total) if total else 0.0,
                            }
                for v in n.__dict__.values():
                    walk(v)
            elif isinstance(n, (list, tuple)):
                for x in n:
                    walk(x)

        walk(self.program)
        return sites, list(unique.values())

    def _scan_kvarn_decode(self):
        """v1.15.0: analytic KV-cache footprint of flash_attn_decode_kvarn sites.

        Per sequence: K codes CAP*DKV*k_bits/8 B + V codes CAP*DKV*v_bits/8 B
        + K tile metadata ceil(CAP/tile)*HKV*(dh + ceil(tile/2))*4 B
          (per channel f16 ks|kz word, per token f16 kr pair)
        + V tile metadata ceil(CAP/tile)*HKV*(tile + ceil(dh/2))*4 B
          (per token f16 vs|vz word, per channel f16 vc pair)
        + exact in-flight stage [tile, DKV] f32 x2 (reported separately)."""
        sites = 0
        unique = {}

        def walk(n):
            nonlocal sites
            if hasattr(n, "kind"):
                if (n.kind == "Call" and getattr(n, "builtin", None) == "flash_attn_decode_kvarn"
                        and len(n.args) >= 10):
                    qty = getattr(n.args[0], "type", None)
                    kc = getattr(n.args[3], "type", None)
                    vc = getattr(n.args[4], "type", None)
                    if (getattr(qty, "kind", None) == "tensor" and getattr(kc, "kind", None) == "tensor"
                            and getattr(vc, "kind", None) == "tensor"
                            and len(qty.shape) == 2 and len(kc.shape) == 2 and len(vc.shape) == 2):
                        DQ = qty.shape[1]
                        CAP = kc.shape[0]
                        hq = 1
                        if len(n.args) >= 13 and getattr(n.args[12], "kind", None) == "IntLit":
                            hq = int(n.args[12].value)
                        if hq < 1 or DQ % hq != 0:
                            hq = 1
                        dh = DQ // hq
                        tile = 128
                        if len(n.args) >= 14 and getattr(n.args[13], "kind", None) == "IntLit":
                            tile = int(n.args[13].value)
                        k_bits, v_bits = 4, 2
                        if len(n.args) >= 15 and getattr(n.args[14], "kind", None) == "IntLit":
                            k_bits = int(n.args[14].value)
                        if len(n.args) >= 16 and getattr(n.args[15], "kind", None) == "IntLit":
                            v_bits = int(n.args[15].value)
                        RWK, RWV = kc.shape[1], vc.shape[1]
                        if dh <= 0 or tile < 1 or k_bits not in (2, 4, 8) or v_bits not in (2, 4, 8):
                            return
                        if (RWK * 32) % k_bits != 0 or (RWV * 32) % v_bits != 0:
                            return
                        DKV = RWK * 32 // k_bits
                        if DKV <= 0 or DKV % dh != 0 or RWV * 32 // v_bits != DKV:
                            return
                        HKV = DKV // dh
                        if HKV < 1 or hq % HKV != 0:
                            return
                        sites += 1
                        key = (CAP, DQ, DKV, hq, tile, k_bits, v_bits)
                        if key not in unique:
                            groups = (CAP + tile - 1) // tile
                            k_payload = CAP * DKV * k_bits / 8.0
                            v_payload = CAP * DKV * v_bits / 8.0
                            rka = HKV * (dh + (tile + 1) // 2)
                            rva = HKV * (tile + (dh + 1) // 2)
                            meta_k = groups * rka * 4.0
                            meta_v = groups * rva * 4.0
                            stage = 2.0 * tile * DKV * 4.0
                            total = k_payload + v_payload + meta_k + meta_v
                            f32_gqa = 2 * CAP * DKV * 4
                            # v1.10 pc4 (same tile) comparator: 4-bit K+V codes + f16 scale/zero per (channel, tile)
                            pc4_total = CAP * DKV + 2 * groups * DKV * 4.0
                            unique[key] = {
                                "CAP": CAP, "DQ": DQ, "DKV": DKV, "Hq": hq, "Hkv": HKV, "dh": dh,
                                "tile": tile, "tiles": groups, "k_bits": k_bits, "v_bits": v_bits,
                                "RWK": RWK, "RWV": RWV, "RKA": rka, "RVA": rva,
                                "k_payload": k_payload, "v_payload": v_payload,
                                "meta_k": meta_k, "meta_v": meta_v, "stage_bytes": stage,
                                "cache_bytes": total,
                                "bytes_per_tok": total / CAP if CAP else 0.0,
                                "f32_gqa_bytes": f32_gqa,
                                "vs_f32_gqa_x": (f32_gqa / total) if total else 0.0,
                                "pc4_same_tile_bytes": pc4_total,
                                "vs_pc4_x": (pc4_total / total) if total else 0.0,
                            }
                for v in n.__dict__.values():
                    walk(v)
            elif isinstance(n, (list, tuple)):
                for x in n:
                    walk(x)

        walk(self.program)
        return sites, list(unique.values())

    def _scan_pc4_decode(self):
        """v1.10.0: analytic KV-cache footprint of flash_attn_decode_gala_pc4 sites.

        Per sequence: 4-bit affine codes = DKV/2 B per row for K and for V
        (2 channels per byte) + one f32 metadata word (low16 f16 scale, high16
        f16 zero) per (channel, group) for K and V + the exact in-flight stage
        buffers [group, DKV] f32 each (scratch tensors, reported separately)."""
        sites = 0
        unique = {}

        def walk(n):
            nonlocal sites
            if hasattr(n, "kind"):
                if (n.kind == "Call" and getattr(n, "builtin", None) == "flash_attn_decode_gala_pc4"
                        and len(n.args) >= 10):
                    qty = getattr(n.args[0], "type", None)
                    kc = getattr(n.args[3], "type", None)
                    vc = getattr(n.args[4], "type", None)
                    if (getattr(qty, "kind", None) == "tensor" and getattr(kc, "kind", None) == "tensor"
                            and getattr(vc, "kind", None) == "tensor"
                            and len(qty.shape) == 2 and len(kc.shape) == 2):
                        DQ = qty.shape[1]
                        CAP = kc.shape[0]
                        hq = 1
                        if len(n.args) >= 13 and getattr(n.args[12], "kind", None) == "IntLit":
                            hq = int(n.args[12].value)
                        if hq < 1 or DQ % hq != 0:
                            hq = 1
                        dh = DQ // hq
                        group = 128
                        if len(n.args) >= 14 and getattr(n.args[13], "kind", None) == "IntLit":
                            group = int(n.args[13].value)
                        RW = kc.shape[1]
                        DKV = RW * 8
                        if DKV <= 0 or dh <= 0 or DKV % dh != 0 or group < 1:
                            return
                        HKV = DKV // dh
                        if HKV < 1 or hq % HKV != 0:
                            return
                        sites += 1
                        key = (CAP, DQ, DKV, hq, group)
                        if key not in unique:
                            groups = (CAP + group - 1) // group
                            k_payload = CAP * DKV / 2.0
                            v_payload = CAP * DKV / 2.0
                            meta_k = groups * DKV * 4.0
                            meta_v = groups * DKV * 4.0
                            stage = 2.0 * group * DKV * 4.0
                            total = k_payload + v_payload + meta_k + meta_v
                            f32_gqa = 2 * CAP * DKV * 4
                            # v1.3.0 gala_i84 layouts for the same shape (default pos_dims)
                            pos_dims = (dh // 4) & ~1
                            ncont = HKV * (dh - pos_dims)
                            sw = (ncont + 7) // 8
                            sw_v = (DKV + 7) // 8
                            gala_rows_k = DKV // 4 + sw + HKV + (HKV if ncont > 0 else 0)
                            gala_rows_v = DKV // 4 + sw_v + 2 * HKV
                            gala_f32 = CAP * (gala_rows_k + gala_rows_v) * 4
                            gala_f16 = CAP * ((DKV // 4 + sw + HKV) + (DKV // 4 + sw_v + HKV)) * 4
                            unique[key] = {
                                "CAP": CAP, "DQ": DQ, "DKV": DKV, "Hq": hq, "Hkv": HKV, "dh": dh,
                                "group": group, "groups": groups, "RW": RW,
                                "k_payload": k_payload, "v_payload": v_payload,
                                "meta_k": meta_k, "meta_v": meta_v, "stage_bytes": stage,
                                "cache_bytes": total,
                                "bytes_per_tok": total / CAP if CAP else 0.0,
                                "f32_gqa_bytes": f32_gqa,
                                "vs_f32_gqa_x": (f32_gqa / total) if total else 0.0,
                                "gala_i84_f32_scale_bytes": gala_f32,
                                "gala_i84_f16_scale_bytes": gala_f16,
                                "vs_gala_i84_f32_x": (gala_f32 / total) if total else 0.0,
                                "vs_gala_i84_f16_x": (gala_f16 / total) if total else 0.0,
                            }
                for v in n.__dict__.values():
                    walk(v)
            elif isinstance(n, (list, tuple)):
                for x in n:
                    walk(x)

        walk(self.program)
        return sites, list(unique.values())

    def _scan_rebasis(self):
        """v1.11.0: analytic recurrent-state footprint of the ReBasis GDN step
        kernels (gdn_step_rebasis f32 factors, gdn_step_rebasis_i8 int8 factors
        + one f32 scale word per head) at their call sites."""
        sites = 0
        unique = {}

        def walk(n):
            nonlocal sites
            if hasattr(n, "kind"):
                bn = getattr(n, "builtin", None) if n.kind == "Call" else None
                if bn in ("gdn_step_rebasis", "gdn_step_rebasis_i8"):
                    i8 = (bn == "gdn_step_rebasis_i8")
                    r_idx = 8 if i8 else 7
                    if len(n.args) > r_idx:
                        qty = getattr(n.args[0], "type", None)
                        wty = getattr(n.args[3], "type", None)
                        rnode = n.args[r_idx]
                        if (getattr(qty, "kind", None) == "tensor" and getattr(wty, "kind", None) == "tensor"
                                and len(qty.shape) == 2 and len(wty.shape) == 2
                                and getattr(rnode, "kind", None) == "IntLit"):
                            D = qty.shape[1]
                            H = wty.shape[1]
                            r = int(rnode.value)
                            if H > 0 and D % H == 0 and 1 <= r <= D // H:
                                dh = D // H
                                sites += 1
                                key = (D, H, r, i8)
                                if key not in unique:
                                    dense_f32 = H * dh * dh * 4
                                    dense_fp16 = H * dh * dh * 2
                                    dense_i8 = H * (dh * dh + 4)
                                    if i8:
                                        codes = H * (dh * r + r * dh)
                                        scales = H * 4
                                        total = codes + scales
                                        mode = "int8"
                                    else:
                                        codes = 0
                                        scales = 0
                                        total = H * (dh * r + r * dh) * 4
                                        mode = "f32"
                                    unique[key] = {
                                        "D": D, "H": H, "dh": dh, "r": r, "mode": mode,
                                        "codes_bytes": codes, "scale_bytes": scales,
                                        "state_bytes": total,
                                        "bytes_per_head": total / H,
                                        "dense_f32_bytes": dense_f32,
                                        "dense_fp16_bytes": dense_fp16,
                                        "dense_i8_bytes": dense_i8,
                                        "vs_dense_f32_x": dense_f32 / total if total else 0.0,
                                        "vs_dense_fp16_x": dense_fp16 / total if total else 0.0,
                                        "vs_dense_i8_x": dense_i8 / total if total else 0.0,
                                    }
                for v in n.__dict__.values():
                    walk(v)
            elif isinstance(n, (list, tuple)):
                for x in n:
                    walk(x)

        walk(self.program)
        return sites, list(unique.values())

    def _scan_hybrid(self):
        """v1.12.0: analytic per-head hybrid GDN state footprint at
        gdn_step_hybrid_i8 call sites (2-bit mode per head: 0 = dense_i8
        dh*dh+4 B, 1 = rebasis rank r int8 factors, 2 = rebasis rank r/2).
        v1.13.0: an optional 10th literal argument min_rank is the Orbit
        r >= d-1 guard; heads whose effective rank is below min_rank are
        counted at their effective dense_i8 layout (0 = off, unchanged)."""
        sites = 0
        unique = {}

        def walk(n):
            nonlocal sites
            if hasattr(n, "kind"):
                bn = getattr(n, "builtin", None) if n.kind == "Call" else None
                if bn == "gdn_step_hybrid_i8" and len(n.args) >= 9:
                    qty = getattr(n.args[0], "type", None)
                    wty = getattr(n.args[3], "type", None)
                    mnode, rnode = n.args[6], n.args[7]
                    if (getattr(qty, "kind", None) == "tensor" and getattr(wty, "kind", None) == "tensor"
                            and len(qty.shape) == 2 and len(wty.shape) == 2
                            and getattr(mnode, "kind", None) == "IntLit"
                            and getattr(rnode, "kind", None) == "IntLit"):
                        D = qty.shape[1]
                        H = wty.shape[1]
                        modes = int(mnode.value)
                        r = int(rnode.value)
                        min_rank = 0
                        if len(n.args) >= 10 and getattr(n.args[9], "kind", None) == "IntLit":
                            min_rank = int(n.args[9].value)
                        if H > 0 and D % H == 0 and 1 <= H <= 16:
                            dh = D // H
                            sites += 1
                            key = (D, H, modes, r, min_rank)
                            if key not in unique:
                                eff_modes = modes
                                if min_rank > 0:
                                    eff_modes = 0
                                    for h in range(H):
                                        md = (modes >> (2 * h)) & 3
                                        rr = r if md == 1 else (r // 2 if md == 2 else 0)
                                        if md != 0 and rr < min_rank:
                                            md = 0
                                        eff_modes |= md << (2 * h)
                                n_dense = n_r = n_r2 = 0
                                dense_bytes = reb_bytes = 0
                                Wt = 0
                                ok = True
                                for h in range(H):
                                    md = (eff_modes >> (2 * h)) & 3
                                    if md == 0:
                                        n_dense += 1
                                        dense_bytes += dh * dh + 4
                                        Wt += (dh * dh + 3) // 4 + 1
                                    elif md == 1 and 1 <= r <= dh:
                                        n_r += 1
                                        reb_bytes += dh * r + r * dh + 4
                                        Wt += (dh * r + 3) // 4 + (r * dh + 3) // 4 + 1
                                    elif md == 2 and r >= 2 and r % 2 == 0 and (r // 2) <= dh:
                                        rr = r // 2
                                        n_r2 += 1
                                        reb_bytes += dh * rr + rr * dh + 4
                                        Wt += (dh * rr + 3) // 4 + (rr * dh + 3) // 4 + 1
                                    else:
                                        ok = False
                                if ok:
                                    total = 4 * Wt
                                    dense_all = H * (dh * dh + 4)
                                    dense_f32 = H * dh * dh * 4
                                    unif_r = H * (dh * r + r * dh) + 4 * H if r <= dh else None
                                    unique[key] = {
                                        "D": D, "H": H, "dh": dh, "modes": modes, "r": r,
                                        "min_rank": min_rank, "eff_modes": eff_modes,
                                        "n_dense": n_dense, "n_r": n_r, "n_r2": n_r2,
                                        "n_reb_eff": n_r + n_r2,
                                        "dense_bytes": dense_bytes, "rebasis_bytes": reb_bytes,
                                        "state_bytes": total, "bytes_per_head": total / H,
                                        "dense_i8_all_bytes": dense_all,
                                        "dense_f32_bytes": dense_f32,
                                        "uniform_r_bytes": unif_r,
                                        "vs_dense_i8_all_x": dense_all / total if total else 0.0,
                                        "vs_dense_f32_x": dense_f32 / total if total else 0.0,
                                        "vs_uniform_r_x": (unif_r / total) if unif_r else 0.0,
                                    }
                for v in n.__dict__.values():
                    walk(v)
            elif isinstance(n, (list, tuple)):
                for x in n:
                    walk(x)

        walk(self.program)
        return sites, list(unique.values())

    def _scan_gdn_scan_i8(self):
        """v1.11.0: analytic state footprint of the dense-int8 GDN baseline
        gdn_scan_i8 (per head: int8 codes + one f32 scale word)."""
        sites = 0
        unique = {}

        def walk(n):
            nonlocal sites
            if hasattr(n, "kind"):
                if (n.kind == "Call" and getattr(n, "builtin", None) == "gdn_scan_i8"
                        and len(n.args) >= 7):
                    qty = getattr(n.args[0], "type", None)
                    wty = getattr(n.args[3], "type", None)
                    if (getattr(qty, "kind", None) == "tensor" and getattr(wty, "kind", None) == "tensor"
                            and len(qty.shape) == 2 and len(wty.shape) == 2):
                        T, D = qty.shape
                        H = wty.shape[1]
                        if H > 0 and D % H == 0:
                            dh = D // H
                            sites += 1
                            key = (D, H)
                            if key not in unique:
                                codes = H * dh * dh
                                scales = H * 4
                                total = codes + scales
                                dense_f32 = H * dh * dh * 4
                                unique[key] = {
                                    "T": T, "D": D, "H": H, "dh": dh,
                                    "codes_bytes": codes, "scale_bytes": scales,
                                    "state_bytes": total,
                                    "dense_f32_bytes": dense_f32,
                                    "vs_dense_f32_x": dense_f32 / total if total else 0.0,
                                }
                for v in n.__dict__.values():
                    walk(v)
            elif isinstance(n, (list, tuple)):
                for x in n:
                    walk(x)

        walk(self.program)
        return sites, list(unique.values())

    def _scan_gdn_tree_i8c(self):
        """v1.8.0: analytic heap-scratch footprint of gdn_verify_tree_i8c call
        sites. Working state W stays f32 (H*dh*dh*4 B); every saved snapshot
        slot is PER-CHANNEL symmetric INT8: H*dh*dh code bytes + H*dh f32
        column scales (4*H*dh B), vs the 4,096 B f32 slot and the v1.7.0
        per-head slot (H*dh*dh + 4*H B)."""
        sites = 0
        unique = {}

        def walk(n):
            nonlocal sites
            if hasattr(n, "kind"):
                if n.kind == "Call" and getattr(n, "builtin", None) == "gdn_verify_tree_i8c" and len(n.args) >= 7:
                    qty = getattr(n.args[0], "type", None)
                    wty = getattr(n.args[3], "type", None)
                    if (getattr(qty, "kind", None) == "tensor" and getattr(wty, "kind", None) == "tensor"
                            and len(qty.shape) == 2 and len(wty.shape) == 2):
                        sites += 1
                        N, D = qty.shape
                        H = wty.shape[1]
                        if H > 0 and D % H == 0:
                            dh = D // H
                            key = (N, D, H)
                            if key not in unique:
                                nn = dh * dh
                                state = H * nn * 4
                                codes = H * nn
                                scale = 4 * H * dh
                                slot_i8 = codes + scale
                                slot_f32 = state
                                per_slot_x = slot_f32 / slot_i8 if slot_i8 else 0.0

                                def tot(slots):
                                    i8_tot = state + slots * slot_i8
                                    return ((1 + slots) * state, i8_tot,
                                            ((1 + slots) * state) / i8_tot if i8_tot else 0.0)

                                b31_f32, b31_i8, b31_x = tot(4)
                                b127_f32, b127_i8, b127_x = tot(6)
                                b255_f32, b255_i8, b255_x = tot(7)
                                unique[key] = {
                                    "N": N, "D": D, "H": H, "dh": dh,
                                    "state_bytes": state,
                                    "codes_bytes": codes, "scale_bytes": scale,
                                    "slot_i8_bytes": slot_i8, "slot_f32_bytes": slot_f32,
                                    "per_slot_x": per_slot_x,
                                    "bin31_slots": 4, "bin31_f32_bytes": b31_f32,
                                    "bin31_i8_bytes": b31_i8, "bin31_x": b31_x,
                                    "bin127_slots": 6, "bin127_f32_bytes": b127_f32,
                                    "bin127_i8_bytes": b127_i8, "bin127_x": b127_x,
                                    "bin255_slots": 7, "bin255_f32_bytes": b255_f32,
                                    "bin255_i8_bytes": b255_i8, "bin255_x": b255_x,
                                }
                for v in n.__dict__.values():
                    walk(v)
            elif isinstance(n, (list, tuple)):
                for x in n:
                    walk(x)

        walk(self.program)
        return sites, list(unique.values())

    def _scan_gdn_tree_i8(self):
        """v1.7.0: analytic heap-scratch footprint of gdn_verify_tree_i8 call
        sites. Working state W stays f32 (H*dh*dh*4 B); every saved snapshot
        slot is per-head symmetric INT8: H*dh*dh code bytes + H f32 scales
        (4*H B), vs the v1.4.0 f32 slot H*dh*dh*4 B. Peak live states are
        1 + slots (slots = E(tree)-1 from gdn_tree_slots(parents)), so total
        is W + slots * slot_i8_bytes."""
        sites = 0
        unique = {}

        def walk(n):
            nonlocal sites
            if hasattr(n, "kind"):
                if n.kind == "Call" and getattr(n, "builtin", None) == "gdn_verify_tree_i8" and len(n.args) >= 7:
                    qty = getattr(n.args[0], "type", None)
                    wty = getattr(n.args[3], "type", None)
                    if (getattr(qty, "kind", None) == "tensor" and getattr(wty, "kind", None) == "tensor"
                            and len(qty.shape) == 2 and len(wty.shape) == 2):
                        sites += 1
                        N, D = qty.shape
                        H = wty.shape[1]
                        if H > 0 and D % H == 0:
                            dh = D // H
                            key = (N, D, H)
                            if key not in unique:
                                nn = dh * dh
                                state = H * nn * 4
                                codes = H * nn
                                scale = 4 * H
                                slot_i8 = codes + scale
                                slot_f32 = state
                                per_slot_x = slot_f32 / slot_i8 if slot_i8 else 0.0

                                def tot(slots):
                                    i8_tot = state + slots * slot_i8
                                    return ((1 + slots) * state, i8_tot,
                                            ((1 + slots) * state) / i8_tot if i8_tot else 0.0)

                                b31_f32, b31_i8, b31_x = tot(4)
                                b127_f32, b127_i8, b127_x = tot(6)
                                b255_f32, b255_i8, b255_x = tot(7)
                                unique[key] = {
                                    "N": N, "D": D, "H": H, "dh": dh,
                                    "state_bytes": state,
                                    "codes_bytes": codes, "scale_bytes": scale,
                                    "slot_i8_bytes": slot_i8, "slot_f32_bytes": slot_f32,
                                    "per_slot_x": per_slot_x,
                                    "bin31_slots": 4, "bin31_f32_bytes": b31_f32,
                                    "bin31_i8_bytes": b31_i8, "bin31_x": b31_x,
                                    "bin127_slots": 6, "bin127_f32_bytes": b127_f32,
                                    "bin127_i8_bytes": b127_i8, "bin127_x": b127_x,
                                    "bin255_slots": 7, "bin255_f32_bytes": b255_f32,
                                    "bin255_i8_bytes": b255_i8, "bin255_x": b255_x,
                                }
                for v in n.__dict__.values():
                    walk(v)
            elif isinstance(n, (list, tuple)):
                for x in n:
                    walk(x)

        walk(self.program)
        return sites, list(unique.values())

    def verifier_peak(self):
        """Peak arena bytes needed by the generated --verify-grad main():
        every @grad function's parameter slabs + max(grad call, forward call)."""
        best = 0
        for item in self.program.items:
            if item.kind != "FnDecl" or item.grad_params is None:
                continue
            finfo = item.fn_info
            param_bytes = sum(tensor_arena_bytes(pty) for _, pty in finfo.params if pty.kind == "tensor")
            ginfo = self._grad_plan_info(item)
            _, fwd_peak = self.callee_alloc(finfo)
            # verifier keeps the grad call's slabs live (no restore before the
            # finite-difference loop) and runs forward calls on top of them.
            need = param_bytes + ginfo["total"] + fwd_peak
            if need > best:
                best = need
        return best

    def compute(self):
        self._collect_decl_types()
        self._scan_engram_tables()
        gdn_sites, gdn_shapes = self._scan_gdn_layers()
        decode_sites, decode_shapes = self._scan_flash_decode()
        decode_i8_sites, decode_i8_shapes = self._scan_flash_decode_i8()
        decode_gala_sites, decode_gala_shapes = self._scan_flash_decode_gala()
        tree_i8_sites, tree_i8_shapes = self._scan_gdn_tree_i8()
        tree_i8c_sites, tree_i8c_shapes = self._scan_gdn_tree_i8c()
        rebasis_sites, rebasis_shapes = self._scan_rebasis()
        gdn_i8_sites, gdn_i8_shapes = self._scan_gdn_scan_i8()
        hybrid_sites, hybrid_shapes = self._scan_hybrid()
        bf16_sites, bf16_shapes = self._scan_bf16()
        kaxis_sites, kaxis_shapes = self._scan_kaxis_decode()
        pc4_sites, pc4_shapes = self._scan_pc4_decode()
        kvarn_sites, kvarn_shapes = self._scan_kvarn_decode()
        main_fn = self.fn_decls.get("main")
        if main_fn is not None:
            ctx = _Ctx(0, 0, top=True)
            self.walk_block(main_fn.body.stmts, ctx, in_main=True)
            peak_arena = ctx.peak
        else:
            peak_arena = 0
        vpeak = self.verifier_peak()
        # Largest @grad call present in the program (for the breakdown lines).
        largest = None
        for name, info in self.grad_info.items():
            if largest is None or info["total"] > largest[1]["total"]:
                largest = (name, info)
        total_heap = self.adam_heap + self.q8_heap + self.lut_heap
        est_rss = BASELINE_RSS_BYTES + peak_arena + total_heap
        return {
            "persistent_bytes": self.persistent_bytes,
            "persistent_tensors": self.persistent_tensors,
            "engram_table_bytes": self.engram_table_bytes,
            "engram_entries": self.engram_entries,
            "engram_tables": self.engram_tables,
            "adam_heap": self.adam_heap,
            "adam_params": self.adam_params,
            "q8_heap": self.q8_heap,
            "q8_tensors": self.q8_tensors,
            "lut_heap": self.lut_heap,
            "lut_tensors": self.lut_tensors,
            "gdn_call_sites": gdn_sites,
            "gdn_shapes": gdn_shapes,
            "gdn_state_bytes": sum(s["state_bytes"] for s in gdn_shapes),
            "gdn_attn_kv_bytes": sum(s["attn_kv_bytes"] for s in gdn_shapes),
            "flash_decode_sites": decode_sites,
            "flash_decode_shapes": decode_shapes,
            "flash_decode_i8_sites": decode_i8_sites,
            "flash_decode_i8_shapes": decode_i8_shapes,
            "flash_decode_gala_sites": decode_gala_sites,
            "flash_decode_gala_shapes": decode_gala_shapes,
            "tree_i8_sites": tree_i8_sites,
            "tree_i8_shapes": tree_i8_shapes,
            "tree_i8c_sites": tree_i8c_sites,
            "tree_i8c_shapes": tree_i8c_shapes,
            "rebasis_sites": rebasis_sites,
            "rebasis_shapes": rebasis_shapes,
            "gdn_i8_sites": gdn_i8_sites,
            "gdn_i8_shapes": gdn_i8_shapes,
            "hybrid_sites": hybrid_sites,
            "hybrid_shapes": hybrid_shapes,
            "bf16_sites": bf16_sites,
            "bf16_shapes": bf16_shapes,
            "kaxis_sites": kaxis_sites,
            "kaxis_shapes": kaxis_shapes,
            "pc4_sites": pc4_sites,
            "pc4_shapes": pc4_shapes,
            "kvarn_sites": kvarn_sites,
            "kvarn_shapes": kvarn_shapes,
            "peak_arena": peak_arena,
            "auto_arena": auto_arena_bytes(peak_arena),
            "verifier_peak": vpeak,
            "verifier_auto_arena": auto_arena_bytes(vpeak),
            "grad_largest": largest,
            "baseline_rss": BASELINE_RSS_BYTES,
            "est_rss": est_rss,
        }


def _mb(n):
    return n / (1024.0 * 1024.0)


def format_mem_plan(plan, filename, grad_info_all=None):
    lines = []
    lines.append("Kerna static memory plan (compile-time estimate, 64-byte aligned arena)")
    lines.append(f"  source                          : {filename}")
    l1 = f"  persistent tensor state (arena) : {plan['persistent_bytes']:,} B ({plan['persistent_tensors']} tensor decls)"
    lines.append(l1)
    if plan["engram_tables"]:
        lines.append(
            f"    - Engram table(s) [inactive]  : {plan['engram_table_bytes']:,} B "
            f"({plan['engram_entries']:,} f32 entries, {plan['engram_tables']} table(s))"
        )
    lines.append(
        f"  AdamW optimizer state (malloc)  : {plan['adam_heap']:,} B "
        f"(2 x f32 moments, {plan['adam_params']} bound tensor(s))"
    )
    lines.append(
        f"  INT8 packed weights (malloc)    : {plan['q8_heap']:,} B "
        f"(int8 + per-channel f32 scales, {plan['q8_tensors']} quantized tensor(s))"
    )
    if plan.get("lut_tensors", 0):
        lines.append(
            f"  LUT ternary packed weights (malloc, v1.22.0 tiled-only) : {plan['lut_heap']:,} B "
            f"(5 trits/byte 1.600 b/w single tiled container + per-channel f32 scales, "
            f"{plan['lut_tensors']} ternary tensor(s); built once per tensor on first use)"
        )
    if (plan.get("gdn_shapes") or plan.get("flash_decode_shapes") or plan.get("flash_decode_i8_shapes")
            or plan.get("flash_decode_gala_shapes")):
        lines.append("  KV cache / linear-attn state (analytic, per sequence, f32):")
        for s in plan.get("gdn_shapes", []):
            lines.append(
                f"    - gdn_scan [T={s['T']}, D={s['D']}, H={s['H']}, dh={s['dh']}]: state {s['state_bytes']:,} B "
                f"(constant in T) vs full RoPE attention KV {s['attn_kv_bytes']:,} B at T={s['T']} -> "
                f"-{s['savings_pct']:.1f}%"
            )
        if plan.get("gdn_shapes"):
            tot_state = plan["gdn_state_bytes"]
            tot_kv = plan["gdn_attn_kv_bytes"]
            pct = (1.0 - tot_state / tot_kv) * 100.0 if tot_kv else 0.0
            lines.append(
                f"    - total ({plan['gdn_call_sites']} gdn_scan call site(s), {len(plan['gdn_shapes'])} unique shape(s)): "
                f"{tot_state:,} B GDN state vs {tot_kv:,} B full-attention KV per sequence -> -{pct:.1f}%"
            )
        for s in plan.get("flash_decode_shapes", []):
            saved_txt = f"-{s['savings_pct']:.1f}%" if s['savings_pct'] > 0.05 else "0.0%"
            lines.append(
                f"    - flash_attn_decode [CAP={s['CAP']}, DQ={s['DQ']}, DKV={s['DKV']}, Hq={s['Hq']}, Hkv={s['Hkv']}, dh={s['dh']}]: "
                f"KV cache {s['cache_bytes']:,} B vs MHA-equivalent {s['mha_kv_bytes']:,} B -> {saved_txt}"
            )
        if plan.get("flash_decode_sites"):
            lines.append(
                f"    - decode sites: {plan['flash_decode_sites']} call site(s), "
                f"{len(plan.get('flash_decode_shapes', []))} unique cache shape(s)"
            )
        for s in plan.get("flash_decode_i8_shapes", []):
            lines.append(
                f"    - flash_attn_decode_i8 [CAP={s['CAP']}, DQ={s['DQ']}, DKV={s['DKV']}, Hq={s['Hq']}, Hkv={s['Hkv']}, dh={s['dh']}]: "
                f"INT8 KV cache {s['cache_bytes']:,} B vs f32 GQA {s['f32_gqa_bytes']:,} B "
                f"({s['vs_f32_gqa_x']:.2f}x smaller) vs MHA-equivalent {s['mha_kv_bytes']:,} B -> -{s['savings_pct']:.1f}%"
            )
        if plan.get("flash_decode_i8_sites"):
            lines.append(
                f"    - decode_i8 sites: {plan['flash_decode_i8_sites']} call site(s), "
                f"{len(plan.get('flash_decode_i8_shapes', []))} unique cache shape(s)"
            )
        for s in plan.get("flash_decode_gala_shapes", []):
            if s.get("scale_f16") == 2:
                lines.append(
                    f"    - flash_attn_decode_gala_i84 [CAP={s['CAP']}, DQ={s['DQ']}, DKV={s['DKV']}, Hq={s['Hq']}, Hkv={s['Hkv']}, dh={s['dh']}, pos_dims={s['pos_dims']}, scale_f16=2]: "
                    f"mixed 8b/4b KV cache (packed 8-bit E8M0 scales) {s['cache_bytes']:,} B (K row {s['row_words_k']} + V row {s['row_words_v']} words; one-byte exponent-only base+stage scales, range 2^-127..2^127) vs f32 GQA {s['f32_gqa_bytes']:,} B "
                    f"({s['vs_f32_gqa_x']:.2f}x smaller) vs MHA-equivalent {s['mha_kv_bytes']:,} B -> -{s['savings_pct']:.1f}%; "
                    f"vs INT8 (v1.2) {s['i8_cache_bytes']:,} B -> {s['vs_i8_x']:.2f}x larger (4-bit residual stage on {s['content_dims']} key / {s['content_dims_v']} value content dims); "
                    f"{s['bytes_per_tok']:.0f} B/tok vs f32 {s['f32_bytes_per_tok']:.0f} B/tok, INT8 {s['i8_bytes_per_tok']:.0f} B/tok; "
                    f"vs f32-scale gala {s['gala_f32_scale_cache_bytes']:,} B -> {s['vs_gala_f32_scale_x']:.2f}x smaller ({s['saved_vs_f32scale_bpt']:.0f} B/tok saved); "
                    f"vs f16 gala {s['gala_f16_scale_cache_bytes']:,} B -> {s['vs_gala_f16_scale_x']:.2f}x smaller ({s['saved_vs_f16scale_bpt']:.0f} B/tok saved)"
                )
                continue
            if s.get("scale_f16"):
                lines.append(
                    f"    - flash_attn_decode_gala_i84 [CAP={s['CAP']}, DQ={s['DQ']}, DKV={s['DKV']}, Hq={s['Hq']}, Hkv={s['Hkv']}, dh={s['dh']}, pos_dims={s['pos_dims']}, scale_f16=1]: "
                    f"mixed 8b/4b KV cache (packed f16 scales) {s['cache_bytes']:,} B (K row {s['row_words_k']} + V row {s['row_words_v']} words; 1 base+stage f16 scale word per head) vs f32 GQA {s['f32_gqa_bytes']:,} B "
                    f"({s['vs_f32_gqa_x']:.2f}x smaller) vs MHA-equivalent {s['mha_kv_bytes']:,} B -> -{s['savings_pct']:.1f}%; "
                    f"vs INT8 (v1.2) {s['i8_cache_bytes']:,} B -> {s['vs_i8_x']:.2f}x larger (4-bit residual stage on {s['content_dims']} key / {s['content_dims_v']} value content dims); "
                    f"{s['bytes_per_tok']:.0f} B/tok vs f32 {s['f32_bytes_per_tok']:.0f} B/tok, INT8 {s['i8_bytes_per_tok']:.0f} B/tok; "
                    f"vs f32-scale gala {s['gala_f32_scale_cache_bytes']:,} B -> {s['vs_gala_f32_scale_x']:.2f}x smaller ({s['saved_vs_f32scale_bpt']:.0f} B/tok saved)"
                )
                continue
            lines.append(
                f"    - flash_attn_decode_gala_i84 [CAP={s['CAP']}, DQ={s['DQ']}, DKV={s['DKV']}, Hq={s['Hq']}, Hkv={s['Hkv']}, dh={s['dh']}, pos_dims={s['pos_dims']}]: "
                f"mixed 8b/4b KV cache {s['cache_bytes']:,} B (K row {s['row_words_k']} + V row {s['row_words_v']} words) vs f32 GQA {s['f32_gqa_bytes']:,} B "
                f"({s['vs_f32_gqa_x']:.2f}x smaller) vs MHA-equivalent {s['mha_kv_bytes']:,} B -> -{s['savings_pct']:.1f}%; "
                f"vs INT8 (v1.2) {s['i8_cache_bytes']:,} B -> {s['vs_i8_x']:.2f}x larger (4-bit residual stage on {s['content_dims']} key / {s['content_dims_v']} value content dims); "
                f"{s['bytes_per_tok']:.0f} B/tok vs f32 {s['f32_bytes_per_tok']:.0f} B/tok, INT8 {s['i8_bytes_per_tok']:.0f} B/tok"
            )
        if plan.get("flash_decode_gala_sites"):
            lines.append(
                f"    - decode_gala sites: {plan['flash_decode_gala_sites']} call site(s), "
                f"{len(plan.get('flash_decode_gala_shapes', []))} unique cache shape(s)"
            )
    else:
        lines.append("  KV cache                        : 0 B (no kv_cache primitive in this program)")
    if plan.get("tree_i8_shapes"):
        lines.append("  GDN tree-verify INT8 snapshot stack (v1.7.0, analytic, heap scratch outside arena):")
        for s in plan["tree_i8_shapes"]:
            lines.append(
                f"    - gdn_verify_tree_i8 [N={s['N']}, D={s['D']}, H={s['H']}, dh={s['dh']}]: "
                f"working state f32 {s['state_bytes']:,} B + INT8 snapshot slot {s['slot_i8_bytes']:,} B "
                f"(int8 codes {s['codes_bytes']:,} B + {s['H']} f32 scales {s['scale_bytes']:,} B) "
                f"vs f32 slot {s['slot_f32_bytes']:,} B -> {s['per_slot_x']:.2f}x smaller per slot; "
                f"total (1+slots) states = {s['state_bytes']:,} + slots*{s['slot_i8_bytes']:,} B vs f32 (1+slots)*{s['slot_f32_bytes']:,} B "
                f"(slots=0 chain: {s['state_bytes']:,} B; slots=4 bin31: {s['bin31_f32_bytes']:,} -> {s['bin31_i8_bytes']:,} B ({s['bin31_x']:.2f}x); "
                f"slots=6 bin127: {s['bin127_f32_bytes']:,} -> {s['bin127_i8_bytes']:,} B ({s['bin127_x']:.2f}x); "
                f"slots=7 bin255: {s['bin255_f32_bytes']:,} -> {s['bin255_i8_bytes']:,} B ({s['bin255_x']:.2f}x))"
            )
        lines.append(
            f"    - tree_i8 sites: {plan['tree_i8_sites']} call site(s), {len(plan['tree_i8_shapes'])} unique shape(s); "
            f"slots = E(tree)-1 from gdn_tree_slots(parents) (0 chain; 4/5/6/7 for 31/63/127/255-node perfect binary trees)"
        )
    if plan.get("tree_i8c_shapes"):
        lines.append("  GDN tree-verify per-channel INT8 snapshot stack (v1.8.0, analytic, heap scratch outside arena):")
        for s in plan["tree_i8c_shapes"]:
            lines.append(
                f"    - gdn_verify_tree_i8c [N={s['N']}, D={s['D']}, H={s['H']}, dh={s['dh']}]: "
                f"working state f32 {s['state_bytes']:,} B + per-channel INT8 snapshot slot {s['slot_i8_bytes']:,} B "
                f"(int8 codes {s['codes_bytes']:,} B + {s['H']}x{s['dh']} f32 column scales {s['scale_bytes']:,} B) "
                f"vs f32 slot {s['slot_f32_bytes']:,} B -> {s['per_slot_x']:.2f}x smaller per slot "
                f"(vs v1.7.0 per-head slot {s['codes_bytes'] + 4 * s['H']:,} B -> {s['slot_i8_bytes'] / (s['codes_bytes'] + 4 * s['H']):.2f}x larger); "
                f"total (1+slots) states = {s['state_bytes']:,} + slots*{s['slot_i8_bytes']:,} B vs f32 (1+slots)*{s['slot_f32_bytes']:,} B "
                f"(slots=0 chain: {s['state_bytes']:,} B; slots=4 bin31: {s['bin31_f32_bytes']:,} -> {s['bin31_i8_bytes']:,} B ({s['bin31_x']:.2f}x); "
                f"slots=6 bin127: {s['bin127_f32_bytes']:,} -> {s['bin127_i8_bytes']:,} B ({s['bin127_x']:.2f}x); "
                f"slots=7 bin255: {s['bin255_f32_bytes']:,} -> {s['bin255_i8_bytes']:,} B ({s['bin255_x']:.2f}x))"
            )
        lines.append(
            f"    - tree_i8c sites: {plan['tree_i8c_sites']} call site(s), {len(plan['tree_i8c_shapes'])} unique shape(s); "
            f"per-channel (per-column) symmetric INT8 with one f32 scale per (head, column)"
        )
    if plan.get("bf16_shapes"):
        lines.append("  BF16 activation GEMM (v1.9.0, analytic, heap pack scratch outside arena):")
        for s in plan["bf16_shapes"]:
            lines.append(
                f"    - matmul_bf16 [M={s['M']}, N={s['N']}, K={s['K']}]: result {s['out_bytes']:,} B arena; "
                f"packed A {s['a_pack_bytes']:,} B/thread + packed B {s['b_pack_bytes']:,} B "
                f"({s['b_pack_tiles']} tile(s), heap) -> streams {s['stream_bf16_bytes']:,} B of bf16 operands "
                f"vs {s['stream_f32_bytes']:,} B f32 ({s['stream_x']:.2f}x less traffic, {s['macs']:,} MACs)"
            )
        lines.append(
            f"    - bf16 sites: {plan['bf16_sites']} call site(s), {len(plan['bf16_shapes'])} unique shape(s); "
            f"activation values are f32 arena slots holding bf16-rounded values (arena footprint unchanged), "
            f"accumulation is f32 (AVX512_BF16 vdpbf16ps when compiled in, KERNA_BF16=0 forces the software rounder)"
        )
    if plan.get("kaxis_shapes"):
        lines.append("  KV cache, K-axis quantizer study (v1.9.0, analytic, per sequence):")
        for s in plan["kaxis_shapes"]:
            lines.append(
                f"    - flash_attn_decode_kaxis [CAP={s['CAP']}, DQ={s['DQ']}, DKV={s['DKV']}, Hq={s['Hq']}, "
                f"Hkv={s['Hkv']}, dh={s['dh']}, K{s['k_bits']}V{s['v_bits']}, key_group={s['key_group']}]: "
                f"{s['cache_bytes']:,} B total ({s['bytes_per_tok']:.1f} B/tok) = K payload {s['k_payload']:,.0f} B + "
                f"V payload {s['v_payload']:,.0f} B + K metadata {s['meta_k']:,.0f} B + V scales {s['meta_v']:,.0f} B; "
                f"rows K {s['RK']} + V {s['RV']} words; vs f32 GQA {s['f32_gqa_bytes']:,} B -> {s['vs_f32_gqa_x']:.2f}x smaller"
            )
        lines.append(
            f"    - kaxis sites: {plan['kaxis_sites']} call site(s), {len(plan['kaxis_shapes'])} unique shape(s); "
            f"key_group=0 = per-token symmetric keys (one f32 scale per (row, kv head)), "
            f"key_group=g = grouped per-channel affine keys (scale + zero point per (kv head, channel, g tokens), "
            f"exact in-flight group staged in kstage)"
        )
    if plan.get("pc4_shapes"):
        lines.append("  KV cache, pc_all22_4bit per-channel affine 4-bit decode (v1.10.0, analytic, per sequence):")
        for s in plan["pc4_shapes"]:
            lines.append(
                f"    - flash_attn_decode_gala_pc4 [CAP={s['CAP']}, DQ={s['DQ']}, DKV={s['DKV']}, Hq={s['Hq']}, "
                f"Hkv={s['Hkv']}, dh={s['dh']}, group={s['group']}]: {s['cache_bytes']:,.1f} B total "
                f"({s['bytes_per_tok']:.2f} B/tok) = K codes {s['k_payload']:,.0f} B + V codes {s['v_payload']:,.0f} B + "
                f"K metadata {s['meta_k']:,.0f} B + V metadata {s['meta_v']:,.0f} B; rows {s['RW']} words each; "
                f"stage scratch {s['stage_bytes']:,.0f} B (kstage+vstage, exact in-flight group); "
                f"vs f32 GQA {s['f32_gqa_bytes']:,} B -> {s['vs_f32_gqa_x']:.2f}x smaller, "
                f"vs v1.3.0 gala_i84 f32-scale {s['gala_i84_f32_scale_bytes']:,} B ({s['vs_gala_i84_f32_x']:.2f}x), "
                f"f16-scale {s['gala_i84_f16_scale_bytes']:,} B ({s['vs_gala_i84_f16_x']:.2f}x)"
            )
        lines.append(
            f"    - pc4 sites: {plan['pc4_sites']} call site(s), {len(plan['pc4_shapes'])} unique shape(s); "
            f"per-channel affine 4-bit (one f16 scale + f16 zero per (channel, group)), all channels at 4 bits, "
            f"exact in-flight group staged in kstage/vstage"
        )
    if plan.get("kvarn_shapes"):
        lines.append("  KV cache, KVarN tile variance-normalized asymmetric KV decode (v1.15.0, analytic, per sequence):")
        for s in plan["kvarn_shapes"]:
            lines.append(
                f"    - flash_attn_decode_kvarn [CAP={s['CAP']}, DQ={s['DQ']}, DKV={s['DKV']}, Hq={s['Hq']}, "
                f"Hkv={s['Hkv']}, dh={s['dh']}, tile={s['tile']}, K{s['k_bits']}V{s['v_bits']}]: "
                f"{s['cache_bytes']:,.1f} B total ({s['bytes_per_tok']:.2f} B/tok) = K codes {s['k_payload']:,.0f} B + "
                f"V codes {s['v_payload']:,.0f} B + K meta {s['meta_k']:,.0f} B + V meta {s['meta_v']:,.0f} B; "
                f"rows K {s['RWK']} + V {s['RWV']} words, aux rows kaux {s['RKA']} / vaux {s['RVA']} words; "
                f"stage scratch {s['stage_bytes']:,.0f} B (kstage+vstage, exact in-flight tile, Hadamard-rotated); "
                f"vs f32 GQA {s['f32_gqa_bytes']:,} B -> {s['vs_f32_gqa_x']:.2f}x smaller, "
                f"vs v1.10 pc4 same tile {s['pc4_same_tile_bytes']:,.0f} B -> {s['vs_pc4_x']:.3f}x "
                f"({'smaller' if s['vs_pc4_x'] > 1.0005 else ('equal' if s['vs_pc4_x'] >= 0.9995 else 'larger')})"
            )
        lines.append(
            f"    - kvarn sites: {plan['kvarn_sites']} call site(s), {len(plan['kvarn_shapes'])} unique shape(s); "
            f"Hadamard channel rotation + VarN dual-scaling + asymmetric RTN (K per channel, V per token), "
            f"f16 folded scales + per-axis residual scale, exact in-flight tile staged in kstage/vstage"
        )
    if plan.get("rebasis_shapes"):
        lines.append("  GDN recurrent state, ReBasis online low-rank step (v1.11.0, analytic, per sequence):")

        def _rel_txt(x):
            if x > 1.005:
                return f"{x:.2f}x smaller"
            if x < 0.995:
                return f"{(1.0 / x):.2f}x larger"
            return "1.00x equal"

        for s in plan["rebasis_shapes"]:
            if s["mode"] == "int8":
                lines.append(
                    f"    - gdn_step_rebasis_i8 [D={s['D']}, H={s['H']}, dh={s['dh']}, r={s['r']}, int8]: "
                    f"state {s['state_bytes']:,} B/seq ({s['bytes_per_head']:.1f} B/head) = int8 codes "
                    f"{s['codes_bytes']:,} B + {s['H']} f32 scale words {s['scale_bytes']:,} B; "
                    f"vs dense f32 {s['dense_f32_bytes']:,} B -> {_rel_txt(s['vs_dense_f32_x'])}, "
                    f"vs dense fp16 {s['dense_fp16_bytes']:,} B -> {_rel_txt(s['vs_dense_fp16_x'])}, "
                    f"vs dense int8 {s['dense_i8_bytes']:,} B -> {_rel_txt(s['vs_dense_i8_x'])}"
                )
            else:
                lines.append(
                    f"    - gdn_step_rebasis [D={s['D']}, H={s['H']}, dh={s['dh']}, r={s['r']}, f32]: "
                    f"state {s['state_bytes']:,} B/seq ({s['bytes_per_head']:.1f} B/head) = U [H, dh*r] + "
                    f"M [H, r*dh] f32; vs dense f32 {s['dense_f32_bytes']:,} B -> "
                    f"{_rel_txt(s['vs_dense_f32_x'])}, vs dense fp16 {s['dense_fp16_bytes']:,} B -> "
                    f"{_rel_txt(s['vs_dense_fp16_x'])}"
                )
        lines.append(
            f"    - rebasis sites: {plan['rebasis_sites']} call site(s), {len(plan['rebasis_shapes'])} unique "
            f"shape(s); rank r literal (1..dh), f32 factors or per-head symmetric int8 codes (4/word) "
            f"+ f16 scale pair word per head (load-time MGS QR re-orthonormalization)"
        )
    if plan.get("gdn_i8_shapes"):
        lines.append("  GDN dense int8 state (v1.11.0, analytic, per sequence):")
        for s in plan["gdn_i8_shapes"]:
            lines.append(
                f"    - gdn_scan_i8 [T={s['T']}, D={s['D']}, H={s['H']}, dh={s['dh']}]: state "
                f"{s['state_bytes']:,} B/seq = int8 codes {s['codes_bytes']:,} B + {s['H']} f32 scale words "
                f"{s['scale_bytes']:,} B; vs dense f32 {s['dense_f32_bytes']:,} B -> "
                f"{s['vs_dense_f32_x']:.2f}x smaller (per-head symmetric int8 state rounded after every token)"
            )
        lines.append(
            f"    - gdn_scan_i8 sites: {plan['gdn_i8_sites']} call site(s), "
            f"{len(plan['gdn_i8_shapes'])} unique shape(s)"
        )
    if plan.get("hybrid_shapes"):
        lines.append("  GDN per-head hybrid int8 state (v1.12.0, analytic, per sequence):")
        for s in plan["hybrid_shapes"]:
            dh = s["dh"]
            parts = []
            if s["n_dense"]:
                parts.append(f"{s['n_dense']}x dense_i8 {dh * dh + 4:,} B")
            if s["n_r"]:
                parts.append(f"{s['n_r']}x rebasis r{s['r']} {2 * dh * s['r'] + 4:,} B")
            if s["n_r2"]:
                rr = s["r"] // 2
                parts.append(f"{s['n_r2']}x rebasis r{rr} {2 * dh * rr + 4:,} B")
            head_desc = " + ".join(parts)
            tail = ""
            if s["uniform_r_bytes"]:
                ratio = s["vs_uniform_r_x"]  # uniform / hybrid
                if ratio > 1.005:
                    tail = f", vs uniform rebasis r{s['r']} {s['uniform_r_bytes']:,} B -> {ratio:.2f}x smaller"
                elif ratio < 0.995:
                    tail = f", vs uniform rebasis r{s['r']} {s['uniform_r_bytes']:,} B -> {1.0 / ratio:.2f}x larger"
                else:
                    tail = f", vs uniform rebasis r{s['r']} {s['uniform_r_bytes']:,} B -> 1.00x equal"
            lines.append(
                f"    - gdn_step_hybrid_i8 [D={s['D']}, H={s['H']}, dh={dh}, modes={s['modes']}, "
                f"r={s['r']}]: state {s['state_bytes']:,} B/seq ({s['bytes_per_head']:.1f} B/head) = "
                f"{head_desc}; vs dense int8 all-heads {s['dense_i8_all_bytes']:,} B -> "
                f"{s['vs_dense_i8_all_x']:.2f}x smaller, vs dense f32 {s['dense_f32_bytes']:,} B -> "
                f"{s['vs_dense_f32_x']:.2f}x smaller" + tail
            )
            if s.get("min_rank", 0) > 0:
                lines.append(
                    f"      Orbit guard min_rank={s['min_rank']} -> effective modes={s['eff_modes']} "
                    f"({s['n_dense']} dense_i8 + {s['n_reb_eff']} rebasis heads)"
                )
        lines.append(
            f"    - gdn_step_hybrid_i8 sites: {plan['hybrid_sites']} call site(s), "
            f"{len(plan['hybrid_shapes'])} unique shape(s); per-head 2-bit mode (0=dense_i8, "
            f"1=rebasis rank r, 2=rebasis rank r/2), heads packed without padding"
        )
    if plan["grad_largest"] is not None:
        gname, ginfo = plan["grad_largest"]
        lines.append(f"  largest @grad call ({gname})")
        lines.append(f"    - forward activation slabs    : {ginfo['forward']:,} B")
        lines.append(f"    - gradient adjoint slabs      : {ginfo['adjoint']:,} B")
        lines.append(f"    - total per call              : {ginfo['total']:,} B")
    lines.append(f"  peak arena usage (static sim)   : {plan['peak_arena']:,} B")
    lines.append(
        f"  auto static arena (compiled)    : {plan['auto_arena']:,} B "
        f"(peak + {plan['auto_arena'] - plan['peak_arena']:,} B headroom, floor 1 MiB)"
    )
    if plan.get("verifier_peak", 0) > 0:
        lines.append(
            f"  verifier auto arena (compiled)  : {plan['verifier_auto_arena']:,} B "
            f"(verifier peak {plan['verifier_peak']:,} B + headroom)"
        )
    lines.append(
        f"  estimated total peak RSS        : ~{_mb(plan['est_rss']):.2f} MB "
        f"(baseline ~{_mb(plan['baseline_rss']):.1f} MB zig-cc C11 binary + arena peak + AdamW + INT8 buffers)"
    )
    lines.append("  note: one aligned_alloc slab of the compiled auto size at startup (virtual; pages")
    lines.append("        touched on use); no malloc in the hot step. KERNA_ARENA_MB=N (or")
    lines.append("        KERNA_ARENA_BYTES=N) overrides the compiled size at runtime; arena_peak()")
    lines.append("        reports the actual high-water mark, arena_cap() the compiled/overridden slab.")
    return "\n".join(lines)
