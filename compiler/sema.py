"""Name resolution, type checking, and compile-time tensor shape checking."""

from .ast import KernaError, Node
from .typesys import (
    Type, I32, I64, F32, F64, BOOL, VOID, STRING,
    tensor_type, array_type, struct_type, shape_str,
)


class StructInfo:
    def __init__(self, name, decl=None, fields=None, synthetic=False):
        self.name = name
        self.decl = decl
        self.fields = fields or []  # list[(name, Type)]
        self.synthetic = synthetic
        self.cname = "ks_" + name.replace("_", "_")

    def field_map(self):
        return dict(self.fields)


class FnInfo:
    def __init__(self, name, params, ret, decl=None, is_grad=False, grad_of=None,
                 grad_params=None, grad_return=None):
        self.name = name
        self.params = params  # list[(name, Type)]
        self.ret = ret
        self.decl = decl
        self.is_grad = is_grad
        self.grad_of = grad_of
        self.grad_params = grad_params or []
        self.cname = ("kgrad_" if is_grad else "kfn_") + name


class Symbol:
    def __init__(self, name, ty, mutable, cname, kind="var", line=0, col=0):
        self.name = name
        self.type = ty
        self.mutable = mutable
        self.cname = cname
        self.kind = kind
        self.line = line
        self.col = col


TENSOR_UNARY = {"relu", "gelu", "rmsnorm", "softmax", "transpose", "sigmoid", "silu"}
TENSOR_BINARY = {"matmul", "add", "sub", "mul", "mse_loss", "cross_entropy"}
BUILTIN_NAMES = {
    "print", "println", "assert", "now_ms", "zeros", "ones", "full", "rand",
    "matmul", "add", "sub", "mul", "relu", "gelu", "rmsnorm", "softmax",
    "transpose", "scale", "mse_loss", "cross_entropy", "sgd", "adamw",
    "tensor_sum", "tensor_at",
    # v0.2 primitives
    "swiglu", "rope", "engram_lookup", "int8_quant_eval", "int8_dequant",
    "tensor_set", "i2f", "max_abs", "tensor_finite", "isfinite", "arena_peak",
    # v0.3 primitives (RSI: Net2Net growth, tensor copy, SIMD introspection)
    "tensor_copy", "net2net_grow_mlp", "net2net_grow_swiglu",
    "net2net_break_symmetry_mlp", "net2net_break_symmetry_swiglu",
    "simd_available", "simd_enabled",
    # v0.4 primitives (raw pre-quantized INT8 GEMM, SIMD kernel level)
    "int8_gemm_raw", "simd_level",
    # v0.5 primitives (fused Gated DeltaNet scan, PRH cosine-Gram alignment loss)
    "gdn_scan", "gram_cos_loss",
    # v0.7 primitives (AVX-512 fast-exp elementwise sigmoid / SiLU)
    "sigmoid", "silu",
    # v0.9 primitives (fused tiled online-softmax flash attention + RoPE, arena introspection)
    "flash_attn_rope", "arena_cap",
    # v1.1 primitives (causal + GQA flash attention, streaming KV decode)
    "flash_attn_decode",
    # v1.2 primitives (INT8 quantized KV decode, fused top-k / argmax)
    "flash_attn_decode_i8", "top_k_idx", "argmax",
    # v1.3 primitives (mixed-precision GALA-style INT8 base + INT4 stage KV decode)
    "flash_attn_decode_gala_i84",
    # v1.4 primitives (parallel top-k/argmax tournament, sampling chain, GDN tree verification)
    "sample_topk_topp", "gdn_verify_tree", "gdn_tree_slots",
    # v1.7 primitives (INT8 snapshot-stack GDN tree verification)
    "gdn_verify_tree_i8",
    # v1.8 primitives (per-channel INT8 snapshot-stack GDN tree verification)
    "gdn_verify_tree_i8c",
    # v1.9 primitives (BF16 activation path with F32 islands, K-axis KV quantizer study)
    "matmul_bf16", "cast_bf16", "add_bf16", "bf16_hw_enabled",
    "flash_attn_decode_kaxis",
    # v1.10 primitives (per-channel affine 4-bit GALA KV decode, pc_all22_4bit format)
    "flash_attn_decode_gala_pc4",
    # v1.11 primitives (ReBasis online low-rank GDN state, int8 factor storage, dense int8 baseline)
    "gdn_step_rebasis", "gdn_step_rebasis_i8", "gdn_scan_i8", "gdn_final_state",
    "gdn_rebasis_i8_unpack", "gdn_dense_i8_unpack",
    # v1.12 primitives (per-head hybrid GDN int8 step + state materializer)
    "gdn_step_hybrid_i8", "gdn_hybrid_i8_dense",
    # v1.13 primitives (Orbit r >= d-1 safety guard, hybrid dense -> int8 state pack)
    "gdn_hybrid_select_mode", "gdn_hybrid_i8_from_dense",
    # v1.14 primitives (Gated DeltaNet-2 scan: channel-wise erase/write/decay gates)
    "gdn2_scan",
    # v1.34 primitives (Context-First DeltaNet scan: shared vector first, matrix residual)
    "cfdn_scan",
    # v1.15 primitives (KVarN tile variance-normalized asymmetric K4/V2 KV decode)
    "flash_attn_decode_kvarn",
    # v1.20 primitives (ternary-weight 1.600 b/w LUT matmul, lut_mm v0.3)
    "ternary_matmul",
    # v1.37 primitives (0-bit G-search 5-trit packed arbitrary f32 weight -> lut_mm)
    "ternary_matmul_gsearch", "lut_mm_gsearch",
    # v1.38 primitives (I+Δ implicit block-identity base + G-search 5-trit Δ -> lut_mm, R43)
    "lut_mm_gsearch_idelta",
    # v1.30 primitives (rank-2 row/col views + reshape, differentiable)
    "tensor_row", "tensor_col", "reshape",
    # v1.30 scalar libm wrappers (f32/f64)
    "sqrt", "exp", "log", "pow", "cos", "tanh",
    # v1.31 primitives (general rank-2 slice + P3 tensor math, differentiable)
    "tensor_slice", "div", "row_mean", "col_mean", "layernorm",
    # v1.32 primitives (B3 real-data binary f32 I/O + bounded tensor print)
    "load_f32", "save_f32", "print_tensor",
}


def hybrid_effective_modes(modes, H, r, min_rank):
    """v1.13.0 Orbit guard: per-head effective mode mask.  A head whose
    effective ReBasis rank (r for mode 1, r/2 for mode 2) is below min_rank
    falls back to dense_i8 (mode 0); min_rank <= 0 leaves modes unchanged."""
    if min_rank <= 0:
        return modes
    eff = 0
    for h in range(H):
        md = (modes >> (2 * h)) & 3
        rr = r if md == 1 else (r // 2 if md == 2 else 0)
        if md != 0 and rr < min_rank:
            md = 0
        eff |= md << (2 * h)
    return eff


class Sema:
    def __init__(self, program):
        self.program = program
        self.filename = program.filename
        self.structs = {}
        self.functions = {}
        self.scopes = []
        self.counter = 0
        self.current_fn = None
        self.loop_depth = 0

    # ---- diagnostics ----
    def error(self, msg, node=None):
        node = node or Node("?", 0, 0)
        raise KernaError(msg, self.filename, getattr(node, "line", 0), getattr(node, "col", 0))

    def fresh(self, prefix):
        self.counter += 1
        return f"{prefix}_{self.counter}"

    # ---- helpers ----
    def push_scope(self):
        self.scopes.append({})

    def pop_scope(self):
        self.scopes.pop()

    def declare(self, sym, node):
        scope = self.scopes[-1]
        if sym.name in scope:
            self.error(f"redeclaration of '{sym.name}' in the same scope", node)
        scope[sym.name] = sym

    def lookup(self, name):
        for scope in reversed(self.scopes):
            if name in scope:
                return scope[name]
        return None

    def resolve_type(self, tn):
        if tn.kind == "prim":
            return {"i32": I32, "i64": I64, "f32": F32, "f64": F64,
                    "bool": BOOL, "void": VOID}[tn.name]
        if tn.kind == "tensor":
            if tn.dtype != "f32":
                self.error(f"unsupported tensor element type '{tn.dtype}' (only f32 is implemented)", tn)
            return tensor_type(tn.shape)
        if tn.kind == "array":
            elem = self.resolve_type(tn.elem)
            if elem.kind == "array":
                self.error("nested arrays are not supported", tn)
            return array_type(elem, tn.length)
        if tn.kind == "named":
            if tn.name not in self.structs:
                self.error(f"unknown type '{tn.name}'", tn)
            return struct_type(tn.name)
        self.error(f"invalid type annotation {tn.kind}", tn)

    def check_same(self, got, want, node, context="value"):
        if got != want:
            self.error(f"type mismatch in {context}: expected {want}, got {got}", node)

    def coerce_literal(self, expr, expected):
        """Allow integer/float literal coercion when the expected type is known."""
        if expr.kind == "IntLit" and expected.is_numeric():
            expr.type = expected
            expr.coerced = True
            return True
        if expr.kind == "FloatLit" and expected.is_float():
            expr.type = expected
            expr.coerced = True
            return True
        return False

    # ---- program ----
    def run(self):
        program = self.program
        # Pass 0: collect struct names so field types can reference structs.
        for item in program.items:
            if item.kind == "StructDecl":
                if item.name in self.structs:
                    self.error(f"duplicate struct '{item.name}'", item)
                self.structs[item.name] = StructInfo(item.name, item)
        # Resolve fields.
        for sinfo in self.structs.values():
            fields = []
            seen = set()
            for fd in sinfo.decl.fields:
                if fd.name in seen:
                    self.error(f"duplicate field '{fd.name}' in struct '{sinfo.name}'", fd)
                seen.add(fd.name)
                fields.append((fd.name, self.resolve_type(fd.type)))
            sinfo.fields = fields

        # Pass 1: register functions and synthetic grad functions.
        for item in program.items:
            if item.kind != "FnDecl":
                continue
            if item.name == "main":
                if item.params:
                    self.error("main must not take parameters", item)
            if item.name in self.functions:
                self.error(f"duplicate function '{item.name}'", item)
            params = [(p.name, self.resolve_type(p.type)) for p in item.params]
            for pname, pty in params:
                if pty.kind == "array":
                    self.error(f"array parameter '{pname}' is not supported (pass a struct or use tensors)", item)
            if len({n for n, _ in params}) != len(params):
                self.error(f"duplicate parameter name in function '{item.name}'", item)
            ret = self.resolve_type(item.ret)
            if ret.kind == "array":
                self.error("returning arrays from functions is not supported", item)
            info = FnInfo(item.name, params, ret, item)
            self.functions[item.name] = info
            item.fn_info = info
            if item.grad_params is not None:
                self.register_grad(info, item)

        # Pass 2: check bodies.
        for item in program.items:
            if item.kind == "FnDecl":
                self.check_fn(item)
            elif item.kind == "StructDecl":
                pass
        return self

    def register_grad(self, finfo, decl):
        params = finfo.params
        ptypes = dict(params)
        if finfo.ret.kind != "tensor" or tuple(finfo.ret.shape) != (1,):
            self.error("@grad functions must return a scalar loss Tensor<f32, [1]>", decl)
        for pname, pty in params:
            if pty.kind == "tensor":
                continue
            # v1.29.0: non-differentiable scalar parameters (f32/f64/i32/i64/bool)
            # are allowed inside @grad functions (constant-folded into scalar
            # argument positions such as scale(x, beta)).
            if pty.kind == "prim" and pty.name in ("f32", "f64", "i32", "i64", "bool"):
                continue
            self.error(f"@grad function parameter '{pname}' must be a tensor or scalar (got {pty})", decl)
        if len(set(decl.grad_params)) != len(decl.grad_params):
            self.error("duplicate parameter in @grad(...) list", decl)
        for name in decl.grad_params:
            if name not in ptypes:
                self.error(f"@grad lists unknown parameter '{name}'", decl)
            if ptypes[name].kind != "tensor":
                self.error(f"@grad parameter '{name}' is not a tensor", decl)
        gname = finfo.name + "_grad"
        if gname in self.functions:
            self.error(f"generated gradient function '{gname}' conflicts with an existing function", decl)
        gstruct_name = "__Grad_" + finfo.name
        fields = [("loss", F32)]
        for pname in decl.grad_params:
            fields.append(("d_" + pname, ptypes[pname]))
        ginfo = StructInfo(gstruct_name, fields=fields, synthetic=True)
        ginfo.cname = "KernaGrad_" + finfo.name
        self.structs[gstruct_name] = ginfo
        gtype = struct_type(gstruct_name)
        gfn = FnInfo(gname, params, gtype, decl=None, is_grad=True,
                     grad_of=finfo, grad_params=list(decl.grad_params), grad_return=gtype)
        gfn.grad_struct = ginfo
        self.functions[gname] = gfn
        finfo.grad_fn = gfn
        finfo.grad_struct = ginfo
        decl.grad_fn = gfn

    # ---- function checking ----
    def check_fn(self, fn):
        self.current_fn = fn
        self.loop_depth = 0
        self.push_scope()
        for p, (pname, pty) in zip(fn.params, fn.fn_info.params):
            sym = Symbol(pname, pty, False, self.fresh("p_" + pname), "param", p.line, p.col)
            p.sym = sym
            self.declare(sym, p)
        fn.fn_info.param_syms = [p.sym for p in fn.params]
        ret = fn.fn_info.ret
        if ret == VOID:
            if fn.name == "main":
                self.error("main must return i32", fn)
        elif fn.name == "main" and ret != I32:
            self.error("main must have return type i32", fn)
        self.check_block(fn.body, new_scope=False)
        self.pop_scope()
        # Validate straight-line SSA shape for differentiable functions.
        if fn.grad_params is not None:
            self.validate_grad_body(fn)
        self.current_fn = None

    def validate_grad_body(self, fn):
        # v1.29.0: @grad bodies may use scalar compile-time bindings, scalar
        # (non-differentiable) parameters, static-range `for` loops (unrolled at
        # compile time) and mutable tensor bindings (SSA-versioned per
        # assignment). The autodiff planner performs the full structural check,
        # so `kernac check` and `kernac build` reject the same programs.
        from .autodiff import build_plan
        build_plan(fn, fn.fn_info, self)

    # ---- statements ----
    def check_block(self, block, new_scope=True):
        if new_scope:
            self.push_scope()
        for stmt in block.stmts:
            self.check_stmt(stmt)
        if new_scope:
            self.pop_scope()

    def check_stmt(self, stmt):
        k = stmt.kind
        if k == "VarDecl":
            expected = self.resolve_type(stmt.type_anno) if stmt.type_anno else None
            if expected == VOID:
                self.error("variable cannot have type void", stmt)
            init_ty = self.infer_expr(stmt.init, expected=expected)
            if expected is not None:
                if init_ty != expected:
                    if not self.coerce_literal(stmt.init, expected):
                        self.error(f"type mismatch in declaration of '{stmt.name}': expected {expected}, got {init_ty}", stmt)
                ty = expected
            else:
                ty = init_ty
            if ty == VOID:
                self.error(f"cannot bind void result to '{stmt.name}'", stmt)
            sym = Symbol(stmt.name, ty, stmt.mutable, self.fresh("v_" + stmt.name),
                         "var", stmt.name_line, stmt.name_col)
            stmt.sym = sym
            self.declare(sym, stmt)
            return
        if k == "Assign":
            target = stmt.target
            if target.kind == "Ident":
                sym = self.lookup(target.name)
                if sym is None:
                    self.error(f"undefined variable '{target.name}'", target)
                if not sym.mutable:
                    self.error(f"cannot assign to immutable variable '{target.name}' (declare it with 'mut')", target)
                target.sym = sym
                target.type = sym.type
                tty = sym.type
            elif target.kind == "Field":
                bt = self.infer_expr(target.base)
                if bt.kind != "struct":
                    self.error("field assignment requires a struct value", target)
                fmap = dict(self.structs[bt.name].fields)
                if target.field not in fmap:
                    self.error(f"struct '{bt.name}' has no field '{target.field}'", target)
                self.require_mutable_lvalue(target.base, target)
                target.type = fmap[target.field]
                target.field_type = target.type
                tty = target.type
            elif target.kind == "Index":
                bt = self.infer_expr(target.base)
                if bt.kind != "array":
                    self.error("index assignment requires an array", target)
                it = self.infer_expr(target.index, expected=I32)
                if it != I32:
                    self.error(f"array index must be i32, got {it}", target.index)
                self.require_mutable_lvalue(target.base, target)
                target.type = bt.elem
                tty = target.type
            else:
                self.error("left side of assignment is not assignable", target)
            val_ty = self.infer_expr(stmt.value, expected=tty)
            if val_ty != tty:
                if not self.coerce_literal(stmt.value, tty):
                    self.error(f"type mismatch in assignment: expected {tty}, got {val_ty}", stmt)
            if stmt.op != "=":
                if not tty.is_numeric():
                    self.error(f"compound assignment '{stmt.op}' requires a numeric type", stmt)
                if stmt.op == "%=" and not tty.is_int():
                    self.error("'%=' requires an integer type", stmt)
            return
        if k == "If":
            ct = self.infer_expr(stmt.cond)
            if ct != BOOL:
                self.error(f"if condition must be bool, got {ct}", stmt.cond)
            self.check_block(stmt.then)
            if stmt.else_ is not None:
                if stmt.else_.kind == "If":
                    self.check_stmt(stmt.else_)
                else:
                    self.check_block(stmt.else_)
            return
        if k == "While":
            ct = self.infer_expr(stmt.cond)
            if ct != BOOL:
                self.error(f"while condition must be bool, got {ct}", stmt.cond)
            self.loop_depth += 1
            self.check_block(stmt.body)
            self.loop_depth -= 1
            return
        if k == "For":
            st = self.infer_expr(stmt.start, expected=I32)
            if st != I32:
                self.error(f"for range start must be i32, got {st}", stmt.start)
            et = self.infer_expr(stmt.end, expected=I32)
            if et != I32:
                self.error(f"for range end must be i32, got {et}", stmt.end)
            self.push_scope()
            sym = Symbol(stmt.var_name, I32, False, self.fresh("i_" + stmt.var_name),
                         "loop", stmt.var_line, stmt.var_col)
            stmt.sym = sym
            self.declare(sym, stmt)
            self.loop_depth += 1
            self.check_block(stmt.body, new_scope=True)
            self.loop_depth -= 1
            self.pop_scope()
            return
        if k == "Return":
            ret = self.current_fn.fn_info.ret
            if stmt.value is None:
                if ret != VOID:
                    self.error(f"function '{self.current_fn.name}' must return {ret}", stmt)
            else:
                if ret == VOID:
                    self.error("void function cannot return a value", stmt)
                vt = self.infer_expr(stmt.value, expected=ret)
                if vt != ret:
                    if not self.coerce_literal(stmt.value, ret):
                        self.error(f"return type mismatch: expected {ret}, got {vt}", stmt)
            return
        if k == "Break":
            if self.loop_depth == 0:
                self.error("'break' outside loop", stmt)
            return
        if k == "Continue":
            if self.loop_depth == 0:
                self.error("'continue' outside loop", stmt)
            return
        if k == "ArenaBlock":
            self.check_block(stmt.body)
            return
        if k == "ExprStmt":
            self.infer_expr(stmt.expr)
            return
        self.error(f"unsupported statement {k}", stmt)

    def require_mutable_lvalue(self, expr, err_node):
        if expr.kind == "Ident":
            sym = self.lookup(expr.name)
            if sym is None:
                self.error(f"undefined variable '{expr.name}'", expr)
            if not sym.mutable:
                self.error(f"cannot modify immutable variable '{expr.name}' (declare it with 'mut')", err_node)
            expr.sym = sym
            expr.type = sym.type
        elif expr.kind in ("Field", "Index"):
            self.require_mutable_lvalue(expr.base, err_node)
        else:
            self.error("expression is not assignable", err_node)

    # ---- expressions ----
    def infer_expr(self, expr, expected=None):
        k = expr.kind
        if k == "IntLit":
            ty = expected if (expected is not None and expected.is_numeric()) else I32
            expr.type = ty
            if ty != I32:
                expr.coerced = True
            return ty
        if k == "FloatLit":
            ty = expected if (expected is not None and expected.is_float()) else F32
            expr.type = ty
            if ty != F32:
                expr.coerced = True
            return ty
        if k == "BoolLit":
            expr.type = BOOL
            return BOOL
        if k == "StrLit":
            expr.type = STRING
            return STRING
        if k == "Ident":
            sym = self.lookup(expr.name)
            if sym is None:
                self.error(f"undefined variable '{expr.name}'", expr)
            expr.sym = sym
            expr.type = sym.type
            return sym.type
        if k == "Unary":
            op = expr.op
            if op == "!":
                t = self.infer_expr(expr.operand)
                if t != BOOL:
                    self.error(f"operator '!' requires bool, got {t}", expr)
                expr.type = BOOL
            else:
                t = self.infer_expr(expr.operand, expected=expected)
                if not t.is_numeric() or t == BOOL:
                    self.error(f"unary '{op}' requires a numeric operand, got {t}", expr)
                expr.type = t
            return expr.type
        if k == "Binary":
            return self.infer_binary(expr, expected)
        if k == "Call":
            return self.infer_call(expr, expected)
        if k == "ArrayLit":
            if expected is not None and expected.kind == "array":
                elem_ty = expected.elem
                if len(expr.elems) != expected.length:
                    self.error(f"array literal has {len(expr.elems)} elements, expected {expected.length}", expr)
                for e in expr.elems:
                    t = self.infer_expr(e, expected=elem_ty)
                    if t != elem_ty and not self.coerce_literal(e, elem_ty):
                        self.error(f"array element type mismatch: expected {elem_ty}, got {t}", e)
                expr.type = expected
                return expected
            if not expr.elems:
                self.error("cannot infer the type of an empty array literal; add a type annotation", expr)
            first = self.infer_expr(expr.elems[0])
            for e in expr.elems[1:]:
                t = self.infer_expr(e, expected=first)
                if t != first and not self.coerce_literal(e, first):
                    self.error(f"array elements must have the same type ({first} vs {t})", e)
            expr.type = array_type(first, len(expr.elems))
            return expr.type
        if k == "StructInit":
            if expr.name not in self.structs:
                self.error(f"unknown struct '{expr.name}'", expr)
            sinfo = self.structs[expr.name]
            fmap = dict(sinfo.fields)
            seen = set()
            for fi in expr.fields:
                if fi.name not in fmap:
                    self.error(f"struct '{expr.name}' has no field '{fi.name}'", fi)
                if fi.name in seen:
                    self.error(f"duplicate field '{fi.name}' in struct literal", fi)
                seen.add(fi.name)
                ft = fmap[fi.name]
                t = self.infer_expr(fi.value, expected=ft)
                if t != ft and not self.coerce_literal(fi.value, ft):
                    self.error(f"field '{fi.name}' expects {ft}, got {t}", fi)
                fi.field_type = ft
            missing = [n for n, _ in sinfo.fields if n not in seen]
            if missing:
                self.error(f"missing field(s) in '{expr.name}' literal: {', '.join(missing)}", expr)
            expr.struct_info = sinfo
            expr.type = struct_type(expr.name)
            return expr.type
        if k == "Field":
            base = self.infer_expr(expr.base)
            if base.kind != "struct":
                self.error(f"field access requires a struct, got {base}", expr)
            if base.name not in self.structs:
                self.error(f"unknown struct type '{base.name}'", expr)
            fmap = dict(self.structs[base.name].fields)
            if expr.field not in fmap:
                self.error(f"struct '{base.name}' has no field '{expr.field}'", expr)
            expr.field_type = fmap[expr.field]
            expr.type = expr.field_type
            return expr.type
        if k == "Index":
            base = self.infer_expr(expr.base)
            if base.kind != "array":
                self.error(f"indexing requires an array, got {base}", expr)
            it = self.infer_expr(expr.index, expected=I32)
            if it != I32:
                self.error(f"array index must be i32, got {it}", expr.index)
            expr.type = base.elem
            return expr.type
        self.error(f"unsupported expression {k}", expr)

    def infer_binary(self, expr, expected):
        op = expr.op
        if op in ("&&", "||"):
            lt = self.infer_expr(expr.left)
            rt = self.infer_expr(expr.right)
            if lt != BOOL or rt != BOOL:
                self.error(f"operator '{op}' requires bool operands, got {lt} and {rt}", expr)
            expr.type = BOOL
            return BOOL
        if op in ("==", "!=", "<", "<=", ">", ">="):
            lt = self.infer_expr(expr.left)
            rt = self.infer_expr(expr.right, expected=lt if lt.is_numeric() else None)
            if rt != lt:
                if not self.coerce_literal(expr.right, lt):
                    self.error(f"comparison '{op}' has mismatched operand types: {lt} and {rt}", expr)
            expr.type = BOOL
            return BOOL
        # arithmetic
        lt = self.infer_expr(expr.left, expected=expected if (expected is not None and expected.is_numeric()) else None)
        rt = self.infer_expr(expr.right, expected=lt if lt.is_numeric() else None)
        if rt != lt:
            if not self.coerce_literal(expr.right, lt):
                self.error(f"binary '{op}' has mismatched operand types: {lt} and {rt}", expr)
        if not lt.is_numeric():
            self.error(f"binary '{op}' requires numeric operands, got {lt}", expr)
        if op == "%" and not lt.is_int():
            self.error("operator '%' requires integer operands", expr)
        expr.type = lt
        return lt

    def const_i32(self, e):
        """v1.31.0: fold a literal-only i32 expression (IntLit, unary +/-, binary
        + - *) to a Python int, or None when it depends on a runtime value."""
        if e.kind == "IntLit":
            return int(e.value)
        if e.kind == "Unary" and e.op in ("-", "+"):
            v = self.const_i32(e.operand)
            if v is None:
                return None
            return -v if e.op == "-" else v
        if e.kind == "Binary" and e.op in ("+", "-", "*"):
            a = self.const_i32(e.left)
            b = self.const_i32(e.right)
            if a is None or b is None:
                return None
            if e.op == "+":
                return a + b
            if e.op == "-":
                return a - b
            return a * b
        return None

    def expect_args(self, expr, n, name):
        if len(expr.args) != n:
            self.error(f"'{name}' expects {n} argument(s), got {len(expr.args)}", expr)

    def infer_tensor_arg(self, arg, context):
        t = self.infer_expr(arg)
        if t.kind != "tensor":
            self.error(f"{context} requires a tensor, got {t}", arg)
        return t

    def broadcast(self, a, b, node, opname):
        if a.kind != "tensor" or b.kind != "tensor":
            self.error(f"{opname} requires tensor operands, got {a} and {b}", node)
        if len(a.shape) == 1 and len(b.shape) == 1:
            if a.shape[0] != b.shape[0]:
                self.error(f"shape mismatch in {opname}: {shape_str(a.shape)} and {shape_str(b.shape)}", node)
            return a.shape
        # Promote rank-1 to [1, N] when combined with a 2-D tensor.
        sa = (1,) + a.shape if len(a.shape) == 1 else a.shape
        sb = (1,) + b.shape if len(b.shape) == 1 else b.shape
        if len(sa) == 1:
            sa = (1, sa[0])
        if len(sb) == 1:
            sb = (1, sb[0])
        m = max(sa[0], sb[0])
        n = max(sa[1], sb[1])
        ok_rows = sa[0] == sb[0] or sa[0] == 1 or sb[0] == 1
        ok_cols = sa[1] == sb[1] or sa[1] == 1 or sb[1] == 1
        if not (ok_rows and ok_cols):
            self.error(
                f"shape mismatch in {opname}: cannot broadcast {shape_str(a.shape)} with {shape_str(b.shape)}",
                node,
            )
        return (m, n)

    def infer_call(self, expr, expected):
        callee = expr.callee
        if callee.kind != "Ident":
            self.error("callee must be a function name", callee)
        name = callee.name
        args = expr.args
        # ---- special / generic builtins ----
        if name in ("print", "println"):
            for a in args:
                t = self.infer_expr(a)
                if t == VOID:
                    self.error("cannot print a void value", a)
                if t.kind in ("array", "struct"):
                    self.error(f"cannot print a value of type {t} (print scalars or tensors)", a)
            expr.type = VOID
            expr.target_kind = "builtin"
            expr.builtin = name
            return VOID
        if name == "assert":
            self.expect_args(expr, 1, name)
            t = self.infer_expr(args[0])
            if t != BOOL:
                self.error(f"assert expects bool, got {t}", args[0])
            expr.type = VOID
            expr.target_kind = "builtin"
            expr.builtin = name
            return VOID
        if name == "now_ms":
            self.expect_args(expr, 0, name)
            expr.type = F64
            expr.target_kind = "builtin"
            expr.builtin = name
            return F64
        if name in ("zeros", "ones"):
            self.expect_args(expr, 0, name)
            if expected is None or expected.kind != "tensor":
                self.error(f"cannot infer tensor shape for {name}(); add a tensor type annotation", expr)
            expr.type = expected
            expr.target_kind = "builtin"
            expr.builtin = name
            return expected
        if name == "full":
            self.expect_args(expr, 1, name)
            if expected is None or expected.kind != "tensor":
                self.error("cannot infer tensor shape for full(); add a tensor type annotation", expr)
            vt = self.infer_expr(args[0], expected=F32)
            if not vt.is_float():
                if not self.coerce_literal(args[0], F32):
                    self.error(f"full() expects an f32 value, got {vt}", args[0])
            expr.type = expected
            expr.target_kind = "builtin"
            expr.builtin = name
            return expected
        if name == "rand":
            self.expect_args(expr, 2, name)
            if expected is None or expected.kind != "tensor":
                self.error("cannot infer tensor shape for rand(); add a tensor type annotation", expr)
            st = self.infer_expr(args[0], expected=I32)
            if st != I32:
                self.error(f"rand() seed must be i32, got {st}", args[0])
            sc = self.infer_expr(args[1], expected=F32)
            if not sc.is_float():
                self.error(f"rand() scale must be f32, got {sc}", args[1])
            expr.type = expected
            expr.target_kind = "builtin"
            expr.builtin = name
            return expected
        # ---- v1.32.0 (B3): real-data binary f32 I/O + bounded tensor print ----
        if name == "load_f32":
            if len(args) != 3:
                self.error(f"'load_f32' expects 3 argument(s) (path, rows, cols), got {len(args)}", expr)
            pt = self.infer_expr(args[0])
            if pt != STRING:
                self.error(f"load_f32 path must be a string, got {pt}", args[0])
            rt = self.infer_expr(args[1], expected=I32)
            if rt != I32:
                self.error(f"load_f32 rows must be i32, got {rt}", args[1])
            ct = self.infer_expr(args[2], expected=I32)
            if ct != I32:
                self.error(f"load_f32 cols must be i32, got {ct}", args[2])
            if expected is None or expected.kind != "tensor":
                self.error("cannot infer tensor shape for load_f32(); add a tensor type annotation", expr)
            er, ec = (1, expected.shape[0]) if len(expected.shape) == 1 else (expected.shape[0], expected.shape[1])
            r_lit = self.const_i32(args[1])
            c_lit = self.const_i32(args[2])
            if r_lit is not None and r_lit != er:
                self.error(f"load_f32 rows argument {r_lit} does not match the annotated tensor shape {shape_str(expected.shape)}", args[1])
            if c_lit is not None and c_lit != ec:
                self.error(f"load_f32 cols argument {c_lit} does not match the annotated tensor shape {shape_str(expected.shape)}", args[2])
            expr.type = expected
            expr.target_kind = "builtin"
            expr.builtin = name
            return expected
        if name == "save_f32":
            self.expect_args(expr, 2, name)
            pt = self.infer_expr(args[0])
            if pt != STRING:
                self.error(f"save_f32 path must be a string, got {pt}", args[0])
            self.infer_tensor_arg(args[1], "save_f32")
            expr.type = VOID
            expr.target_kind = "builtin"
            expr.builtin = name
            return VOID
        if name == "print_tensor":
            if len(args) not in (1, 2):
                self.error(f"'print_tensor' expects 1 or 2 argument(s) (tensor [, count]), got {len(args)}", expr)
            self.infer_tensor_arg(args[0], "print_tensor")
            if len(args) == 2:
                nt = self.infer_expr(args[1], expected=I32)
                if nt != I32:
                    self.error(f"print_tensor count must be i32, got {nt}", args[1])
            expr.type = VOID
            expr.target_kind = "builtin"
            expr.builtin = name
            return VOID
        # ---- tensor operations ----
        if name == "matmul":
            self.expect_args(expr, 2, name)
            a = self.infer_tensor_arg(args[0], "matmul")
            b = self.infer_tensor_arg(args[1], "matmul")
            if len(a.shape) != 2 or len(b.shape) != 2:
                self.error(f"matmul requires rank-2 tensors, got {a} and {b}", expr)
            M, K = a.shape
            K2, N = b.shape
            if K != K2:
                self.error(f"shape mismatch in matmul: {shape_str(a.shape)} @ {shape_str(b.shape)} requires inner dimensions {K} == {K2}", expr)
            res = tensor_type((M, N))
            expr.type = res
            expr.target_kind = "builtin"
            expr.builtin = name
            expr.a_type, expr.b_type = a, b
            return res
        if name in ("add", "sub", "mul", "div", "mse_loss", "cross_entropy"):
            self.expect_args(expr, 2, name)
            a = self.infer_tensor_arg(args[0], name)
            b = self.infer_tensor_arg(args[1], name)
            if name in ("mse_loss", "cross_entropy"):
                if a.shape != b.shape:
                    self.error(f"shape mismatch in {name}: {shape_str(a.shape)} vs {shape_str(b.shape)} (must be identical)", expr)
                if name == "cross_entropy" and len(a.shape) != 2:
                    self.error("cross_entropy expects rank-2 [batch, classes] tensors", expr)
                res = tensor_type((1,))
            else:
                sh = self.broadcast(a, b, expr, name)
                res = tensor_type(sh)
                if len(a.shape) == 1 and len(b.shape) == 1:
                    res = tensor_type(a.shape)
            expr.type = res
            expr.target_kind = "builtin"
            expr.builtin = name
            expr.a_type, expr.b_type = a, b
            return res
        if name in ("relu", "gelu", "rmsnorm", "softmax", "sigmoid", "silu"):
            self.expect_args(expr, 1, name)
            a = self.infer_tensor_arg(args[0], name)
            expr.type = a
            expr.target_kind = "builtin"
            expr.builtin = name
            expr.a_type = a
            return a
        if name == "transpose":
            self.expect_args(expr, 1, name)
            a = self.infer_tensor_arg(args[0], "transpose")
            if len(a.shape) != 2:
                self.error("transpose requires a rank-2 tensor", expr)
            res = tensor_type((a.shape[1], a.shape[0]))
            expr.type = res
            expr.target_kind = "builtin"
            expr.builtin = name
            expr.a_type = a
            return res
        if name == "scale":
            self.expect_args(expr, 2, name)
            a = self.infer_tensor_arg(args[0], "scale")
            st = self.infer_expr(args[1], expected=F32)
            if not st.is_float():
                if not self.coerce_literal(args[1], F32):
                    self.error(f"scale() expects an f32 scalar, got {st}", args[1])
            expr.type = a
            expr.target_kind = "builtin"
            expr.builtin = name
            expr.a_type = a
            return a
        if name == "sgd":
            self.expect_args(expr, 3, name)
            w = self.infer_tensor_arg(args[0], "sgd")
            g = self.infer_tensor_arg(args[1], "sgd")
            if w.shape != g.shape:
                self.error(f"shape mismatch in sgd: parameter {shape_str(w.shape)} vs gradient {shape_str(g.shape)}", expr)
            lr = self.infer_expr(args[2], expected=F32)
            if not lr.is_float():
                self.error(f"sgd learning rate must be f32, got {lr}", args[2])
            expr.type = VOID
            expr.target_kind = "builtin"
            expr.builtin = name
            return VOID
        if name == "adamw":
            self.expect_args(expr, 8, name)
            w = self.infer_tensor_arg(args[0], "adamw")
            g = self.infer_tensor_arg(args[1], "adamw")
            if w.shape != g.shape:
                self.error(f"shape mismatch in adamw: parameter {shape_str(w.shape)} vs gradient {shape_str(g.shape)}", expr)
            for idx, label in [(2, "learning rate"), (3, "beta1"), (4, "beta2"), (5, "eps"), (6, "weight decay")]:
                t = self.infer_expr(args[idx], expected=F32)
                if not t.is_float():
                    self.error(f"adamw {label} must be f32, got {t}", args[idx])
            st = self.infer_expr(args[7], expected=I32)
            if st != I32:
                self.error(f"adamw step must be i32, got {st}", args[7])
            expr.type = VOID
            expr.target_kind = "builtin"
            expr.builtin = name
            return VOID
        if name == "tensor_sum":
            self.expect_args(expr, 1, name)
            self.infer_tensor_arg(args[0], "tensor_sum")
            expr.type = F32
            expr.target_kind = "builtin"
            expr.builtin = name
            return F32
        if name == "tensor_at":
            self.expect_args(expr, 2, name)
            self.infer_tensor_arg(args[0], "tensor_at")
            it = self.infer_expr(args[1], expected=I32)
            if it != I32:
                self.error(f"tensor_at index must be i32, got {it}", args[1])
            expr.type = F32
            expr.target_kind = "builtin"
            expr.builtin = name
            return F32
        # ---- v1.30.0 tensor views: rank-2 row / col extraction + reshape ----
        if name in ("tensor_row", "tensor_col"):
            self.expect_args(expr, 2, name)
            a = self.infer_tensor_arg(args[0], name)
            if len(a.shape) != 2:
                self.error(f"{name} requires a rank-2 tensor, got {a}", expr)
            it = self.infer_expr(args[1], expected=I32)
            if it != I32:
                self.error(f"{name} index must be i32, got {it}", args[1])
            # Literal indices are bounds-checked at compile time; dynamic
            # indices are bounds-checked by the runtime kernel.
            lit = None
            if args[1].kind == "IntLit":
                lit = int(args[1].value)
            elif (args[1].kind == "Unary" and args[1].op in ("-", "+")
                  and args[1].operand.kind == "IntLit"):
                lit = int(args[1].operand.value) * (-1 if args[1].op == "-" else 1)
            if lit is not None:
                limit = a.shape[0] if name == "tensor_row" else a.shape[1]
                axis = "rows" if name == "tensor_row" else "cols"
                if lit < 0 or lit >= limit:
                    self.error(f"{name} index {lit} out of bounds for {a} ({axis} 0..{limit - 1})", args[1])
            if name == "tensor_row":
                res = tensor_type((1, a.shape[1]))
            else:
                res = tensor_type((a.shape[0], 1))
            expr.type = res
            expr.target_kind = "builtin"
            expr.builtin = name
            expr.a_type = a
            return res
        if name == "reshape":
            self.expect_args(expr, 1, name)
            a = self.infer_tensor_arg(args[0], "reshape")
            if expected is None or expected.kind != "tensor":
                self.error("cannot infer the target shape for reshape(); add a tensor type annotation", expr)
            n_in = 1
            for d in a.shape:
                n_in *= d
            n_out = 1
            for d in expected.shape:
                n_out *= d
            if n_in != n_out:
                self.error(
                    f"reshape element-count mismatch: {shape_str(a.shape)} has {n_in} elements, "
                    f"target {shape_str(expected.shape)} has {n_out}", expr)
            expr.type = expected
            expr.target_kind = "builtin"
            expr.builtin = name
            expr.a_type = a
            return expected
        # ---- v1.31.0: general rank-2 slice + P3 tensor math ----
        if name == "tensor_slice":
            self.expect_args(expr, 5, name)
            a = self.infer_tensor_arg(args[0], "tensor_slice")
            if len(a.shape) != 2:
                self.error(f"tensor_slice requires a rank-2 tensor, got {a}", expr)
            bounds = []
            for k, label in zip(range(1, 5), ("r0", "r1", "c0", "c1")):
                it = self.infer_expr(args[k], expected=I32)
                if it != I32:
                    self.error(f"tensor_slice {label} must be i32, got {it}", args[k])
                bounds.append(self.const_i32(args[k]))
            M, N = a.shape
            if all(v is not None for v in bounds):
                r0, r1, c0, c1 = bounds
                if r0 < 0 or c0 < 0 or r1 > M or c1 > N or r0 >= r1 or c0 >= c1:
                    self.error(
                        f"tensor_slice range r[{r0}:{r1}] c[{c0}:{c1}] out of bounds for {a} "
                        f"(rows 0..{M}, cols 0..{N}; a non-empty half-open box is required)", expr)
                res = tensor_type((r1 - r0, c1 - c0))
                if expected is not None and expected.kind == "tensor" and tuple(expected.shape) != tuple(res.shape):
                    self.error(
                        f"tensor_slice result shape mismatch: slice gives {shape_str(res.shape)} "
                        f"but the annotation is {shape_str(expected.shape)}", expr)
            else:
                if expected is None or expected.kind != "tensor":
                    self.error("cannot infer the result shape for tensor_slice() with runtime bounds; "
                               "add a tensor type annotation (or use integer-literal bounds)", expr)
                if len(expected.shape) != 2 or expected.shape[0] <= 0 or expected.shape[1] <= 0:
                    self.error(f"tensor_slice result annotation must be a positive rank-2 tensor, got {expected}", expr)
                res = expected
            expr.type = res
            expr.target_kind = "builtin"
            expr.builtin = name
            expr.a_type = a
            return res
        if name in ("exp", "log"):
            # Overloaded on the argument type: tensor -> elementwise tensor op
            # (differentiable); scalar f32/f64 -> libm wrapper (v1.30.0).
            self.expect_args(expr, 1, name)
            exp_t = expected if (expected is not None and expected.is_float()) else F32
            t = self.infer_expr(args[0], expected=exp_t)
            if t.kind == "tensor":
                expr.type = t
                expr.target_kind = "builtin"
                expr.builtin = name
                expr.a_type = t
                return t
            if not t.is_float():
                if not self.coerce_literal(args[0], F32):
                    self.error(f"{name} expects a float scalar or a tensor, got {t}", args[0])
                t = F32
            expr.type = t
            expr.target_kind = "builtin"
            expr.builtin = name
            return t
        if name in ("row_mean", "col_mean"):
            self.expect_args(expr, 1, name)
            a = self.infer_tensor_arg(args[0], name)
            if len(a.shape) != 2:
                self.error(f"{name} requires a rank-2 tensor, got {a}", expr)
            res = tensor_type((a.shape[0], 1)) if name == "row_mean" else tensor_type((1, a.shape[1]))
            expr.type = res
            expr.target_kind = "builtin"
            expr.builtin = name
            expr.a_type = a
            return res
        if name == "layernorm":
            self.expect_args(expr, 2, name)
            a = self.infer_tensor_arg(args[0], "layernorm")
            if len(a.shape) != 2:
                self.error(f"layernorm requires a rank-2 tensor, got {a}", expr)
            et = self.infer_expr(args[1], expected=F32)
            if not et.is_float():
                if not self.coerce_literal(args[1], F32):
                    self.error(f"layernorm eps must be an f32 scalar, got {et}", args[1])
            expr.type = a
            expr.target_kind = "builtin"
            expr.builtin = name
            expr.a_type = a
            return a
        # ---- v0.2 primitives ----
        if name == "swiglu":
            self.expect_args(expr, 3, name)
            x = self.infer_tensor_arg(args[0], "swiglu")
            wg = self.infer_tensor_arg(args[1], "swiglu")
            wu = self.infer_tensor_arg(args[2], "swiglu")
            if len(x.shape) != 2 or len(wg.shape) != 2 or len(wu.shape) != 2:
                self.error(f"swiglu requires rank-2 tensors, got x={x}, w_gate={wg}, w_up={wu}", expr)
            M, K = x.shape
            Kg, N = wg.shape
            if K != Kg:
                self.error(f"shape mismatch in swiglu: x {shape_str(x.shape)} @ w_gate {shape_str(wg.shape)} requires inner dimensions {K} == {Kg}", expr)
            if wu.shape != wg.shape:
                self.error(f"shape mismatch in swiglu: w_gate {shape_str(wg.shape)} and w_up {shape_str(wu.shape)} must have identical shapes", expr)
            res = tensor_type((M, N))
            expr.type = res
            expr.target_kind = "builtin"
            expr.builtin = name
            expr.a_type, expr.b_type, expr.c_type = x, wg, wu
            return res
        if name == "rope":
            if len(args) not in (1, 2):
                self.error(f"'rope' expects 1 or 2 argument(s), got {len(args)}", expr)
            a = self.infer_tensor_arg(args[0], "rope")
            if len(a.shape) != 2:
                self.error(f"rope requires a rank-2 [positions, dim] tensor, got {a}", expr)
            if a.shape[1] % 2 != 0:
                self.error(f"rope requires an even head dimension, got dim={a.shape[1]} in {a}", expr)
            if len(args) == 2:
                pt = self.infer_expr(args[1], expected=I32)
                if pt != I32:
                    if not self.coerce_literal(args[1], I32):
                        self.error(f"rope period must be i32, got {pt}", args[1])
            expr.type = a
            expr.target_kind = "builtin"
            expr.builtin = name
            expr.a_type = a
            return a
        if name == "engram_lookup":
            self.expect_args(expr, 3, name)
            ids = self.infer_tensor_arg(args[0], "engram_lookup")
            table = self.infer_tensor_arg(args[1], "engram_lookup")
            gate = self.infer_tensor_arg(args[2], "engram_lookup")
            if len(ids.shape) != 1:
                self.error(f"engram_lookup ids must be a rank-1 tensor of token ids, got {ids}", expr)
            if len(table.shape) != 2:
                self.error(f"engram_lookup table must be rank-2 [rows, dim], got {table}", expr)
            if len(gate.shape) != 1 or gate.shape[0] != table.shape[1]:
                self.error(f"shape mismatch in engram_lookup: gate {shape_str(gate.shape)} must match table width {table.shape[1]}", expr)
            res = tensor_type((ids.shape[0], table.shape[1]))
            expr.type = res
            expr.target_kind = "builtin"
            expr.builtin = name
            expr.a_type, expr.b_type, expr.c_type = ids, table, gate
            return res
        if name in ("int8_quant_eval", "int8_dequant", "int8_gemm_raw", "ternary_matmul",
                    "ternary_matmul_gsearch", "lut_mm_gsearch", "lut_mm_gsearch_idelta"):
            if name in ("int8_quant_eval", "int8_gemm_raw", "ternary_matmul",
                        "ternary_matmul_gsearch", "lut_mm_gsearch", "lut_mm_gsearch_idelta"):
                self.expect_args(expr, 2, name)
                a = self.infer_tensor_arg(args[0], name)
                b = self.infer_tensor_arg(args[1], name)
                if len(a.shape) != 2 or len(b.shape) != 2:
                    self.error(f"{name} requires rank-2 tensors, got {a} and {b}", expr)
                M, K = a.shape
                K2, N = b.shape
                if K != K2:
                    self.error(f"shape mismatch in {name}: {shape_str(a.shape)} @ {shape_str(b.shape)} requires inner dimensions {K} == {K2}", expr)
                if name == "lut_mm_gsearch_idelta" and K > 0 and N % K != 0:
                    self.error(f"shape mismatch in lut_mm_gsearch_idelta: weight {shape_str(b.shape)} needs output cols N divisible by inner dim K (implicit block-identity base [I_K | I_K | ... | I_K]); got N={N}, K={K}", expr)
                res = tensor_type((M, N))
            else:
                self.expect_args(expr, 1, name)
                a = self.infer_tensor_arg(args[0], name)
                if len(a.shape) != 2:
                    self.error(f"int8_dequant requires a rank-2 weight tensor, got {a}", expr)
                res = tensor_type(a.shape)
            expr.type = res
            expr.target_kind = "builtin"
            expr.builtin = name
            return res
        if name == "tensor_set":
            self.expect_args(expr, 3, name)
            self.infer_tensor_arg(args[0], "tensor_set")
            it = self.infer_expr(args[1], expected=I32)
            if it != I32:
                self.error(f"tensor_set index must be i32, got {it}", args[1])
            vt = self.infer_expr(args[2], expected=F32)
            if not vt.is_float():
                if not self.coerce_literal(args[2], F32):
                    self.error(f"tensor_set value must be f32, got {vt}", args[2])
            expr.type = VOID
            expr.target_kind = "builtin"
            expr.builtin = name
            return VOID
        if name == "i2f":
            self.expect_args(expr, 1, name)
            t = self.infer_expr(args[0], expected=I32)
            if t != I32:
                self.error(f"i2f expects i32, got {t}", args[0])
            expr.type = F32
            expr.target_kind = "builtin"
            expr.builtin = name
            return F32
        if name == "max_abs":
            self.expect_args(expr, 1, name)
            self.infer_tensor_arg(args[0], "max_abs")
            expr.type = F32
            expr.target_kind = "builtin"
            expr.builtin = name
            return F32
        if name == "tensor_finite":
            self.expect_args(expr, 1, name)
            self.infer_tensor_arg(args[0], "tensor_finite")
            expr.type = BOOL
            expr.target_kind = "builtin"
            expr.builtin = name
            return BOOL
        if name == "isfinite":
            self.expect_args(expr, 1, name)
            t = self.infer_expr(args[0], expected=F32)
            if not t.is_float():
                if not self.coerce_literal(args[0], F32):
                    self.error(f"isfinite expects a float value, got {t}", args[0])
            expr.type = BOOL
            expr.target_kind = "builtin"
            expr.builtin = name
            return BOOL
        # ---- v1.30.0 scalar math (clean libm wrappers, f32/f64) ----
        # (exp/log were moved to the tensor-dispatching branch above in v1.31.0.)
        if name in ("sqrt", "pow", "cos", "tanh"):
            self.expect_args(expr, 2 if name == "pow" else 1, name)
            exp_t = expected if (expected is not None and expected.is_float()) else F32
            t = self.infer_expr(args[0], expected=exp_t)
            if not t.is_float():
                if not self.coerce_literal(args[0], F32):
                    self.error(f"{name} expects a float value (f32/f64), got {t}", args[0])
                t = F32
            if name == "pow":
                t2 = self.infer_expr(args[1], expected=t)
                if t2 != t and not self.coerce_literal(args[1], t):
                    self.error(f"pow exponent type mismatch: expected {t}, got {t2}", args[1])
            expr.type = t
            expr.target_kind = "builtin"
            expr.builtin = name
            return t
        if name == "arena_peak":
            self.expect_args(expr, 0, name)
            expr.type = I64
            expr.target_kind = "builtin"
            expr.builtin = name
            return I64
        if name == "arena_cap":
            self.expect_args(expr, 0, name)
            expr.type = I64
            expr.target_kind = "builtin"
            expr.builtin = name
            return I64
        # ---- v0.3 primitives ----
        if name == "tensor_copy":
            self.expect_args(expr, 2, name)
            dst = self.infer_tensor_arg(args[0], "tensor_copy")
            src = self.infer_tensor_arg(args[1], "tensor_copy")
            if tuple(dst.shape) != tuple(src.shape):
                self.error(f"shape mismatch in tensor_copy: {shape_str(dst.shape)} vs {shape_str(src.shape)} (must be identical)", expr)
            expr.type = VOID
            expr.target_kind = "builtin"
            expr.builtin = name
            return VOID
        if name == "net2net_grow_mlp":
            self.expect_args(expr, 4, name)
            w1s = self.infer_tensor_arg(args[0], "net2net_grow_mlp")
            w2s = self.infer_tensor_arg(args[1], "net2net_grow_mlp")
            w1d = self.infer_tensor_arg(args[2], "net2net_grow_mlp")
            w2d = self.infer_tensor_arg(args[3], "net2net_grow_mlp")
            for t in (w1s, w2s, w1d, w2d):
                if len(t.shape) != 2:
                    self.error(f"net2net_grow_mlp requires rank-2 tensors, got {t}", expr)
            D, H = w1s.shape
            exp = ((D, H), (H, D), (D, 2 * H), (2 * H, D))
            got = (tuple(w1s.shape), tuple(w2s.shape), tuple(w1d.shape), tuple(w2d.shape))
            if got != exp:
                self.error(
                    "shape mismatch in net2net_grow_mlp: expected w1 [D,H], w2 [H,D], w1_wide [D,2H], w2_wide [2H,D]; "
                    f"got {shape_str(w1s.shape)}, {shape_str(w2s.shape)}, {shape_str(w1d.shape)}, {shape_str(w2d.shape)}",
                    expr,
                )
            expr.type = VOID
            expr.target_kind = "builtin"
            expr.builtin = name
            return VOID
        if name == "net2net_grow_swiglu":
            self.expect_args(expr, 6, name)
            wg = self.infer_tensor_arg(args[0], "net2net_grow_swiglu")
            wu = self.infer_tensor_arg(args[1], "net2net_grow_swiglu")
            w2 = self.infer_tensor_arg(args[2], "net2net_grow_swiglu")
            wgd = self.infer_tensor_arg(args[3], "net2net_grow_swiglu")
            wud = self.infer_tensor_arg(args[4], "net2net_grow_swiglu")
            w2d = self.infer_tensor_arg(args[5], "net2net_grow_swiglu")
            for t in (wg, wu, w2, wgd, wud, w2d):
                if len(t.shape) != 2:
                    self.error(f"net2net_grow_swiglu requires rank-2 tensors, got {t}", expr)
            D, H = wg.shape
            exp = tuple(tuple(x) for x in ((D, H), (D, H), (H, D), (D, 2 * H), (D, 2 * H), (2 * H, D)))
            got = tuple(tuple(t.shape) for t in (wg, wu, w2, wgd, wud, w2d))
            if got != exp:
                self.error(
                    "shape mismatch in net2net_grow_swiglu: expected wg/wu [D,H], w2 [H,D], wide wg/wu [D,2H], w2 [2H,D]; "
                    f"got {shape_str(wg.shape)}, {shape_str(wu.shape)}, {shape_str(w2.shape)}, "
                    f"{shape_str(wgd.shape)}, {shape_str(wud.shape)}, {shape_str(w2d.shape)}",
                    expr,
                )
            expr.type = VOID
            expr.target_kind = "builtin"
            expr.builtin = name
            return VOID
        if name == "net2net_break_symmetry_mlp":
            self.expect_args(expr, 3, name)
            w1w = self.infer_tensor_arg(args[0], "net2net_break_symmetry_mlp")
            if len(w1w.shape) != 2 or w1w.shape[1] % 2 != 0:
                self.error(f"net2net_break_symmetry_mlp requires a rank-2 wide weight with an even hidden width, got {w1w}", expr)
            sc = self.infer_expr(args[1], expected=F32)
            if not sc.is_float():
                self.error(f"net2net_break_symmetry scale must be f32, got {sc}", args[1])
            sd = self.infer_expr(args[2], expected=I32)
            if sd != I32:
                self.error(f"net2net_break_symmetry seed must be i32, got {sd}", args[2])
            expr.type = VOID
            expr.target_kind = "builtin"
            expr.builtin = name
            return VOID
        if name == "net2net_break_symmetry_swiglu":
            self.expect_args(expr, 4, name)
            wgw = self.infer_tensor_arg(args[0], "net2net_break_symmetry_swiglu")
            wuw = self.infer_tensor_arg(args[1], "net2net_break_symmetry_swiglu")
            if tuple(wgw.shape) != tuple(wuw.shape) or len(wgw.shape) != 2 or wgw.shape[1] % 2 != 0:
                self.error(f"net2net_break_symmetry_swiglu requires matching rank-2 wide wg/wu with an even hidden width, got {wgw} and {wuw}", expr)
            sc = self.infer_expr(args[2], expected=F32)
            if not sc.is_float():
                self.error(f"net2net_break_symmetry scale must be f32, got {sc}", args[2])
            sd = self.infer_expr(args[3], expected=I32)
            if sd != I32:
                self.error(f"net2net_break_symmetry seed must be i32, got {sd}", args[3])
            expr.type = VOID
            expr.target_kind = "builtin"
            expr.builtin = name
            return VOID
        if name in ("simd_available", "simd_enabled"):
            self.expect_args(expr, 0, name)
            expr.type = BOOL
            expr.target_kind = "builtin"
            expr.builtin = name
            return BOOL
        if name == "simd_level":
            self.expect_args(expr, 0, name)
            expr.type = I32
            expr.target_kind = "builtin"
            expr.builtin = name
            return I32
        # ---- v0.5 primitives ----
        if name == "gdn_scan":
            self.expect_args(expr, 5, name)
            q = self.infer_tensor_arg(args[0], "gdn_scan")
            k = self.infer_tensor_arg(args[1], "gdn_scan")
            v = self.infer_tensor_arg(args[2], "gdn_scan")
            wb = self.infer_tensor_arg(args[3], "gdn_scan")
            wa = self.infer_tensor_arg(args[4], "gdn_scan")
            for ty, nm in ((q, "q"), (k, "k"), (v, "v")):
                if len(ty.shape) != 2:
                    self.error(f"gdn_scan requires rank-2 tensors, got {nm}={ty}", expr)
            if tuple(q.shape) != tuple(k.shape) or tuple(q.shape) != tuple(v.shape):
                self.error(
                    "shape mismatch in gdn_scan: q/k/v must have identical shapes, got "
                    f"{shape_str(q.shape)}, {shape_str(k.shape)}, {shape_str(v.shape)}", expr)
            T, D = q.shape
            for ty, nm in ((wb, "wb"), (wa, "wa")):
                if len(ty.shape) != 2:
                    self.error(f"gdn_scan requires rank-2 gate tensors [T, H], got {nm}={ty}", expr)
                if ty.shape[0] != T:
                    self.error(
                        f"shape mismatch in gdn_scan: gate {nm} {shape_str(ty.shape)} must have the same "
                        f"row count T={T} as q {shape_str(q.shape)}", expr)
            if tuple(wb.shape) != tuple(wa.shape):
                self.error(
                    "shape mismatch in gdn_scan: gate tensors wb "
                    f"{shape_str(wb.shape)} and wa {shape_str(wa.shape)} must have identical shapes", expr)
            H = wb.shape[1]
            if H < 1 or D % H != 0:
                self.error(
                    f"shape mismatch in gdn_scan: q width D={D} must be divisible by head count "
                    f"H={H} (gate shape {shape_str(wb.shape)})", expr)
            dh = D // H
            if dh > 64:
                self.error(
                    f"gdn_scan: per-head dim dh={dh} exceeds the runtime limit 64 (D={D}, H={H})", expr)
            res = tensor_type((T, D))
            expr.type = res
            expr.target_kind = "builtin"
            expr.builtin = name
            return res
        # ---- v1.14 primitives: Gated DeltaNet-2 scan (channel-wise gates) ----
        if name == "gdn2_scan":
            if len(args) != 7:
                self.error(
                    f"'gdn2_scan' expects 7 arguments (q, k, v, eb, ww, wd, H), got {len(args)}", expr)
            q = self.infer_tensor_arg(args[0], "gdn2_scan")
            k = self.infer_tensor_arg(args[1], "gdn2_scan")
            v = self.infer_tensor_arg(args[2], "gdn2_scan")
            eb = self.infer_tensor_arg(args[3], "gdn2_scan")
            ww = self.infer_tensor_arg(args[4], "gdn2_scan")
            wd = self.infer_tensor_arg(args[5], "gdn2_scan")
            for ty, nm in ((q, "q"), (k, "k"), (v, "v"), (eb, "eb"), (ww, "ww"), (wd, "wd")):
                if len(ty.shape) != 2:
                    self.error(f"gdn2_scan requires rank-2 tensors, got {nm}={ty}", expr)
            if tuple(q.shape) != tuple(k.shape) or tuple(q.shape) != tuple(v.shape):
                self.error(
                    "shape mismatch in gdn2_scan: q/k/v must have identical shapes, got "
                    f"{shape_str(q.shape)}, {shape_str(k.shape)}, {shape_str(v.shape)}", expr)
            T, D = q.shape
            for ty, nm in ((eb, "eb"), (ww, "ww"), (wd, "wd")):
                if tuple(ty.shape) != (T, D):
                    self.error(
                        f"shape mismatch in gdn2_scan: channel-wise gate {nm} {shape_str(ty.shape)} "
                        f"must have the same shape as q {shape_str(q.shape)}", expr)
            hnode = args[6]
            if hnode.kind != "IntLit" or hnode.value < 1:
                self.error(
                    "gdn2_scan head count H must be a positive integer literal so the per-head "
                    "state layout is statically known", hnode)
            self.infer_expr(hnode, expected=I32)
            H = int(hnode.value)
            if D % H != 0:
                self.error(
                    f"shape mismatch in gdn2_scan: q width D={D} must be divisible by head count H={H}",
                    hnode)
            dh = D // H
            if dh > 64:
                self.error(
                    f"gdn2_scan: per-head dim dh={dh} exceeds the runtime limit 64 (D={D}, H={H})", expr)
            res = tensor_type((T, D))
            expr.type = res
            expr.target_kind = "builtin"
            expr.builtin = name
            return res
        # ---- v1.34 primitives: Context-First DeltaNet scan (cfdn_scan) ----
        if name == "cfdn_scan":
            if len(args) != 9:
                self.error(
                    f"'cfdn_scan' expects 9 arguments (q, k, v, eb, ww, wd, theta, u, H), got {len(args)}", expr)
            q = self.infer_tensor_arg(args[0], "cfdn_scan")
            k = self.infer_tensor_arg(args[1], "cfdn_scan")
            v = self.infer_tensor_arg(args[2], "cfdn_scan")
            eb = self.infer_tensor_arg(args[3], "cfdn_scan")
            ww = self.infer_tensor_arg(args[4], "cfdn_scan")
            wd = self.infer_tensor_arg(args[5], "cfdn_scan")
            theta = self.infer_tensor_arg(args[6], "cfdn_scan")
            u = self.infer_tensor_arg(args[7], "cfdn_scan")
            for ty, nm in ((q, "q"), (k, "k"), (v, "v"), (eb, "eb"), (ww, "ww"),
                           (wd, "wd"), (theta, "theta"), (u, "u")):
                if len(ty.shape) != 2:
                    self.error(f"cfdn_scan requires rank-2 tensors, got {nm}={ty}", expr)
            if tuple(q.shape) != tuple(k.shape) or tuple(q.shape) != tuple(v.shape):
                self.error(
                    "shape mismatch in cfdn_scan: q/k/v must have identical shapes, got "
                    f"{shape_str(q.shape)}, {shape_str(k.shape)}, {shape_str(v.shape)}", expr)
            T, D = q.shape
            for ty, nm in ((eb, "eb"), (ww, "ww"), (wd, "wd")):
                if tuple(ty.shape) != (T, D):
                    self.error(
                        f"shape mismatch in cfdn_scan: channel-wise gate {nm} {shape_str(ty.shape)} "
                        f"must have the same shape as q {shape_str(q.shape)}", expr)
            hnode = args[8]
            if hnode.kind != "IntLit" or hnode.value < 1:
                self.error(
                    "cfdn_scan head count H must be a positive integer literal so the per-head "
                    "state layout is statically known", hnode)
            self.infer_expr(hnode, expected=I32)
            H = int(hnode.value)
            if D % H != 0:
                self.error(
                    f"shape mismatch in cfdn_scan: q width D={D} must be divisible by head count H={H}",
                    hnode)
            dh = D // H
            if dh > 64:
                self.error(
                    f"cfdn_scan: per-head dim dh={dh} exceeds the runtime limit 64 (D={D}, H={H})", expr)
            if tuple(theta.shape) != (H, 1):
                self.error(
                    f"shape mismatch in cfdn_scan: theta must be [H={H}, 1], got {shape_str(theta.shape)}", expr)
            if tuple(u.shape) != (H, dh):
                self.error(
                    f"shape mismatch in cfdn_scan: u must be [H={H}, dh={dh}], got {shape_str(u.shape)}", expr)
            res = tensor_type((T, D))
            expr.type = res
            expr.target_kind = "builtin"
            expr.builtin = name
            return res
        # ---- v1.11 primitives: ReBasis online low-rank GDN state ----
        if name in ("gdn_step_rebasis", "gdn_step_rebasis_i8"):
            i8m = (name == "gdn_step_rebasis_i8")
            want = 10 if i8m else 9
            if len(args) != want:
                form = ("q, k, v, wb, wa, Uw, Mw, sc, r, pos" if i8m
                        else "q, k, v, wb, wa, U, M, r, pos")
                self.error(f"'{name}' expects {want} arguments ({form}), got {len(args)}", expr)
            q = self.infer_tensor_arg(args[0], name)
            k = self.infer_tensor_arg(args[1], name)
            v = self.infer_tensor_arg(args[2], name)
            wb = self.infer_tensor_arg(args[3], name)
            wa = self.infer_tensor_arg(args[4], name)
            for ty, nm in ((q, "q"), (k, "k"), (v, "v")):
                if len(ty.shape) != 2:
                    self.error(f"{name} requires rank-2 tensors, got {nm}={ty}", expr)
            if tuple(q.shape) != tuple(k.shape) or tuple(q.shape) != tuple(v.shape):
                self.error(
                    f"shape mismatch in {name}: q/k/v must have identical shapes, got "
                    f"{shape_str(q.shape)}, {shape_str(k.shape)}, {shape_str(v.shape)}", expr)
            if q.shape[0] != 1:
                self.error(
                    f"{name} expects single-token q/k/v of shape [1, D], got {shape_str(q.shape)}", expr)
            D = q.shape[1]
            for ty, nm in ((wb, "wb"), (wa, "wa")):
                if len(ty.shape) != 2:
                    self.error(f"{name} requires gate tensors of shape [1, H], got {nm}={ty}", expr)
                if ty.shape[0] != 1:
                    self.error(
                        f"{name} requires single-token gate tensors [1, H], got {nm}={shape_str(ty.shape)}", expr)
            if tuple(wb.shape) != tuple(wa.shape):
                self.error(
                    f"shape mismatch in {name}: gate tensors wb {shape_str(wb.shape)} and "
                    f"wa {shape_str(wa.shape)} must be identical", expr)
            H = wb.shape[1]
            if H < 1 or D % H != 0:
                self.error(
                    f"shape mismatch in {name}: q width D={D} must be divisible by head count H={H}", expr)
            dh = D // H
            if dh > 64:
                self.error(
                    f"{name}: per-head dim dh={dh} exceeds the runtime limit 64 (D={D}, H={H})", expr)
            r_idx = 8 if i8m else 7
            pos_idx = r_idx + 1
            rnode = args[r_idx]
            if rnode.kind != "IntLit" or rnode.value < 1:
                self.error(
                    f"{name} rank r must be a positive integer literal (1..dh) so the state layout "
                    f"is statically known", rnode)
            self.infer_expr(rnode, expected=I32)
            r = int(rnode.value)
            if r > dh:
                self.error(f"shape mismatch in {name}: rank r={r} exceeds per-head dim dh={dh}", rnode)
            pt = self.infer_expr(args[pos_idx], expected=I32)
            if pt != I32:
                if not self.coerce_literal(args[pos_idx], I32):
                    self.error(f"{name} pos must be i32, got {pt}", args[pos_idx])
            if i8m:
                Uw = self.infer_tensor_arg(args[5], name)
                Mw = self.infer_tensor_arg(args[6], name)
                sc = self.infer_tensor_arg(args[7], name)
                WU = (dh * r + 3) // 4
                WM = (r * dh + 3) // 4
                if len(Uw.shape) != 2 or tuple(Uw.shape) != (H, WU):
                    self.error(
                        f"shape mismatch in {name}: Uw must be [H={H}, ceil(dh*r/4)={WU}] "
                        f"(dh={dh}, r={r}), got {shape_str(Uw.shape) if len(Uw.shape) == 2 else Uw}", expr)
                if len(Mw.shape) != 2 or tuple(Mw.shape) != (H, WM):
                    self.error(
                        f"shape mismatch in {name}: Mw must be [H={H}, ceil(r*dh/4)={WM}] "
                        f"(dh={dh}, r={r}), got {shape_str(Mw.shape) if len(Mw.shape) == 2 else Mw}", expr)
                if len(sc.shape) != 2 or tuple(sc.shape) != (H, 1):
                    self.error(
                        f"shape mismatch in {name}: sc must be [H={H}, 1] (one f32 word per head: "
                        f"low16 f16 U scale, high16 f16 M scale), got "
                        f"{shape_str(sc.shape) if len(sc.shape) == 2 else sc}", expr)
            else:
                U = self.infer_tensor_arg(args[5], name)
                M = self.infer_tensor_arg(args[6], name)
                if len(U.shape) != 2 or tuple(U.shape) != (H, dh * r):
                    self.error(
                        f"shape mismatch in {name}: U must be [H={H}, dh*r={dh * r}] (dh={dh}, r={r}), "
                        f"got {shape_str(U.shape) if len(U.shape) == 2 else U}", expr)
                if len(M.shape) != 2 or tuple(M.shape) != (H, r * dh):
                    self.error(
                        f"shape mismatch in {name}: M must be [H={H}, r*dh={r * dh}] (dh={dh}, r={r}), "
                        f"got {shape_str(M.shape) if len(M.shape) == 2 else M}", expr)
            res = tensor_type((1, D))
            expr.type = res
            expr.target_kind = "builtin"
            expr.builtin = name
            return res
        if name == "gdn_scan_i8" or name == "gdn_final_state":
            i8s = (name == "gdn_scan_i8")
            want = 7 if i8s else 5
            if len(args) != want:
                form = ("q, k, v, wb, wa, Sw, sc" if i8s else "q, k, v, wb, wa")
                self.error(f"'{name}' expects {want} arguments ({form}), got {len(args)}", expr)
            q = self.infer_tensor_arg(args[0], name)
            k = self.infer_tensor_arg(args[1], name)
            v = self.infer_tensor_arg(args[2], name)
            wb = self.infer_tensor_arg(args[3], name)
            wa = self.infer_tensor_arg(args[4], name)
            for ty, nm in ((q, "q"), (k, "k"), (v, "v")):
                if len(ty.shape) != 2:
                    self.error(f"{name} requires rank-2 tensors, got {nm}={ty}", expr)
            if tuple(q.shape) != tuple(k.shape) or tuple(q.shape) != tuple(v.shape):
                self.error(
                    f"shape mismatch in {name}: q/k/v must have identical shapes, got "
                    f"{shape_str(q.shape)}, {shape_str(k.shape)}, {shape_str(v.shape)}", expr)
            T, D = q.shape
            if T < 1:
                self.error(f"{name} requires a non-empty sequence (T >= 1)", expr)
            for ty, nm in ((wb, "wb"), (wa, "wa")):
                if len(ty.shape) != 2:
                    self.error(f"{name} requires rank-2 gate tensors [T, H], got {nm}={ty}", expr)
                if ty.shape[0] != T:
                    self.error(
                        f"shape mismatch in {name}: gate {nm} {shape_str(ty.shape)} must have the same "
                        f"row count T={T} as q {shape_str(q.shape)}", expr)
            if tuple(wb.shape) != tuple(wa.shape):
                self.error(
                    f"shape mismatch in {name}: gate tensors wb {shape_str(wb.shape)} and "
                    f"wa {shape_str(wa.shape)} must be identical", expr)
            H = wb.shape[1]
            if H < 1 or D % H != 0:
                self.error(
                    f"shape mismatch in {name}: q width D={D} must be divisible by head count H={H}", expr)
            dh = D // H
            if dh > 64:
                self.error(
                    f"{name}: per-head dim dh={dh} exceeds the runtime limit 64 (D={D}, H={H})", expr)
            if i8s:
                Sw = self.infer_tensor_arg(args[5], name)
                sc = self.infer_tensor_arg(args[6], name)
                W = (dh * dh + 3) // 4
                if len(Sw.shape) != 2 or tuple(Sw.shape) != (H, W):
                    self.error(
                        f"shape mismatch in {name}: Sw must be [H={H}, ceil(dh*dh/4)={W}] (dh={dh}), got "
                        f"{shape_str(Sw.shape) if len(Sw.shape) == 2 else Sw}", expr)
                if len(sc.shape) != 2 or tuple(sc.shape) != (H, 1):
                    self.error(
                        f"shape mismatch in {name}: sc must be [H={H}, 1] (one f32 word per head: "
                        f"low16 f16 scale), got {shape_str(sc.shape) if len(sc.shape) == 2 else sc}", expr)
                res = tensor_type((T, D))
            else:
                res = tensor_type((H, dh * dh))
            expr.type = res
            expr.target_kind = "builtin"
            expr.builtin = name
            return res
        if name == "gdn_rebasis_i8_unpack":
            if len(args) != 5:
                self.error(
                    f"'gdn_rebasis_i8_unpack' expects 5 arguments (Uw, Mw, sc, r, dh), got {len(args)}", expr)
            Uw = self.infer_tensor_arg(args[0], name)
            Mw = self.infer_tensor_arg(args[1], name)
            sc = self.infer_tensor_arg(args[2], name)
            rnode = args[3]
            if rnode.kind != "IntLit" or rnode.value < 1:
                self.error(f"{name} rank r must be a positive integer literal (1..dh)", rnode)
            self.infer_expr(rnode, expected=I32)
            r = int(rnode.value)
            dnode = args[4]
            if dnode.kind != "IntLit" or dnode.value < 1:
                self.error(f"{name} dh must be a positive integer literal (1..64)", dnode)
            self.infer_expr(dnode, expected=I32)
            dh = int(dnode.value)
            if dh > 64:
                self.error(f"{name}: dh={dh} exceeds the runtime limit 64", dnode)
            if r > dh:
                self.error(f"shape mismatch in {name}: rank r={r} exceeds dh={dh}", rnode)
            if len(Uw.shape) != 2:
                self.error(f"{name} requires rank-2 tensors, got Uw={Uw}", expr)
            H = Uw.shape[0]
            WU = (dh * r + 3) // 4
            if tuple(Uw.shape) != (H, WU):
                self.error(
                    f"shape mismatch in {name}: Uw must be [H={H}, ceil(dh*r/4)={WU}] (dh={dh}, r={r}), "
                    f"got {shape_str(Uw.shape)}", expr)
            if len(Mw.shape) != 2 or tuple(Mw.shape) != (H, WU):
                self.error(
                    f"shape mismatch in {name}: Mw must be [H={H}, ceil(r*dh/4)={WU}] (dh={dh}, r={r}), "
                    f"got {shape_str(Mw.shape) if len(Mw.shape) == 2 else Mw}", expr)
            if len(sc.shape) != 2 or tuple(sc.shape) != (H, 1):
                self.error(
                    f"shape mismatch in {name}: sc must be [H={H}, 1], got "
                    f"{shape_str(sc.shape) if len(sc.shape) == 2 else sc}", expr)
            res = tensor_type((H, dh * r + r * dh))
            expr.type = res
            expr.target_kind = "builtin"
            expr.builtin = name
            return res
        if name == "gdn_dense_i8_unpack":
            if len(args) != 3:
                self.error(
                    f"'gdn_dense_i8_unpack' expects 3 arguments (Sw, sc, dh), got {len(args)}", expr)
            Sw = self.infer_tensor_arg(args[0], name)
            sc = self.infer_tensor_arg(args[1], name)
            dnode = args[2]
            if dnode.kind != "IntLit" or dnode.value < 1:
                self.error(f"{name} dh must be a positive integer literal (1..64)", dnode)
            self.infer_expr(dnode, expected=I32)
            dh = int(dnode.value)
            if dh > 64:
                self.error(f"{name}: dh={dh} exceeds the runtime limit 64", dnode)
            if len(Sw.shape) != 2:
                self.error(f"{name} requires rank-2 tensors, got Sw={Sw}", expr)
            H = Sw.shape[0]
            W = (dh * dh + 3) // 4
            if tuple(Sw.shape) != (H, W):
                self.error(
                    f"shape mismatch in {name}: Sw must be [H={H}, ceil(dh*dh/4)={W}] (dh={dh}), got "
                    f"{shape_str(Sw.shape)}", expr)
            if len(sc.shape) != 2 or tuple(sc.shape) != (H, 1):
                self.error(
                    f"shape mismatch in {name}: sc must be [H={H}, 1], got "
                    f"{shape_str(sc.shape) if len(sc.shape) == 2 else sc}", expr)
            res = tensor_type((H, dh * dh))
            expr.type = res
            expr.target_kind = "builtin"
            expr.builtin = name
            return res
        # ---- v1.12 primitives: per-head hybrid GDN (dense_i8 + ReBasis i8) ----
        if name == "gdn_step_hybrid_i8":
            if len(args) not in (9, 10):
                self.error(
                    "'gdn_step_hybrid_i8' expects 9 arguments (q, k, v, wb, wa, Hst, modes, r, pos) "
                    "or 10 with the Orbit guard min_rank, got "
                    f"{len(args)}", expr)
            q = self.infer_tensor_arg(args[0], name)
            k = self.infer_tensor_arg(args[1], name)
            v = self.infer_tensor_arg(args[2], name)
            wb = self.infer_tensor_arg(args[3], name)
            wa = self.infer_tensor_arg(args[4], name)
            Hst = self.infer_tensor_arg(args[5], name)
            for ty, nm in ((q, "q"), (k, "k"), (v, "v")):
                if len(ty.shape) != 2:
                    self.error(f"{name} requires rank-2 tensors, got {nm}={ty}", expr)
            if tuple(q.shape) != tuple(k.shape) or tuple(q.shape) != tuple(v.shape):
                self.error(
                    f"shape mismatch in {name}: q/k/v must have identical shapes, got "
                    f"{shape_str(q.shape)}, {shape_str(k.shape)}, {shape_str(v.shape)}", expr)
            if q.shape[0] != 1:
                self.error(
                    f"{name} expects single-token q/k/v of shape [1, D], got {shape_str(q.shape)}", expr)
            D = q.shape[1]
            for ty, nm in ((wb, "wb"), (wa, "wa")):
                if len(ty.shape) != 2 or ty.shape[0] != 1:
                    self.error(
                        f"{name} requires single-token gate tensors [1, H], got {nm}={ty}", expr)
            if tuple(wb.shape) != tuple(wa.shape):
                self.error(
                    f"shape mismatch in {name}: gate tensors wb {shape_str(wb.shape)} and "
                    f"wa {shape_str(wa.shape)} must be identical", expr)
            H = wb.shape[1]
            if H < 1 or D % H != 0:
                self.error(
                    f"shape mismatch in {name}: q width D={D} must be divisible by head count H={H}", expr)
            if H > 16:
                self.error(
                    f"{name}: H={H} exceeds 16 heads (2-bit mode field per head in one i32 literal)", expr)
            dh = D // H
            if dh > 64:
                self.error(
                    f"{name}: per-head dim dh={dh} exceeds the runtime limit 64 (D={D}, H={H})", expr)
            mnode = args[6]
            if mnode.kind != "IntLit" or mnode.value < 0:
                self.error(
                    f"{name} modes must be a non-negative integer literal (2 bits per head: "
                    "0=dense_i8, 1=rebasis rank r, 2=rebasis rank r/2)", mnode)
            self.infer_expr(mnode, expected=I32)
            modes = int(mnode.value)
            if modes >= (1 << (2 * H)):
                self.error(
                    f"{name}: modes={modes} has bits above head H={H} (2 bits per head)", mnode)
            rnode = args[7]
            if rnode.kind != "IntLit" or rnode.value < 1:
                self.error(
                    f"{name} rank r must be a positive integer literal (1..dh)", rnode)
            self.infer_expr(rnode, expected=I32)
            r = int(rnode.value)
            if r > 64:
                self.error(f"{name}: rank r={r} exceeds the runtime limit 64", rnode)
            min_rank = 0
            if len(args) == 10:
                krnode = args[9]
                if krnode.kind != "IntLit" or krnode.value < 0:
                    self.error(
                        f"{name} min_rank (Orbit r >= d-1 guard) must be a non-negative integer "
                        "literal (0 = off; e.g. tracked non-commutative group dim d-1)", krnode)
                self.infer_expr(krnode, expected=I32)
                min_rank = int(krnode.value)
                if min_rank > 64:
                    self.error(f"{name}: min_rank={min_rank} exceeds the runtime limit 64", krnode)
            eff_modes = hybrid_effective_modes(modes, H, r, min_rank)
            Wt = 0
            n_dense = n_reb = 0
            for h in range(H):
                md = (modes >> (2 * h)) & 3
                if md == 3:
                    self.error(
                        f"{name}: head {h} mode 3 is invalid (2 bits per head: 0=dense_i8, "
                        "1=rebasis rank r, 2=rebasis rank r/2)", mnode)
                if md == 1 and r > dh:
                    self.error(
                        f"shape mismatch in {name}: rank r={r} exceeds per-head dim dh={dh} "
                        f"(head {h} is rebasis mode 1)", rnode)
                if md == 2 and (r < 2 or (r & 1) or (r // 2) > dh):
                    self.error(
                        f"shape mismatch in {name}: head {h} mode 2 needs even r >= 2 with "
                        f"r/2 <= dh={dh}, got r={r}", rnode)
                emd = (eff_modes >> (2 * h)) & 3
                if emd == 0:
                    Wt += (dh * dh + 3) // 4 + 1
                    n_dense += 1
                elif emd == 1:
                    Wt += (dh * r + 3) // 4 + (r * dh + 3) // 4 + 1
                    n_reb += 1
                else:
                    rr = r // 2
                    Wt += (dh * rr + 3) // 4 + (rr * dh + 3) // 4 + 1
                    n_reb += 1
            guard_txt = "" if min_rank <= 0 else f", min_rank={min_rank} -> effective modes={eff_modes}"
            if len(Hst.shape) != 2 or tuple(Hst.shape) != (1, Wt):
                self.error(
                    f"shape mismatch in {name}: Hst must be [1, Wt={Wt}] (H={H}, dh={dh}, "
                    f"modes={modes}{guard_txt}, r={r}: {n_dense} dense_i8 + {n_reb} rebasis heads), "
                    f"got {shape_str(Hst.shape) if len(Hst.shape) == 2 else Hst}", expr)
            pt = self.infer_expr(args[8], expected=I32)
            if pt != I32:
                if not self.coerce_literal(args[8], I32):
                    self.error(f"{name} pos must be i32, got {pt}", args[8])
            res = tensor_type((1, D))
            expr.type = res
            expr.target_kind = "builtin"
            expr.builtin = name
            return res
        if name == "gdn_hybrid_i8_dense":
            if len(args) not in (5, 6):
                self.error(
                    "'gdn_hybrid_i8_dense' expects 5 arguments (Hst, modes, r, dh, H) or 6 with "
                    f"the Orbit guard min_rank, got {len(args)}", expr)
            Hst = self.infer_tensor_arg(args[0], name)
            mnode, rnode, dnode, hnode = args[1], args[2], args[3], args[4]
            for node, nm in ((mnode, "modes"), (rnode, "r"), (dnode, "dh"), (hnode, "H")):
                if node.kind != "IntLit" or node.value < 0:
                    self.error(f"{name} {nm} must be a non-negative integer literal", node)
                self.infer_expr(node, expected=I32)
            modes = int(mnode.value)
            r = int(rnode.value)
            dh = int(dnode.value)
            H = int(hnode.value)
            if H < 1 or H > 16:
                self.error(f"{name}: H={H} out of range (1..16)", hnode)
            if dh < 1 or dh > 64:
                self.error(f"{name}: dh={dh} exceeds the runtime limit 64", dnode)
            if r < 1 or r > 64:
                self.error(f"{name}: rank r={r} out of range (1..64)", rnode)
            if modes >= (1 << (2 * H)):
                self.error(f"{name}: modes={modes} has bits above head H={H}", mnode)
            min_rank = 0
            if len(args) == 6:
                krnode = args[5]
                if krnode.kind != "IntLit" or krnode.value < 0:
                    self.error(
                        f"{name} min_rank (Orbit r >= d-1 guard) must be a non-negative integer "
                        "literal (0 = off)", krnode)
                self.infer_expr(krnode, expected=I32)
                min_rank = int(krnode.value)
                if min_rank > 64:
                    self.error(f"{name}: min_rank={min_rank} exceeds the runtime limit 64", krnode)
            eff_modes = hybrid_effective_modes(modes, H, r, min_rank)
            Wt = 0
            for h in range(H):
                md = (modes >> (2 * h)) & 3
                if md == 3:
                    self.error(f"{name}: head {h} mode 3 is invalid", mnode)
                if md == 1 and r > dh:
                    self.error(f"{name}: rank r={r} exceeds dh={dh}", rnode)
                if md == 2 and (r < 2 or (r & 1) or (r // 2) > dh):
                    self.error(f"{name}: mode 2 head {h} needs even r >= 2 with r/2 <= dh={dh}", rnode)
                emd = (eff_modes >> (2 * h)) & 3
                if emd == 0:
                    Wt += (dh * dh + 3) // 4 + 1
                elif emd == 1:
                    Wt += (dh * r + 3) // 4 + (r * dh + 3) // 4 + 1
                else:
                    rr = r // 2
                    Wt += (dh * rr + 3) // 4 + (rr * dh + 3) // 4 + 1
            guard_txt = "" if min_rank <= 0 else f", min_rank={min_rank} -> effective modes={eff_modes}"
            if len(Hst.shape) != 2 or tuple(Hst.shape) != (1, Wt):
                self.error(
                    f"shape mismatch in {name}: Hst must be [1, Wt={Wt}] (H={H}, dh={dh}, "
                    f"modes={modes}{guard_txt}, r={r}), got "
                    f"{shape_str(Hst.shape) if len(Hst.shape) == 2 else Hst}", expr)
            res = tensor_type((H, dh * dh))
            expr.type = res
            expr.target_kind = "builtin"
            expr.builtin = name
            return res
        if name == "gdn_hybrid_select_mode":
            if len(args) != 4:
                self.error(
                    "'gdn_hybrid_select_mode' expects 4 arguments (modes, H, r, min_rank), got "
                    f"{len(args)}", expr)
            for i, nm in enumerate(("modes", "H", "r", "min_rank")):
                t = self.infer_expr(args[i], expected=I32)
                if t != I32 and not self.coerce_literal(args[i], I32):
                    self.error(f"gdn_hybrid_select_mode {nm} must be i32, got {t}", args[i])
            expr.type = I32
            expr.target_kind = "builtin"
            expr.builtin = name
            return I32
        if name == "gdn_hybrid_i8_from_dense":
            if len(args) != 5:
                self.error(
                    "'gdn_hybrid_i8_from_dense' expects 5 arguments (dense state, modes, r, dh, H), "
                    f"got {len(args)}", expr)
            Sd = self.infer_tensor_arg(args[0], name)
            mnode, rnode, dnode, hnode = args[1], args[2], args[3], args[4]
            for node, nm in ((mnode, "modes"), (rnode, "r"), (dnode, "dh"), (hnode, "H")):
                if node.kind != "IntLit" or node.value < 0:
                    self.error(f"{name} {nm} must be a non-negative integer literal", node)
                self.infer_expr(node, expected=I32)
            modes = int(mnode.value)
            r = int(rnode.value)
            dh = int(dnode.value)
            H = int(hnode.value)
            if H < 1 or H > 16:
                self.error(f"{name}: H={H} out of range (1..16)", hnode)
            if dh < 1 or dh > 64:
                self.error(f"{name}: dh={dh} exceeds the runtime limit 64", dnode)
            if r < 1 or r > 64:
                self.error(f"{name}: rank r={r} out of range (1..64)", rnode)
            if modes >= (1 << (2 * H)):
                self.error(f"{name}: modes={modes} has bits above head H={H}", mnode)
            Wt = 0
            for h in range(H):
                md = (modes >> (2 * h)) & 3
                if md == 3:
                    self.error(f"{name}: head {h} mode 3 is invalid", mnode)
                if md == 0:
                    Wt += (dh * dh + 3) // 4 + 1
                elif md == 1:
                    if r > dh:
                        self.error(f"{name}: rank r={r} exceeds dh={dh}", rnode)
                    Wt += (dh * r + 3) // 4 + (r * dh + 3) // 4 + 1
                else:
                    if r < 2 or (r & 1) or (r // 2) > dh:
                        self.error(f"{name}: mode 2 head {h} needs even r >= 2 with r/2 <= dh={dh}", rnode)
                    rr = r // 2
                    Wt += (dh * rr + 3) // 4 + (rr * dh + 3) // 4 + 1
            if len(Sd.shape) != 2 or tuple(Sd.shape) != (H, dh * dh):
                self.error(
                    f"shape mismatch in {name}: dense state must be [H={H}, dh*dh={dh * dh}] "
                    f"(dh={dh}), got "
                    f"{shape_str(Sd.shape) if len(Sd.shape) == 2 else Sd}", expr)
            res = tensor_type((1, Wt))
            expr.type = res
            expr.target_kind = "builtin"
            expr.builtin = name
            return res
        if name == "gram_cos_loss":
            self.expect_args(expr, 2, name)
            s = self.infer_tensor_arg(args[0], "gram_cos_loss")
            t = self.infer_tensor_arg(args[1], "gram_cos_loss")
            if len(s.shape) != 2 or len(t.shape) != 2:
                self.error(f"gram_cos_loss requires rank-2 tensors, got {s} and {t}", expr)
            if s.shape[0] != t.shape[0]:
                self.error(
                    "shape mismatch in gram_cos_loss: student "
                    f"{shape_str(s.shape)} and teacher {shape_str(t.shape)} must have the same number of rows", expr)
            res = tensor_type((1,))
            expr.type = res
            expr.target_kind = "builtin"
            expr.builtin = name
            return res
        # ---- v0.9 / v1.1 primitives: causal + GQA flash attention ----
        if name == "flash_attn_rope":
            if len(args) not in (3, 4, 5, 6, 7):
                self.error(
                    "'flash_attn_rope' expects 3 to 7 arguments "
                    "(q, k, v [, period [, scale [, causal [, hq]]]]), got "
                    f"{len(args)}", expr)
            q = self.infer_tensor_arg(args[0], "flash_attn_rope")
            k = self.infer_tensor_arg(args[1], "flash_attn_rope")
            v = self.infer_tensor_arg(args[2], "flash_attn_rope")
            for ty, nm in ((q, "q"), (k, "k"), (v, "v")):
                if len(ty.shape) != 2:
                    self.error(f"flash_attn_rope requires rank-2 tensors, got {nm}={ty}", expr)
            T, DQ = q.shape
            if k.shape[0] != T or v.shape[0] != T:
                self.error(
                    "shape mismatch in flash_attn_rope: q/k/v must have the same row count T, got "
                    f"{shape_str(q.shape)}, {shape_str(k.shape)}, {shape_str(v.shape)}", expr)
            if k.shape[1] != v.shape[1]:
                self.error(
                    "shape mismatch in flash_attn_rope: k and v must have identical shapes, got "
                    f"{shape_str(k.shape)} and {shape_str(v.shape)}", expr)
            if len(args) >= 4:
                pt = self.infer_expr(args[3], expected=I32)
                if pt != I32:
                    if not self.coerce_literal(args[3], I32):
                        self.error(f"flash_attn_rope period must be i32, got {pt}", args[3])
            if len(args) >= 5:
                st = self.infer_expr(args[4], expected=F32)
                if not st.is_float():
                    if not self.coerce_literal(args[4], F32):
                        self.error(f"flash_attn_rope scale must be f32, got {st}", args[4])
            if len(args) >= 6:
                ct = self.infer_expr(args[5], expected=I32)
                if ct != I32:
                    if not self.coerce_literal(args[5], I32):
                        self.error(f"flash_attn_rope causal flag must be i32 (0/1), got {ct}", args[5])
            hq = 1
            if len(args) == 7:
                if args[6].kind != "IntLit" or args[6].value < 1:
                    self.error(
                        "flash_attn_rope hq (query head count) must be a positive integer literal "
                        "so the head layout is statically known", args[6])
                self.infer_expr(args[6], expected=I32)
                hq = args[6].value
            if hq == 1:
                if tuple(q.shape) != tuple(k.shape) or tuple(q.shape) != tuple(v.shape):
                    self.error(
                        "shape mismatch in flash_attn_rope: q/k/v must have identical shapes when hq=1, got "
                        f"{shape_str(q.shape)}, {shape_str(k.shape)}, {shape_str(v.shape)}", expr)
                dh = DQ
            else:
                if DQ % hq != 0:
                    self.error(
                        f"shape mismatch in flash_attn_rope: query width {DQ} is not divisible by "
                        f"head count hq={hq}", expr)
                dh = DQ // hq
                if k.shape[1] % dh != 0:
                    self.error(
                        f"shape mismatch in flash_attn_rope: k/v width {k.shape[1]} is not divisible by "
                        f"head dim dh={dh} (query width {DQ} / hq {hq})", expr)
                hkv = k.shape[1] // dh
                if hq % hkv != 0:
                    self.error(
                        f"shape mismatch in flash_attn_rope: query heads hq={hq} must be a multiple of "
                        f"kv heads hkv={hkv} (GQA grouping dh={dh})", expr)
            if dh % 2 != 0:
                self.error(f"flash_attn_rope requires an even head dimension (for RoPE), got head dim={dh} in {q}", expr)
            expr.type = q
            expr.target_kind = "builtin"
            expr.builtin = name
            expr.a_type, expr.b_type, expr.c_type = q, k, v
            return q
        if name == "flash_attn_decode":
            if len(args) not in (6, 7, 8, 9):
                self.error(
                    "'flash_attn_decode' expects 6 to 9 arguments "
                    "(q, k, v, kcache, vcache, pos [, period [, scale [, hq]]]), got "
                    f"{len(args)}", expr)
            q = self.infer_tensor_arg(args[0], "flash_attn_decode")
            k = self.infer_tensor_arg(args[1], "flash_attn_decode")
            v = self.infer_tensor_arg(args[2], "flash_attn_decode")
            kc = self.infer_tensor_arg(args[3], "flash_attn_decode")
            vc = self.infer_tensor_arg(args[4], "flash_attn_decode")
            for ty, nm in ((q, "q"), (k, "k"), (v, "v"), (kc, "kcache"), (vc, "vcache")):
                if len(ty.shape) != 2:
                    self.error(f"flash_attn_decode requires rank-2 tensors, got {nm}={ty}", expr)
            if q.shape[0] != 1 or k.shape[0] != 1 or v.shape[0] != 1:
                self.error(
                    "flash_attn_decode expects single-token q/k/v of shape [1, D], got "
                    f"q {shape_str(q.shape)}, k {shape_str(k.shape)}, v {shape_str(v.shape)}", expr)
            if tuple(k.shape) != tuple(v.shape):
                self.error(
                    "shape mismatch in flash_attn_decode: k and v must be identical, got "
                    f"{shape_str(k.shape)} and {shape_str(v.shape)}", expr)
            if tuple(kc.shape) != tuple(vc.shape):
                self.error(
                    "shape mismatch in flash_attn_decode: kcache and vcache must be identical "
                    f"[CAP, HKV*dh], got {shape_str(kc.shape)} and {shape_str(vc.shape)}", expr)
            if kc.shape[1] != k.shape[1]:
                self.error(
                    f"shape mismatch in flash_attn_decode: cache width {kc.shape[1]} must equal "
                    f"k/v width {k.shape[1]}", expr)
            pos_t = self.infer_expr(args[5], expected=I32)
            if pos_t != I32:
                if not self.coerce_literal(args[5], I32):
                    self.error(f"flash_attn_decode pos must be i32, got {pos_t}", args[5])
            if len(args) >= 7:
                pt = self.infer_expr(args[6], expected=I32)
                if pt != I32:
                    if not self.coerce_literal(args[6], I32):
                        self.error(f"flash_attn_decode period must be i32, got {pt}", args[6])
            if len(args) >= 8:
                st = self.infer_expr(args[7], expected=F32)
                if not st.is_float():
                    if not self.coerce_literal(args[7], F32):
                        self.error(f"flash_attn_decode scale must be f32, got {st}", args[7])
            hq = 1
            if len(args) == 9:
                if args[8].kind != "IntLit" or args[8].value < 1:
                    self.error(
                        "flash_attn_decode hq (query head count) must be a positive integer literal "
                        "so the head layout is statically known", args[8])
                self.infer_expr(args[8], expected=I32)
                hq = args[8].value
            DQ = q.shape[1]
            DKV = k.shape[1]
            if hq == 1:
                if DQ != DKV:
                    self.error(
                        f"shape mismatch in flash_attn_decode: k/v width {DKV} must equal query width "
                        f"{DQ} when hq=1", expr)
                dh = DQ
            else:
                if DQ % hq != 0:
                    self.error(
                        f"shape mismatch in flash_attn_decode: query width {DQ} is not divisible by "
                        f"head count hq={hq}", expr)
                dh = DQ // hq
                if DKV % dh != 0:
                    self.error(
                        f"shape mismatch in flash_attn_decode: k/v width {DKV} is not divisible by "
                        f"head dim dh={dh} (query width {DQ} / hq {hq})", expr)
                hkv = DKV // dh
                if hq % hkv != 0:
                    self.error(
                        f"shape mismatch in flash_attn_decode: query heads hq={hq} must be a multiple "
                        f"of kv heads hkv={hkv} (GQA grouping dh={dh})", expr)
            if dh % 2 != 0:
                self.error(f"flash_attn_decode requires an even head dimension (for RoPE), got head dim={dh} in {q}", expr)
            expr.type = q
            expr.target_kind = "builtin"
            expr.builtin = name
            expr.a_type, expr.b_type, expr.c_type = q, k, v
            return q
        if name == "flash_attn_decode_kaxis":
            if len(args) not in (8, 9, 10, 11, 12, 13, 14):
                self.error(
                    "'flash_attn_decode_kaxis' expects 8 to 14 arguments (q, k, v, kcache, vcache, kaux, kstage, "
                    "pos [, period [, scale [, hq [, k_bits [, v_bits [, key_group]]]]]]), got "
                    f"{len(args)}", expr)
            q = self.infer_tensor_arg(args[0], "flash_attn_decode_kaxis")
            k = self.infer_tensor_arg(args[1], "flash_attn_decode_kaxis")
            v = self.infer_tensor_arg(args[2], "flash_attn_decode_kaxis")
            kc = self.infer_tensor_arg(args[3], "flash_attn_decode_kaxis")
            vc = self.infer_tensor_arg(args[4], "flash_attn_decode_kaxis")
            kaux = self.infer_tensor_arg(args[5], "flash_attn_decode_kaxis")
            kst = self.infer_tensor_arg(args[6], "flash_attn_decode_kaxis")
            for ty, nm in ((q, "q"), (k, "k"), (v, "v"), (kc, "kcache"), (vc, "vcache"),
                           (kaux, "kaux"), (kst, "kstage")):
                if len(ty.shape) != 2:
                    self.error(f"flash_attn_decode_kaxis requires rank-2 tensors, got {nm}={ty}", expr)
            if q.shape[0] != 1 or k.shape[0] != 1 or v.shape[0] != 1:
                self.error(
                    "flash_attn_decode_kaxis expects single-token q/k/v of shape [1, D], got "
                    f"q {shape_str(q.shape)}, k {shape_str(k.shape)}, v {shape_str(v.shape)}", expr)
            if tuple(k.shape) != tuple(v.shape):
                self.error(
                    "shape mismatch in flash_attn_decode_kaxis: k and v must be identical, got "
                    f"{shape_str(k.shape)} and {shape_str(v.shape)}", expr)
            if kc.shape[0] != vc.shape[0]:
                self.error(
                    "shape mismatch in flash_attn_decode_kaxis: kcache and vcache must have the same row count "
                    f"CAP, got {shape_str(kc.shape)} and {shape_str(vc.shape)}", expr)
            pos_t = self.infer_expr(args[7], expected=I32)
            if pos_t != I32:
                if not self.coerce_literal(args[7], I32):
                    self.error(f"flash_attn_decode_kaxis pos must be i32, got {pos_t}", args[7])
            if len(args) >= 9:
                pt = self.infer_expr(args[8], expected=I32)
                if pt != I32:
                    if not self.coerce_literal(args[8], I32):
                        self.error(f"flash_attn_decode_kaxis period must be i32, got {pt}", args[8])
            if len(args) >= 10:
                st = self.infer_expr(args[9], expected=F32)
                if not st.is_float():
                    if not self.coerce_literal(args[9], F32):
                        self.error(f"flash_attn_decode_kaxis scale must be f32, got {st}", args[9])
            hq = 1
            if len(args) >= 11:
                if args[10].kind != "IntLit" or args[10].value < 1:
                    self.error(
                        "flash_attn_decode_kaxis hq (query head count) must be a positive integer literal "
                        "so the head layout is statically known", args[10])
                self.infer_expr(args[10], expected=I32)
                hq = args[10].value
            k_bits = 8
            v_bits = 8
            key_group = 0
            for idx, nm in ((11, "k_bits"), (12, "v_bits")):
                if len(args) > idx:
                    if args[idx].kind != "IntLit" or args[idx].value not in (8, 4):
                        self.error(
                            f"flash_attn_decode_kaxis {nm} must be the integer literal 8 or 4 "
                            "(code width), got a non-literal or other value", args[idx])
                    self.infer_expr(args[idx], expected=I32)
                    if nm == "k_bits":
                        k_bits = args[idx].value
                    else:
                        v_bits = args[idx].value
            if len(args) > 13:
                if args[13].kind != "IntLit" or args[13].value < 0:
                    self.error(
                        "flash_attn_decode_kaxis key_group must be a non-negative integer literal "
                        "(0 = naive per-token symmetric keys, g > 0 = grouped per-channel affine keys "
                        "with g tokens per group)", args[13])
                self.infer_expr(args[13], expected=I32)
                key_group = args[13].value
            DQ = q.shape[1]
            DKV = k.shape[1]
            if hq == 1:
                if DQ != DKV:
                    self.error(
                        f"shape mismatch in flash_attn_decode_kaxis: k/v width {DKV} must equal query width "
                        f"{DQ} when hq=1", expr)
                dh = DQ
                hkv = 1
            else:
                if DQ % hq != 0:
                    self.error(
                        f"shape mismatch in flash_attn_decode_kaxis: query width {DQ} is not divisible by "
                        f"head count hq={hq}", expr)
                dh = DQ // hq
                if DKV % dh != 0:
                    self.error(
                        f"shape mismatch in flash_attn_decode_kaxis: k/v width {DKV} is not divisible by "
                        f"head dim dh={dh} (query width {DQ} / hq {hq})", expr)
                hkv = DKV // dh
                if hq % hkv != 0:
                    self.error(
                        f"shape mismatch in flash_attn_decode_kaxis: query heads hq={hq} must be a multiple "
                        f"of kv heads hkv={hkv} (GQA grouping dh={dh})", expr)
            if dh % 2 != 0:
                self.error(
                    f"flash_attn_decode_kaxis requires an even head dimension (for RoPE), got head dim={dh} in {q}",
                    expr)
            if (k_bits == 4 or v_bits == 4) and DKV % 8 != 0:
                self.error(
                    f"flash_attn_decode_kaxis requires k/v width {DKV} divisible by 8 for 4-bit codes",
                    args[11] if len(args) > 11 else expr)
            if (k_bits == 8 or v_bits == 8) and DKV % 4 != 0:
                self.error(
                    f"flash_attn_decode_kaxis requires k/v width {DKV} divisible by 4 (int8 codes are packed "
                    "4 per f32 word)", expr)
            cap = kc.shape[0]
            if key_group > cap:
                self.error(
                    f"flash_attn_decode_kaxis key_group={key_group} exceeds the cache capacity CAP={cap} "
                    f"(kcache {shape_str(kc.shape)})", args[13])
            kw = (DKV * k_bits + 31) // 32
            vw = (DKV * v_bits + 31) // 32
            row_k = kw + (0 if key_group > 0 else hkv)
            row_v = vw + hkv
            if kc.shape[1] != row_k:
                self.error(
                    f"shape mismatch in flash_attn_decode_kaxis: kcache width must be DKV*k_bits/32"
                    f"{'' if key_group > 0 else ' + HKV (per-token key scales)'} = {row_k} "
                    f"(DKV={DKV}, k_bits={k_bits}, hkv={hkv}, key_group={key_group}), got {kc.shape[1]}", expr)
            if vc.shape[1] != row_v:
                self.error(
                    f"shape mismatch in flash_attn_decode_kaxis: vcache width must be DKV*v_bits/32 + HKV = "
                    f"{row_v} (DKV={DKV}, v_bits={v_bits}, hkv={hkv}), got {vc.shape[1]}", expr)
            if key_group > 0:
                groups = (cap + key_group - 1) // key_group
                if kaux.shape[0] < groups or kaux.shape[1] != 2 * hkv * dh:
                    self.error(
                        f"shape mismatch in flash_attn_decode_kaxis: kaux must be "
                        f"[ceil(CAP/key_group)={groups}, 2*HKV*dh={2 * hkv * dh}] for grouped per-channel keys, "
                        f"got {shape_str(kaux.shape)}", expr)
                if kst.shape[0] < key_group or kst.shape[1] != DKV:
                    self.error(
                        f"shape mismatch in flash_attn_decode_kaxis: kstage must be "
                        f"[key_group={key_group}, DKV={DKV}] (the in-flight group's exact keys), "
                        f"got {shape_str(kst.shape)}", expr)
            # output shape
            res = tensor_type((1, DQ))
            expr.type = res
            expr.target_kind = "builtin"
            expr.builtin = name
            expr.a_type = q
            return res
        if name == "flash_attn_decode_gala_pc4":
            if len(args) not in (10, 11, 12, 13, 14):
                self.error(
                    "'flash_attn_decode_gala_pc4' expects 10 to 14 arguments (q, k, v, kcache, vcache, kaux, "
                    "vaux, kstage, vstage, pos [, period [, scale [, hq [, group]]]]]), got "
                    f"{len(args)}", expr)
            q = self.infer_tensor_arg(args[0], "flash_attn_decode_gala_pc4")
            k = self.infer_tensor_arg(args[1], "flash_attn_decode_gala_pc4")
            v = self.infer_tensor_arg(args[2], "flash_attn_decode_gala_pc4")
            kc = self.infer_tensor_arg(args[3], "flash_attn_decode_gala_pc4")
            vc = self.infer_tensor_arg(args[4], "flash_attn_decode_gala_pc4")
            kaux = self.infer_tensor_arg(args[5], "flash_attn_decode_gala_pc4")
            vaux = self.infer_tensor_arg(args[6], "flash_attn_decode_gala_pc4")
            kst = self.infer_tensor_arg(args[7], "flash_attn_decode_gala_pc4")
            vst = self.infer_tensor_arg(args[8], "flash_attn_decode_gala_pc4")
            for ty, nm in ((q, "q"), (k, "k"), (v, "v"), (kc, "kcache"), (vc, "vcache"),
                           (kaux, "kaux"), (vaux, "vaux"), (kst, "kstage"), (vst, "vstage")):
                if len(ty.shape) != 2:
                    self.error(f"flash_attn_decode_gala_pc4 requires rank-2 tensors, got {nm}={ty}", expr)
            if q.shape[0] != 1 or k.shape[0] != 1 or v.shape[0] != 1:
                self.error(
                    "flash_attn_decode_gala_pc4 expects single-token q/k/v of shape [1, D], got "
                    f"q {shape_str(q.shape)}, k {shape_str(k.shape)}, v {shape_str(v.shape)}", expr)
            if tuple(k.shape) != tuple(v.shape):
                self.error(
                    "shape mismatch in flash_attn_decode_gala_pc4: k and v must be identical, got "
                    f"{shape_str(k.shape)} and {shape_str(v.shape)}", expr)
            if kc.shape[0] != vc.shape[0]:
                self.error(
                    "shape mismatch in flash_attn_decode_gala_pc4: kcache and vcache must have the same row "
                    f"count CAP, got {shape_str(kc.shape)} and {shape_str(vc.shape)}", expr)
            pos_t = self.infer_expr(args[9], expected=I32)
            if pos_t != I32:
                if not self.coerce_literal(args[9], I32):
                    self.error(f"flash_attn_decode_gala_pc4 pos must be i32, got {pos_t}", args[9])
            if len(args) >= 11:
                pt = self.infer_expr(args[10], expected=I32)
                if pt != I32:
                    if not self.coerce_literal(args[10], I32):
                        self.error(f"flash_attn_decode_gala_pc4 period must be i32, got {pt}", args[10])
            if len(args) >= 12:
                st = self.infer_expr(args[11], expected=F32)
                if not st.is_float():
                    if not self.coerce_literal(args[11], F32):
                        self.error(f"flash_attn_decode_gala_pc4 scale must be f32, got {st}", args[11])
            hq = 1
            if len(args) >= 13:
                if args[12].kind != "IntLit" or args[12].value < 1:
                    self.error(
                        "flash_attn_decode_gala_pc4 hq (query head count) must be a positive integer literal "
                        "so the head layout is statically known", args[12])
                self.infer_expr(args[12], expected=I32)
                hq = args[12].value
            group = 128
            if len(args) >= 14:
                if args[13].kind != "IntLit" or args[13].value < 1:
                    self.error(
                        "flash_attn_decode_gala_pc4 group (tokens per quantization group) must be a positive "
                        "integer literal", args[13])
                self.infer_expr(args[13], expected=I32)
                group = args[13].value
            DQ = q.shape[1]
            DKV = k.shape[1]
            if hq == 1:
                if DQ != DKV:
                    self.error(
                        f"shape mismatch in flash_attn_decode_gala_pc4: k/v width {DKV} must equal query width "
                        f"{DQ} when hq=1", expr)
                dh = DQ
                hkv = 1
            else:
                if DQ % hq != 0:
                    self.error(
                        f"shape mismatch in flash_attn_decode_gala_pc4: query width {DQ} is not divisible by "
                        f"head count hq={hq}", expr)
                dh = DQ // hq
                if DKV % dh != 0:
                    self.error(
                        f"shape mismatch in flash_attn_decode_gala_pc4: k/v width {DKV} is not divisible by "
                        f"head dim dh={dh} (query width {DQ} / hq {hq})", expr)
                hkv = DKV // dh
                if hq % hkv != 0:
                    self.error(
                        f"shape mismatch in flash_attn_decode_gala_pc4: query heads hq={hq} must be a multiple "
                        f"of kv heads hkv={hkv} (GQA grouping dh={dh})", expr)
            if dh % 2 != 0:
                self.error(
                    f"flash_attn_decode_gala_pc4 requires an even head dimension (for RoPE), got head dim={dh} in {q}",
                    expr)
            if DKV % 8 != 0:
                self.error(
                    f"flash_attn_decode_gala_pc4 requires k/v width {DKV} divisible by 8 "
                    "(4-bit codes are packed 2 per byte, 8 bytes per f32 row word group)", expr)
            cap = kc.shape[0]
            if group > cap:
                self.error(
                    f"flash_attn_decode_gala_pc4 group={group} exceeds the cache capacity CAP={cap} "
                    f"(kcache {shape_str(kc.shape)})", args[13] if len(args) >= 14 else expr)
            row_w = DKV // 8
            if kc.shape[1] != row_w:
                self.error(
                    f"shape mismatch in flash_attn_decode_gala_pc4: kcache width must be DKV/8 = {row_w} "
                    f"f32 words (DKV={DKV} nibbles, 2 per byte), got {kc.shape[1]}", expr)
            if vc.shape[1] != row_w:
                self.error(
                    f"shape mismatch in flash_attn_decode_gala_pc4: vcache width must be DKV/8 = {row_w} "
                    f"f32 words (DKV={DKV} nibbles, 2 per byte), got {vc.shape[1]}", expr)
            groups = (cap + group - 1) // group
            if kaux.shape[0] < groups or kaux.shape[1] != DKV:
                self.error(
                    f"shape mismatch in flash_attn_decode_gala_pc4: kaux must be "
                    f"[ceil(CAP/group)={groups}, DKV={DKV}] (one f32 word per (channel, group): "
                    f"low16 f16 scale, high16 f16 zero), got {shape_str(kaux.shape)}", expr)
            if vaux.shape[0] < groups or vaux.shape[1] != DKV:
                self.error(
                    f"shape mismatch in flash_attn_decode_gala_pc4: vaux must be "
                    f"[ceil(CAP/group)={groups}, DKV={DKV}], got {shape_str(vaux.shape)}", expr)
            if kst.shape[0] < group or kst.shape[1] != DKV:
                self.error(
                    f"shape mismatch in flash_attn_decode_gala_pc4: kstage must be [group={group}, "
                    f"DKV={DKV}] (exact in-flight group rows), got {shape_str(kst.shape)}", expr)
            if vst.shape[0] < group or vst.shape[1] != DKV:
                self.error(
                    f"shape mismatch in flash_attn_decode_gala_pc4: vstage must be [group={group}, "
                    f"DKV={DKV}], got {shape_str(vst.shape)}", expr)
            res = tensor_type((1, DQ))
            expr.type = res
            expr.target_kind = "builtin"
            expr.builtin = name
            expr.a_type = q
            return res
        if name == "flash_attn_decode_kvarn":
            if len(args) not in (10, 11, 12, 13, 14, 15, 16, 17):
                self.error(
                    "'flash_attn_decode_kvarn' expects 10 to 17 arguments (q, k, v, kcache, vcache, kaux, "
                    "vaux, kstage, vstage, pos [, period [, scale [, hq [, tile [, k_bits [, v_bits "
                    "[, rotate]]]]]]]]), got "
                    f"{len(args)}", expr)
            q = self.infer_tensor_arg(args[0], "flash_attn_decode_kvarn")
            k = self.infer_tensor_arg(args[1], "flash_attn_decode_kvarn")
            v = self.infer_tensor_arg(args[2], "flash_attn_decode_kvarn")
            kc = self.infer_tensor_arg(args[3], "flash_attn_decode_kvarn")
            vc = self.infer_tensor_arg(args[4], "flash_attn_decode_kvarn")
            kaux = self.infer_tensor_arg(args[5], "flash_attn_decode_kvarn")
            vaux = self.infer_tensor_arg(args[6], "flash_attn_decode_kvarn")
            kst = self.infer_tensor_arg(args[7], "flash_attn_decode_kvarn")
            vst = self.infer_tensor_arg(args[8], "flash_attn_decode_kvarn")
            for ty, nm in ((q, "q"), (k, "k"), (v, "v"), (kc, "kcache"), (vc, "vcache"),
                           (kaux, "kaux"), (vaux, "vaux"), (kst, "kstage"), (vst, "vstage")):
                if len(ty.shape) != 2:
                    self.error(f"flash_attn_decode_kvarn requires rank-2 tensors, got {nm}={ty}", expr)
            if q.shape[0] != 1 or k.shape[0] != 1 or v.shape[0] != 1:
                self.error(
                    "flash_attn_decode_kvarn expects single-token q/k/v of shape [1, D], got "
                    f"q {shape_str(q.shape)}, k {shape_str(k.shape)}, v {shape_str(v.shape)}", expr)
            if tuple(k.shape) != tuple(v.shape):
                self.error(
                    "shape mismatch in flash_attn_decode_kvarn: k and v must be identical, got "
                    f"{shape_str(k.shape)} and {shape_str(v.shape)}", expr)
            if kc.shape[0] != vc.shape[0]:
                self.error(
                    "shape mismatch in flash_attn_decode_kvarn: kcache and vcache must have the same row "
                    f"count CAP, got {shape_str(kc.shape)} and {shape_str(vc.shape)}", expr)
            pos_t = self.infer_expr(args[9], expected=I32)
            if pos_t != I32:
                if not self.coerce_literal(args[9], I32):
                    self.error(f"flash_attn_decode_kvarn pos must be i32, got {pos_t}", args[9])
            if len(args) >= 11:
                pt = self.infer_expr(args[10], expected=I32)
                if pt != I32:
                    if not self.coerce_literal(args[10], I32):
                        self.error(f"flash_attn_decode_kvarn period must be i32, got {pt}", args[10])
            if len(args) >= 12:
                st = self.infer_expr(args[11], expected=F32)
                if not st.is_float():
                    if not self.coerce_literal(args[11], F32):
                        self.error(f"flash_attn_decode_kvarn scale must be f32, got {st}", args[11])
            hq = 1
            if len(args) >= 13:
                if args[12].kind != "IntLit" or args[12].value < 1:
                    self.error(
                        "flash_attn_decode_kvarn hq (query head count) must be a positive integer literal "
                        "so the head layout is statically known", args[12])
                self.infer_expr(args[12], expected=I32)
                hq = args[12].value
            tile = 128
            if len(args) >= 14:
                if args[13].kind != "IntLit" or args[13].value < 1:
                    self.error(
                        "flash_attn_decode_kvarn tile (tokens per variance-normalized tile) must be a "
                        "positive integer literal", args[13])
                self.infer_expr(args[13], expected=I32)
                tile = args[13].value
            k_bits = 4
            if len(args) >= 15:
                if args[14].kind != "IntLit" or args[14].value not in (2, 4, 8):
                    self.error(
                        "flash_attn_decode_kvarn k_bits must be the integer literal 2, 4 or 8", args[14])
                self.infer_expr(args[14], expected=I32)
                k_bits = args[14].value
            v_bits = 2
            if len(args) >= 16:
                if args[15].kind != "IntLit" or args[15].value not in (2, 4, 8):
                    self.error(
                        "flash_attn_decode_kvarn v_bits must be the integer literal 2, 4 or 8", args[15])
                self.infer_expr(args[15], expected=I32)
                v_bits = args[15].value
            rotate = 1
            if len(args) >= 17:
                if args[16].kind != "IntLit" or args[16].value not in (0, 1):
                    self.error(
                        "flash_attn_decode_kvarn rotate (Hadamard channel rotation, 1 = on, 0 = off) must be "
                        "the integer literal 0 or 1", args[16])
                self.infer_expr(args[16], expected=I32)
                rotate = args[16].value
            DQ = q.shape[1]
            DKV = k.shape[1]
            if hq == 1:
                if DQ != DKV:
                    self.error(
                        f"shape mismatch in flash_attn_decode_kvarn: k/v width {DKV} must equal query width "
                        f"{DQ} when hq=1", expr)
                dh = DQ
                hkv = 1
            else:
                if DQ % hq != 0:
                    self.error(
                        f"shape mismatch in flash_attn_decode_kvarn: query width {DQ} is not divisible by "
                        f"head count hq={hq}", expr)
                dh = DQ // hq
                if DKV % dh != 0:
                    self.error(
                        f"shape mismatch in flash_attn_decode_kvarn: k/v width {DKV} is not divisible by "
                        f"head dim dh={dh} (query width {DQ} / hq {hq})", expr)
                hkv = DKV // dh
                if hq % hkv != 0:
                    self.error(
                        f"shape mismatch in flash_attn_decode_kvarn: query heads hq={hq} must be a multiple "
                        f"of kv heads hkv={hkv} (GQA grouping dh={dh})", expr)
            if dh % 2 != 0:
                self.error(
                    f"flash_attn_decode_kvarn requires an even head dimension (for RoPE), got head dim={dh} in {q}",
                    expr)
            if (dh * k_bits) % 8 != 0 or (DKV * k_bits) % 32 != 0:
                self.error(
                    f"flash_attn_decode_kvarn k_bits={k_bits} requires dh*k_bits={dh * k_bits} divisible by 8 "
                    f"and DKV*k_bits={DKV * k_bits} divisible by 32 (f32 word packing)", expr)
            if (dh * v_bits) % 8 != 0 or (DKV * v_bits) % 32 != 0:
                self.error(
                    f"flash_attn_decode_kvarn v_bits={v_bits} requires dh*v_bits={dh * v_bits} divisible by 8 "
                    f"and DKV*v_bits={DKV * v_bits} divisible by 32 (f32 word packing)", expr)
            cap = kc.shape[0]
            if tile > cap:
                self.error(
                    f"flash_attn_decode_kvarn tile={tile} exceeds the cache capacity CAP={cap} "
                    f"(kcache {shape_str(kc.shape)})", args[13] if len(args) >= 14 else expr)
            rwk = DKV * k_bits // 32
            rwv = DKV * v_bits // 32
            if kc.shape[1] != rwk:
                self.error(
                    f"shape mismatch in flash_attn_decode_kvarn: kcache width must be DKV*k_bits/32 = {rwk} "
                    f"f32 words (DKV={DKV}, k_bits={k_bits}), got {kc.shape[1]}", expr)
            if vc.shape[1] != rwv:
                self.error(
                    f"shape mismatch in flash_attn_decode_kvarn: vcache width must be DKV*v_bits/32 = {rwv} "
                    f"f32 words (DKV={DKV}, v_bits={v_bits}), got {vc.shape[1]}", expr)
            groups = (cap + tile - 1) // tile
            nkrw = (tile + 1) // 2
            nvcw = (dh + 1) // 2
            rka = hkv * (dh + nkrw)
            rva = hkv * (tile + nvcw)
            if kaux.shape[0] < groups or kaux.shape[1] != rka:
                self.error(
                    f"shape mismatch in flash_attn_decode_kvarn: kaux must be "
                    f"[ceil(CAP/tile)={groups}, Hkv*(dh+ceil(tile/2))={rka}] "
                    f"(per tile per kv head: dh words f16 ks|kz pairs, ceil(tile/2) words f16 kr pairs), "
                    f"got {shape_str(kaux.shape)}", expr)
            if vaux.shape[0] < groups or vaux.shape[1] != rva:
                self.error(
                    f"shape mismatch in flash_attn_decode_kvarn: vaux must be "
                    f"[ceil(CAP/tile)={groups}, Hkv*(tile+ceil(dh/2))={rva}] "
                    f"(per tile per kv head: tile words f16 vs|vz pairs, ceil(dh/2) words f16 vc pairs), "
                    f"got {shape_str(vaux.shape)}", expr)
            if kst.shape[0] < tile or kst.shape[1] != DKV:
                self.error(
                    f"shape mismatch in flash_attn_decode_kvarn: kstage must be [tile={tile}, "
                    f"DKV={DKV}] (exact in-flight tile rows), got {shape_str(kst.shape)}", expr)
            if vst.shape[0] < tile or vst.shape[1] != DKV:
                self.error(
                    f"shape mismatch in flash_attn_decode_kvarn: vstage must be [tile={tile}, "
                    f"DKV={DKV}], got {shape_str(vst.shape)}", expr)
            res = tensor_type((1, DQ))
            expr.type = res
            expr.target_kind = "builtin"
            expr.builtin = name
            expr.a_type = q
            return res
        if name == "matmul_bf16":
            self.expect_args(expr, 2, name)
            a = self.infer_tensor_arg(args[0], "matmul_bf16")
            b = self.infer_tensor_arg(args[1], "matmul_bf16")
            if len(a.shape) != 2 or len(b.shape) != 2:
                self.error(f"matmul_bf16 requires rank-2 tensors, got {a} and {b}", expr)
            M, K = a.shape
            K2, N = b.shape
            if K != K2:
                self.error(f"shape mismatch in matmul_bf16: {shape_str(a.shape)} @ {shape_str(b.shape)} "
                           f"requires inner dimensions {K} == {K2}", expr)
            res = tensor_type((M, N))
            expr.type = res
            expr.target_kind = "builtin"
            expr.builtin = name
            expr.a_type, expr.b_type = a, b
            return res
        if name == "add_bf16":
            self.expect_args(expr, 2, name)
            a = self.infer_tensor_arg(args[0], "add_bf16")
            b = self.infer_tensor_arg(args[1], "add_bf16")
            sh = self.broadcast(a, b, expr, "add_bf16")
            res = tensor_type(sh)
            if len(a.shape) == 1 and len(b.shape) == 1:
                res = tensor_type(a.shape)
            expr.type = res
            expr.target_kind = "builtin"
            expr.builtin = name
            expr.a_type, expr.b_type = a, b
            return res
        if name == "cast_bf16":
            self.expect_args(expr, 1, name)
            a = self.infer_tensor_arg(args[0], "cast_bf16")
            expr.type = a
            expr.target_kind = "builtin"
            expr.builtin = name
            expr.a_type = a
            return a
        if name == "bf16_hw_enabled":
            self.expect_args(expr, 0, name)
            expr.type = I32
            expr.target_kind = "builtin"
            expr.builtin = name
            return I32
        if name == "flash_attn_decode_i8":
            if len(args) not in (6, 7, 8, 9):
                self.error(
                    "'flash_attn_decode_i8' expects 6 to 9 arguments "
                    "(q, k, v, kcache, vcache, pos [, period [, scale [, hq]]]), got "
                    f"{len(args)}", expr)
            q = self.infer_tensor_arg(args[0], "flash_attn_decode_i8")
            k = self.infer_tensor_arg(args[1], "flash_attn_decode_i8")
            v = self.infer_tensor_arg(args[2], "flash_attn_decode_i8")
            kc = self.infer_tensor_arg(args[3], "flash_attn_decode_i8")
            vc = self.infer_tensor_arg(args[4], "flash_attn_decode_i8")
            for ty, nm in ((q, "q"), (k, "k"), (v, "v"), (kc, "kcache"), (vc, "vcache")):
                if len(ty.shape) != 2:
                    self.error(f"flash_attn_decode_i8 requires rank-2 tensors, got {nm}={ty}", expr)
            if q.shape[0] != 1 or k.shape[0] != 1 or v.shape[0] != 1:
                self.error(
                    "flash_attn_decode_i8 expects single-token q/k/v of shape [1, D], got "
                    f"q {shape_str(q.shape)}, k {shape_str(k.shape)}, v {shape_str(v.shape)}", expr)
            if tuple(k.shape) != tuple(v.shape):
                self.error(
                    "shape mismatch in flash_attn_decode_i8: k and v must be identical, got "
                    f"{shape_str(k.shape)} and {shape_str(v.shape)}", expr)
            if tuple(kc.shape) != tuple(vc.shape):
                self.error(
                    "shape mismatch in flash_attn_decode_i8: kcache and vcache must be identical "
                    f"[CAP, DKV/4 + HKV], got {shape_str(kc.shape)} and {shape_str(vc.shape)}", expr)
            pos_t = self.infer_expr(args[5], expected=I32)
            if pos_t != I32:
                if not self.coerce_literal(args[5], I32):
                    self.error(f"flash_attn_decode_i8 pos must be i32, got {pos_t}", args[5])
            if len(args) >= 7:
                pt = self.infer_expr(args[6], expected=I32)
                if pt != I32:
                    if not self.coerce_literal(args[6], I32):
                        self.error(f"flash_attn_decode_i8 period must be i32, got {pt}", args[6])
            if len(args) >= 8:
                st = self.infer_expr(args[7], expected=F32)
                if not st.is_float():
                    if not self.coerce_literal(args[7], F32):
                        self.error(f"flash_attn_decode_i8 scale must be f32, got {st}", args[7])
            hq = 1
            if len(args) == 9:
                if args[8].kind != "IntLit" or args[8].value < 1:
                    self.error(
                        "flash_attn_decode_i8 hq (query head count) must be a positive integer literal "
                        "so the head layout is statically known", args[8])
                self.infer_expr(args[8], expected=I32)
                hq = args[8].value
            DQ = q.shape[1]
            DKV = k.shape[1]
            if hq == 1:
                if DQ != DKV:
                    self.error(
                        f"shape mismatch in flash_attn_decode_i8: k/v width {DKV} must equal query width "
                        f"{DQ} when hq=1", expr)
                dh = DQ
                hkv = 1
            else:
                if DQ % hq != 0:
                    self.error(
                        f"shape mismatch in flash_attn_decode_i8: query width {DQ} is not divisible by "
                        f"head count hq={hq}", expr)
                dh = DQ // hq
                if DKV % dh != 0:
                    self.error(
                        f"shape mismatch in flash_attn_decode_i8: k/v width {DKV} is not divisible by "
                        f"head dim dh={dh} (query width {DQ} / hq {hq})", expr)
                hkv = DKV // dh
                if hq % hkv != 0:
                    self.error(
                        f"shape mismatch in flash_attn_decode_i8: query heads hq={hq} must be a multiple "
                        f"of kv heads hkv={hkv} (GQA grouping dh={dh})", expr)
            if dh % 2 != 0:
                self.error(f"flash_attn_decode_i8 requires an even head dimension (for RoPE), got head dim={dh} in {q}", expr)
            if DKV % 4 != 0:
                self.error(
                    f"flash_attn_decode_i8 requires k/v width {DKV} divisible by 4 "
                    "(int8 payload is packed 4 codes per f32 word)", expr)
            row_words = DKV // 4 + hkv
            if kc.shape[1] != row_words:
                self.error(
                    f"shape mismatch in flash_attn_decode_i8: kcache/vcache width must be DKV/4 + HKV = "
                    f"{row_words} (packed int8 payload + per-head f32 scale), got {kc.shape[1]}", expr)
            expr.type = q
            expr.target_kind = "builtin"
            expr.builtin = name
            expr.a_type, expr.b_type, expr.c_type = q, k, v
            return q
        if name == "flash_attn_decode_gala_i84":
            if len(args) not in (6, 7, 8, 9, 10, 11):
                self.error(
                    "'flash_attn_decode_gala_i84' expects 6 to 11 arguments "
                    "(q, k, v, kcache, vcache, pos [, period [, scale [, hq [, pos_dims [, scale_f16]]]]]), got "
                    f"{len(args)}", expr)
            q = self.infer_tensor_arg(args[0], "flash_attn_decode_gala_i84")
            k = self.infer_tensor_arg(args[1], "flash_attn_decode_gala_i84")
            v = self.infer_tensor_arg(args[2], "flash_attn_decode_gala_i84")
            kc = self.infer_tensor_arg(args[3], "flash_attn_decode_gala_i84")
            vc = self.infer_tensor_arg(args[4], "flash_attn_decode_gala_i84")
            for ty, nm in ((q, "q"), (k, "k"), (v, "v"), (kc, "kcache"), (vc, "vcache")):
                if len(ty.shape) != 2:
                    self.error(f"flash_attn_decode_gala_i84 requires rank-2 tensors, got {nm}={ty}", expr)
            if q.shape[0] != 1 or k.shape[0] != 1 or v.shape[0] != 1:
                self.error(
                    "flash_attn_decode_gala_i84 expects single-token q/k/v of shape [1, D], got "
                    f"q {shape_str(q.shape)}, k {shape_str(k.shape)}, v {shape_str(v.shape)}", expr)
            if tuple(k.shape) != tuple(v.shape):
                self.error(
                    "shape mismatch in flash_attn_decode_gala_i84: k and v must be identical, got "
                    f"{shape_str(k.shape)} and {shape_str(v.shape)}", expr)
            if kc.shape[0] != vc.shape[0]:
                self.error(
                    "shape mismatch in flash_attn_decode_gala_i84: kcache and vcache must have the same row count "
                    f"CAP, got {shape_str(kc.shape)} and {shape_str(vc.shape)}", expr)
            pos_t = self.infer_expr(args[5], expected=I32)
            if pos_t != I32:
                if not self.coerce_literal(args[5], I32):
                    self.error(f"flash_attn_decode_gala_i84 pos must be i32, got {pos_t}", args[5])
            if len(args) >= 7:
                pt = self.infer_expr(args[6], expected=I32)
                if pt != I32:
                    if not self.coerce_literal(args[6], I32):
                        self.error(f"flash_attn_decode_gala_i84 period must be i32, got {pt}", args[6])
            if len(args) >= 8:
                st = self.infer_expr(args[7], expected=F32)
                if not st.is_float():
                    if not self.coerce_literal(args[7], F32):
                        self.error(f"flash_attn_decode_gala_i84 scale must be f32, got {st}", args[7])
            hq = 1
            if len(args) >= 9:
                if args[8].kind != "IntLit" or args[8].value < 1:
                    self.error(
                        "flash_attn_decode_gala_i84 hq (query head count) must be a positive integer literal "
                        "so the head layout is statically known", args[8])
                self.infer_expr(args[8], expected=I32)
                hq = args[8].value
            DQ = q.shape[1]
            DKV = k.shape[1]
            if hq == 1:
                if DQ != DKV:
                    self.error(
                        f"shape mismatch in flash_attn_decode_gala_i84: k/v width {DKV} must equal query width "
                        f"{DQ} when hq=1", expr)
                dh = DQ
                hkv = 1
            else:
                if DQ % hq != 0:
                    self.error(
                        f"shape mismatch in flash_attn_decode_gala_i84: query width {DQ} is not divisible by "
                        f"head count hq={hq}", expr)
                dh = DQ // hq
                if DKV % dh != 0:
                    self.error(
                        f"shape mismatch in flash_attn_decode_gala_i84: k/v width {DKV} is not divisible by "
                        f"head dim dh={dh} (query width {DQ} / hq {hq})", expr)
                hkv = DKV // dh
                if hq % hkv != 0:
                    self.error(
                        f"shape mismatch in flash_attn_decode_gala_i84: query heads hq={hq} must be a multiple "
                        f"of kv heads hkv={hkv} (GQA grouping dh={dh})", expr)
            if dh % 2 != 0:
                self.error(
                    f"flash_attn_decode_gala_i84 requires an even head dimension (for RoPE), got head dim={dh} in {q}",
                    expr)
            if DKV % 4 != 0:
                self.error(
                    f"flash_attn_decode_gala_i84 requires k/v width {DKV} divisible by 4 "
                    "(int8 base payload is packed 4 codes per f32 word)", expr)
            if len(args) >= 10:
                if args[9].kind != "IntLit" or args[9].value < 0:
                    self.error(
                        "flash_attn_decode_gala_i84 pos_dims (positional dims per head, kept at base INT8 only) "
                        "must be a non-negative integer literal", args[9])
                self.infer_expr(args[9], expected=I32)
                pos_dims = args[9].value
            else:
                pos_dims = (dh // 4) & ~1
            scale_f16 = 0
            if len(args) == 11:
                if args[10].kind != "IntLit" or args[10].value not in (0, 1, 2):
                    self.error(
                        "flash_attn_decode_gala_i84 scale_f16 (0 = f32 scales, 1 = packed IEEE fp16 base+stage "
                        "scales, 2 = packed 8-bit E8M0 exponent-only scales) must be the integer literal 0, 1 or 2", args[10])
                self.infer_expr(args[10], expected=I32)
                scale_f16 = args[10].value
            if pos_dims % 2 != 0:
                self.error(
                    f"flash_attn_decode_gala_i84 pos_dims={pos_dims} must be even "
                    "(positional dims are RoPE pairs; content dims are stage-nibble packed in pairs)", args[9] if len(args) == 10 else expr)
            if pos_dims > dh:
                self.error(
                    f"flash_attn_decode_gala_i84 pos_dims={pos_dims} exceeds head dim dh={dh}", args[9] if len(args) == 10 else expr)
            # key keeps the last pos_dims dims of every head at base INT8 only;
            # value has no positional part so all dh dims are stage-refined.
            ncont_k = hkv * (dh - pos_dims)
            sw_k = (ncont_k + 7) // 8
            ncont_v = hkv * dh
            sw_v = (ncont_v + 7) // 8
            if scale_f16 == 2:
                # v1.6.0: one-byte E8M0 scales (base bytes then stage bytes), packed into f32 words
                nscale_k = (hkv + (hkv if ncont_k > 0 else 0) + 3) // 4
                nscale_v = (2 * hkv + 3) // 4
                row_words_k = DKV // 4 + sw_k + nscale_k
                row_words_v = DKV // 4 + sw_v + nscale_v
            elif scale_f16:
                # v1.5.0: one packed f32 word per head holds both f16 scales
                row_words_k = DKV // 4 + sw_k + hkv
                row_words_v = DKV // 4 + sw_v + hkv
            else:
                row_words_k = DKV // 4 + sw_k + hkv + (hkv if ncont_k > 0 else 0)
                row_words_v = DKV // 4 + sw_v + hkv + hkv
            if kc.shape[1] != row_words_k:
                if scale_f16 == 2:
                    self.error(
                        f"shape mismatch in flash_attn_decode_gala_i84: kcache width must be DKV/4 + "
                        f"ceil(HKV*(dh-pos_dims)/8) + ceil((HKV(+HKV))/4) = {row_words_k} for scale_f16=2 "
                        f"(one-byte E8M0 base+stage scales; DKV={DKV}, hkv={hkv}, dh={dh}, pos_dims={pos_dims}), "
                        f"got {kc.shape[1]}", expr)
                if scale_f16:
                    self.error(
                        f"shape mismatch in flash_attn_decode_gala_i84: kcache width must be DKV/4 + "
                        f"ceil(HKV*(dh-pos_dims)/8) + HKV = {row_words_k} for scale_f16=1 "
                        f"(packed f16 base+stage scale word per head; DKV={DKV}, hkv={hkv}, dh={dh}, pos_dims={pos_dims}), "
                        f"got {kc.shape[1]}", expr)
                self.error(
                    f"shape mismatch in flash_attn_decode_gala_i84: kcache width must be DKV/4 + "
                    f"ceil(HKV*(dh-pos_dims)/8) + HKV (+ HKV stage scales) = {row_words_k} "
                    f"(DKV={DKV}, hkv={hkv}, dh={dh}, pos_dims={pos_dims}), got {kc.shape[1]}", expr)
            if vc.shape[1] != row_words_v:
                if scale_f16 == 2:
                    self.error(
                        f"shape mismatch in flash_attn_decode_gala_i84: vcache width must be DKV/4 + "
                        f"ceil(HKV*dh/8) + ceil(2*HKV/4) = {row_words_v} for scale_f16=2 "
                        f"(one-byte E8M0 base+stage scales; DKV={DKV}, hkv={hkv}, dh={dh}), "
                        f"got {vc.shape[1]}", expr)
                if scale_f16:
                    self.error(
                        f"shape mismatch in flash_attn_decode_gala_i84: vcache width must be DKV/4 + "
                        f"ceil(HKV*dh/8) + HKV = {row_words_v} for scale_f16=1 "
                        f"(packed f16 base+stage scale word per head; DKV={DKV}, hkv={hkv}, dh={dh}), "
                        f"got {vc.shape[1]}", expr)
                self.error(
                    f"shape mismatch in flash_attn_decode_gala_i84: vcache width must be DKV/4 + "
                    f"ceil(HKV*dh/8) + 2*HKV = {row_words_v} "
                    f"(DKV={DKV}, hkv={hkv}, dh={dh}), got {vc.shape[1]}", expr)
            expr.type = q
            expr.target_kind = "builtin"
            expr.builtin = name
            expr.a_type, expr.b_type, expr.c_type = q, k, v
            return q
        if name == "top_k_idx":
            if len(args) != 2:
                self.error(f"'top_k_idx' expects 2 arguments (x, k), got {len(args)}", expr)
            x = self.infer_tensor_arg(args[0], "top_k_idx")
            if len(x.shape) != 2:
                self.error(f"top_k_idx requires a rank-2 tensor [rows, vocab], got {x}", expr)
            if args[1].kind != "IntLit" or args[1].value < 1:
                self.error(
                    "top_k_idx k must be a positive integer literal so the result shape is statically known",
                    args[1])
            self.infer_expr(args[1], expected=I32)
            k = args[1].value
            if k > 128:
                self.error(f"top_k_idx k={k} exceeds the runtime limit 128", args[1])
            if k > x.shape[1]:
                self.error(
                    f"top_k_idx k={k} exceeds the row length {x.shape[1]} of {x}", args[1])
            res = tensor_type((x.shape[0], k))
            expr.type = res
            expr.target_kind = "builtin"
            expr.builtin = name
            expr.a_type = x
            return res
        if name == "argmax":
            self.expect_args(expr, 1, name)
            x = self.infer_tensor_arg(args[0], "argmax")
            if len(x.shape) not in (1, 2):
                self.error(f"argmax requires a rank-1 or rank-2 tensor, got {x}", expr)
            expr.type = I32
            expr.target_kind = "builtin"
            expr.builtin = name
            expr.a_type = x
            return I32
        if name == "sample_topk_topp":
            if len(args) != 5:
                self.error(
                    "'sample_topk_topp' expects 5 arguments (x, k, top_p, temp, seed), "
                    f"got {len(args)}", expr)
            x = self.infer_tensor_arg(args[0], "sample_topk_topp")
            if len(x.shape) != 2:
                self.error(f"sample_topk_topp requires a rank-2 tensor [rows, vocab], got {x}", expr)
            if args[1].kind != "IntLit" or args[1].value < 1:
                self.error(
                    "sample_topk_topp k must be a positive integer literal so the candidate "
                    "count is statically bounded", args[1])
            self.infer_expr(args[1], expected=I32)
            k = args[1].value
            if k > 128:
                self.error(f"sample_topk_topp k={k} exceeds the runtime limit 128", args[1])
            if k > x.shape[1]:
                self.error(
                    f"sample_topk_topp k={k} exceeds the row length {x.shape[1]} of {x}", args[1])
            pt = self.infer_expr(args[2], expected=F32)
            if not pt.is_float():
                if not self.coerce_literal(args[2], F32):
                    self.error(f"sample_topk_topp top_p must be f32, got {pt}", args[2])
            tt = self.infer_expr(args[3], expected=F32)
            if not tt.is_float():
                if not self.coerce_literal(args[3], F32):
                    self.error(f"sample_topk_topp temp must be f32, got {tt}", args[3])
            st = self.infer_expr(args[4], expected=I32)
            if st != I32:
                if not self.coerce_literal(args[4], I32):
                    self.error(f"sample_topk_topp seed must be i32, got {st}", args[4])
            res = tensor_type((x.shape[0],))
            expr.type = res
            expr.target_kind = "builtin"
            expr.builtin = name
            expr.a_type = x
            return res
        if name == "gdn_verify_tree" or name == "gdn_verify_tree_i8" or name == "gdn_verify_tree_i8c":
            bn = name
            if len(args) != 7:
                self.error(
                    f"'{bn}' expects 7 arguments (q, k, v, wb, wa, parents, state0), "
                    f"got {len(args)}", expr)
            q = self.infer_tensor_arg(args[0], bn)
            k = self.infer_tensor_arg(args[1], bn)
            v = self.infer_tensor_arg(args[2], bn)
            wb = self.infer_tensor_arg(args[3], bn)
            wa = self.infer_tensor_arg(args[4], bn)
            parents = self.infer_tensor_arg(args[5], bn)
            state0 = self.infer_tensor_arg(args[6], bn)
            for ty, nm in ((q, "q"), (k, "k"), (v, "v")):
                if len(ty.shape) != 2:
                    self.error(f"{bn} requires rank-2 tensors, got {nm}={ty}", expr)
            if tuple(q.shape) != tuple(k.shape) or tuple(q.shape) != tuple(v.shape):
                self.error(
                    f"shape mismatch in {bn}: q/k/v must have identical shapes, got "
                    f"{shape_str(q.shape)}, {shape_str(k.shape)}, {shape_str(v.shape)}", expr)
            N, D = q.shape
            for ty, nm in ((wb, "wb"), (wa, "wa")):
                if len(ty.shape) != 2:
                    self.error(
                        f"{bn} requires rank-2 gate tensors [N, H], got {nm}={ty}", expr)
                if ty.shape[0] != N:
                    self.error(
                        f"shape mismatch in {bn}: gate {nm} {shape_str(ty.shape)} must "
                        f"have the same node count N={N} as q {shape_str(q.shape)}", expr)
            if tuple(wb.shape) != tuple(wa.shape):
                self.error(
                    f"shape mismatch in {bn}: gate tensors wb "
                    f"{shape_str(wb.shape)} and wa {shape_str(wa.shape)} must be identical", expr)
            H = wb.shape[1]
            if H < 1 or D % H != 0:
                self.error(
                    f"shape mismatch in {bn}: q width D={D} must be divisible by head "
                    f"count H={H} (gate shape {shape_str(wb.shape)})", expr)
            dh = D // H
            if dh > 64:
                self.error(
                    f"{bn}: per-head dim dh={dh} exceeds the runtime limit 64 "
                    f"(D={D}, H={H})", expr)
            if len(parents.shape) != 1 or parents.shape[0] != N:
                self.error(
                    f"shape mismatch in {bn}: parents must be a rank-1 tensor [N={N}], "
                    f"got {parents}", expr)
            if len(state0.shape) != 2 or state0.shape[0] != H or state0.shape[1] != dh * dh:
                self.error(
                    f"shape mismatch in {bn}: state0 must be [H={H}, dh*dh={dh * dh}], "
                    f"got {state0}", expr)
            res = tensor_type((N, D))
            expr.type = res
            expr.target_kind = "builtin"
            expr.builtin = name
            expr.a_type, expr.b_type = q, parents
            return res
        if name == "gdn_tree_slots":
            self.expect_args(expr, 1, name)
            parents = self.infer_tensor_arg(args[0], "gdn_tree_slots")
            if len(parents.shape) != 1:
                self.error(
                    f"gdn_tree_slots requires a rank-1 parents tensor [N], got {parents}", expr)
            expr.type = I32
            expr.target_kind = "builtin"
            expr.builtin = name
            expr.a_type = parents
            return I32
        if name in BUILTIN_NAMES:
            self.error(f"builtin '{name}' cannot be used with this signature", expr)
        # ---- user / generated gradient functions ----
        if name not in self.functions:
            self.error(f"undefined function '{name}'", callee)
        finfo = self.functions[name]
        # Registering a synthetic grad function replaced FnInfo.ret; re-fetch here.
        if len(args) != len(finfo.params):
            self.error(f"function '{name}' expects {len(finfo.params)} argument(s), got {len(args)}", expr)
        for i, (a, (pname, pty)) in enumerate(zip(args, finfo.params)):
            t = self.infer_expr(a, expected=pty)
            if t != pty:
                if not self.coerce_literal(a, pty):
                    self.error(f"argument {i + 1} ('{pname}') of '{name}': expected {pty}, got {t}", a)
        expr.type = finfo.ret
        expr.target_kind = "grad" if finfo.is_grad else "user"
        expr.fn_info = finfo
        callee.sym_ref = finfo
        return finfo.ret


def check_program(program):
    return Sema(program).run()
