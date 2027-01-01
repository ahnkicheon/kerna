"""C11 code generator for Kerna (portable backend, plus verifier emission)."""

from .ast import KernaError
from .autodiff import build_plan
from .memplan import MemPlan, auto_arena_bytes, TENSOR_RESULT_BUILTINS, init_is_fresh_tensor
from .typesys import Type, I32, I64, F32, F64, BOOL, VOID, STRING


def c_escape(s):
    out = ['"']
    for ch in s:
        o = ord(ch)
        if ch == "\\":
            out.append("\\\\")
        elif ch == '"':
            out.append('\\"')
        elif ch == "\n":
            out.append("\\n")
        elif ch == "\t":
            out.append("\\t")
        elif ch == "\r":
            out.append("\\r")
        elif ch == "\0":
            out.append("\\0")
        elif o < 32 or o == 127:
            out.append("\\x%02x" % o)
        else:
            out.append(ch)
    out.append('"')
    return "".join(out)


class Codegen:
    def __init__(self, program, sema):
        self.program = program
        self.sema = sema
        self.filename = program.filename
        self.lines = []
        self.indent = 0
        self.tmp = 0
        self.mark = 0
        self.marks = []  # list[(kind, cname)], kind in {"loop", "arena"}
        self.tensor_decl_depth = {}  # tensor var cname -> len(marks) at declaration
        self.adamw_names = set()
        self.q8_names = set()
        self.lut_names = set()
        self.lut_gsearch_names = set()
        self.lut_idelta_names = set()

    # ---- helpers ----
    def emit(self, line=""):
        if line == "":
            self.lines.append("")
        else:
            self.lines.append("    " * self.indent + line)

    def fresh_tmp(self):
        self.tmp += 1
        return f"t{self.tmp}"

    def fresh_mark(self):
        self.mark += 1
        return f"mk{self.mark}"

    def scan_adamw_names(self, node=None):
        names = set()

        def walk(n):
            if hasattr(n, "kind"):
                if n.kind == "Call" and getattr(n, "builtin", None) == "adamw":
                    if n.args and n.args[0].kind == "Ident":
                        names.add(n.args[0].name)
                for v in n.__dict__.values():
                    walk(v)
            elif isinstance(n, (list, tuple)):
                for x in n:
                    walk(x)

        walk(node if node is not None else self.program)
        return names

    def scan_q8_names(self, node=None):
        names = set()

        def walk(n):
            if hasattr(n, "kind"):
                if n.kind == "Call" and getattr(n, "builtin", None) in ("int8_quant_eval", "int8_dequant", "int8_gemm_raw"):
                    idx = 0 if n.builtin == "int8_dequant" else 1
                    if len(n.args) > idx and n.args[idx].kind == "Ident":
                        names.add(n.args[idx].name)
                for v in n.__dict__.values():
                    walk(v)
            elif isinstance(n, (list, tuple)):
                for x in n:
                    walk(x)

        walk(node if node is not None else self.program)
        return names

    # v1.20.0: ternary_matmul weight tensors (arg 1) get kerna_lut_bind at
    # declaration so the 1.600 b/w container is built outside hot loops.
    def scan_lut_names(self, node=None):
        return self.scan_lut_names_for(("ternary_matmul",), node)

    # v1.37.0: ternary_matmul_gsearch / lut_mm_gsearch weight tensors (arg 1)
    # get kerna_lut_bind_gsearch (0-bit G-search container) at declaration.
    def scan_lut_gsearch_names(self, node=None):
        return self.scan_lut_names_for(("ternary_matmul_gsearch", "lut_mm_gsearch"), node)

    # v1.38.0: lut_mm_gsearch_idelta weight tensors (arg 1) get
    # kerna_lut_bind_gsearch_idelta (I+Δ implicit block-identity G-search).
    def scan_lut_idelta_names(self, node=None):
        return self.scan_lut_names_for(("lut_mm_gsearch_idelta",), node)

    def scan_lut_names_for(self, builtins, node=None):
        names = set()

        def walk(n):
            if hasattr(n, "kind"):
                if n.kind == "Call" and getattr(n, "builtin", None) in builtins:
                    if len(n.args) > 1 and n.args[1].kind == "Ident":
                        names.add(n.args[1].name)
                for v in n.__dict__.values():
                    walk(v)
            elif isinstance(n, (list, tuple)):
                for x in n:
                    walk(x)

        walk(node if node is not None else self.program)
        return names

    def ctype(self, ty):
        if ty.kind == "prim":
            return {"i32": "int32_t", "i64": "int64_t", "f32": "float",
                    "f64": "double", "bool": "bool", "void": "void"}[ty.name]
        if ty.kind == "tensor":
            return "KernaTensor"
        if ty.kind == "string":
            return "const char *"
        if ty.kind == "struct":
            return self.sema.structs[ty.name].cname
        if ty.kind == "array":
            return self.ctype(ty.elem)
        raise KernaError(f"cannot map type {ty} to C", self.filename, 0, 0)

    @staticmethod
    def tdims(ty):
        if len(ty.shape) == 1:
            return 1, ty.shape[0]
        return ty.shape[0], ty.shape[1]

    def error(self, msg, node=None):
        raise KernaError(msg, self.filename, getattr(node, "line", 0), getattr(node, "col", 0))

    def addr(self, expr):
        return f"&({expr})"

    # ---- top-level generation ----
    def generate(self, include_main=True):
        self.lines = []
        self.indent = 0
        self.emit("/* Generated by kernac - do not edit by hand. */")
        self.emit('#include "kerna.h"')
        self.emit("")
        self.emit_struct_defs()
        self.emit("")
        self.emit_prototypes()
        self.emit("")
        for item in self.program.items:
            if item.kind == "FnDecl":
                self.emit_forward_function(item)
                self.emit("")
                if item.grad_params is not None:
                    self.emit_grad_function(item)
                    self.emit("")
        if include_main:
            # v0.9.0: auto-sized static arena - compile-time peak from the
            # static memory plan + small headroom (single aligned_alloc slab;
            # overridable at runtime with KERNA_ARENA_MB).
            arena_bytes = MemPlan(self.program, self.sema).compute()["auto_arena"]
            self.emit("int main(void) {")
            self.indent += 1
            self.emit("KernaCtx ctx;")
            self.emit(f"kerna_ctx_init(&ctx, (size_t){arena_bytes}u);")
            self.emit("int rc = (int)kfn_main(&ctx);")
            self.emit("kerna_ctx_free(&ctx);")
            self.emit("return rc;")
            self.indent -= 1
            self.emit("}")
        return "\n".join(self.lines) + "\n"

    def emit_struct_defs(self):
        # Topologically order user structs by field dependencies.
        normal = [s for s in self.sema.structs.values() if not s.synthetic]
        order = []
        state = {}

        def visit(s):
            st = state.get(s.name, 0)
            if st == 1:
                self.error(f"recursive struct '{s.name}' is not supported by value")
            if st == 2:
                return
            state[s.name] = 1
            for _, fty in s.fields:
                if fty.kind == "struct" and fty.name in self.sema.structs and not self.sema.structs[fty.name].synthetic:
                    visit(self.sema.structs[fty.name])
            state[s.name] = 2
            order.append(s)

        for s in normal:
            visit(s)
        for s in order:
            self.emit(f"typedef struct {s.cname} {{")
            self.indent += 1
            for fname, fty in s.fields:
                if fty.kind == "array":
                    self.emit(f"{self.ctype(fty.elem)} f_{fname}[{fty.length}];")
                else:
                    self.emit(f"{self.ctype(fty)} f_{fname};")
            self.indent -= 1
            self.emit(f"}} {s.cname};")
        for s in self.sema.structs.values():
            if s.synthetic:
                self.emit(f"typedef struct {s.cname} {{")
                self.indent += 1
                for fname, fty in s.fields:
                    self.emit(f"{self.ctype(fty)} f_{fname};")
                self.indent -= 1
                self.emit(f"}} {s.cname};")

    def fn_params_c(self, finfo):
        decl = finfo.grad_of.decl if finfo.is_grad else finfo.decl
        syms = decl.fn_info.param_syms
        return [(pname, pty, sym.cname) for (pname, pty), sym in zip(finfo.params, syms)]

    def sig_string(self, finfo, ret_ty=None):
        params = self.fn_params_c(finfo)
        pstr = ", ".join(f"{self.ctype(pty)} {cname}" for _, pty, cname in params)
        sig = f"KernaCtx *ctx"
        if pstr:
            sig += ", " + pstr
        return f"static {self.ctype(ret_ty or finfo.ret)} {finfo.cname}({sig})"

    def emit_prototypes(self):
        for item in self.program.items:
            if item.kind != "FnDecl":
                continue
            self.emit(self.sig_string(item.fn_info) + ";")
            if item.grad_params is not None:
                self.emit(self.sig_string(item.fn_info.grad_fn, item.fn_info.grad_fn.ret) + ";")

    # ---- functions ----
    def emit_forward_function(self, fn):
        finfo = fn.fn_info
        self.adamw_names = self.scan_adamw_names(fn.body)
        self.q8_names = self.scan_q8_names(fn.body)
        self.lut_names = self.scan_lut_names(fn.body)
        self.lut_gsearch_names = self.scan_lut_gsearch_names(fn.body)
        self.lut_idelta_names = self.scan_lut_idelta_names(fn.body)
        self.emit(self.sig_string(finfo) + " {")
        self.indent += 1
        self.tmp = 0
        self.mark = 0
        self.marks = []
        self.tensor_decl_depth = {}
        for p in fn.params:
            if p.sym.type.kind == "tensor" and p.name in self.adamw_names:
                self.emit(f"kerna_adamw_bind(ctx, &{p.sym.cname});")
        for stmt in fn.body.stmts:
            self.gen_stmt(stmt)
        self.indent -= 1
        self.emit("}")

    # v1.32.0 (B1): a @grad plan with many unrolled op sites is emitted as a
    # set of small non-inline helper functions sharing one arena-tensor state
    # struct, instead of one gigantic straight-line C function.  clang/LLVM
    # memory for the giant function grew linearly with the unroll count and
    # OOM'd around N=20-24 (4 GB host); per-helper functions stay small.
    GRAD_OUTLINE_MIN_OPS = 64
    GRAD_OUTLINE_CHUNK = 40
    GRAD_OUTLINE_ADJ_CHUNK = 128

    def grad_scalar_inits(self, v, ref=""):
        """v1.32.0: compute the scalar local initializers of SSA op v, set its
        scalar cname attributes, and return [(ctype, member, expr)] pairs."""
        out = []
        if v.op == "scale":
            out.append(("float", f"alpha{v.id}", self.emit_expr(v.alpha_expr)))
            v.alpha_cname = f"{ref}alpha{v.id}"
        if v.op in ("tensor_row", "tensor_col"):
            out.append(("int32_t", f"idx{v.id}", self.emit_expr(v.index_expr)))
            v.index_cname = f"{ref}idx{v.id}"
        if v.op == "tensor_slice":
            for tag, aexpr in zip(("r0", "r1", "c0", "c1"), v.slice_exprs):
                out.append(("int32_t", f"{tag}_{v.id}", self.emit_expr(aexpr)))
                setattr(v, f"{tag}_cname", f"{ref}{tag}_{v.id}")
        if v.op == "layernorm":
            out.append(("float", f"eps{v.id}", self.emit_expr(v.eps_expr)))
            v.eps_cname = f"{ref}eps{v.id}"
        if v.op == "rope":
            if v.period_expr is not None:
                out.append(("int32_t", f"period{v.id}", self.emit_expr(v.period_expr)))
                v.period_cname = f"{ref}period{v.id}"
            else:
                v.period_cname = "0"
        if v.op == "flash_attn_rope":
            if v.period_expr is not None:
                out.append(("int32_t", f"period{v.id}", self.emit_expr(v.period_expr)))
                v.period_cname = f"{ref}period{v.id}"
            else:
                v.period_cname = "0"
            if v.scale_expr is not None:
                out.append(("float", f"scale{v.id}", self.emit_expr(v.scale_expr)))
                v.scale_cname = f"{ref}scale{v.id}"
            else:
                v.scale_cname = "0.0f"
            if v.causal_expr is not None:
                out.append(("int32_t", f"causal{v.id}", self.emit_expr(v.causal_expr)))
                v.causal_cname = f"{ref}causal{v.id}"
            else:
                v.causal_cname = "0"
            if v.hq_expr is not None:
                out.append(("int32_t", f"hq{v.id}", self.emit_expr(v.hq_expr)))
                v.hq_cname = f"{ref}hq{v.id}"
            else:
                v.hq_cname = "1"
        return out

    def emit_grad_function(self, fn):
        finfo = fn.fn_info
        gfn = finfo.grad_fn
        plan = build_plan(fn, finfo, self.sema)
        work_ops = [v for v in plan.values if v.op != "param"]
        if len(work_ops) >= self.GRAD_OUTLINE_MIN_OPS:
            self.emit_grad_function_outlined(fn, finfo, gfn, plan, work_ops)
            return
        self.emit(self.sig_string(gfn) + " {")
        self.indent += 1
        self.tmp = 0
        self.mark = 0
        self.marks = []
        param_cname = {}
        for (pname, pty), sym in zip(finfo.params, finfo.param_syms):
            param_cname[pname] = sym.cname
        # Forward SSA pass: parameters are aliases, operations allocate arena slabs.
        for v in plan.values:
            if v.op == "param":
                self.emit(f"KernaTensor {v.var_cname} = {param_cname[v.name]};")
                continue
            rows, cols = self.tdims(v.type)
            for cty, nm, ex in self.grad_scalar_inits(v, ""):
                self.emit(f"{cty} {nm} = ({cty})({ex});")
            if v.op == "swiglu":
                v.gate_cname = f"s{v.id}_gate"
                v.up_cname = f"s{v.id}_up"
                self.emit(f"KernaTensor {v.var_cname} = kerna_tensor_alloc(ctx, {rows}, {cols});")
                self.emit(f"KernaTensor {v.gate_cname} = kerna_tensor_alloc(ctx, {rows}, {cols});")
                self.emit(f"KernaTensor {v.up_cname} = kerna_tensor_alloc(ctx, {rows}, {cols});")
                self.emit_grad_forward_op(v, plan)
                continue
            self.emit(f"KernaTensor {v.var_cname} = kerna_tensor_alloc(ctx, {rows}, {cols});")
            self.emit_grad_forward_op(v, plan)
        # Adjoint slabs: all zeroed once per gradient evaluation, no runtime tape.
        for v in plan.values:
            rows, cols = self.tdims(v.type)
            self.emit(f"KernaTensor {v.adj_cname} = kerna_tensor_alloc(ctx, {rows}, {cols});")
            self.emit(f"kerna_tensor_zero(&{v.adj_cname});")
        self.emit(f"{plan.values[plan.loss_id].adj_cname}.d[0] = 1.0f;")
        # Reverse sweep in reverse SSA order.
        for v in reversed(plan.values):
            if v.op == "param":
                continue
            self.emit_grad_backward_op(v, plan)
        # Build the return struct.
        self.emit(f"{self.ctype(gfn.ret)} out;")
        self.emit(f"out.f_loss = {plan.values[plan.loss_id].var_cname}.d[0];")
        for pname in fn.grad_params:
            pid = plan.param_ssa[pname]
            self.emit(f"out.f_d_{pname} = {plan.values[pid].adj_cname};")
        self.emit("return out;")
        self.indent -= 1
        self.emit("}")

    def emit_grad_function_outlined(self, fn, finfo, gfn, plan, work_ops):
        """v1.32.0 (B1): outlined @grad emission.

        Same SSA forward pass, adjoint slab allocation and reverse sweep as the
        inline emitter, but cut into small KERNA_NOINLINE static helpers that
        share one stack-allocated state struct `KernaGradLocals_<fn>`.  The
        arena allocation order is unchanged: each forward helper allocates its
        own output slab right before the op that fills it, and the adjoint
        helpers allocate/zero all adjoint slabs in SSA order before the reverse
        helpers run.
        """
        sname = f"KernaGradLocals_{fn.name}"
        gbase = f"{gfn.cname}_hlp"
        saved_indent = self.indent
        for v in plan.values:
            v.var_cname = f"L->s{v.id}"
            v.adj_cname = f"L->a{v.id}"
            if v.op == "swiglu":
                v.gate_cname = f"L->s{v.id}_gate"
                v.up_cname = f"L->s{v.id}_up"
        scalar_inits = {}
        for v in plan.values:
            if v.op == "param":
                continue
            scalar_inits[v.id] = self.grad_scalar_inits(v, "L->")
        # 1) State struct typedef (file scope).
        self.indent = 0
        self.emit(f"typedef struct {sname} {{")
        self.indent = 1
        for v in plan.values:
            self.emit(f"KernaTensor s{v.id};")
            self.emit(f"KernaTensor a{v.id};")
        for v in plan.values:
            for cty, nm, _ in scalar_inits.get(v.id, []):
                self.emit(f"{cty} {nm};")
            if v.op == "swiglu":
                self.emit(f"KernaTensor s{v.id}_gate;")
                self.emit(f"KernaTensor s{v.id}_up;")
        self.indent = 0
        self.emit(f"}} {sname};")
        self.emit("")
        # 2) Forward helpers: allocate the output slab(s) then run the op.
        fchunks = [work_ops[i:i + self.GRAD_OUTLINE_CHUNK]
                   for i in range(0, len(work_ops), self.GRAD_OUTLINE_CHUNK)]
        for ci, chunk in enumerate(fchunks):
            self.emit(f"KERNA_NOINLINE static void {gbase}_f{ci}(KernaCtx *ctx, {sname} *L) {{")
            self.indent = 1
            for v in chunk:
                rows, cols = self.tdims(v.type)
                self.emit(f"L->s{v.id} = kerna_tensor_alloc(ctx, {rows}, {cols});")
                if v.op == "swiglu":
                    self.emit(f"L->s{v.id}_gate = kerna_tensor_alloc(ctx, {rows}, {cols});")
                    self.emit(f"L->s{v.id}_up = kerna_tensor_alloc(ctx, {rows}, {cols});")
                self.emit_grad_forward_op(v, plan)
            self.indent = 0
            self.emit("}")
            self.emit("")
        # 3) Adjoint slab helpers: allocate + zero in SSA order.
        achunks = [plan.values[i:i + self.GRAD_OUTLINE_ADJ_CHUNK]
                   for i in range(0, len(plan.values), self.GRAD_OUTLINE_ADJ_CHUNK)]
        for ci, chunk in enumerate(achunks):
            self.emit(f"KERNA_NOINLINE static void {gbase}_a{ci}(KernaCtx *ctx, {sname} *L) {{")
            self.indent = 1
            for v in chunk:
                rows, cols = self.tdims(v.type)
                self.emit(f"L->a{v.id} = kerna_tensor_alloc(ctx, {rows}, {cols});")
                self.emit(f"kerna_tensor_zero(&L->a{v.id});")
            self.indent = 0
            self.emit("}")
            self.emit("")
        # 4) Reverse-sweep helpers in reverse SSA order.
        bops = list(reversed(work_ops))
        bchunks = [bops[i:i + self.GRAD_OUTLINE_CHUNK]
                   for i in range(0, len(bops), self.GRAD_OUTLINE_CHUNK)]
        for ci, chunk in enumerate(bchunks):
            self.emit(f"KERNA_NOINLINE static void {gbase}_b{ci}(KernaCtx *ctx, {sname} *L) {{")
            self.indent = 1
            for v in chunk:
                self.emit_grad_backward_op(v, plan)
            self.indent = 0
            self.emit("}")
            self.emit("")
        # 5) The grad entry point: aliases, scalar locals, helper calls, result.
        self.emit(self.sig_string(gfn) + " {")
        self.indent = 1
        self.tmp = 0
        self.mark = 0
        self.marks = []
        self.emit(f"{sname} Lst;")
        self.emit(f"{sname} *L = &Lst;")
        for (pname, pty), sym in zip(finfo.params, finfo.param_syms):
            if pty.kind == "tensor":
                pid = plan.param_ssa[pname]
                self.emit(f"L->s{pid} = {sym.cname};")
        for v in plan.values:
            if v.op == "param":
                continue
            for cty, nm, ex in scalar_inits[v.id]:
                self.emit(f"L->{nm} = ({cty})({ex});")
        for ci in range(len(fchunks)):
            self.emit(f"{gbase}_f{ci}(ctx, L);")
        for ci in range(len(achunks)):
            self.emit(f"{gbase}_a{ci}(ctx, L);")
        self.emit(f"L->a{plan.loss_id}.d[0] = 1.0f;")
        for ci in range(len(bchunks)):
            self.emit(f"{gbase}_b{ci}(ctx, L);")
        self.emit(f"{self.ctype(gfn.ret)} out;")
        self.emit(f"out.f_loss = L->s{plan.loss_id}.d[0];")
        for pname in fn.grad_params:
            pid = plan.param_ssa[pname]
            self.emit(f"out.f_d_{pname} = L->a{pid};")
        self.emit("return out;")
        self.indent = saved_indent
        self.emit("}")

    def emit_grad_forward_op(self, v, plan):
        vs = lambda i: plan.values[i].var_cname
        out = v.var_cname
        args = [vs(i) for i in v.inputs]
        op = v.op
        if op == "matmul":
            self.emit(f"kerna_matmul(ctx, &{out}, &{args[0]}, &{args[1]});")
        elif op in ("add", "sub", "mul"):
            cname = {"add": "kerna_add", "sub": "kerna_sub", "mul": "kerna_mul"}[op]
            self.emit(f"{cname}(ctx, &{out}, &{args[0]}, &{args[1]});")
        elif op in ("relu", "gelu", "rmsnorm", "softmax", "transpose", "sigmoid", "silu"):
            self.emit(f"kerna_{op}(ctx, &{out}, &{args[0]});")
        elif op == "scale":
            self.emit(f"kerna_scale(ctx, &{out}, &{args[0]}, {v.alpha_cname});")
        elif op == "mse_loss":
            self.emit(f"kerna_mse_loss(ctx, &{out}, &{args[0]}, &{args[1]});")
        elif op == "cross_entropy":
            self.emit(f"kerna_cross_entropy(ctx, &{out}, &{args[0]}, &{args[1]});")
        elif op == "transpose":
            self.emit(f"kerna_transpose(ctx, &{out}, &{args[0]});")
        elif op == "swiglu":
            self.emit(f"kerna_swiglu_fwd(ctx, &{out}, &{v.gate_cname}, &{v.up_cname}, &{args[0]}, &{args[1]}, &{args[2]});")
        elif op == "rope":
            self.emit(f"kerna_rope(ctx, &{out}, &{args[0]}, {v.period_cname});")
        elif op == "flash_attn_rope":
            self.emit(
                f"kerna_flash_attn_rope(ctx, &{out}, &{args[0]}, &{args[1]}, &{args[2]}, "
                f"{v.period_cname}, {v.scale_cname}, {v.causal_cname}, {v.hq_cname});")
        elif op == "engram_lookup":
            self.emit(f"kerna_engram_lookup(ctx, &{out}, &{args[0]}, &{args[1]}, &{args[2]});")
        elif op == "gdn_scan":
            self.emit(
                f"kerna_gdn_scan(ctx, &{out}, &{args[0]}, &{args[1]}, &{args[2]}, &{args[3]}, &{args[4]});")
        elif op == "gdn2_scan":
            self.emit(
                f"kerna_gdn2_scan(ctx, &{out}, &{args[0]}, &{args[1]}, &{args[2]}, &{args[3]}, &{args[4]}, &{args[5]}, {v.h_lit});")
        elif op == "cfdn_scan":
            self.emit(
                f"kerna_cfdn_scan(ctx, &{out}, &{args[0]}, &{args[1]}, &{args[2]}, &{args[3]}, "
                f"&{args[4]}, &{args[5]}, &{args[6]}, &{args[7]}, {v.h_lit});")
        elif op == "gram_cos_loss":
            self.emit(f"kerna_gram_cos_loss(ctx, &{out}, &{args[0]}, &{args[1]});")
        elif op in ("tensor_row", "tensor_col"):
            self.emit(f"kerna_{op}(ctx, &{out}, &{args[0]}, {v.index_cname});")
        elif op == "reshape":
            self.emit(f"kerna_reshape(ctx, &{out}, &{args[0]});")
        elif op == "tensor_slice":
            self.emit(f"kerna_tensor_slice(ctx, &{out}, &{args[0]}, {v.r0_cname}, {v.r1_cname}, {v.c0_cname}, {v.c1_cname});")
        elif op in ("exp", "log", "row_mean", "col_mean"):
            self.emit(f"kerna_{op}(ctx, &{out}, &{args[0]});")
        elif op == "div":
            self.emit(f"kerna_div(ctx, &{out}, &{args[0]}, &{args[1]});")
        elif op == "layernorm":
            self.emit(f"kerna_layernorm(ctx, &{out}, &{args[0]}, {v.eps_cname});")
        else:
            self.error(f"internal: unsupported autodiff op {op}", v.node)

    def emit_grad_backward_op(self, v, plan):
        vs = lambda i: plan.values[i].var_cname
        ad = lambda i: plan.values[i].adj_cname
        out_adj = v.adj_cname
        args = [vs(i) for i in v.inputs]
        adjs = [ad(i) for i in v.inputs]
        op = v.op
        if op == "matmul":
            self.emit(f"kerna_grad_matmul_a(ctx, &{adjs[0]}, &{out_adj}, &{args[1]});")
            self.emit(f"kerna_grad_matmul_b(ctx, &{adjs[1]}, &{args[0]}, &{out_adj});")
        elif op in ("add", "sub", "mul"):
            self.emit(f"kerna_grad_{op}(ctx, &{adjs[0]}, &{adjs[1]}, &{out_adj}, &{args[0]}, &{args[1]});")
        elif op in ("relu", "gelu", "rmsnorm", "sigmoid", "silu"):
            self.emit(f"kerna_grad_{op}(&{adjs[0]}, &{out_adj}, &{args[0]});")
        elif op == "softmax":
            self.emit(f"kerna_grad_softmax(&{adjs[0]}, &{out_adj}, &{v.var_cname});")
        elif op == "transpose":
            self.emit(f"kerna_grad_transpose(&{adjs[0]}, &{out_adj});")
        elif op == "scale":
            self.emit(f"kerna_grad_scale(&{adjs[0]}, &{out_adj}, {v.alpha_cname});")
        elif op == "mse_loss":
            self.emit(f"kerna_grad_mse(&{adjs[0]}, &{adjs[1]}, &{out_adj}, &{args[0]}, &{args[1]});")
        elif op == "cross_entropy":
            self.emit(f"kerna_grad_cross_entropy(ctx, &{adjs[0]}, &{adjs[1]}, &{out_adj}, &{args[0]}, &{args[1]});")
        elif op == "swiglu":
            self.emit(f"kerna_grad_swiglu(ctx, &{adjs[0]}, &{adjs[1]}, &{adjs[2]}, &{out_adj}, &{args[0]}, &{args[1]}, &{args[2]}, &{v.gate_cname}, &{v.up_cname});")
        elif op == "rope":
            self.emit(f"kerna_grad_rope(&{adjs[0]}, &{out_adj}, {v.period_cname});")
        elif op == "flash_attn_rope":
            self.emit(
                f"kerna_grad_flash_attn_rope(ctx, &{adjs[0]}, &{adjs[1]}, &{adjs[2]}, "
                f"&{out_adj}, &{args[0]}, &{args[1]}, &{args[2]}, &{v.var_cname}, "
                f"{v.period_cname}, {v.scale_cname}, {v.causal_cname}, {v.hq_cname});")
        elif op == "engram_lookup":
            # ids (adjs[0]) is a non-differentiable integer token tensor: no adjoint update.
            self.emit(f"kerna_grad_engram(ctx, &{adjs[1]}, &{adjs[2]}, &{out_adj}, &{args[0]}, &{args[1]}, &{args[2]});")
        elif op == "gdn_scan":
            self.emit(
                f"kerna_grad_gdn_scan(ctx, &{adjs[0]}, &{adjs[1]}, &{adjs[2]}, &{adjs[3]}, &{adjs[4]}, "
                f"&{out_adj}, &{args[0]}, &{args[1]}, &{args[2]}, &{args[3]}, &{args[4]});")
        elif op == "gdn2_scan":
            self.emit(
                f"kerna_grad_gdn2_scan(ctx, &{adjs[0]}, &{adjs[1]}, &{adjs[2]}, &{adjs[3]}, &{adjs[4]}, &{adjs[5]}, "
                f"&{out_adj}, &{args[0]}, &{args[1]}, &{args[2]}, &{args[3]}, &{args[4]}, &{args[5]}, {v.h_lit});")
        elif op == "cfdn_scan":
            self.emit(
                f"kerna_grad_cfdn_scan(ctx, &{adjs[0]}, &{adjs[1]}, &{adjs[2]}, &{adjs[3]}, "
                f"&{adjs[4]}, &{adjs[5]}, &{adjs[6]}, &{adjs[7]}, &{out_adj}, "
                f"&{args[0]}, &{args[1]}, &{args[2]}, &{args[3]}, &{args[4]}, &{args[5]}, "
                f"&{args[6]}, &{args[7]}, {v.h_lit});")
        elif op == "gram_cos_loss":
            self.emit(f"kerna_grad_gram_cos(ctx, &{adjs[0]}, &{adjs[1]}, &{out_adj}, &{args[0]}, &{args[1]});")
        elif op in ("tensor_row", "tensor_col"):
            self.emit(f"kerna_grad_{op}(&{adjs[0]}, &{out_adj}, {v.index_cname});")
        elif op == "reshape":
            self.emit(f"kerna_grad_reshape(&{adjs[0]}, &{out_adj});")
        elif op == "tensor_slice":
            self.emit(f"kerna_grad_tensor_slice(&{adjs[0]}, &{out_adj}, {v.r0_cname}, {v.r1_cname}, {v.c0_cname}, {v.c1_cname});")
        elif op == "exp":
            self.emit(f"kerna_grad_exp(&{adjs[0]}, &{out_adj}, &{v.var_cname});")
        elif op == "log":
            self.emit(f"kerna_grad_log(&{adjs[0]}, &{out_adj}, &{args[0]});")
        elif op == "div":
            self.emit(f"kerna_grad_div(ctx, &{adjs[0]}, &{adjs[1]}, &{out_adj}, &{args[0]}, &{args[1]});")
        elif op in ("row_mean", "col_mean"):
            self.emit(f"kerna_grad_{op}(&{adjs[0]}, &{out_adj});")
        elif op == "layernorm":
            self.emit(f"kerna_grad_layernorm(&{adjs[0]}, &{out_adj}, &{args[0]}, {v.eps_cname});")
        else:
            self.error(f"internal: unsupported autodiff backward op {op}", v.node)

    # ---- statements ----
    def gen_block_stmts(self, block):
        for stmt in block.stmts:
            self.gen_stmt(stmt)

    def gen_stmt(self, stmt):
        k = stmt.kind
        if k == "VarDecl":
            self.gen_var_decl(stmt)
        elif k == "Assign":
            lv = self.emit_lvalue(stmt.target)
            val = self.emit_expr(stmt.value)
            tty = getattr(stmt.target, "type", None)
            if stmt.op == "=" and tty is not None and tty.kind == "tensor":
                # v1.29.0 (P0): a tensor binding declared in an enclosing scope
                # keeps its own arena slab. Assigning it inside a loop or arena
                # block would otherwise rebind it to the iteration's transient
                # slab, which kerna_arena_restore() frees at the end of the
                # iteration; later allocations then overwrite its data silently.
                # Copy into the binding's persistent slab instead (no new
                # allocation; memplan already accounts the RHS temporary).
                root = stmt.target
                while root.kind in ("Field", "Index"):
                    root = root.base
                rsym = getattr(root, "sym", None) if root.kind == "Ident" else None
                d = self.tensor_decl_depth.get(rsym.cname, 0) if rsym is not None else 0
                if len(self.marks) > d:
                    self.emit(f"if (({lv}).d != ({val}).d) kerna_tensor_copy(&({lv}), &({val}));")
                    return
            self.emit(f"{lv} {stmt.op} {val};")
        elif k == "If":
            cond = self.emit_expr(stmt.cond)
            self.emit(f"if ({cond}) {{")
            self.indent += 1
            self.gen_block_stmts(stmt.then)
            self.indent -= 1
            if stmt.else_ is not None:
                self.emit("} else {")
                self.indent += 1
                if stmt.else_.kind == "If":
                    self.gen_stmt(stmt.else_)
                else:
                    self.gen_block_stmts(stmt.else_)
                self.indent -= 1
            self.emit("}")
        elif k == "While":
            cond = self.emit_expr(stmt.cond)
            self.emit(f"while ({cond}) {{")
            self.indent += 1
            mk = self.fresh_mark()
            self.emit(f"size_t {mk} = kerna_arena_save(&ctx->arena);")
            self.marks.append(("loop", mk))
            self.gen_block_stmts(stmt.body)
            self.marks.pop()
            self.emit(f"kerna_arena_restore(&ctx->arena, {mk});")
            self.indent -= 1
            self.emit("}")
        elif k == "For":
            start = self.emit_expr(stmt.start)
            end = self.emit_expr(stmt.end)
            iv = stmt.sym.cname
            self.emit(f"for (int32_t {iv} = {start}; {iv} < {end}; ++{iv}) {{")
            self.indent += 1
            mk = self.fresh_mark()
            self.emit(f"size_t {mk} = kerna_arena_save(&ctx->arena);")
            self.marks.append(("loop", mk))
            self.gen_block_stmts(stmt.body)
            self.marks.pop()
            self.emit(f"kerna_arena_restore(&ctx->arena, {mk});")
            self.indent -= 1
            self.emit("}")
        elif k == "Return":
            if stmt.value is None:
                self.emit("return;")
            else:
                val = self.emit_expr(stmt.value)
                self.emit(f"return {val};")
        elif k in ("Break", "Continue"):
            # Restore all arena marks up to and including the innermost loop mark.
            idx = None
            for i in range(len(self.marks) - 1, -1, -1):
                if self.marks[i][0] == "loop":
                    idx = i
                    break
            if idx is not None:
                for _, mk in reversed(self.marks[idx:]):
                    self.emit(f"kerna_arena_restore(&ctx->arena, {mk});")
            self.emit("break;" if k == "Break" else "continue;")
        elif k == "ArenaBlock":
            self.emit("{")
            self.indent += 1
            mk = self.fresh_mark()
            self.emit(f"size_t {mk} = kerna_arena_save(&ctx->arena);")
            self.marks.append(("arena", mk))
            self.gen_block_stmts(stmt.body)
            self.marks.pop()
            self.emit(f"kerna_arena_restore(&ctx->arena, {mk});")
            self.indent -= 1
            self.emit("}")
        elif k == "ExprStmt":
            val = self.emit_expr(stmt.expr)
            if val is not None:
                self.emit(f"(void)({val});")
        else:
            self.error(f"unsupported statement {k}", stmt)

    def gen_var_decl(self, stmt):
        ty = stmt.sym.type
        cname = stmt.sym.cname
        if ty.kind == "array":
            if stmt.init.kind != "ArrayLit":
                self.error("array variables must be initialized with an array literal", stmt)
            vals = [self.emit_expr(e) for e in stmt.init.elems]
            self.emit(f"{self.ctype(ty.elem)} {cname}[{ty.length}] = {{ {', '.join(vals)} }};")
        else:
            val = self.emit_expr(stmt.init)
            if ty.kind == "tensor" and stmt.mutable and not init_is_fresh_tensor(stmt.init):
                # v1.29.0 (P0): a mutable tensor binding initialized from a value
                # that lives elsewhere (e.g. `let mut h = z` or a helper call)
                # gets its own dedicated slab, so in-loop assignment (which
                # writes into the binding's slab, see gen_stmt Assign) can never
                # mutate the aliased source tensor.
                rows, cols = self.tdims(ty)
                self.emit(f"KernaTensor {cname} = kerna_tensor_alloc(ctx, {rows}, {cols});")
                self.emit(f"kerna_tensor_copy(&{cname}, &({val}));")
            else:
                self.emit(f"{self.ctype(ty)} {cname} = {val};")
        if ty.kind == "tensor":
            # Scope depth of the declaration: assignments inside a deeper
            # loop/arena scope must copy into this slab (see gen_stmt Assign).
            self.tensor_decl_depth[cname] = len(self.marks)
        if ty.kind == "tensor" and stmt.name in self.adamw_names:
            self.emit(f"kerna_adamw_bind(ctx, &{cname});")
        if ty.kind == "tensor" and stmt.name in self.q8_names:
            self.emit(f"kerna_q8_bind(ctx, &{cname});")
        if ty.kind == "tensor" and stmt.name in self.lut_names:
            self.emit(f"kerna_lut_bind(ctx, &{cname});")
        if ty.kind == "tensor" and stmt.name in self.lut_gsearch_names:
            self.emit(f"kerna_lut_bind_gsearch(ctx, &{cname});")
        if ty.kind == "tensor" and stmt.name in self.lut_idelta_names:
            self.emit(f"kerna_lut_bind_gsearch_idelta(ctx, &{cname});")

    def emit_lvalue(self, expr):
        if expr.kind == "Ident":
            return expr.sym.cname
        if expr.kind == "Field":
            return f"{self.emit_lvalue(expr.base)}.f_{expr.field}"
        if expr.kind == "Index":
            base = self.emit_lvalue(expr.base)
            idx = self.emit_expr(expr.index)
            return f"{base}[{idx}]"
        self.error("expression is not an lvalue", expr)

    # ---- expressions ----
    def emit_expr(self, expr):
        k = expr.kind
        if k == "IntLit":
            ty = expr.type
            text = expr.text
            if ty.is_float():
                body = text if ("." in text or "e" in text or "E" in text) else text + ".0"
                return f"({body}f)" if ty == F32 else f"({body})"
            if ty == I64:
                return f"({text}LL)"
            return f"({text})"
        if k == "FloatLit":
            text = repr(expr.value)
            if "e" not in text and "E" not in text and "." not in text:
                text += ".0"
            if expr.type == F64:
                return f"({text})"
            return f"({text}f)"
        if k == "BoolLit":
            return "true" if expr.value else "false"
        if k == "StrLit":
            return c_escape(expr.value)
        if k == "Ident":
            return expr.sym.cname
        if k == "Unary":
            v = self.emit_expr(expr.operand)
            return f"({expr.op}{v})"
        if k == "Binary":
            l = self.emit_expr(expr.left)
            r = self.emit_expr(expr.right)
            return f"({l} {expr.op} {r})"
        if k == "Call":
            return self.emit_call(expr)
        if k == "Field":
            base = self.emit_expr(expr.base)
            return f"{base}.f_{expr.field}"
        if k == "Index":
            base = self.emit_expr(expr.base)
            idx = self.emit_expr(expr.index)
            return f"{base}[{idx}]"
        if k == "StructInit":
            sinfo = expr.struct_info
            vals = {fi.name: fi.value for fi in expr.fields}
            ordered = []
            for fname, _ in sinfo.fields:
                v = self.emit_expr(vals[fname])
                ordered.append(f".f_{fname} = {v}")
            return f"({sinfo.cname}){{ {', '.join(ordered)} }}"
        self.error(f"unsupported expression {k}", expr)

    def emit_call(self, expr):
        tk = getattr(expr, "target_kind", None)
        if tk in ("user", "grad"):
            vals = [self.emit_expr(a) for a in expr.args]
            finfo = expr.fn_info
            call = f"{finfo.cname}(ctx"
            if vals:
                call += ", " + ", ".join(vals)
            call += ")"
            ret = finfo.ret
            if ret == VOID:
                self.emit(call + ";")
                return None
            if tk == "grad" or ret.kind in ("tensor", "struct"):
                tmp = self.fresh_tmp()
                self.emit(f"{self.ctype(ret)} {tmp} = {call};")
                return tmp
            return call
        name = expr.builtin
        args = expr.args
        if name in ("print", "println"):
            for a in args:
                if a.kind == "StrLit":
                    self.emit(f"kerna_print_str({c_escape(a.value)});")
                    continue
                v = self.emit_expr(a)
                t = a.type
                if t.kind == "tensor":
                    self.emit(f"kerna_print_tensor(&({v}));")
                elif t == F32:
                    self.emit(f"kerna_print_f32({v});")
                elif t == F64:
                    self.emit(f"kerna_print_f64({v});")
                elif t == I32:
                    self.emit(f"kerna_print_i32({v});")
                elif t == I64:
                    self.emit(f"kerna_print_i64({v});")
                elif t == BOOL:
                    self.emit(f"kerna_print_bool({v});")
                elif t.kind == "string":
                    self.emit(f"kerna_print_str({v});")
                else:
                    self.error(f"cannot print type {t}", a)
            if name == "println":
                self.emit('kerna_print_str("\\n");')
            return None
        if name == "load_f32":
            # v1.32.0 (B3): binary f32 file -> fresh arena tensor.  Kernel checks
            # shape args against the annotated shape and the exact byte length.
            path = self.emit_expr(args[0])
            r = self.emit_expr(args[1])
            c = self.emit_expr(args[2])
            rows, cols = self.tdims(expr.type)
            tmp = self.fresh_tmp()
            self.emit(f"KernaTensor {tmp} = kerna_load_f32(ctx, {path}, (int32_t)({r}), (int32_t)({c}), {rows}, {cols});")
            return tmp
        if name == "save_f32":
            path = self.emit_expr(args[0])
            t = self.emit_expr(args[1])
            self.emit(f"kerna_save_f32({path}, {self.addr(t)});")
            return None
        if name == "print_tensor":
            t = self.emit_expr(args[0])
            if len(args) == 2:
                n = self.emit_expr(args[1])
                self.emit(f"kerna_print_tensor_n({self.addr(t)}, (int32_t)({n}));")
            else:
                self.emit(f"kerna_print_tensor({self.addr(t)});")
            return None
        if name == "assert":
            v = self.emit_expr(args[0])
            self.emit(f'kerna_assert({v}, "assertion failed at line {expr.line}");')
            return None
        if name == "now_ms":
            return "kerna_now_ms()"
        if name in ("zeros", "ones", "full", "rand"):
            prepared = []
            if name == "full":
                prepared = [self.emit_expr(args[0])]
            elif name == "rand":
                prepared = [self.emit_expr(args[0]), self.emit_expr(args[1])]
            rows, cols = self.tdims(expr.type)
            tmp = self.fresh_tmp()
            self.emit(f"KernaTensor {tmp} = kerna_tensor_alloc(ctx, {rows}, {cols});")
            if name == "zeros":
                self.emit(f"kerna_tensor_fill(&{tmp}, 0.0f);")
            elif name == "ones":
                self.emit(f"kerna_tensor_fill(&{tmp}, 1.0f);")
            elif name == "full":
                self.emit(f"kerna_tensor_fill(&{tmp}, (float)({prepared[0]}));")
            elif name == "rand":
                self.emit(f"kerna_tensor_rand(&{tmp}, (int32_t)({prepared[0]}), (float)({prepared[1]}));")
            return tmp
        if name == "flash_attn_decode_kaxis":
            q = self.emit_expr(args[0])
            k = self.emit_expr(args[1])
            v = self.emit_expr(args[2])
            kc = self.emit_expr(args[3])
            vc = self.emit_expr(args[4])
            kaux = self.emit_expr(args[5])
            kst = self.emit_expr(args[6])
            pos = self.emit_expr(args[7])
            period = self.emit_expr(args[8]) if len(args) > 8 else "0"
            scale = self.emit_expr(args[9]) if len(args) > 9 else "0.0f"
            hq = self.emit_expr(args[10]) if len(args) > 10 else "1"
            kb = self.emit_expr(args[11]) if len(args) > 11 else "8"
            vb = self.emit_expr(args[12]) if len(args) > 12 else "8"
            kg = self.emit_expr(args[13]) if len(args) > 13 else "0"
            rows, cols = self.tdims(expr.type)
            tmp = self.fresh_tmp()
            self.emit(f"KernaTensor {tmp} = kerna_tensor_alloc(ctx, {rows}, {cols});")
            self.emit(
                f"kerna_flash_attn_decode_kaxis(ctx, &{tmp}, {self.addr(q)}, {self.addr(k)}, {self.addr(v)}, "
                f"{self.addr(kc)}, {self.addr(vc)}, {self.addr(kaux)}, {self.addr(kst)}, (int32_t)({pos}), "
                f"(int32_t)({period}), (float)({scale}), (int32_t)({hq}), (int32_t)({kb}), (int32_t)({vb}), "
                f"(int32_t)({kg}));")
            return tmp
        if name == "flash_attn_decode_gala_pc4":
            q = self.emit_expr(args[0])
            k = self.emit_expr(args[1])
            v = self.emit_expr(args[2])
            kc = self.emit_expr(args[3])
            vc = self.emit_expr(args[4])
            kaux = self.emit_expr(args[5])
            vaux = self.emit_expr(args[6])
            kst = self.emit_expr(args[7])
            vst = self.emit_expr(args[8])
            pos = self.emit_expr(args[9])
            period = self.emit_expr(args[10]) if len(args) > 10 else "0"
            scale = self.emit_expr(args[11]) if len(args) > 11 else "0.0f"
            hq = self.emit_expr(args[12]) if len(args) > 12 else "1"
            grp = self.emit_expr(args[13]) if len(args) > 13 else "128"
            rows, cols = self.tdims(expr.type)
            tmp = self.fresh_tmp()
            self.emit(f"KernaTensor {tmp} = kerna_tensor_alloc(ctx, {rows}, {cols});")
            self.emit(
                f"kerna_flash_attn_decode_gala_pc4(ctx, &{tmp}, {self.addr(q)}, {self.addr(k)}, {self.addr(v)}, "
                f"{self.addr(kc)}, {self.addr(vc)}, {self.addr(kaux)}, {self.addr(vaux)}, {self.addr(kst)}, "
                f"{self.addr(vst)}, (int32_t)({pos}), (int32_t)({period}), (float)({scale}), (int32_t)({hq}), "
                f"(int32_t)({grp}));")
            return tmp
        if name == "flash_attn_decode_kvarn":
            q = self.emit_expr(args[0])
            k = self.emit_expr(args[1])
            v = self.emit_expr(args[2])
            kc = self.emit_expr(args[3])
            vc = self.emit_expr(args[4])
            kaux = self.emit_expr(args[5])
            vaux = self.emit_expr(args[6])
            kst = self.emit_expr(args[7])
            vst = self.emit_expr(args[8])
            pos = self.emit_expr(args[9])
            period = self.emit_expr(args[10]) if len(args) > 10 else "0"
            scale = self.emit_expr(args[11]) if len(args) > 11 else "0.0f"
            hq = self.emit_expr(args[12]) if len(args) > 12 else "1"
            tile = self.emit_expr(args[13]) if len(args) > 13 else "128"
            kb = self.emit_expr(args[14]) if len(args) > 14 else "4"
            vb = self.emit_expr(args[15]) if len(args) > 15 else "2"
            rot = self.emit_expr(args[16]) if len(args) > 16 else "1"
            rows, cols = self.tdims(expr.type)
            tmp = self.fresh_tmp()
            self.emit(f"KernaTensor {tmp} = kerna_tensor_alloc(ctx, {rows}, {cols});")
            self.emit(
                f"kerna_flash_attn_decode_kvarn(ctx, &{tmp}, {self.addr(q)}, {self.addr(k)}, {self.addr(v)}, "
                f"{self.addr(kc)}, {self.addr(vc)}, {self.addr(kaux)}, {self.addr(vaux)}, {self.addr(kst)}, "
                f"{self.addr(vst)}, (int32_t)({pos}), (int32_t)({period}), (float)({scale}), (int32_t)({hq}), "
                f"(int32_t)({tile}), (int32_t)({kb}), (int32_t)({vb}), (int32_t)({rot}));")
            return tmp
        if name in ("matmul_bf16", "add_bf16"):
            a = self.emit_expr(args[0])
            b = self.emit_expr(args[1])
            rows, cols = self.tdims(expr.type)
            tmp = self.fresh_tmp()
            self.emit(f"KernaTensor {tmp} = kerna_tensor_alloc(ctx, {rows}, {cols});")
            cname = "kerna_matmul_bf16" if name == "matmul_bf16" else "kerna_add_bf16"
            self.emit(f"{cname}(ctx, &{tmp}, {self.addr(a)}, {self.addr(b)});")
            return tmp
        if name == "cast_bf16":
            a = self.emit_expr(args[0])
            rows, cols = self.tdims(expr.type)
            tmp = self.fresh_tmp()
            self.emit(f"KernaTensor {tmp} = kerna_tensor_alloc(ctx, {rows}, {cols});")
            self.emit(f"kerna_cast_bf16(ctx, &{tmp}, {self.addr(a)});")
            return tmp
        if name == "bf16_hw_enabled":
            return "kerna_bf16_path_avx512()"
        if name in ("matmul", "add", "sub", "mul", "div", "mse_loss", "cross_entropy"):
            a = self.emit_expr(args[0])
            b = self.emit_expr(args[1])
            rows, cols = self.tdims(expr.type)
            tmp = self.fresh_tmp()
            self.emit(f"KernaTensor {tmp} = kerna_tensor_alloc(ctx, {rows}, {cols});")
            cname = {"mse_loss": "kerna_mse_loss", "cross_entropy": "kerna_cross_entropy"}.get(name, "kerna_" + name)
            self.emit(f"{cname}(ctx, &{tmp}, {self.addr(a)}, {self.addr(b)});")
            return tmp
        if name in ("relu", "gelu", "rmsnorm", "softmax", "transpose", "sigmoid", "silu"):
            a = self.emit_expr(args[0])
            rows, cols = self.tdims(expr.type)
            tmp = self.fresh_tmp()
            self.emit(f"KernaTensor {tmp} = kerna_tensor_alloc(ctx, {rows}, {cols});")
            self.emit(f"kerna_{name}(ctx, &{tmp}, {self.addr(a)});")
            return tmp
        if name in ("exp", "log", "row_mean", "col_mean") and expr.type.kind == "tensor":
            # v1.31.0: tensor exp/log (scalar exp/log stay on the libm path
            # below) + axis means; each materialises a fresh slab.
            a = self.emit_expr(args[0])
            rows, cols = self.tdims(expr.type)
            tmp = self.fresh_tmp()
            self.emit(f"KernaTensor {tmp} = kerna_tensor_alloc(ctx, {rows}, {cols});")
            self.emit(f"kerna_{name}(ctx, &{tmp}, {self.addr(a)});")
            return tmp
        if name == "layernorm":
            a = self.emit_expr(args[0])
            eps = self.emit_expr(args[1])
            rows, cols = self.tdims(expr.type)
            tmp = self.fresh_tmp()
            self.emit(f"KernaTensor {tmp} = kerna_tensor_alloc(ctx, {rows}, {cols});")
            self.emit(f"kerna_layernorm(ctx, &{tmp}, {self.addr(a)}, (float)({eps}));")
            return tmp
        if name == "tensor_slice":
            a = self.emit_expr(args[0])
            r0 = self.emit_expr(args[1])
            r1 = self.emit_expr(args[2])
            c0 = self.emit_expr(args[3])
            c1 = self.emit_expr(args[4])
            rows, cols = self.tdims(expr.type)
            tmp = self.fresh_tmp()
            self.emit(f"KernaTensor {tmp} = kerna_tensor_alloc(ctx, {rows}, {cols});")
            self.emit(
                f"kerna_tensor_slice(ctx, &{tmp}, {self.addr(a)}, (int32_t)({r0}), (int32_t)({r1}), "
                f"(int32_t)({c0}), (int32_t)({c1}));")
            return tmp
        if name == "scale":
            a = self.emit_expr(args[0])
            alpha = self.emit_expr(args[1])
            rows, cols = self.tdims(expr.type)
            tmp = self.fresh_tmp()
            self.emit(f"KernaTensor {tmp} = kerna_tensor_alloc(ctx, {rows}, {cols});")
            self.emit(f"kerna_scale(ctx, &{tmp}, {self.addr(a)}, (float)({alpha}));")
            return tmp
        if name == "sgd":
            w = self.emit_expr(args[0])
            g = self.emit_expr(args[1])
            lr = self.emit_expr(args[2])
            self.emit(f"kerna_sgd(ctx, {self.addr(w)}, {self.addr(g)}, (float)({lr}));")
            return None
        if name == "adamw":
            w = self.emit_expr(args[0])
            g = self.emit_expr(args[1])
            scalars = [self.emit_expr(x) for x in args[2:7]]
            step = self.emit_expr(args[7])
            self.emit(
                f"kerna_adamw(ctx, {self.addr(w)}, {self.addr(g)}, "
                f"(float)({scalars[0]}), (float)({scalars[1]}), (float)({scalars[2]}), "
                f"(float)({scalars[3]}), (float)({scalars[4]}), (int32_t)({step}));"
            )
            return None
        if name == "tensor_sum":
            a = self.emit_expr(args[0])
            return f"kerna_tensor_sum({self.addr(a)})"
        if name == "tensor_at":
            a = self.emit_expr(args[0])
            idx = self.emit_expr(args[1])
            return f"kerna_tensor_at({self.addr(a)}, (int32_t)({idx}))"
        if name in ("tensor_row", "tensor_col"):
            a = self.emit_expr(args[0])
            idx = self.emit_expr(args[1])
            rows, cols = self.tdims(expr.type)
            tmp = self.fresh_tmp()
            self.emit(f"KernaTensor {tmp} = kerna_tensor_alloc(ctx, {rows}, {cols});")
            self.emit(f"kerna_{name}(ctx, &{tmp}, {self.addr(a)}, (int32_t)({idx}));")
            return tmp
        if name == "reshape":
            a = self.emit_expr(args[0])
            rows, cols = self.tdims(expr.type)
            tmp = self.fresh_tmp()
            self.emit(f"KernaTensor {tmp} = kerna_tensor_alloc(ctx, {rows}, {cols});")
            self.emit(f"kerna_reshape(ctx, &{tmp}, {self.addr(a)});")
            return tmp
        if name == "swiglu":
            x = self.emit_expr(args[0])
            wg = self.emit_expr(args[1])
            wu = self.emit_expr(args[2])
            rows, cols = self.tdims(expr.type)
            tmp = self.fresh_tmp()
            self.emit(f"KernaTensor {tmp} = kerna_tensor_alloc(ctx, {rows}, {cols});")
            self.emit(f"kerna_swiglu(ctx, &{tmp}, {self.addr(x)}, {self.addr(wg)}, {self.addr(wu)});")
            return tmp
        if name == "rope":
            a = self.emit_expr(args[0])
            period = self.emit_expr(args[1]) if len(args) > 1 else "0"
            rows, cols = self.tdims(expr.type)
            tmp = self.fresh_tmp()
            self.emit(f"KernaTensor {tmp} = kerna_tensor_alloc(ctx, {rows}, {cols});")
            self.emit(f"kerna_rope(ctx, &{tmp}, {self.addr(a)}, (int32_t)({period}));")
            return tmp
        if name == "flash_attn_rope":
            q = self.emit_expr(args[0])
            k = self.emit_expr(args[1])
            v = self.emit_expr(args[2])
            period = self.emit_expr(args[3]) if len(args) > 3 else "0"
            scale = self.emit_expr(args[4]) if len(args) > 4 else "0.0f"
            causal = self.emit_expr(args[5]) if len(args) > 5 else "0"
            hq = self.emit_expr(args[6]) if len(args) > 6 else "1"
            rows, cols = self.tdims(expr.type)
            tmp = self.fresh_tmp()
            self.emit(f"KernaTensor {tmp} = kerna_tensor_alloc(ctx, {rows}, {cols});")
            self.emit(
                f"kerna_flash_attn_rope(ctx, &{tmp}, {self.addr(q)}, {self.addr(k)}, {self.addr(v)}, "
                f"(int32_t)({period}), (float)({scale}), (int32_t)({causal}), (int32_t)({hq}));")
            return tmp
        if name == "flash_attn_decode":
            q = self.emit_expr(args[0])
            k = self.emit_expr(args[1])
            v = self.emit_expr(args[2])
            kc = self.emit_expr(args[3])
            vc = self.emit_expr(args[4])
            pos = self.emit_expr(args[5])
            period = self.emit_expr(args[6]) if len(args) > 6 else "0"
            scale = self.emit_expr(args[7]) if len(args) > 7 else "0.0f"
            hq = self.emit_expr(args[8]) if len(args) > 8 else "1"
            rows, cols = self.tdims(expr.type)
            tmp = self.fresh_tmp()
            self.emit(f"KernaTensor {tmp} = kerna_tensor_alloc(ctx, {rows}, {cols});")
            self.emit(
                f"kerna_flash_attn_decode(ctx, &{tmp}, {self.addr(q)}, {self.addr(k)}, {self.addr(v)}, "
                f"{self.addr(kc)}, {self.addr(vc)}, (int32_t)({pos}), (int32_t)({period}), "
                f"(float)({scale}), (int32_t)({hq}));")
            return tmp
        if name == "flash_attn_decode_i8":
            q = self.emit_expr(args[0])
            k = self.emit_expr(args[1])
            v = self.emit_expr(args[2])
            kc = self.emit_expr(args[3])
            vc = self.emit_expr(args[4])
            pos = self.emit_expr(args[5])
            period = self.emit_expr(args[6]) if len(args) > 6 else "0"
            scale = self.emit_expr(args[7]) if len(args) > 7 else "0.0f"
            hq = self.emit_expr(args[8]) if len(args) > 8 else "1"
            rows, cols = self.tdims(expr.type)
            tmp = self.fresh_tmp()
            self.emit(f"KernaTensor {tmp} = kerna_tensor_alloc(ctx, {rows}, {cols});")
            self.emit(
                f"kerna_flash_attn_decode_i8(ctx, &{tmp}, {self.addr(q)}, {self.addr(k)}, {self.addr(v)}, "
                f"{self.addr(kc)}, {self.addr(vc)}, (int32_t)({pos}), (int32_t)({period}), "
                f"(float)({scale}), (int32_t)({hq}));")
            return tmp
        if name == "flash_attn_decode_gala_i84":
            q = self.emit_expr(args[0])
            k = self.emit_expr(args[1])
            v = self.emit_expr(args[2])
            kc = self.emit_expr(args[3])
            vc = self.emit_expr(args[4])
            pos = self.emit_expr(args[5])
            period = self.emit_expr(args[6]) if len(args) > 6 else "0"
            scale = self.emit_expr(args[7]) if len(args) > 7 else "0.0f"
            hq = self.emit_expr(args[8]) if len(args) > 8 else "1"
            if len(args) > 9:
                pd = self.emit_expr(args[9])
            else:
                # same default as sema: last dh/4 dims (rounded down to even) are positional
                DQ = self.tdims(expr.type)[1]
                hqv = args[8].value if len(args) > 8 and getattr(args[8], "kind", None) == "IntLit" else 1
                dh = DQ // hqv if hqv > 0 else DQ
                pd = str((dh // 4) & ~1)
            sf16 = self.emit_expr(args[10]) if len(args) > 10 else "0"
            rows, cols = self.tdims(expr.type)
            tmp = self.fresh_tmp()
            self.emit(f"KernaTensor {tmp} = kerna_tensor_alloc(ctx, {rows}, {cols});")
            self.emit(
                f"kerna_flash_attn_decode_gala_i84(ctx, &{tmp}, {self.addr(q)}, {self.addr(k)}, {self.addr(v)}, "
                f"{self.addr(kc)}, {self.addr(vc)}, (int32_t)({pos}), (int32_t)({period}), "
                f"(float)({scale}), (int32_t)({hq}), (int32_t)({pd}), (int32_t)({sf16}));")
            return tmp
        if name == "top_k_idx":
            x = self.emit_expr(args[0])
            k = self.emit_expr(args[1])
            rows, cols = self.tdims(expr.type)
            tmp = self.fresh_tmp()
            self.emit(f"KernaTensor {tmp} = kerna_tensor_alloc(ctx, {rows}, {cols});")
            self.emit(f"kerna_top_k_idx(ctx, &{tmp}, {self.addr(x)}, (int32_t)({k}));")
            return tmp
        if name == "argmax":
            x = self.emit_expr(args[0])
            return f"kerna_argmax(ctx, {self.addr(x)})"
        if name == "sample_topk_topp":
            x = self.emit_expr(args[0])
            k = self.emit_expr(args[1])
            tp = self.emit_expr(args[2])
            temp = self.emit_expr(args[3])
            seed = self.emit_expr(args[4])
            rows, cols = self.tdims(expr.type)
            tmp = self.fresh_tmp()
            self.emit(f"KernaTensor {tmp} = kerna_tensor_alloc(ctx, {rows}, {cols});")
            self.emit(
                f"kerna_sample_topk_topp(ctx, &{tmp}, {self.addr(x)}, (int32_t)({k}), "
                f"(float)({tp}), (float)({temp}), (int32_t)({seed}));")
            return tmp
        if name == "gdn_verify_tree":
            q = self.emit_expr(args[0])
            k = self.emit_expr(args[1])
            v = self.emit_expr(args[2])
            wb = self.emit_expr(args[3])
            wa = self.emit_expr(args[4])
            parents = self.emit_expr(args[5])
            state0 = self.emit_expr(args[6])
            rows, cols = self.tdims(expr.type)
            tmp = self.fresh_tmp()
            self.emit(f"KernaTensor {tmp} = kerna_tensor_alloc(ctx, {rows}, {cols});")
            self.emit(
                f"kerna_gdn_verify_tree(ctx, &{tmp}, {self.addr(q)}, {self.addr(k)}, "
                f"{self.addr(v)}, {self.addr(wb)}, {self.addr(wa)}, {self.addr(parents)}, "
                f"{self.addr(state0)});")
            return tmp
        if name == "gdn_verify_tree_i8":
            q = self.emit_expr(args[0])
            k = self.emit_expr(args[1])
            v = self.emit_expr(args[2])
            wb = self.emit_expr(args[3])
            wa = self.emit_expr(args[4])
            parents = self.emit_expr(args[5])
            state0 = self.emit_expr(args[6])
            rows, cols = self.tdims(expr.type)
            tmp = self.fresh_tmp()
            self.emit(f"KernaTensor {tmp} = kerna_tensor_alloc(ctx, {rows}, {cols});")
            self.emit(
                f"kerna_gdn_verify_tree_i8(ctx, &{tmp}, {self.addr(q)}, {self.addr(k)}, "
                f"{self.addr(v)}, {self.addr(wb)}, {self.addr(wa)}, {self.addr(parents)}, "
                f"{self.addr(state0)});")
            return tmp
        if name == "gdn_verify_tree_i8c":
            q = self.emit_expr(args[0])
            k = self.emit_expr(args[1])
            v = self.emit_expr(args[2])
            wb = self.emit_expr(args[3])
            wa = self.emit_expr(args[4])
            parents = self.emit_expr(args[5])
            state0 = self.emit_expr(args[6])
            rows, cols = self.tdims(expr.type)
            tmp = self.fresh_tmp()
            self.emit(f"KernaTensor {tmp} = kerna_tensor_alloc(ctx, {rows}, {cols});")
            self.emit(
                f"kerna_gdn_verify_tree_i8c(ctx, &{tmp}, {self.addr(q)}, {self.addr(k)}, "
                f"{self.addr(v)}, {self.addr(wb)}, {self.addr(wa)}, {self.addr(parents)}, "
                f"{self.addr(state0)});")
            return tmp
        if name == "gdn_tree_slots":
            parents = self.emit_expr(args[0])
            return f"kerna_gdn_tree_slots({self.addr(parents)})"
        if name == "gdn_step_rebasis":
            q = self.emit_expr(args[0])
            k = self.emit_expr(args[1])
            v = self.emit_expr(args[2])
            wb = self.emit_expr(args[3])
            wa = self.emit_expr(args[4])
            U = self.emit_expr(args[5])
            M = self.emit_expr(args[6])
            r = self.emit_expr(args[7])
            pos = self.emit_expr(args[8])
            rows, cols = self.tdims(expr.type)
            tmp = self.fresh_tmp()
            self.emit(f"KernaTensor {tmp} = kerna_tensor_alloc(ctx, {rows}, {cols});")
            self.emit(
                f"kerna_gdn_step_rebasis(ctx, &{tmp}, {self.addr(q)}, {self.addr(k)}, "
                f"{self.addr(v)}, {self.addr(wb)}, {self.addr(wa)}, {self.addr(U)}, "
                f"{self.addr(M)}, (int32_t)({r}), (int32_t)({pos}));")
            return tmp
        if name == "gdn_step_rebasis_i8":
            q = self.emit_expr(args[0])
            k = self.emit_expr(args[1])
            v = self.emit_expr(args[2])
            wb = self.emit_expr(args[3])
            wa = self.emit_expr(args[4])
            Uw = self.emit_expr(args[5])
            Mw = self.emit_expr(args[6])
            sc = self.emit_expr(args[7])
            r = self.emit_expr(args[8])
            pos = self.emit_expr(args[9])
            rows, cols = self.tdims(expr.type)
            tmp = self.fresh_tmp()
            self.emit(f"KernaTensor {tmp} = kerna_tensor_alloc(ctx, {rows}, {cols});")
            self.emit(
                f"kerna_gdn_step_rebasis_i8(ctx, &{tmp}, {self.addr(q)}, {self.addr(k)}, "
                f"{self.addr(v)}, {self.addr(wb)}, {self.addr(wa)}, {self.addr(Uw)}, "
                f"{self.addr(Mw)}, {self.addr(sc)}, (int32_t)({r}), (int32_t)({pos}));")
            return tmp
        if name == "gdn_scan_i8":
            q = self.emit_expr(args[0])
            k = self.emit_expr(args[1])
            v = self.emit_expr(args[2])
            wb = self.emit_expr(args[3])
            wa = self.emit_expr(args[4])
            Sw = self.emit_expr(args[5])
            sc = self.emit_expr(args[6])
            rows, cols = self.tdims(expr.type)
            tmp = self.fresh_tmp()
            self.emit(f"KernaTensor {tmp} = kerna_tensor_alloc(ctx, {rows}, {cols});")
            self.emit(
                f"kerna_gdn_scan_i8(ctx, &{tmp}, {self.addr(q)}, {self.addr(k)}, {self.addr(v)}, "
                f"{self.addr(wb)}, {self.addr(wa)}, {self.addr(Sw)}, {self.addr(sc)});")
            return tmp
        if name == "gdn_final_state":
            q = self.emit_expr(args[0])
            k = self.emit_expr(args[1])
            v = self.emit_expr(args[2])
            wb = self.emit_expr(args[3])
            wa = self.emit_expr(args[4])
            rows, cols = self.tdims(expr.type)
            tmp = self.fresh_tmp()
            self.emit(f"KernaTensor {tmp} = kerna_tensor_alloc(ctx, {rows}, {cols});")
            self.emit(
                f"kerna_gdn_final_state(ctx, &{tmp}, {self.addr(q)}, {self.addr(k)}, {self.addr(v)}, "
                f"{self.addr(wb)}, {self.addr(wa)});")
            return tmp
        if name == "gdn_rebasis_i8_unpack":
            Uw = self.emit_expr(args[0])
            Mw = self.emit_expr(args[1])
            sc = self.emit_expr(args[2])
            r = self.emit_expr(args[3])
            dh = self.emit_expr(args[4])
            rows, cols = self.tdims(expr.type)
            tmp = self.fresh_tmp()
            self.emit(f"KernaTensor {tmp} = kerna_tensor_alloc(ctx, {rows}, {cols});")
            self.emit(
                f"kerna_gdn_rebasis_i8_unpack(ctx, &{tmp}, {self.addr(Uw)}, {self.addr(Mw)}, "
                f"{self.addr(sc)}, (int32_t)({r}), (int32_t)({dh}));")
            return tmp
        if name == "gdn_dense_i8_unpack":
            Sw = self.emit_expr(args[0])
            sc = self.emit_expr(args[1])
            dh = self.emit_expr(args[2])
            rows, cols = self.tdims(expr.type)
            tmp = self.fresh_tmp()
            self.emit(f"KernaTensor {tmp} = kerna_tensor_alloc(ctx, {rows}, {cols});")
            self.emit(
                f"kerna_gdn_dense_i8_unpack(ctx, &{tmp}, {self.addr(Sw)}, {self.addr(sc)}, "
                f"(int32_t)({dh}));")
            return tmp
        if name == "gdn_step_hybrid_i8":
            q = self.emit_expr(args[0])
            k = self.emit_expr(args[1])
            v = self.emit_expr(args[2])
            wb = self.emit_expr(args[3])
            wa = self.emit_expr(args[4])
            Hst = self.emit_expr(args[5])
            modes = self.emit_expr(args[6])
            r = self.emit_expr(args[7])
            pos = self.emit_expr(args[8])
            min_rank = self.emit_expr(args[9]) if len(args) == 10 else "0"
            rows, cols = self.tdims(expr.type)
            tmp = self.fresh_tmp()
            self.emit(f"KernaTensor {tmp} = kerna_tensor_alloc(ctx, {rows}, {cols});")
            self.emit(
                f"kerna_gdn_step_hybrid_i8(ctx, &{tmp}, {self.addr(q)}, {self.addr(k)}, "
                f"{self.addr(v)}, {self.addr(wb)}, {self.addr(wa)}, {self.addr(Hst)}, "
                f"(int32_t)({modes}), (int32_t)({r}), (int32_t)({pos}), (int32_t)({min_rank}));")
            return tmp
        if name == "gdn_hybrid_i8_dense":
            Hst = self.emit_expr(args[0])
            modes = self.emit_expr(args[1])
            r = self.emit_expr(args[2])
            dh = self.emit_expr(args[3])
            Hh = self.emit_expr(args[4])
            min_rank = self.emit_expr(args[5]) if len(args) == 6 else "0"
            rows, cols = self.tdims(expr.type)
            tmp = self.fresh_tmp()
            self.emit(f"KernaTensor {tmp} = kerna_tensor_alloc(ctx, {rows}, {cols});")
            self.emit(
                f"kerna_gdn_hybrid_i8_dense(ctx, &{tmp}, {self.addr(Hst)}, (int32_t)({modes}), "
                f"(int32_t)({r}), (int32_t)({dh}), (int32_t)({Hh}), (int32_t)({min_rank}));")
            return tmp
        if name == "gdn_hybrid_select_mode":
            modes = self.emit_expr(args[0])
            Hh = self.emit_expr(args[1])
            r = self.emit_expr(args[2])
            min_rank = self.emit_expr(args[3])
            return (f"((int32_t)kerna_hybrid_select_mode((int32_t)({modes}), (int32_t)({Hh}), "
                    f"(int32_t)({r}), (int32_t)({min_rank})))")
        if name == "gdn_hybrid_i8_from_dense":
            Sd = self.emit_expr(args[0])
            modes = self.emit_expr(args[1])
            r = self.emit_expr(args[2])
            dh = self.emit_expr(args[3])
            Hh = self.emit_expr(args[4])
            rows, cols = self.tdims(expr.type)
            tmp = self.fresh_tmp()
            self.emit(f"KernaTensor {tmp} = kerna_tensor_alloc(ctx, {rows}, {cols});")
            self.emit(
                f"kerna_gdn_hybrid_i8_from_dense(ctx, &{tmp}, {self.addr(Sd)}, (int32_t)({modes}), "
                f"(int32_t)({r}), (int32_t)({dh}), (int32_t)({Hh}));")
            return tmp
        if name == "engram_lookup":
            ids = self.emit_expr(args[0])
            table = self.emit_expr(args[1])
            gate = self.emit_expr(args[2])
            rows, cols = self.tdims(expr.type)
            tmp = self.fresh_tmp()
            self.emit(f"KernaTensor {tmp} = kerna_tensor_alloc(ctx, {rows}, {cols});")
            self.emit(f"kerna_engram_lookup(ctx, &{tmp}, {self.addr(ids)}, {self.addr(table)}, {self.addr(gate)});")
            return tmp
        if name == "gdn_scan":
            q = self.emit_expr(args[0])
            k = self.emit_expr(args[1])
            v = self.emit_expr(args[2])
            wb = self.emit_expr(args[3])
            wa = self.emit_expr(args[4])
            rows, cols = self.tdims(expr.type)
            tmp = self.fresh_tmp()
            self.emit(f"KernaTensor {tmp} = kerna_tensor_alloc(ctx, {rows}, {cols});")
            self.emit(
                f"kerna_gdn_scan(ctx, &{tmp}, {self.addr(q)}, {self.addr(k)}, {self.addr(v)}, "
                f"{self.addr(wb)}, {self.addr(wa)});")
            return tmp
        if name == "gdn2_scan":
            q = self.emit_expr(args[0])
            k = self.emit_expr(args[1])
            v = self.emit_expr(args[2])
            eb = self.emit_expr(args[3])
            ww = self.emit_expr(args[4])
            wd = self.emit_expr(args[5])
            H = self.emit_expr(args[6])
            rows, cols = self.tdims(expr.type)
            tmp = self.fresh_tmp()
            self.emit(f"KernaTensor {tmp} = kerna_tensor_alloc(ctx, {rows}, {cols});")
            self.emit(
                f"kerna_gdn2_scan(ctx, &{tmp}, {self.addr(q)}, {self.addr(k)}, {self.addr(v)}, "
                f"{self.addr(eb)}, {self.addr(ww)}, {self.addr(wd)}, (int32_t)({H}));")
            return tmp
        if name == "cfdn_scan":
            q = self.emit_expr(args[0])
            k = self.emit_expr(args[1])
            v = self.emit_expr(args[2])
            eb = self.emit_expr(args[3])
            ww = self.emit_expr(args[4])
            wd = self.emit_expr(args[5])
            theta = self.emit_expr(args[6])
            u = self.emit_expr(args[7])
            H = self.emit_expr(args[8])
            rows, cols = self.tdims(expr.type)
            tmp = self.fresh_tmp()
            self.emit(f"KernaTensor {tmp} = kerna_tensor_alloc(ctx, {rows}, {cols});")
            self.emit(
                f"kerna_cfdn_scan(ctx, &{tmp}, {self.addr(q)}, {self.addr(k)}, {self.addr(v)}, "
                f"{self.addr(eb)}, {self.addr(ww)}, {self.addr(wd)}, {self.addr(theta)}, "
                f"{self.addr(u)}, (int32_t)({H}));")
            return tmp
        if name == "gram_cos_loss":
            s = self.emit_expr(args[0])
            t = self.emit_expr(args[1])
            tmp = self.fresh_tmp()
            self.emit(f"KernaTensor {tmp} = kerna_tensor_alloc(ctx, 1, 1);")
            self.emit(f"kerna_gram_cos_loss(ctx, &{tmp}, {self.addr(s)}, {self.addr(t)});")
            return tmp
        if name == "int8_quant_eval":
            x = self.emit_expr(args[0])
            w = self.emit_expr(args[1])
            rows, cols = self.tdims(expr.type)
            tmp = self.fresh_tmp()
            self.emit(f"KernaTensor {tmp} = kerna_tensor_alloc(ctx, {rows}, {cols});")
            self.emit(f"kerna_int8_matmul(ctx, &{tmp}, {self.addr(x)}, {self.addr(w)});")
            return tmp
        if name == "int8_gemm_raw":
            x = self.emit_expr(args[0])
            w = self.emit_expr(args[1])
            rows, cols = self.tdims(expr.type)
            tmp = self.fresh_tmp()
            self.emit(f"KernaTensor {tmp} = kerna_tensor_alloc(ctx, {rows}, {cols});")
            self.emit(f"kerna_int8_matmul_raw(ctx, &{tmp}, {self.addr(x)}, {self.addr(w)});")
            return tmp
        if name == "ternary_matmul":
            x = self.emit_expr(args[0])
            w = self.emit_expr(args[1])
            rows, cols = self.tdims(expr.type)
            tmp = self.fresh_tmp()
            self.emit(f"KernaTensor {tmp} = kerna_tensor_alloc(ctx, {rows}, {cols});")
            self.emit(f"kerna_lut_matmul(ctx, &{tmp}, {self.addr(x)}, {self.addr(w)});")
            return tmp
        if name in ("ternary_matmul_gsearch", "lut_mm_gsearch"):
            x = self.emit_expr(args[0])
            w = self.emit_expr(args[1])
            rows, cols = self.tdims(expr.type)
            tmp = self.fresh_tmp()
            self.emit(f"KernaTensor {tmp} = kerna_tensor_alloc(ctx, {rows}, {cols});")
            self.emit(f"kerna_lut_matmul_gsearch(ctx, &{tmp}, {self.addr(x)}, {self.addr(w)});")
            return tmp
        if name == "lut_mm_gsearch_idelta":
            x = self.emit_expr(args[0])
            w = self.emit_expr(args[1])
            rows, cols = self.tdims(expr.type)
            tmp = self.fresh_tmp()
            self.emit(f"KernaTensor {tmp} = kerna_tensor_alloc(ctx, {rows}, {cols});")
            self.emit(f"kerna_lut_matmul_gsearch_idelta(ctx, &{tmp}, {self.addr(x)}, {self.addr(w)});")
            return tmp
        if name == "int8_dequant":
            w = self.emit_expr(args[0])
            rows, cols = self.tdims(expr.type)
            tmp = self.fresh_tmp()
            self.emit(f"KernaTensor {tmp} = kerna_tensor_alloc(ctx, {rows}, {cols});")
            self.emit(f"kerna_int8_dequant(ctx, &{tmp}, {self.addr(w)});")
            return tmp
        if name == "tensor_set":
            t = self.emit_expr(args[0])
            idx = self.emit_expr(args[1])
            v = self.emit_expr(args[2])
            self.emit(f"kerna_tensor_set({self.addr(t)}, (int32_t)({idx}), (float)({v}));")
            return None
        if name == "i2f":
            x = self.emit_expr(args[0])
            return f"((float)({x}))"
        if name == "max_abs":
            t = self.emit_expr(args[0])
            return f"kerna_tensor_max_abs({self.addr(t)})"
        if name == "tensor_finite":
            t = self.emit_expr(args[0])
            return f"kerna_tensor_finite({self.addr(t)})"
        if name == "isfinite":
            x = self.emit_expr(args[0])
            return f"kerna_isfinite((double)({x}))"
        if name in ("sqrt", "exp", "log", "pow", "cos", "tanh"):
            # v1.30.0 scalar libm wrappers: f32 -> <fn>f, f64 -> <fn>.
            # (tensor exp/log were handled earlier in the tensor branch.)
            x = self.emit_expr(args[0])
            cfn = name if expr.type == F64 else (name + "f")
            if name == "pow":
                y = self.emit_expr(args[1])
                return f"{cfn}({x}, {y})"
            return f"{cfn}({x})"
        if name == "arena_peak":
            return "((int64_t)ctx->arena.peak)"
        if name == "arena_cap":
            return "((int64_t)ctx->arena.cap)"
        if name == "tensor_copy":
            dst = self.emit_expr(args[0])
            src = self.emit_expr(args[1])
            self.emit(f"kerna_tensor_copy(&({dst}), &({src}));")
            return None
        if name == "net2net_grow_mlp":
            a = [self.emit_expr(x) for x in args]
            self.emit(f"kerna_net2net_grow_mlp(&({a[0]}), &({a[1]}), &({a[2]}), &({a[3]}));")
            return None
        if name == "net2net_grow_swiglu":
            a = [self.emit_expr(x) for x in args]
            self.emit(
                f"kerna_net2net_grow_swiglu(&({a[0]}), &({a[1]}), &({a[2]}), &({a[3]}), &({a[4]}), &({a[5]}));"
            )
            return None
        if name == "net2net_break_symmetry_mlp":
            a = [self.emit_expr(x) for x in args]
            self.emit(f"kerna_net2net_break_symmetry_mlp(&({a[0]}), (float)({a[1]}), (int32_t)({a[2]}));")
            return None
        if name == "net2net_break_symmetry_swiglu":
            a = [self.emit_expr(x) for x in args]
            self.emit(
                f"kerna_net2net_break_symmetry_swiglu(&({a[0]}), &({a[1]}), (float)({a[2]}), (int32_t)({a[3]}));"
            )
            return None
        if name == "simd_available":
            return "(kerna_simd_available() != 0)"
        if name == "simd_enabled":
            return "(kerna_simd_enabled() != 0)"
        if name == "simd_level":
            return "((int32_t)kerna_simd_level())"
        self.error(f"internal: unhandled builtin '{name}'", expr)

    # ---- verifier ----
    def generate_verifier(self):
        src = self.generate(include_main=False)
        grad_fns = [it for it in self.program.items if it.kind == "FnDecl" and it.grad_params is not None]
        vlines = []
        vlines.append("/* ---- generated finite-difference gradient verifier ---- */")
        for fn in grad_fns:
            vlines.extend(self.verifier_function(fn))
        vlines.append("")
        vlines.append("int main(void) {")
        vlines.append("    KernaCtx ctx;")
        verifier_arena = MemPlan(self.program, self.sema).compute()["verifier_auto_arena"]
        vlines.append(f"    kerna_ctx_init(&ctx, (size_t){verifier_arena}u);")
        if not grad_fns:
            vlines.append('    printf("NO_GRAD_FUNCTIONS\\n");')
            vlines.append("    kerna_ctx_free(&ctx);")
            vlines.append("    return 2;")
        else:
            vlines.append("    int failed = 0;")
            for fn in grad_fns:
                vlines.append(f"    failed += verify_{fn.name}(&ctx);")
            vlines.append('    printf("%s\\n", failed ? "GRAD_CHECKS_FAILED" : "ALL_GRAD_CHECKS_PASSED");')
            vlines.append("    kerna_ctx_free(&ctx);")
            vlines.append("    return failed ? 1 : 0;")
        vlines.append("}")
        return src + "\n".join(vlines) + "\n"

    def verifier_function(self, fn):
        finfo = fn.fn_info
        params = finfo.params
        pnames = [p for p, _ in params]
        grad_set = set(fn.grad_params)
        out = []
        out.append(f"static int verify_{fn.name}(KernaCtx *ctx) {{")
        out.append("    size_t base_mark = kerna_arena_save(&ctx->arena);")
        import math as _math
        for i, (pname, pty) in enumerate(params):
            if pty.kind != "tensor":
                # v1.29.0: non-differentiable scalar parameter (f32/f64/i32/i64/bool)
                sval = {"f32": "0.75f", "f64": "0.75", "i32": "2", "i64": "2LL", "bool": "true"}.get(pty.name, "0")
                out.append(f"    {self.ctype(pty)} p_{i} = {sval};")
                continue
            rows, cols = self.tdims(pty)
            # Keep activations well-conditioned for f32 central differences:
            # fan-in style scaling avoids saturated softmax / exploding values.
            scale = (0.35 / _math.sqrt(rows)) if rows > 1 else 0.25
            out.append(f"    KernaTensor p_{i} = kerna_tensor_alloc(ctx, {rows}, {cols});")
            out.append(f"    kerna_tensor_rand(&p_{i}, {101 + i}, {scale:.9g}f);")
        call_args = ", ".join(f"p_{i}" for i in range(len(params)))
        gtype = finfo.grad_fn.ret
        out.append(f"    {self.ctype(gtype)} g = {finfo.grad_fn.cname}(ctx, {call_args});")
        grad_indices = [i for i, pname in enumerate(pnames) if pname in grad_set]
        for i in grad_indices:
            pname = pnames[i]
            out.append(f"    float *ana_{i} = (float *)malloc((size_t)p_{i}.size * sizeof(float));")
            out.append(f"    if (!ana_{i}) kerna_fatal(\"verifier out of memory\");")
            out.append(f"    memcpy(ana_{i}, g.f_d_{pname}.d, (size_t)p_{i}.size * sizeof(float));")
        out.append("    const float eps = 1.0e-3f;")
        out.append("    const double tol = 1.0e-3;")
        out.append("    double max_err = 0.0;")
        out.append("    int total_samples = 0;")
        out.append("    int worst_param = -1, worst_idx = -1;")
        out.append("    double worst_num = 0.0, worst_ana = 0.0;")
        for i in grad_indices:
            pname = pnames[i]
            out.append(f"    {{ /* finite differences for parameter {pname} */")
            out.append(f"        int n = p_{i}.size;")
            out.append(f"        int ns = n <= 24 ? n : 24;")
            out.append(f"        for (int s = 0; s < ns; ++s) {{")
            out.append(f"            int idx = (ns == n) ? s : (s == ns - 1 ? n - 1 : (int)(((long long)s * n) / ns));")
            out.append(f"            size_t mk = kerna_arena_save(&ctx->arena);")
            out.append(f"            p_{i}.d[idx] += eps;")
            out.append(f"            float lp = {finfo.cname}(ctx, {call_args}).d[0];")
            out.append(f"            kerna_arena_restore(&ctx->arena, mk);")
            out.append(f"            p_{i}.d[idx] -= 2.0f * eps;")
            out.append(f"            float lm = {finfo.cname}(ctx, {call_args}).d[0];")
            out.append(f"            kerna_arena_restore(&ctx->arena, mk);")
            out.append(f"            p_{i}.d[idx] += eps;")
            out.append(f"            double num = ((double)lp - (double)lm) / (2.0 * (double)eps);")
            out.append(f"            double ana = (double)ana_{i}[idx];")
            out.append(f"            double err = fabs(num - ana);")
            out.append(f"            if (!isfinite(lp) || !isfinite(lm) || !isfinite(ana)) err = 1.0e9;")
            out.append(f"            if (err > max_err) {{")
            out.append(f"                max_err = err; worst_param = {i}; worst_idx = idx; worst_num = num; worst_ana = ana;")
            out.append(f"            }}")
            out.append(f"            total_samples++;")
            out.append(f"        }}")
            out.append(f"    }}")
        for i in grad_indices:
            out.append(f"    free(ana_{i});")
        out.append(f"    kerna_arena_restore(&ctx->arena, base_mark);")
        out.append("    int pass = (max_err <= tol);")
        out.append('    const char *worst_name = "none";')
        for i in grad_indices:
            out.append(f'    if (worst_param == {i}) worst_name = "{pnames[i]}";')
        out.append(f'    printf("VERIFY_GRAD {fn.name} max_abs_err=%.3e tol=%.3e samples=%d worst_param=%s worst_idx=%d numeric=%.7g analytic=%.7g %s\\n",')
        out.append('           max_err, tol, total_samples, worst_name, worst_idx, worst_num, worst_ana, pass ? "PASS" : "FAIL");')
        out.append("    return pass ? 0 : 1;")
        out.append("}")
        out.append("")
        return out
