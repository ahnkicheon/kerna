"""Compile-time reverse-mode autodiff planner for Kerna @grad functions.

There is no runtime autograd tape. The plan is an SSA DAG; codegen emits a
straight-line C11 forward pass followed by a reverse sweep that calls fused
gradient kernels and accumulates into arena-allocated adjoint slabs.

v1.29.0 extensions (P1):
  * scalar (non-differentiable) parameters -- f32/f64/i32/i64/bool -- may appear
    in scalar argument positions (e.g. scale(x, beta));
  * scalar `let` bindings are compile-time expression templates: when a scalar
    binding is referenced it is substituted into the scalar argument position
    (constant/param expression folding), so no scalar SSA slab is needed;
  * static-range `for k in a..b { ... }` loops with constant bounds are
    unrolled at compile time, the loop variable becoming an integer literal in
    every substituted scalar expression;
  * `let mut` tensor bindings with `=` reassignment are supported: each
    assignment SSA-versions the binding (a new SSA value is appended and the
    variable's current SSA mapping is updated), so unrolled loop chains and
    residual stacks become ordinary SSA DAGs whose gradients accumulate
    through the existing reverse sweep.

Runaway unroll guards (MAX_GRAD_UNROLL) and clear diagnostics replace the old
straight-line-only restrictions.

v1.30.0 (P2) extensions:
  * `tensor_row(x, i)` -- rank-2 row view [M,N] -> [1,N]; reverse rule
    scatter-adds the [1,N] adjoint into row i of dx;
  * `tensor_col(x, j)` -- rank-2 column view [M,N] -> [M,1]; reverse rule
    scatter-adds the [M,1] adjoint into column j of dx;
  * `reshape(x)` -- shape change with equal element count (static target shape
    from the type annotation); reverse rule adds the flat adjoint back.
  The index of a row/col view is an ordinary scalar expression (literal,
  unrolled loop variable, scalar let or scalar i32 parameter), resolved with
  the same substitution as the other scalar argument positions.

v1.31.0 extensions:
  * `tensor_slice(x, r0, r1, c0, c1)` -- general rank-2 box slice
    [M,N] -> [r1-r0, c1-c0] (literal or runtime i32 bounds); reverse rule
    scatter-adds the block adjoint into dx[r0:r1, c0:c1], so a weight stack
    `[N*D, D]` sliced per layer in a `for j in 0..N` unroll accumulates all
    layers' gradients in its single adjoint slab;
  * P3 tensor math: elementwise `exp` / `log` / `div` (broadcast), axis
    reductions `row_mean` ([M,N] -> [M,1]) / `col_mean` ([M,N] -> [1,N]) and
    `layernorm(x, eps)` ([M,N] -> [M,N], per-row mean/variance normalization).

v1.32.0 (B2, P0 trust fix):
  * a scalar `let` (or any scalar argument position) inside @grad that reads a
    tensor derived from a differentiated parameter is now rejected at `check`
    time.  Such reads (e.g. `let s = tensor_at(z, 0); scale(z, s)` or
    `let s = tensor_sum(z)`) were previously folded as compile-time constants:
    the gradient dropped the d s / d z term and produced silently wrong
    numbers.  Reads of a non-differentiated tensor *parameter* used as a
    scalar stay allowed (they are genuinely constant w.r.t. the grad params).
"""

from .ast import KernaError, Node
from .typesys import I32

TENSOR_OPS = {
    "matmul", "add", "sub", "mul", "relu", "gelu", "rmsnorm", "softmax",
    "transpose", "scale", "mse_loss", "cross_entropy",
    "swiglu", "rope", "engram_lookup",
    "gdn_scan", "gdn2_scan", "cfdn_scan", "gram_cos_loss",
    "sigmoid", "silu",
    "flash_attn_rope",
    # v1.30.0: differentiable rank-2 row / col views + reshape
    "tensor_row", "tensor_col", "reshape",
    # v1.31.0: differentiable rank-2 slice + P3 tensor math
    "tensor_slice", "exp", "log", "div",
    "row_mean", "col_mean", "layernorm",
}

SCALAR_PARAM_TYPES = ("f32", "f64", "i32", "i64", "bool")
MAX_GRAD_UNROLL = 4096


class SSAVal:
    def __init__(self, vid, name, op, ty, inputs=None, node=None, alpha_expr=None):
        self.id = vid
        self.name = name
        self.op = op
        self.type = ty
        self.inputs = inputs or []       # list[int] tensor input SSA ids
        self.node = node
        self.alpha_expr = alpha_expr     # AST for scale()
        self.period_expr = None          # AST for rope(x, period) / flash_attn_rope
        self.scale_expr = None           # AST for flash_attn_rope(q,k,v,period,scale)
        self.causal_expr = None          # AST for flash_attn_rope(..., causal)
        self.hq_expr = None              # AST for flash_attn_rope(..., hq)
        self.h_lit = None                # int literal H for gdn2_scan
        self.index_expr = None           # AST for tensor_row(x, i) / tensor_col(x, j)
        self.slice_exprs = None          # ASTs [r0, r1, c0, c1] for tensor_slice
        self.eps_expr = None             # AST for layernorm(x, eps)
        self.arg_types = []
        self.var_cname = f"s{vid}"
        self.adj_cname = f"a{vid}"
        self.tainted = False            # v1.32.0: depends on a differentiated param


class GradPlan:
    def __init__(self, fn, fn_info, grad_fn):
        self.fn = fn
        self.fn_info = fn_info
        self.grad_fn = grad_fn
        self.params = []        # list[(name, Type)]
        self.values = []        # list[SSAVal] indexed by id
        self.param_ssa = {}     # param name -> ssa id (tensor params only)
        self.var_ssa = {}       # local tensor var name -> ssa id
        self.scalar_params = []  # list[(name, Type)] non-differentiable scalar params
        self.loss_id = -1
        self.grad_param_names = list(fn.grad_params)
        self.unrolled_iters = 0  # diagnostics: total static loop iterations unrolled


def _clone_ast(n):
    """Deep-copy an AST Node tree (Symbol / Type objects are shared by design)."""
    if isinstance(n, Node):
        kw = {}
        for k, v in n.__dict__.items():
            if k in ("kind", "line", "col"):
                continue
            kw[k] = _clone_ast(v)
        return Node(n.kind, n.line, n.col, **kw)
    if isinstance(n, list):
        return [_clone_ast(x) for x in n]
    if isinstance(n, tuple):
        return tuple(_clone_ast(x) for x in n)
    return n


def build_plan(fn, fn_info, sema):
    if fn.grad_params is None:
        raise KernaError("internal: build_plan on non-@grad function", sema.filename, fn.line, fn.col)
    gfn = fn_info.grad_fn
    plan = GradPlan(fn, fn_info, gfn)
    plan.params = list(fn_info.params)

    # Scalar compile-time environment: scalar `let` bindings and unrolled loop
    # variables map to an already-resolved AST expression that is substituted
    # into scalar argument positions.
    env_scalar = {}

    def err(msg, node):
        raise KernaError(msg, sema.filename, getattr(node, "line", fn.line), getattr(node, "col", fn.col))

    def add_val(name, op, ty, inputs, node, alpha_expr=None):
        v = SSAVal(len(plan.values), name, op, ty, inputs, node, alpha_expr)
        # v1.32.0 (B2): a value is "tainted" when it depends on a parameter
        # listed in @grad(...).  Scalar positions may not read tainted tensors.
        if op == "param":
            v.tainted = name in plan.grad_param_names
        else:
            v.tainted = any(plan.values[i].tainted for i in inputs)
        plan.values.append(v)
        return v.id

    def tensor_idents(node):
        """Collect Ident nodes naming a tensor binding visible in this @grad body."""
        found = []

        def walk(n):
            if isinstance(n, Node):
                if n.kind == "Ident" and n.name in plan.var_ssa:
                    found.append(n)
                for kk, vv in n.__dict__.items():
                    if kk in ("kind", "line", "col"):
                        continue
                    walk(vv)
            elif isinstance(n, (list, tuple)):
                for x in n:
                    walk(x)

        walk(node)
        return found

    def check_scalar_expr(expr, what, node):
        """v1.32.0 (B2): scalar positions must not read differentiated tensors.

        Scalar `let` bindings and scalar arguments are substituted into the
        generated kernel calls as compile-time scalar expressions; a tensor
        read there (tensor_at / tensor_sum / max_abs ...) is NOT differentiated,
        so the gradient silently dropped that path.  Reject it at check time.
        A non-differentiated tensor *parameter* read stays legal: it is
        constant with respect to the grad parameters, so its derivative is 0.
        """
        for ident in tensor_idents(expr):
            vid = plan.var_ssa[ident.name]
            if plan.values[vid].tainted:
                err(f"scalar {what} reads tensor '{ident.name}' inside @grad, which depends on a "
                    f"differentiated parameter; tensor-derived scalars are folded as constants and would "
                    f"silently drop their gradient (use a differentiable tensor op such as "
                    f"tensor_row/tensor_col/tensor_slice instead)", node)
            if plan.values[vid].op != "param":
                err(f"scalar {what} reads derived tensor '{ident.name}' inside @grad; only scalar "
                    f"constants, scalar parameters or non-differentiated tensor parameters may be read "
                    f"as scalars inside @grad", node)
        return expr

    # Parameters: tensor parameters become SSA values in declaration order;
    # scalar parameters (v1.29.0) are non-differentiable runtime values already
    # present in the generated gradient function's parameter list.
    for (pname, pty), psym in zip(fn_info.params, fn_info.param_syms):
        if pty.kind == "tensor":
            vid = add_val(pname, "param", pty, [], fn)
            plan.param_ssa[pname] = vid
            plan.var_ssa[pname] = vid
        elif pty.kind == "prim" and pty.name in SCALAR_PARAM_TYPES:
            plan.scalar_params.append((pname, pty))
        else:
            err(f"@grad function parameter '{pname}' must be a tensor or scalar (got {pty})", fn)

    def subst(n):
        """Resolve scalar lets / unrolled loop variables by AST substitution."""
        if isinstance(n, Node):
            if n.kind == "Ident" and n.name in env_scalar:
                return _clone_ast(env_scalar[n.name])
            kw = {}
            for kk, vv in n.__dict__.items():
                if kk in ("kind", "line", "col"):
                    continue
                kw[kk] = subst(vv)
            return Node(n.kind, n.line, n.col, **kw)
        if isinstance(n, list):
            return [subst(x) for x in n]
        if isinstance(n, tuple):
            return tuple(subst(x) for x in n)
        return n

    def const_int(n, orig):
        if n.kind == "IntLit":
            return int(n.value)
        if n.kind == "Unary" and n.op in ("-", "+"):
            v = const_int(n.operand, orig)
            return -v if n.op == "-" else v
        if n.kind == "Binary" and n.op in ("+", "-", "*", "/", "%"):
            a = const_int(n.left, orig)
            b = const_int(n.right, orig)
            if n.op == "+":
                return a + b
            if n.op == "-":
                return a - b
            if n.op == "*":
                return a * b
            if b == 0:
                err("division by zero in static 'for' range inside @grad", orig)
            q = abs(a) // abs(b)
            tq = -q if (a < 0) != (b < 0) else q
            if n.op == "/":
                return tq
            return a - tq * b
        err("static 'for' range inside @grad must be an integer constant expression "
            "(loop bounds may not depend on runtime scalar parameters)", orig)

    def resolve_tensor(expr):
        if expr.kind == "Ident":
            if expr.name not in plan.var_ssa:
                err(f"unresolved tensor '{expr.name}' inside @grad function", expr)
            return plan.var_ssa[expr.name]
        if expr.kind != "Call" or getattr(expr, "target_kind", None) != "builtin" or expr.builtin not in TENSOR_OPS:
            err("@grad functions support only differentiable tensor builtins (matmul, add, sub, mul, div, relu, gelu, rmsnorm, layernorm, row_mean, col_mean, exp, log, softmax, sigmoid, silu, transpose, scale, mse_loss, cross_entropy, swiglu, rope, engram_lookup, gdn_scan, gdn2_scan, cfdn_scan, gram_cos_loss, flash_attn_rope, tensor_row, tensor_col, reshape, tensor_slice) in tensor expressions; int8_quant_eval, int8_gemm_raw, ternary_matmul, ternary_matmul_gsearch, lut_mm_gsearch, lut_mm_gsearch_idelta, flash_attn_decode, flash_attn_decode_i8, flash_attn_decode_gala_i84, top_k_idx, argmax, sample_topk_topp, gdn_verify_tree, gdn_verify_tree_i8, gdn_verify_tree_i8c, gdn_tree_slots, matmul_bf16, add_bf16, cast_bf16, bf16_hw_enabled, flash_attn_decode_kaxis, flash_attn_decode_gala_pc4, gdn_step_rebasis, gdn_step_rebasis_i8, gdn_scan_i8, gdn_final_state, gdn_rebasis_i8_unpack, gdn_dense_i8_unpack, gdn_step_hybrid_i8 and gdn_hybrid_i8_dense are inference-only; gdn_hybrid_select_mode and gdn_hybrid_i8_from_dense are inference-only; flash_attn_decode_kvarn is inference-only", expr)
        op = expr.builtin
        # All tensor operands must be simple names or nested tensor builtins.
        tensor_args = list(expr.args)
        alpha_expr = None
        period_expr = None
        scale_expr = None
        causal_expr = None
        hq_expr = None
        h_lit = None
        index_expr = None
        slice_exprs = None
        eps_expr = None
        if op == "scale":
            tensor_args = [expr.args[0]]
            alpha_expr = check_scalar_expr(subst(expr.args[1]), f"argument of {op}()", expr)
        elif op == "rope":
            tensor_args = [expr.args[0]]
            if len(expr.args) > 1:
                period_expr = check_scalar_expr(subst(expr.args[1]), f"argument of {op}()", expr)
        elif op == "flash_attn_rope":
            tensor_args = list(expr.args[:3])
            if len(expr.args) > 3:
                period_expr = check_scalar_expr(subst(expr.args[3]), f"argument of {op}()", expr)
            if len(expr.args) > 4:
                scale_expr = check_scalar_expr(subst(expr.args[4]), f"argument of {op}()", expr)
            if len(expr.args) > 5:
                causal_expr = check_scalar_expr(subst(expr.args[5]), f"argument of {op}()", expr)
            if len(expr.args) > 6:
                hq_expr = check_scalar_expr(subst(expr.args[6]), f"argument of {op}()", expr)
        elif op == "gdn2_scan":
            # (q, k, v, eb, ww, wd, H): six tensor operands + the H literal.
            tensor_args = list(expr.args[:6])
            if expr.args[6].kind != "IntLit":
                err("gdn2_scan head count H must be a positive integer literal inside @grad", expr.args[6])
            h_lit = int(expr.args[6].value)
        elif op == "cfdn_scan":
            # (q, k, v, eb, ww, wd, theta, u, H): eight tensor operands + H literal.
            tensor_args = list(expr.args[:8])
            if expr.args[8].kind != "IntLit":
                err("cfdn_scan head count H must be a positive integer literal inside @grad", expr.args[8])
            h_lit = int(expr.args[8].value)
        elif op in ("tensor_row", "tensor_col"):
            # (x, i): one tensor operand + a scalar i32 index expression
            # (literal, unrolled loop variable, scalar let or scalar param).
            tensor_args = [expr.args[0]]
            index_expr = check_scalar_expr(subst(expr.args[1]), f"argument of {op}()", expr)
        elif op == "reshape":
            # (x): the target shape is the SSA value's static type (from the
            #  caller's type annotation); element count was checked by sema.
            tensor_args = [expr.args[0]]
        elif op == "tensor_slice":
            # (x, r0, r1, c0, c1): one tensor operand + four scalar i32 bound
            # expressions (literal, unrolled loop variable arithmetic, scalar
            # let or scalar param). The result shape is the SSA value's static
            # type (literal bounds folded by sema, runtime bounds annotated).
            tensor_args = [expr.args[0]]
            slice_exprs = [check_scalar_expr(subst(expr.args[i]), f"argument of {op}()", expr)
                           for i in (1, 2, 3, 4)]
        elif op == "layernorm":
            # (x, eps): one tensor operand + an f32 scalar expression.
            tensor_args = [expr.args[0]]
            eps_expr = check_scalar_expr(subst(expr.args[1]), f"argument of {op}()", expr)
        inputs = []
        atypes = []
        for a in tensor_args:
            if a.type.kind != "tensor":
                err(f"internal: non-tensor operand to {op}", a)
            inputs.append(resolve_tensor(a))
            atypes.append(a.type)
        vid = add_val(expr.name if hasattr(expr, "name") else "", op, expr.type, inputs, expr, alpha_expr)
        v = plan.values[vid]
        v.arg_types = atypes
        v.period_expr = period_expr
        v.scale_expr = scale_expr
        v.causal_expr = causal_expr
        v.hq_expr = hq_expr
        v.h_lit = h_lit
        v.index_expr = index_expr
        v.slice_exprs = slice_exprs
        v.eps_expr = eps_expr
        v.var_name = None
        return vid

    def process_block(stmts, allow_return=False):
        # Names declared in this block shadow outer bindings; assignments to
        # outer mutable tensor bindings persist after the block.
        undo = []

        def process_stmt(st):
            k = st.kind
            if k == "VarDecl":
                ty = st.sym.type
                if ty.kind == "tensor":
                    vid = resolve_tensor(st.init)
                    name = st.name
                    had = name in plan.var_ssa
                    undo.append(("tensor", name, had, plan.var_ssa.get(name)))
                    plan.var_ssa[name] = vid
                    st.ssa_id = vid
                    return
                if ty.kind == "prim":
                    if st.mutable:
                        err("@grad scalar bindings must be compile-time constants: use 'let' (no 'mut'); "
                            "only mutable tensor bindings are supported inside @grad functions", st)
                    if ty.name not in SCALAR_PARAM_TYPES:
                        err(f"@grad scalar binding '{st.name}' has unsupported type {ty}", st)
                    resolved = subst(st.init)
                    name = st.name
                    check_scalar_expr(resolved, f"let '{name}'", st)
                    had = name in env_scalar
                    undo.append(("scalar", name, had, env_scalar.get(name)))
                    env_scalar[name] = resolved
                    return
                err("@grad functions may only contain tensor and scalar let bindings", st)
            if k == "Assign":
                t = st.target
                if t.kind != "Ident":
                    err("@grad functions support assignment only to a mutable tensor variable (plain identifier)", st)
                tty = getattr(t, "type", None)
                if tty is None or tty.kind != "tensor":
                    err("@grad functions only support reassignment of mutable tensor variables "
                        "(scalar bindings are compile-time constants)", st)
                if st.op != "=":
                    err("compound assignment is not supported inside @grad functions", st)
                name = t.name
                if name not in plan.var_ssa:
                    err(f"unresolved tensor '{name}' inside @grad function", t)
                vid = resolve_tensor(st.value)
                st.ssa_id = vid
                plan.var_ssa[name] = vid
                return
            if k == "For":
                sv = const_int(subst(st.start), st.start)
                ev = const_int(subst(st.end), st.end)
                if ev - sv > MAX_GRAD_UNROLL:
                    err(f"static @grad loop unrolls to {ev - sv} iterations; the limit is {MAX_GRAD_UNROLL}", st)
                vname = st.var_name
                had = vname in env_scalar
                old = env_scalar.get(vname)
                try:
                    for kk in range(sv, ev):
                        lit = Node("IntLit", getattr(st, "var_line", st.line), getattr(st, "var_col", st.col),
                                   value=kk, text=str(kk))
                        lit.type = I32
                        env_scalar[vname] = lit
                        plan.unrolled_iters += 1
                        process_block(st.body.stmts)
                finally:
                    if had:
                        env_scalar[vname] = old
                    else:
                        env_scalar.pop(vname, None)
                return
            if k == "Return":
                if not allow_return:
                    err("'return' inside a loop is not supported inside @grad functions", st)
                vid = resolve_tensor(st.value)
                v = plan.values[vid]
                if v.type.kind != "tensor" or tuple(v.type.shape) != (1,):
                    err("@grad function must return a Tensor<f32, [1]> loss", st.value)
                plan.loss_id = vid
                st.ssa_id = vid
                return
            err("@grad functions support only tensor/scalar let bindings, static-range for loops, "
                "assignment to mutable tensor variables, and a final return", st)

        try:
            for st in stmts:
                process_stmt(st)
        finally:
            for kind, name, had, old in reversed(undo):
                d = plan.var_ssa if kind == "tensor" else env_scalar
                if had:
                    d[name] = old
                else:
                    d.pop(name, None)

    process_block(fn.body.stmts, allow_return=True)
    if plan.loss_id < 0:
        err("@grad function has no return loss", fn)
    return plan
