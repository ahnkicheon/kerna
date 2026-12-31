"""Compile-time reverse-mode autodiff planner for Kerna @grad functions.

There is no runtime autograd tape. The plan is an SSA DAG; codegen emits a
straight-line C11 forward pass followed by a reverse sweep that calls fused
gradient kernels and accumulates into arena-allocated adjoint slabs.
"""

from .ast import KernaError

TENSOR_OPS = {
    "matmul", "add", "sub", "mul", "relu", "gelu", "rmsnorm", "softmax",
    "transpose", "scale", "mse_loss", "cross_entropy",
    "swiglu", "rope", "engram_lookup",
    "gdn_scan", "gdn2_scan", "gram_cos_loss",
    "sigmoid", "silu",
    "flash_attn_rope",
}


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
        self.arg_types = []
        self.var_cname = f"s{vid}"
        self.adj_cname = f"a{vid}"


class GradPlan:
    def __init__(self, fn, fn_info, grad_fn):
        self.fn = fn
        self.fn_info = fn_info
        self.grad_fn = grad_fn
        self.params = []        # list[(name, Type)]
        self.values = []        # list[SSAVal] indexed by id
        self.param_ssa = {}     # param name -> ssa id
        self.var_ssa = {}       # local tensor var name -> ssa id
        self.loss_id = -1
        self.grad_param_names = list(fn.grad_params)


def build_plan(fn, fn_info, sema):
    if fn.grad_params is None:
        raise KernaError("internal: build_plan on non-@grad function", sema.filename, fn.line, fn.col)
    gfn = fn_info.grad_fn
    plan = GradPlan(fn, fn_info, gfn)
    plan.params = list(fn_info.params)

    def err(msg, node):
        raise KernaError(msg, sema.filename, getattr(node, "line", fn.line), getattr(node, "col", fn.col))

    def add_val(name, op, ty, inputs, node, alpha_expr=None):
        v = SSAVal(len(plan.values), name, op, ty, inputs, node, alpha_expr)
        plan.values.append(v)
        return v.id

    # Parameters become SSA values in declaration order.
    for (pname, pty), psym in zip(fn_info.params, fn_info.param_syms):
        vid = add_val(pname, "param", pty, [], fn)
        plan.param_ssa[pname] = vid
        plan.var_ssa[pname] = vid

    def resolve_tensor(expr):
        if expr.kind == "Ident":
            if expr.name not in plan.var_ssa:
                err(f"unresolved tensor '{expr.name}' inside @grad function", expr)
            return plan.var_ssa[expr.name]
        if expr.kind != "Call" or getattr(expr, "target_kind", None) != "builtin" or expr.builtin not in TENSOR_OPS:
            err("@grad functions support only differentiable tensor builtins (matmul, add, sub, mul, relu, gelu, rmsnorm, softmax, sigmoid, silu, transpose, scale, mse_loss, cross_entropy, swiglu, rope, engram_lookup, gdn_scan, gdn2_scan, gram_cos_loss, flash_attn_rope) in tensor expressions; int8_quant_eval, int8_gemm_raw, ternary_matmul, flash_attn_decode, flash_attn_decode_i8, flash_attn_decode_gala_i84, top_k_idx, argmax, sample_topk_topp, gdn_verify_tree, gdn_verify_tree_i8, gdn_verify_tree_i8c, gdn_tree_slots, matmul_bf16, add_bf16, cast_bf16, bf16_hw_enabled, flash_attn_decode_kaxis, flash_attn_decode_gala_pc4, gdn_step_rebasis, gdn_step_rebasis_i8, gdn_scan_i8, gdn_final_state, gdn_rebasis_i8_unpack gdn_dense_i8_unpack, gdn_step_hybrid_i8 and gdn_hybrid_i8_dense are inference-only; gdn_hybrid_select_mode and gdn_hybrid_i8_from_dense are inference-only; flash_attn_decode_kvarn is inference-only", expr)
        op = expr.builtin
        # All tensor operands must be simple names or nested tensor builtins.
        tensor_args = list(expr.args)
        alpha_expr = None
        period_expr = None
        scale_expr = None
        causal_expr = None
        hq_expr = None
        h_lit = None
        if op == "scale":
            tensor_args = [expr.args[0]]
            alpha_expr = expr.args[1]
        elif op == "rope":
            tensor_args = [expr.args[0]]
            if len(expr.args) > 1:
                period_expr = expr.args[1]
        elif op == "flash_attn_rope":
            tensor_args = list(expr.args[:3])
            if len(expr.args) > 3:
                period_expr = expr.args[3]
            if len(expr.args) > 4:
                scale_expr = expr.args[4]
            if len(expr.args) > 5:
                causal_expr = expr.args[5]
            if len(expr.args) > 6:
                hq_expr = expr.args[6]
        elif op == "gdn2_scan":
            # (q, k, v, eb, ww, wd, H): six tensor operands + the H literal.
            tensor_args = list(expr.args[:6])
            h_lit = int(expr.args[6].value)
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
        v.var_name = None
        return vid

    for stmt in fn.body.stmts:
        if stmt.kind == "VarDecl":
            if stmt.sym.type.kind != "tensor":
                err("only tensor let-bindings are allowed inside @grad functions (scalar constants must be literals)", stmt)
            vid = resolve_tensor(stmt.init)
            plan.var_ssa[stmt.name] = vid
            stmt.ssa_id = vid
        elif stmt.kind == "Return":
            vid = resolve_tensor(stmt.value)
            v = plan.values[vid]
            if v.type.kind != "tensor" or tuple(v.type.shape) != (1,):
                err("@grad function must return a Tensor<f32, [1]> loss", stmt.value)
            plan.loss_id = vid
            stmt.ssa_id = vid
        else:
            err("@grad functions must be straight-line SSA (let/return only)", stmt)
    if plan.loss_id < 0:
        err("@grad function has no return loss", fn)
    return plan
