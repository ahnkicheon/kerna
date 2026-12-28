"""Recursive-descent parser for Kerna."""

from .ast import KernaError, Node
from .lexer import Lexer

PRIMITIVES = {"i32", "i64", "f32", "f64", "bool", "void"}


class Parser:
    def __init__(self, tokens, filename="<input>"):
        self.tokens = tokens
        self.filename = filename
        self.i = 0

    @classmethod
    def from_source(cls, source, filename="<input>"):
        return cls(Lexer(source, filename).tokenize(), filename)

    # ---- token helpers ----
    def peek(self, k=0):
        j = self.i + k
        if j >= len(self.tokens):
            return self.tokens[-1]
        return self.tokens[j]

    def at(self, *kinds):
        return self.peek().kind in kinds

    def match(self, *kinds):
        if self.peek().kind in kinds:
            return self._advance()
        return None

    def _advance(self):
        tok = self.tokens[self.i]
        if tok.kind != "EOF":
            self.i += 1
        return tok

    def expect(self, kind, what=None):
        tok = self.peek()
        if tok.kind != kind:
            wanted = what or repr(kind)
            got = tok.kind if tok.kind != "EOF" else "end of file"
            self.error(f"expected {wanted}, found {got}", tok)
        return self._advance()

    def error(self, msg, tok=None):
        tok = tok or self.peek()
        raise KernaError(msg, self.filename, tok.line, tok.col)

    # ---- types ----
    def parse_type(self):
        tok = self.peek()
        if tok.kind == "[":
            self._advance()
            elem = self.parse_type()
            self.expect(";", "';' in array type")
            length_tok = self.expect("INT", "array length")
            length = int(length_tok.value)
            if length <= 0:
                self.error("array length must be positive", length_tok)
            self.expect("]", "']'")
            return Node("array", tok.line, tok.col, elem=elem, length=length)
        if tok.kind != "IDENT":
            self.error("expected a type", tok)
        name = self._advance().value
        if name == "Tensor":
            self.expect("<", "'<' after Tensor")
            dtype = self.expect("IDENT", "tensor element type (f32)").value
            self.expect(",", "',' in Tensor type")
            self.expect("[", "'[' for tensor shape")
            dims = []
            while True:
                d = self.expect("INT", "integer tensor dimension")
                dv = int(d.value)
                if dv <= 0:
                    self.error("tensor dimensions must be positive", d)
                dims.append(dv)
                if not self.match(","):
                    break
            self.expect("]", "']' closing tensor shape")
            self.expect(">", "'>' closing Tensor type")
            if len(dims) not in (1, 2):
                self.error("Tensor currently supports rank 1 or 2 shapes", tok)
            return Node("tensor", tok.line, tok.col, dtype=dtype, shape=tuple(dims))
        if name in PRIMITIVES:
            if name == "void":
                return Node("prim", tok.line, tok.col, name="void")
            return Node("prim", tok.line, tok.col, name=name)
        return Node("named", tok.line, tok.col, name=name)

    # ---- program / declarations ----
    def parse_program(self):
        items = []
        while not self.at("EOF"):
            if self.at("@"):
                tok = self._advance()
                gtok = self.expect("IDENT", "'grad' after '@'")
                if gtok.value != "grad":
                    self.error("expected 'grad' after '@'", gtok)
                # The lexer returns IDENT 'grad' because grad is not a keyword.
                self.expect("(", "'(' after @grad")
                names = []
                if not self.at(")"):
                    while True:
                        names.append(self.expect("IDENT", "tensor parameter name").value)
                        if not self.match(","):
                            break
                self.expect(")", "')' after @grad list")
                fn = self.parse_fn(annotation_tok=tok, grad_params=names)
                items.append(fn)
            elif self.at("fn"):
                items.append(self.parse_fn())
            elif self.at("struct"):
                items.append(self.parse_struct())
            else:
                self.error(f"unexpected token {self.peek().kind!r} at top level")
        return Node("Program", 1, 1, items=items, filename=self.filename)

    def parse_fn(self, annotation_tok=None, grad_params=None):
        prev = self.peek()
        self.expect("fn", "'fn'")
        name_tok = self.expect("IDENT", "function name")
        self.expect("(", "'(' after function name")
        params = []
        if not self.at(")"):
            while True:
                ptok = self.expect("IDENT", "parameter name")
                self.expect(":", "':' after parameter name")
                ty = self.parse_type()
                params.append(Node("Param", ptok.line, ptok.col, name=ptok.value, type=ty))
                if not self.match(","):
                    break
        self.expect(")", "')' after parameters")
        ret = Node("prim", prev.line, prev.col, name="void")
        if self.match("->"):
            ret = self.parse_type()
        body = self.parse_block()
        return Node(
            "FnDecl", prev.line, prev.col, name=name_tok.value, params=params,
            ret=ret, body=body, grad_params=grad_params,
            annotation_line=(annotation_tok.line if annotation_tok else prev.line),
            annotation_col=(annotation_tok.col if annotation_tok else prev.col),
        )

    def parse_struct(self):
        tok = self.expect("struct")
        name_tok = self.expect("IDENT", "struct name")
        self.expect("{", "'{'")
        fields = []
        while not self.at("}"):
            ftok = self.expect("IDENT", "field name")
            self.expect(":", "':' after field name")
            ty = self.parse_type()
            fields.append(Node("FieldDecl", ftok.line, ftok.col, name=ftok.value, type=ty))
            if not self.match(","):
                break
        self.expect("}", "'}' closing struct")
        return Node("StructDecl", tok.line, tok.col, name=name_tok.value, fields=fields)

    # ---- statements ----
    def parse_block(self):
        tok = self.expect("{", "'{'")
        stmts = []
        while not self.at("}", "EOF"):
            stmts.append(self.parse_stmt())
        self.expect("}", "'}'")
        return Node("Block", tok.line, tok.col, stmts=stmts)

    def parse_stmt(self):
        tok = self.peek()
        if tok.kind in ("let", "mut"):
            return self.parse_var_decl()
        if tok.kind == "if":
            return self.parse_if()
        if tok.kind == "while":
            self._advance()
            cond = self.parse_expr()
            body = self.parse_block()
            return Node("While", tok.line, tok.col, cond=cond, body=body)
        if tok.kind == "for":
            self._advance()
            var_tok = self.expect("IDENT", "loop variable")
            self.expect("in", "'in' in for loop")
            start = self.parse_expr()
            self.expect("..", "'..' in for range")
            end = self.parse_expr()
            body = self.parse_block()
            return Node("For", tok.line, tok.col, var_name=var_tok.value,
                        var_line=var_tok.line, var_col=var_tok.col,
                        start=start, end=end, body=body)
        if tok.kind == "return":
            self._advance()
            value = None
            if not self.at(";"):
                value = self.parse_expr()
            self.expect(";", "';' after return")
            return Node("Return", tok.line, tok.col, value=value)
        if tok.kind == "break":
            self._advance(); self.expect(";", "';' after break")
            return Node("Break", tok.line, tok.col)
        if tok.kind == "continue":
            self._advance(); self.expect(";", "';' after continue")
            return Node("Continue", tok.line, tok.col)
        if tok.kind == "arena":
            self._advance()
            body = self.parse_block()
            return Node("ArenaBlock", tok.line, tok.col, body=body)
        # assignment or expression statement
        expr = self.parse_expr()
        if self.at("=", "+=", "-=", "*=", "/=", "%="):
            op = self._advance().kind
            value = self.parse_expr()
            self.expect(";", "';' after assignment")
            return Node("Assign", tok.line, tok.col, target=expr, op=op, value=value)
        self.expect(";", "';' after expression")
        return Node("ExprStmt", tok.line, tok.col, expr=expr)

    def parse_var_decl(self):
        tok = self._advance()
        mutable = tok.kind == "mut"
        if tok.kind == "let" and self.match("mut"):
            mutable = True
        name_tok = self.expect("IDENT", "variable name")
        type_anno = None
        if self.match(":"):
            type_anno = self.parse_type()
        self.expect("=", "'=' in variable declaration")
        init = self.parse_expr()
        self.expect(";", "';' after variable declaration")
        return Node("VarDecl", tok.line, tok.col, name=name_tok.value, mutable=mutable,
                    type_anno=type_anno, init=init,
                    name_line=name_tok.line, name_col=name_tok.col)

    def parse_if(self):
        tok = self.expect("if")
        cond = self.parse_expr()
        then = self.parse_block()
        else_ = None
        if self.match("else"):
            if self.at("if"):
                else_ = self.parse_if()
            else:
                else_ = self.parse_block()
        return Node("If", tok.line, tok.col, cond=cond, then=then, else_=else_)

    # ---- expressions ----
    def parse_expr(self, min_prec=1):
        left = self.parse_unary()
        while True:
            tok = self.peek()
            prec = self.BINARY_PREC.get(tok.kind)
            if prec is None or prec < min_prec:
                break
            op = self._advance()
            right = self.parse_expr(prec + 1)
            left = Node("Binary", op.line, op.col, op=op.kind, left=left, right=right)
        return left

    BINARY_PREC = {
        "||": 1, "&&": 2,
        "==": 3, "!=": 3,
        "<": 4, "<=": 4, ">": 4, ">=": 4,
        "+": 5, "-": 5,
        "*": 6, "/": 6, "%": 6,
    }

    def parse_unary(self):
        tok = self.peek()
        if tok.kind in ("-", "!", "+"):
            self._advance()
            operand = self.parse_unary()
            return Node("Unary", tok.line, tok.col, op=tok.kind, operand=operand)
        return self.parse_postfix()

    def parse_postfix(self):
        expr = self.parse_primary()
        while True:
            tok = self.peek()
            if tok.kind == "(":
                self._advance()
                args = []
                if not self.at(")"):
                    while True:
                        args.append(self.parse_expr())
                        if not self.match(","):
                            break
                self.expect(")", "')' after arguments")
                expr = Node("Call", expr.line, expr.col, callee=expr, args=args)
            elif tok.kind == ".":
                self._advance()
                field = self.expect("IDENT", "field name after '.'")
                expr = Node("Field", tok.line, tok.col, base=expr, field=field.value)
            elif tok.kind == "[":
                self._advance()
                index = self.parse_expr()
                self.expect("]", "']' after index")
                expr = Node("Index", tok.line, tok.col, base=expr, index=index)
            else:
                break
        return expr

    def _looks_like_struct_init(self):
        # Called just after consuming the struct name; current token is next.
        # Distinguish `Point { x: 1 }` from a condition such as `if flag { ... }`
        # by checking that the token after '{' is IDENT followed by ':'.
        if self.peek(0).kind != "{":
            return False
        t2 = self.peek(1)
        t3 = self.peek(2)
        return t2.kind == "IDENT" and t3.kind == ":"

    def parse_primary(self):
        tok = self.peek()
        if tok.kind == "INT":
            self._advance()
            return Node("IntLit", tok.line, tok.col, value=int(tok.value), text=tok.value)
        if tok.kind == "FLOAT":
            self._advance()
            return Node("FloatLit", tok.line, tok.col, value=float(tok.value), text=tok.value)
        if tok.kind == "STRING":
            self._advance()
            return Node("StrLit", tok.line, tok.col, value=tok.value)
        if tok.kind in ("true", "false"):
            self._advance()
            return Node("BoolLit", tok.line, tok.col, value=(tok.kind == "true"))
        if tok.kind == "IDENT":
            self._advance()
            if self._looks_like_struct_init():
                self.expect("{", "'{'")
                fields = []
                while not self.at("}"):
                    ftok = self.expect("IDENT", "field name")
                    self.expect(":", "':' in struct literal")
                    val = self.parse_expr()
                    fields.append(Node("FieldInit", ftok.line, ftok.col, name=ftok.value, value=val))
                    if not self.match(","):
                        break
                self.expect("}", "'}' closing struct literal")
                return Node("StructInit", tok.line, tok.col, name=tok.value, fields=fields)
            return Node("Ident", tok.line, tok.col, name=tok.value)
        if tok.kind == "(":
            self._advance()
            e = self.parse_expr()
            self.expect(")", "')'")
            e.paren = True
            return e
        if tok.kind == "[":
            self._advance()
            elems = []
            if not self.at("]"):
                while True:
                    elems.append(self.parse_expr())
                    if not self.match(","):
                        break
            self.expect("]", "']' closing array literal")
            return Node("ArrayLit", tok.line, tok.col, elems=elems)
        self.error(f"expected expression, found {tok.kind!r}", tok)


def parse_source(source, filename="<input>"):
    return Parser.from_source(source, filename).parse_program()
