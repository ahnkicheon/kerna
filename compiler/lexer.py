"""Hand-written lexer for Kerna (.krn)."""

from .ast import KernaError

KEYWORDS = {
    "fn", "let", "mut", "if", "else", "while", "for", "in", "return",
    "break", "continue", "struct", "arena", "true", "false",
}

TWO_CHAR_OPS = {
    "==", "!=", "<=", ">=", "&&", "||", "+=", "-=", "*=", "/=", "%=", "->", "..",
}

ONE_CHAR = set("+-*/%<>=!&|(){}[];,:.@<>")


class Token:
    __slots__ = ("kind", "value", "line", "col", "pos")

    def __init__(self, kind, value, line, col, pos):
        self.kind = kind
        self.value = value
        self.line = line
        self.col = col
        self.pos = pos

    def __repr__(self):
        return f"Token({self.kind!r}, {self.value!r}, {self.line}:{self.col})"


class Lexer:
    def __init__(self, source, filename="<input>"):
        self.src = source
        self.filename = filename
        self.i = 0
        self.line = 1
        self.col = 1
        self.n = len(source)

    def error(self, msg, line=None, col=None):
        raise KernaError(msg, self.filename, line or self.line, col or self.col)

    def _advance(self):
        ch = self.src[self.i]
        self.i += 1
        if ch == "\n":
            self.line += 1
            self.col = 1
        else:
            self.col += 1
        return ch

    def _peek(self, k=0):
        j = self.i + k
        return self.src[j] if j < self.n else ""

    def tokenize(self):
        out = []
        while self.i < self.n:
            ch = self._peek()
            if ch in " \t\r\n":
                self._advance()
                continue
            if ch == "/" and self._peek(1) == "/":
                while self.i < self.n and self._peek() != "\n":
                    self._advance()
                continue
            if ch == "/" and self._peek(1) == "*":
                self._advance(); self._advance()
                while self.i < self.n and not (self._peek() == "*" and self._peek(1) == "/"):
                    self._advance()
                if self.i >= self.n:
                    self.error("unterminated block comment")
                self._advance(); self._advance()
                continue
            line, col, pos = self.line, self.col, self.i
            if ch.isalpha() or ch == "_":
                start = self.i
                while self._peek().isalnum() or self._peek() == "_":
                    self._advance()
                word = self.src[start:self.i]
                kind = word if word in KEYWORDS else "IDENT"
                out.append(Token(kind, word, line, col, pos))
                continue
            if ch.isdigit():
                start = self.i
                while self._peek().isdigit():
                    self._advance()
                is_float = False
                if self._peek() == "." and self._peek(1) != "." and self._peek(1).isdigit():
                    is_float = True
                    self._advance()
                    while self._peek().isdigit():
                        self._advance()
                if self._peek() in "eE":
                    is_float = True
                    self._advance()
                    if self._peek() in "+-":
                        self._advance()
                    if not self._peek().isdigit():
                        self.error("malformed exponent in number", line, col)
                    while self._peek().isdigit():
                        self._advance()
                text = self.src[start:self.i]
                out.append(Token("FLOAT" if is_float else "INT", text, line, col, pos))
                continue
            if ch == '"':
                self._advance()
                buf = []
                while self.i < self.n and self._peek() != '"':
                    c = self._advance()
                    if c == "\\":
                        if self.i >= self.n:
                            self.error("unterminated string escape", line, col)
                        esc = self._advance()
                        table = {"n": "\n", "t": "\t", "r": "\r", "\\": "\\", '"': '"', "0": "\0"}
                        if esc not in table:
                            self.error(f"unknown escape \\{esc} in string", line, col)
                        buf.append(table[esc])
                    else:
                        if c == "\n":
                            self.error("unterminated string literal", line, col)
                        buf.append(c)
                if self.i >= self.n:
                    self.error("unterminated string literal", line, col)
                self._advance()
                out.append(Token("STRING", "".join(buf), line, col, pos))
                continue
            two = self.src[self.i:self.i + 2]
            if two in TWO_CHAR_OPS:
                self._advance(); self._advance()
                out.append(Token(two, two, line, col, pos))
                continue
            if ch in ONE_CHAR:
                self._advance()
                out.append(Token(ch, ch, line, col, pos))
                continue
            self.error(f"unexpected character {ch!r}", line, col)
        out.append(Token("EOF", "", self.line, self.col, self.i))
        return out
