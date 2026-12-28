"""AST and shared compiler error types for Kerna."""


class KernaError(Exception):
    """A user-facing compile diagnostic with source location."""

    def __init__(self, message, filename="<input>", line=0, col=0):
        self.message = message
        self.filename = filename
        self.line = line
        self.col = col
        super().__init__(self.format())

    def format(self):
        loc = f"{self.filename}:{self.line}:{self.col}"
        return f"{loc}: error: {self.message}"


class Node:
    """Lightweight AST node; node.kind selects the payload fields."""

    def __init__(self, kind, line=0, col=0, **kw):
        self.kind = kind
        self.line = line
        self.col = col
        self.__dict__.update(kw)

    def __repr__(self):
        return f"Node({self.kind}@{self.line}:{self.col})"


# Type annotations are plain Node objects:
#   Node('prim', name='i32')
#   Node('tensor', dtype='f32', shape=(32, 128))
#   Node('array', elem=<TypeNode>, length=5)
#   Node('named', name='Point')
