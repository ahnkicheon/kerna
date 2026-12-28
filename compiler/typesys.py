"""Static type and tensor-shape representation for Kerna."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Type:
    kind: str
    name: str = ""
    shape: tuple = ()
    elem: object = None
    length: int = 0

    def __str__(self):
        if self.kind == "prim":
            return self.name
        if self.kind == "string":
            return "str"
        if self.kind == "tensor":
            dims = ", ".join(str(d) for d in self.shape)
            return f"Tensor<{self.name}, [{dims}]>"
        if self.kind == "array":
            return f"[{self.elem}; {self.length}]"
        if self.kind == "struct":
            return self.name
        return self.kind

    def is_numeric(self):
        return self.kind == "prim" and self.name in ("i32", "i64", "f32", "f64")

    def is_int(self):
        return self.kind == "prim" and self.name in ("i32", "i64")

    def is_float(self):
        return self.kind == "prim" and self.name in ("f32", "f64")


I32 = Type("prim", "i32")
I64 = Type("prim", "i64")
F32 = Type("prim", "f32")
F64 = Type("prim", "f64")
BOOL = Type("prim", "bool")
VOID = Type("prim", "void")
STRING = Type("string")


def tensor_type(shape, dtype="f32"):
    return Type("tensor", name=dtype, shape=tuple(shape))


def array_type(elem, length):
    return Type("array", elem=elem, length=length)


def struct_type(name):
    return Type("struct", name=name)


def shape_str(shape):
    return "[" + ", ".join(str(x) for x in shape) + "]"
