from dataclasses import field
from math import prod
from re import fullmatch
from typing import Protocol

from xpgrad.graph import DType, Node, Shape

class Const(Node):
  value: float
  of: DType = field(default=DType.float32, repr=False)
  def infer(self):
    if type(self.value) is not float: raise TypeError(f"const is float and got {self.value!r}")
    return (), self.of

class Named(Protocol):
  @property
  def name(self) -> str: ...

class Array(Protocol):
  @property
  def shape(self) -> Shape: ...
  @property
  def dtype(self) -> Named: ...

class Buffer(Node):
  data: Array = field(repr=False)
  owner: object = field(default=None, repr=False)
  def infer(self):
    name = self.data.dtype.name
    if name not in DType.__members__: raise ValueError(f"unsupported dtype {name}")
    return self.data.shape, DType[name]

class Unary(Node):
  x: Node
  @property
  def srcs(self): return (self.x,)
  def infer(self): return self.x.shape, self.x.dtype

class Binary(Node):
  x: Node
  y: Node
  @property
  def srcs(self): return self.x, self.y
  def infer(self):
    x, y = self.x, self.y
    if (x.shape, x.dtype) != (y.shape, y.dtype):
      raise ValueError(f"{type(self).__name__} needs equal shapes and dtypes and got {x} and {y}")
    return x.shape, x.dtype

class Add(Binary): pass
class Mul(Binary): pass

def _check_shape(shape: Shape):
  if type(shape) is not tuple or not all(type(n) is int and n >= 0 for n in shape):
    raise ValueError(f"shape is a tuple of non-negative integers and got {shape!r}")

class Reshape(Unary):
  to: Shape
  def infer(self):
    _check_shape(self.to)
    if prod(self.to) != prod(self.x.shape): raise ValueError(f"can't reshape {self.x} to {self.to}")
    return self.to, self.x.dtype

class Expand(Unary):
  to: Shape
  def infer(self):
    _check_shape(self.to)
    if len(self.to) != len(self.x.shape) or any(a not in (1, b) for a, b in zip(self.x.shape, self.to)):
      raise ValueError(f"can't expand {self.x} to {self.to}")
    return self.to, self.x.dtype

class Tanh(Unary): pass

class Sum(Unary):
  axes: Shape
  def infer(self):
    _check_shape(self.axes)
    ndim = len(self.x.shape)
    if self.axes != tuple(sorted(set(self.axes))) or any(a >= ndim for a in self.axes):
      raise ValueError(f"can't sum {self.x} over {self.axes}")
    return tuple(1 if i in self.axes else n for i, n in enumerate(self.x.shape)), self.x.dtype

class Einsum(Binary):
  spec: str
  # this is minimalistic einsum check
  def infer(self):
    # divide einsum notation in groups
    parts = fullmatch(r"([a-zA-Z]*),([a-zA-Z]*)->([a-zA-Z]*)", self.spec)
    if parts is None or self.x.dtype != self.y.dtype: raise ValueError(f"invalid einsum {self.spec!r} for {self.x} and {self.y}")
    a, b, out = parts.groups()
    # now verify sizes of each part
    sizes: dict[str, int] = {}
    for letters, operand in ((a, self.x), (b, self.y)):
      if len(letters) != len(operand.shape): raise ValueError(f"{self.spec!r} doesn't match {operand}")
      for c, n in zip(letters, operand.shape):
        if sizes.setdefault(c, n) != n: raise ValueError(f"axis {c} is both {sizes[c]} and {n}")
    if len(set(out)) != len(out) or not set(out) <= sizes.keys(): raise ValueError(f"invalid einsum output in {self.spec!r}")
    return tuple(sizes[c] for c in out), self.x.dtype




