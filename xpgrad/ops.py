from dataclasses import field
from math import prod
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



