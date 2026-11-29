import numpy as np
from numpy.typing import ArrayLike

from xpgrad.graph import DType, Node, Shape, show
from xpgrad.interp import run
from xpgrad.ops import Add, Binary, Buffer, Const, Expand, Mul, Reshape

type Operand = Tensor | float

class Tensor:
  __slots__ = ("node",)
  __array_ufunc__ = None # numpy will bring back operators to us
  node: Node
  def __init__(self, data: ArrayLike, dtype: str = "float32"):
    array = np.array(data, dtype)
    array.flags.writeable = False
    self.node = Buffer(array)
  @classmethod
  def of(cls, node: Node) -> Tensor:
    t = object.__new__(cls)
    t.node = node
    return t
  @property
  def shape(self) -> Shape: return self.node.shape
  @property
  def dtype(self) -> DType: return self.node.dtype
  def numpy(self) -> np.ndarray: return run(self.node)[0]
  def show(self) -> str: return show(self.node)
  def __repr__(self): return f"Tensor({self.dtype.name}{list(self.shape)})"
  def __bool__(self): raise TypeError("tensor does not work as bool")
  # ---- ops ----
  def __add__(self, x: Operand) -> Tensor: return _binary(Add, self, x)
  def __radd__(self, x: Operand) -> Tensor: return _binary(Add, self, x, swap=True)
  def __mul__(self, x: Operand) -> Tensor: return _binary(Mul, self, x)
  def __rmul__(self, x: Operand) -> Tensor: return _binary(Mul, self, x, swap=True)

# elevate operand to node
def _node(x: Operand, dtype: DType) -> Node:
  match x:
    case Tensor(): return x.node
    case int() | float() if not isinstance(x, bool): return Const(float(x), dtype)
    case _: raise TypeError(f"expected a tensor or a number and got {type(x).__name__}")

def _broadcast(n: Node, shape: Shape) -> Node:
  padded = (1,) * (len(shape) - len(n.shape)) + n.shape
  if padded != n.shape: n = Reshape(n, padded)
  return n if n.shape == shape else Expand(n, shape)

def _binary(op: type[Binary], t: Tensor, other: Operand, swap: bool = False) -> Tensor:
  x, y = t.node, _node(other, t.dtype)
  if swap: x, y = y, x
  shape = np.broadcast_shapes(x.shape, y.shape)
  return Tensor.of(op(_broadcast(x, shape), _broadcast(y, shape)))

