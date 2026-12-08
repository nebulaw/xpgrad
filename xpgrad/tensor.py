from math import prod
from string import ascii_uppercase

import numpy as np
from numpy.typing import ArrayLike

from xpgrad.graph import DType, Node, Shape, show
from xpgrad.interp import run
from xpgrad.ops import Add, Binary, Buffer, Const, Expand, Mul, Reshape, Tanh, Sum, Einsum

type Operand = Tensor | float

class Tensor:
  __slots__ = ("node", "grad")
  __array_ufunc__ = None # numpy will bring back operators to us
  node: Node
  grad: Tensor | None
  def __init__(self, data: ArrayLike, dtype: str = "float32", *, requires_grad: bool = False):
    array = np.array(data, dtype)
    array.flags.writeable = False
    self.node = Buffer(array, self if requires_grad else None)
    self.grad = None
  @classmethod
  def of(cls, node: Node) -> Tensor: t = object.__new__(cls); t.node, t.grad = node, None; return t
  @property
  def shape(self) -> Shape: return self.node.shape
  @property
  def requires_grad(self) -> bool: return isinstance(self.node, Buffer) and self.node.owner is self
  @property
  def dtype(self) -> DType: return self.node.dtype
  def numpy(self) -> np.ndarray: return run(self.node)[0]
  def show(self) -> str: return show(self.node)
  def __repr__(self): return f"Tensor({self.dtype.name}{list(self.shape)})"
  def __bool__(self): raise TypeError("tensor does not work as bool")
  # binary ops
  def __add__(self, x: Operand) -> Tensor: return _binary(Add, self, x)
  def __radd__(self, x: Operand) -> Tensor: return _binary(Add, self, x, swap=True)
  def __mul__(self, x: Operand) -> Tensor: return _binary(Mul, self, x)
  def __rmul__(self, x: Operand) -> Tensor: return _binary(Mul, self, x, swap=True)
  # unary ops
  def tanh(self) -> Tensor: return Tensor.of(Tanh(self.node))
  def sum(self, axis: int | Shape | None = None, keepdims: bool = False) -> Tensor:
    ndim = len(self.shape)
    match axis:
      case None: axes = tuple(range(ndim))
      case int(): axes = (axis,)
      case _: axes = axis
    if any(not -ndim <= a < ndim for a in axes): raise ValueError(f"no axis {axis} in {self}")
    out = Sum(self.node, tuple(sorted(a % ndim for a in axes))) # -1 becomes the last axis
    if keepdims: return Tensor.of(out)
    kept = tuple(n for i, n in enumerate(self.shape) if i not in out.axes)
    return Tensor.of(Reshape(out, kept))
  def __matmul__(self, y: Tensor) -> Tensor:
    if not isinstance(y, Tensor) or min(len(self.shape), len(y.shape)) < 2:
      raise ValueError("matmul needs two tensors with 2 or more dims")
    batch = np.broadcast_shapes(self.shape[:-2], y.shape[:-2])
    b = ascii_uppercase[:len(batch)] # caps for batches so no overlap with ijk
    return Tensor.of(Einsum(
      _broadcast(self.node, batch + self.shape[-2:]),
      _broadcast(y.node, batch + y.shape[-2:]),
      f"{b}ij,{b}jk->{b}ik"
    ))
  def reshape(self, *shape: int) -> Tensor: return Tensor.of(Reshape(self.node, shape))
  def expand(self, *shape: int) -> Tensor: return Tensor.of(Expand(self.node, shape))
  # composed ones
  def __neg__(self) -> Tensor: return self * -1
  def __sub__(self, x: Operand) -> Tensor: return self + Tensor.of(_node(x, self.dtype)) * -1
  def __rsub__(self, x: Operand) -> Tensor: return -self + x
  def sigmoid(self) -> Tensor: return 0.5 * (1 + (0.5 * self).tanh())
  def mean(self) -> Tensor: return self.sum() * (1 / prod(self.shape))
  def backward(self) -> None:
    from xpgrad.grad import grads # to avoid diamond problem
    if self.shape != (): raise ValueError(f"backward() needs a scalar and got {self}")
    for n, g in grads(self.node).items():
      if isinstance(n, Buffer) and isinstance(t := n.owner, Tensor):
        t.grad = g if t.grad is None else t.grad + g
  def assign(self, data: ArrayLike) -> None:
    if not isinstance(self.node, Buffer): raise ValueError("only a leaf tensor can be assigned")
    array = np.array(data, self.dtype.name)
    if array.shape != self.shape: raise ValueError(f"can't assign {list(array.shape)} to {self}")
    array.flags.writeable = False
    self.node = Buffer(array, self.node.owner)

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

