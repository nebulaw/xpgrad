from collections.abc import Callable
import numpy as np

from xpgrad.graph import Node, toposort
from xpgrad.ops import Add, Buffer, Const, Expand, Reshape, Mul, Tanh, Sum, Einsum

rules: dict[type[Node], Callable[..., object]] = {
  Const:    lambda n: np.array(n.value, n.dtype.name),
  Buffer:   lambda n: n.data,
  Add:      lambda _, x, y: x + y,
  Mul:      lambda _, x, y: x * y,
  Reshape:  lambda n, x: x.reshape(n.to),
  Expand:   lambda n, x: np.broadcast_to(x, n.to),
  Tanh:     lambda _, x: np.tanh(x),
  Sum:      lambda n, x: x.sum(axis=n.axes, keepdims=True),
  Einsum:   lambda n, x, y: np.einsum(n.spec, x, y),
}

def run(*roots: Node) -> list[np.ndarray]:
  values: dict[Node, np.ndarray] = {}
  for n in toposort(*roots):
    values[n] = np.asarray(rules[type(n)](n, *[values[s] for s in n.srcs]))
  return [values[r] for r in roots]



