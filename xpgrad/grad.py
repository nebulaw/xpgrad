from collections.abc import Callable

from xpgrad.graph import Node, toposort
from xpgrad.ops import Add, Const, Buffer, Einsum, Reshape, Expand, Mul, Sum, Tanh
from xpgrad.tensor import Tensor

def _tanh(n: Node, g: Tensor, x: Tensor):
  y = Tensor.of(n)
  return (g * (1 - y * y),)

def _expand(n: Expand, g: Tensor, x: Tensor):
  axes = tuple(i for i, (a, b) in enumerate(zip(x.shape, n.shape)) if a != b)
  return (g.sum(axes, keepdims=True),)

def _contract(xletts: str, x: Tensor, yletts: str, y: Tensor, oletts: str, g: Tensor) -> Tensor:
  if len(set(xletts)) != len(xletts): raise NotImplementedError(f"repeated letter in {xletts!r}")
  kept = "".join(c for c in xletts if c in yletts + oletts)
  gx = Tensor.of(Einsum(y.node, g.node, f"{yletts},{oletts}->{kept}"))
  if kept == xletts: return gx
  return gx.reshape(*(n if c in kept else 1 for c, n in zip(xletts, x.shape))).expand(*x.shape)

def _einsum(n: Einsum, g: Tensor, x: Tensor, y: Tensor):
  ins, out = n.spec.split("->")
  a, b = ins.split(",")
  return _contract(a, x, b, y, out, g), _contract(b, y, a, x, out, g)

rules: dict[type[Node], Callable[..., tuple[Tensor, ...]]] = {
  Add:      lambda _, g, x, y: (g, g),
  Mul:      lambda _, g, x, y: ((g * y), (g * x)),
  Sum:      lambda _, g, x: (g.expand(*x.shape),),
  Tanh:     _tanh,
  Reshape:  lambda _, g, x: (g.reshape(*x.shape),),
  Expand:   _expand,
  Einsum:   _einsum,
}

def grads(out: Node) -> dict[Node, Tensor]:
  order = toposort(out)
  wanted: set[Node] = set()
  for n in order:
    if isinstance(n, Buffer) and n.owner is not None or any(s in wanted for s in n.srcs): wanted.add(n)
  grads = {out: Tensor.of(Const(1.0, out.dtype))}
  for n in reversed(order):
    if n not in wanted or not n.srcs: continue
    pieces = rules[type(n)](n, grads[n], *map(Tensor.of, n.srcs))
    for s, g in zip(n.srcs, pieces, strict=True):
      if s in wanted: grads[s] = grads[s] + g if s in grads else g
  return grads

