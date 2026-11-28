from dataclasses import dataclass, field, fields
from enum import Enum, auto
from typing import dataclass_transform, cast

type Shape = tuple[int, ...]

class DType(Enum):
  float32 = auto()
  float64 = auto()
  def __repr__(self): return self.name

# node meta class and no op would require a decorator
@dataclass_transform(eq_default=False, frozen_default=True, field_specifiers=(field,))
class NodeMeta(type):
  def __new__(mcs, name: str, bases: tuple[type, ...], namespace: dict[str, object]):
    cls = super().__new__(mcs, name, bases, namespace)
    if "__slots__" in namespace: return cls # dataclass will rebuild the class for slots
    return dataclass(frozen=True, eq=False, repr=False, slots=True)(cls)

class Node(metaclass=NodeMeta):
  shape: Shape = field(init=False)
  dtype: DType = field(init=False)
  def __post_init__(self):
    shape, dtype = self.infer()
    object.__setattr__(self, "shape", shape)
    object.__setattr__(self, "dtype", dtype)
  def infer(self) -> tuple[Shape, DType]:
    raise NotImplementedError
  @property
  def srcs(self) -> tuple[Node, ...]: return ()
  @property
  def attrs(self) -> tuple[object, ...]:
    return tuple(v for f in fields(self) if f.init and f.repr and not isinstance(v := getattr(self, f.name), Node))
  def __repr__(self): return f"<{type(self).__name__} {self.dtype.name}{list(self.shape)}>"

def toposort(*roots: Node) -> list[Node]:
  order: list[Node] = []
  seen: set[Node] = set()
  stack: list[Node | None] = list(reversed(roots))
  while stack:
    n = stack.pop()
    if n is None: order.append(cast(Node, stack.pop()))
    elif n not in seen:
      seen.add(n)
      stack += (n, None, *reversed(n.srcs))
  return order

def show(*roots: Node) -> str:
  order = toposort(*roots)
  names = {n: f"v{i}" for i, n in enumerate(order)}
  def line(n: Node) -> str:
    attrs = f"[{', '.join(map(repr, n.attrs))}]" if n.attrs else ""
    srcs = "".join(f" {names[s]}" for s in n.srcs)
    return f"{names[n]} : {n.dtype.name}{list(n.shape)} = {type(n).__name__.lower()}{attrs}{srcs}"
  return "\n".join(map(line, order))

