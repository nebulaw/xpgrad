import numpy as np

from xpgrad.tensor import Tensor

class Optimizer:
  def __init__(self, params, lr:float):
    if not all(isinstance(p, Tensor) and p.requires_grad for p in params):
      raise ValueError("optimizer needs tensors requiring grads")
    self.params = params
    self.lr = lr
  def zero_grad(self) -> None:
    for p in self.params: p.grad = None
  def step(self) -> None: raise NotImplementedError

class SGD(Optimizer):
  def __init__(self, params, lr: float = 0.01, momentum: float = 0.0, weight_decay: float = 0.0, nesterov: bool = False):
    if momentum < 0 or weight_decay < 0: raise ValueError("momentum and weight_decay should be non-negative")
    super().__init__(params, lr)
    self.momentum = momentum
    self.weight_decay = weight_decay
    self.nesterov = nesterov
    self._vel: dict[int, np.ndarray] = {}
  def step(self) -> None:
    for i, p in enumerate(self.params):
      if p.grad is None: continue
      g = p.grad.numpy()
      if self.weight_decay: g = g + self.weight_decay * p.node.data
      if self.momentum:
        v = self._vel.get(i)
        if v is None: v = self._vel[i] = np.zeros_like(p.node.data)
        v *= self.momentum
        v += g
        g = self.momentum * v + g if self.nesterov else v
      p.assign(p.node.data - self.lr * g)





