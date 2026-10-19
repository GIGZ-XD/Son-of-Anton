import numpy as np
from typing import List
from anton.core.parameter import Parameter
from anton.optimization.optimizer import Optimizer

class SGD(Optimizer):
    """Stochastic Gradient Descent with Momentum and Decoupled Weight Decay."""
    def __init__(self, params: List[Parameter], lr: float = 1e-2, momentum: float = 0.0, weight_decay: float = 0.0):
        super().__init__(params, lr=lr, weight_decay=weight_decay)
        self.momentum = momentum
        self.velocities = [np.zeros_like(p.data) for p in self.params]

    def step(self) -> None:
        for i, p in enumerate(self.params):
            if p.grad is None:
                continue

            grad = p.grad.copy()

            if self.momentum != 0.0:
                self.velocities[i] = self.momentum * self.velocities[i] + grad
                update = self.velocities[i]
            else:
                update = grad

            if self.weight_decay != 0.0:
                p.data -= self.lr * self.weight_decay * p.data

            p.data -= self.lr * update