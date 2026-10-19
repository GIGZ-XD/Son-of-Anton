import numpy as np
from typing import List
from anton.core.parameter import Parameter
from anton.optimization.optimizer import Optimizer

class AdamW(Optimizer):
    """
    AdamW Optimizer with Decoupled Weight Decay.
    Tracks 1st (m) and 2nd (v) uncentered moment estimates with bias correction.
    """
    def __init__(
        self,
        params: List[Parameter],
        lr: float = 1e-3,
        betas: tuple = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.01
    ):
        super().__init__(params, lr=lr, weight_decay=weight_decay)
        self.beta1, self.beta2 = betas
        self.eps = eps
        self.t = 0
        
        self.m = [np.zeros_like(p.data) for p in self.params]
        self.v = [np.zeros_like(p.data) for p in self.params]

    def step(self) -> None:
        self.t += 1
        bias_correction1 = 1.0 - (self.beta1 ** self.t)
        bias_correction2 = 1.0 - (self.beta2 ** self.t)
        
        for i, p in enumerate(self.params):
            if p.grad is None:
                continue

            grad = p.grad.copy()

            # Update moment estimates
            self.m[i] = self.beta1 * self.m[i] + (1.0 - self.beta1) * grad
            self.v[i] = self.beta2 * self.v[i] + (1.0 - self.beta2) * (grad ** 2)

            # Compute bias-corrected moments
            m_hat = self.m[i] / bias_correction1
            v_hat = self.v[i] / bias_correction2

            # Apply decoupled weight decay
            if self.weight_decay != 0.0:
                p.data -= self.lr * self.weight_decay * p.data

            # Apply Adam step
            p.data -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)