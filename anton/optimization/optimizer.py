from typing import List
from anton.core.parameter import Parameter

class Optimizer:
    """Base class for all Son of Anton parameter optimizers."""
    def __init__(self, params: List[Parameter], lr: float = 1e-3, weight_decay: float = 0.0):
        self.params = [p for p in params if getattr(p, 'requires_grad', True)]
        self.lr = lr
        self.weight_decay = weight_decay

    def zero_grad(self) -> None:
        """Clears accumulated gradients across all tracked parameters."""
        for p in self.params:
            p.grad = None

    def step(self) -> None:
        raise NotImplementedError("Subclasses must implement step()")