import numpy as np
from anton.core.module import Module
from anton.core.parameter import Parameter
from anton.autograd.variable import Variable

class LayerNorm(Module):
    """
    Layer Normalization over trailing feature dimension.
    y = (x - mean) / sqrt(var + eps) * gamma + beta
    """
    def __init__(self, normalized_shape: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.gamma = Parameter(np.ones((normalized_shape,)))
        self.beta = Parameter(np.zeros((normalized_shape,)))

    def forward(self, x: Variable) -> Variable:
        mean = x.mean(axis=-1, keepdims=True)
        var = ((x - mean) ** 2).mean(axis=-1, keepdims=True)
        x_norm = (x - mean) / ((var + self.eps) ** 0.5)
        return x_norm * self.gamma + self.beta

    def __call__(self, x: Variable) -> Variable:
        return self.forward(x)


class RMSNorm(Module):
    """
    Root Mean Square Normalization over trailing feature dimension.
    y = x / sqrt(mean(x^2) + eps) * gamma
    """
    def __init__(self, normalized_shape: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.gamma = Parameter(np.ones((normalized_shape,)))

    def forward(self, x: Variable) -> Variable:
        rms = ((x ** 2).mean(axis=-1, keepdims=True) + self.eps) ** 0.5
        return (x / rms) * self.gamma

    def __call__(self, x: Variable) -> Variable:
        return self.forward(x)