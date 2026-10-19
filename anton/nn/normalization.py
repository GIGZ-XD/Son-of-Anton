import numpy as np
from anton.core.module import Module
from anton.core.parameter import Parameter
from anton.autograd.variable import Variable, _to_variable

class LayerNorm(Module):
    def __init__(self, normalized_shape: int, eps: float = 1e-5):
        super().__init__()
        self.normalized_shape = normalized_shape
        self.eps = eps
        self.gamma = Parameter(np.ones((normalized_shape,), dtype=np.float32))
        self.beta = Parameter(np.zeros((normalized_shape,), dtype=np.float32))

    def forward(self, x: Variable) -> Variable:
        mean = x.mean(axis=-1, keepdims=True)
        var = ((x - mean) ** 2).mean(axis=-1, keepdims=True)
        x_norm = (x - mean) / ((var + self.eps) ** 0.5)
        
        gamma_var = _to_variable(self.gamma)
        gamma_var._source = self.gamma
        
        beta_var = _to_variable(self.beta)
        beta_var._source = self.beta
        
        return x_norm * gamma_var + beta_var

    def __call__(self, x: Variable) -> Variable:
        return self.forward(x)


class RMSNorm(Module):
    def __init__(self, normalized_shape: int, eps: float = 1e-5):
        super().__init__()
        self.normalized_shape = normalized_shape
        self.eps = eps
        self.gamma = Parameter(np.ones((normalized_shape,), dtype=np.float32))

    def forward(self, x: Variable) -> Variable:
        rms = ((x ** 2).mean(axis=-1, keepdims=True) + self.eps) ** 0.5
        x_norm = x / rms
        
        gamma_var = _to_variable(self.gamma)
        gamma_var._source = self.gamma
        
        return x_norm * gamma_var

    def __call__(self, x: Variable) -> Variable:
        return self.forward(x)