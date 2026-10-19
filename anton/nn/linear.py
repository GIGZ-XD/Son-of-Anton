import numpy as np
from anton.core.module import Module
from anton.core.parameter import Parameter
from anton.autograd.variable import Variable, _to_variable
class Linear(Module):
    """
    Applies an affine transformation Y = XW + b.
    Weight shape: [in_features, out_features]
    Bias shape: [out_features]
    """
    def __init__(self, in_features: int, out_features: int, bias: bool = True):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        
        # Xavier / Glorot uniform initialization
        limit = np.sqrt(6.0 / (in_features + out_features))
        weight_data = np.random.uniform(-limit, limit, size=(in_features, out_features))
        self.weight = Parameter(weight_data)
        
        if bias:
            self.bias = Parameter(np.zeros((out_features,)))
        else:
            self.bias = None

    def forward(self, x: Variable) -> Variable:
        w_var = _to_variable(self.weight)
        w_var._source = self.weight
        
        out = x @ w_var
        if self.bias is not None:
            b_var = _to_variable(self.bias)
            b_var._source = self.bias
            out = out + b_var
        return out

    def __call__(self, x: Variable) -> Variable:
        return self.forward(x)