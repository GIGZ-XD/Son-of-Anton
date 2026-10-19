import numpy as np
from anton.core.module import Module
from anton.autograd.variable import Variable, _accum

class ReLU(Module):
    """Rectified Linear Unit activation: y = max(0, x)"""
    def forward(self, x: Variable) -> Variable:
        out_data = np.maximum(0.0, x.data)
        out = Variable(out_data, requires_grad=x.requires_grad)
        if x.requires_grad:
            def _backward():
                if out.grad is None:
                    return
                _accum(x, out.grad * (x.data > 0).astype(np.float32))
            out._backward = _backward
            out._prev = {x}
        return out

    def __call__(self, x: Variable) -> Variable:
        return self.forward(x)


class GELU(Module):
    """
    Gaussian Error Linear Unit (GELU) activation:
    GELU(x) = 0.5 * x * (1 + tanh(sqrt(2 / pi) * (x + 0.044715 * x^3)))
    """
    def forward(self, x: Variable) -> Variable:
        x_data = x.data
        cdf = 0.5 * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (x_data + 0.044715 * (x_data ** 3))))
        out_data = x_data * cdf
        out = Variable(out_data, requires_grad=x.requires_grad)
        
        if x.requires_grad:
            def _backward():
                if out.grad is None:
                    return
                tanh_out = np.tanh(np.sqrt(2.0 / np.pi) * (x_data + 0.044715 * (x_data ** 3)))
                sech2 = 1.0 - (tanh_out ** 2)
                d_cdf = 0.5 * sech2 * np.sqrt(2.0 / np.pi) * (1.0 + 3.0 * 0.044715 * (x_data ** 2))
                d_gelu = cdf + x_data * d_cdf
                _accum(x, out.grad * d_gelu)
            out._backward = _backward
            out._prev = {x}
        return out

    def __call__(self, x: Variable) -> Variable:
        return self.forward(x)