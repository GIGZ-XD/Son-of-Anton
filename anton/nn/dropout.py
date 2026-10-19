import numpy as np
from anton.core.module import Module
from anton.autograd.variable import Variable

def _accum(v, g):
    if g is None:
        return
    if v.grad is None:
        v.grad = np.array(g, copy=True, dtype=np.float32)
    else:
        v.grad += g
    if hasattr(v, '_source') and v._source is not None and hasattr(v._source, 'grad'):
        v._source.grad = v.grad

class Dropout(Module):
    """
    Inverted Dropout module for Son of Anton architecture.
    Applies element-wise masking with keep probability (1 - p) and scales outputs by 1 / (1 - p).
    When dropout_rate p == 0.0, acts as an identity pass-through.
    """
    def __init__(self, p: float = 0.0):
        super().__init__()
        self.p = p

    def forward(self, x: Variable) -> Variable:
        if self.p == 0.0:
            return x
        
        keep_prob = 1.0 - self.p
        mask = (np.random.uniform(0.0, 1.0, size=x.shape) < keep_prob).astype(np.float32) / keep_prob
        out_data = x.data * mask
        out = Variable(out_data, requires_grad=x.requires_grad)
        
        if x.requires_grad:
            def _backward():
                if out.grad is None:
                    return
                _accum(x, out.grad * mask)
            out._backward = _backward
            out._prev = {x}
            
        return out

    def __call__(self, x: Variable) -> Variable:
        return self.forward(x)