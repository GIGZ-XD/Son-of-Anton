import numpy as np

def _to_variable(obj):
    if isinstance(obj, Variable):
        return obj
    req_grad = getattr(obj, 'requires_grad', False)
    return Variable(obj, requires_grad=req_grad)


class Variable:
    """
    Autograd Variable node wrapping a NumPy array data tensor and tracking computational graph history.
    """
    def __init__(self, data, requires_grad: bool = True):
        if isinstance(data, Variable):
            self.data = data.data
            self.requires_grad = data.requires_grad or requires_grad
            self.grad = data.grad
        elif isinstance(data, np.ndarray):
            self.data = data if np.issubdtype(data.dtype, np.floating) else data.astype(np.float32)
            self.requires_grad = requires_grad
            self.grad = np.zeros_like(self.data, dtype=np.float32) if requires_grad else None
        elif hasattr(data, 'data') and not isinstance(data, np.ndarray):
            # Unwraps Parameter or Tensor objects cleanly without calling np.array(Parameter)
            d = data.data
            self.data = d if np.issubdtype(d.dtype, np.floating) else d.astype(np.float32)
            self.requires_grad = getattr(data, 'requires_grad', requires_grad)
            if hasattr(data, 'grad') and data.grad is not None:
                self.grad = data.grad
            else:
                self.grad = np.zeros_like(self.data, dtype=np.float32) if self.requires_grad else None
        elif hasattr(data, 'value'):
            v = np.array(data.value, dtype=np.float32)
            self.data = v
            self.requires_grad = requires_grad
            self.grad = np.zeros_like(self.data, dtype=np.float32) if requires_grad else None
        else:
            v = np.array(data, dtype=np.float32)
            self.data = v
            self.requires_grad = requires_grad
            self.grad = np.zeros_like(self.data, dtype=np.float32) if requires_grad else None

        self._backward = lambda: None
        self._prev = set()

    @property
    def shape(self):
        return self.data.shape

    @property
    def ndim(self):
        return self.data.ndim

    # --- Addition ---

    def __add__(self, other):
        other = _to_variable(other)
        out = Variable(self.data + other.data, requires_grad=self.requires_grad or other.requires_grad)
        
        if out.requires_grad:
            def _backward():
                if self.requires_grad and self.grad is not None:
                    g = out.grad
                    if g.ndim > self.data.ndim:
                        g = g.sum(axis=tuple(range(g.ndim - self.data.ndim)))
                    for i, dim in enumerate(self.data.shape):
                        if dim == 1:
                            g = g.sum(axis=i, keepdims=True)
                    self.grad += g
                if other.requires_grad and other.grad is not None:
                    g = out.grad
                    if g.ndim > other.data.ndim:
                        g = g.sum(axis=tuple(range(g.ndim - other.data.ndim)))
                    for i, dim in enumerate(other.data.shape):
                        if dim == 1:
                            g = g.sum(axis=i, keepdims=True)
                    other.grad += g
            out._backward = _backward
            out._prev = {self, other}
        return out

    def __radd__(self, other):
        return self.__add__(other)

    # --- Subtraction ---

    def __sub__(self, other):
        other = _to_variable(other)
        return self.__add__(-other)

    def __rsub__(self, other):
        other = _to_variable(other)
        return other.__sub__(self)

    def __neg__(self):
        return self * -1.0

    # --- Multiplication ---

    def __mul__(self, other):
        other = _to_variable(other)
        out = Variable(self.data * other.data, requires_grad=self.requires_grad or other.requires_grad)
        
        if out.requires_grad:
            def _backward():
                if self.requires_grad and self.grad is not None:
                    g = out.grad * other.data
                    if g.ndim > self.data.ndim:
                        g = g.sum(axis=tuple(range(g.ndim - self.data.ndim)))
                    for i, dim in enumerate(self.data.shape):
                        if dim == 1:
                            g = g.sum(axis=i, keepdims=True)
                    self.grad += g
                if other.requires_grad and other.grad is not None:
                    g = out.grad * self.data
                    if g.ndim > other.data.ndim:
                        g = g.sum(axis=tuple(range(g.ndim - other.data.ndim)))
                    for i, dim in enumerate(other.data.shape):
                        if dim == 1:
                            g = g.sum(axis=i, keepdims=True)
                    other.grad += g
            out._backward = _backward
            out._prev = {self, other}
        return out

    def __rmul__(self, other):
        return self.__mul__(other)

    # --- Division ---

    def __truediv__(self, other):
        other = _to_variable(other)
        return self * (other ** -1.0)

    def __rtruediv__(self, other):
        other = _to_variable(other)
        return other.__truediv__(self)

    # --- Power ---

    def __pow__(self, power):
        if isinstance(power, Variable):
            p_val = power.data
        elif isinstance(power, (int, float, np.number)):
            p_val = power
        else:
            raise TypeError(f"Power must be int, float or Variable, got {type(power)}")
            
        out = Variable(self.data ** p_val, requires_grad=self.requires_grad)
        
        if self.requires_grad:
            def _backward():
                if self.grad is not None:
                    grad_scale = p_val * (self.data ** (p_val - 1))
                    self.grad += out.grad * grad_scale
            out._backward = _backward
            out._prev = {self}
        return out

    # --- Matrix Multiplication ---

    def __matmul__(self, other):
        other = _to_variable(other)
        out = Variable(np.matmul(self.data, other.data), requires_grad=self.requires_grad or other.requires_grad)
        
        if out.requires_grad:
            def _backward():
                if self.requires_grad and self.grad is not None:
                    B_T = np.swapaxes(other.data, -1, -2)
                    gA = np.matmul(out.grad, B_T)
                    if gA.ndim > self.data.ndim:
                        gA = gA.sum(axis=tuple(range(gA.ndim - self.data.ndim)))
                    for i, dim in enumerate(self.data.shape):
                        if dim == 1:
                            gA = gA.sum(axis=i, keepdims=True)
                    self.grad += gA
                if other.requires_grad and other.grad is not None:
                    A_T = np.swapaxes(self.data, -1, -2)
                    gB = np.matmul(A_T, out.grad)
                    if gB.ndim > other.data.ndim:
                        gB = gB.sum(axis=tuple(range(gB.ndim - other.data.ndim)))
                    for i, dim in enumerate(other.data.shape):
                        if dim == 1:
                            gB = gB.sum(axis=i, keepdims=True)
                    other.grad += gB
            out._backward = _backward
            out._prev = {self, other}
        return out

    def __rmatmul__(self, other):
        other = _to_variable(other)
        return other.__matmul__(self)

    # --- Reductions ---

    def mean(self, axis=None, keepdims=False):
        out_data = np.mean(self.data, axis=axis, keepdims=keepdims)
        out = Variable(out_data, requires_grad=self.requires_grad)
        
        if self.requires_grad:
            def _backward():
                if self.grad is not None:
                    if axis is None:
                        N = self.data.size
                    elif isinstance(axis, int):
                        N = self.data.shape[axis]
                    else:
                        N = int(np.prod([self.data.shape[a] for a in axis]))
                    
                    grad_output = out.grad
                    if not keepdims and axis is not None:
                        if isinstance(axis, int):
                            grad_output = np.expand_dims(grad_output, axis=axis)
                        else:
                            for a in sorted(axis):
                                grad_output = np.expand_dims(grad_output, axis=a)
                                
                    self.grad += (grad_output / N) * np.ones_like(self.data)
            out._backward = _backward
            out._prev = {self}
        return out