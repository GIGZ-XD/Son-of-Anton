import numpy as np
from anton.autograd.graph import Node

class Variable:
    def __init__(self, data, requires_grad: bool = False):
        self.data = np.array(data, dtype=np.float32) if not isinstance(data, np.ndarray) else data
        self.requires_grad = requires_grad
        self.grad = None  # Must start as None before backward() is called
        
        # Every Variable holds a reference to its computation graph Node
        self.node = Node(value=self, parents=[], operation=None)

    def zero_grad(self) -> None:
        """Reset the accumulated gradient."""
        self.grad = None

    def __repr__(self) -> str:
        return f"Variable({self.data}, requires_grad={self.requires_grad})"

    
def _extract_array(obj) -> np.ndarray:
    while True:
        if isinstance(obj, Variable):
            obj = obj.data
        elif hasattr(obj, 'value'):
            obj = obj.value
        elif hasattr(obj, 'tensor'):
            obj = obj.tensor
        elif hasattr(obj, 'data') and not isinstance(obj, np.ndarray):
            obj = obj.data
        else:
            break

    if isinstance(obj, np.ndarray):
        arr = np.asarray(obj)
    else:
        arr = np.array(obj)

    if np.issubdtype(arr.dtype, np.floating):
        return arr.astype(np.float32) if arr.dtype != np.float32 else arr
    else:
        return arr.astype(np.float32)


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
        self.data = _extract_array(data)
        
        if isinstance(data, Variable):
            self.requires_grad = data.requires_grad or requires_grad
            self.grad = data.grad if data.grad is not None else (np.zeros_like(self.data) if self.requires_grad else None)
        else:
            self.requires_grad = getattr(data, 'requires_grad', requires_grad)
            if hasattr(data, 'grad') and getattr(data, 'grad', None) is not None:
                self.grad = data.grad
            else:
                self.grad = np.zeros_like(self.data) if self.requires_grad else None

        self._backward = lambda: None
        self._prev = set()

    @property
    def shape(self):
        return self.data.shape

    @property
    def ndim(self):
        return self.data.ndim

    # --- Full Topological Backpropagation ---

    def backward(self, grad=None):
        if grad is None:
            self.grad = np.ones_like(self.data)
        else:
            self.grad = grad if isinstance(grad, np.ndarray) else np.array(grad, dtype=np.float32)

        topo = []
        visited = set()

        def build_topo(v):
            if v not in visited:
                visited.add(v)
                for child in getattr(v, '_prev', set()):
                    build_topo(child)
                topo.append(v)

        build_topo(self)

        for node in reversed(topo):
            if hasattr(node, '_backward'):
                node._backward()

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

    # --- Reductions & Transformations ---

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

    def reshape(self, *shape):
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            shape = tuple(shape[0])
        out = Variable(self.data.reshape(shape), requires_grad=self.requires_grad)
        if self.requires_grad:
            def _backward():
                if self.grad is not None:
                    self.grad += out.grad.reshape(self.data.shape)
            out._backward = _backward
            out._prev = {self}
        return out

    def transpose(self, *axes):
        if len(axes) == 1 and isinstance(axes[0], (tuple, list)):
            axes = tuple(axes[0])
        out = Variable(self.data.transpose(axes), requires_grad=self.requires_grad)
        if self.requires_grad:
            def _backward():
                if self.grad is not None:
                    inv_axes = np.argsort(axes)
                    self.grad += out.grad.transpose(inv_axes)
            out._backward = _backward
            out._prev = {self}
        return out

    def softmax(self, axis=-1):
        max_val = np.max(self.data, axis=axis, keepdims=True)
        exp_data = np.exp(self.data - max_val)
        sum_exp = np.sum(exp_data, axis=axis, keepdims=True)
        out_data = exp_data / sum_exp
        out = Variable(out_data, requires_grad=self.requires_grad)
        
        if self.requires_grad:
            def _backward():
                if self.grad is not None:
                    sum_dp_p = np.sum(out.grad * out_data, axis=axis, keepdims=True)
                    self.grad += out_data * (out.grad - sum_dp_p)
            out._backward = _backward
            out._prev = {self}
        return out