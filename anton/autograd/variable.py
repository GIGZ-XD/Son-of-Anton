import numpy as np
from anton.autograd.graph import create_leaf_node


def _extract_array(obj) -> np.ndarray:
    """Unwrap Variable / Tensor / Parameter (or anything array-like) into an ndarray."""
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

    arr = np.asarray(obj)
    if np.issubdtype(arr.dtype, np.floating):
        return arr  # keep float32/float64 as given
    return arr.astype(np.float32)


def _to_variable(obj):
    if isinstance(obj, Variable):
        return obj
    return Variable(obj, requires_grad=getattr(obj, 'requires_grad', False))


def _unbroadcast(g, shape):
    """Sum a broadcasted gradient back down to `shape`."""
    while g.ndim > len(shape):
        g = g.sum(axis=0)
    for i, d in enumerate(shape):
        if d == 1 and g.shape[i] != 1:
            g = g.sum(axis=i, keepdims=True)
    return g


def _accum(v, g):
    """Accumulate gradient `g` into Variable `v` (creating v.grad lazily)."""
    g = _unbroadcast(np.asarray(g), v.data.shape)
    v.grad = g.copy() if v.grad is None else v.grad + g
    # A Variable built from a Parameter is a throwaway wrapper: forward the
    # gradient to the Parameter so optimizers see it (and reuse accumulates).
    src = getattr(v, '_source', None)
    if src is not None:
        src.grad = g.copy() if src.grad is None else src.grad + g


class Variable:

    # Add inside class Variable in anton/autograd/variable.py

    def sum(self, axis=None, keepdims=False):
        """Sum reduction along specified axis."""
        out_data = np.sum(self.data, axis=axis, keepdims=keepdims)
        out = Variable(out_data, requires_grad=self.requires_grad)
        
        if self.requires_grad:
            def _backward():
                if out.grad is None:
                    return
                g = out.grad
                if not keepdims and axis is not None:
                    if isinstance(axis, int):
                        g = np.expand_dims(g, axis=axis)
                    else:
                        for a in sorted(axis):
                            g = np.expand_dims(g, axis=a)
                _accum(self, np.broadcast_to(g, self.data.shape))
            out._backward = _backward
            out._prev = {self}
        return out
    """
    Autograd Variable node wrapping a NumPy array and tracking computational graph history.
    """
    def __init__(self, data, requires_grad=False, node=None):
        self._source = None
        if isinstance(data, Variable):
            requires_grad = requires_grad or data.requires_grad
        elif hasattr(data, 'grad') and hasattr(data, 'requires_grad'):
            # Tensor/Parameter: remember it so gradients are written back to it
            self._source = data
            requires_grad = requires_grad or data.requires_grad

        self.data = _extract_array(data)
        self.requires_grad = requires_grad
        self.grad = None  # created lazily on first accumulation / backward()

        self._backward = lambda: None
        self._prev = set()
        self.node = node if node is not None else create_leaf_node(self)

    def zero_grad(self):
        self.grad = None

    def __repr__(self):
        return f"Variable({self.data!r}, requires_grad={self.requires_grad})"

    @property
    def shape(self):
        return self.data.shape

    @property
    def ndim(self):
        return self.data.ndim

    # --- Full Topological Backpropagation ---

    def backward(self, grad=None):
        # Iterative post-order DFS (no recursion-limit problems on deep graphs)
        topo, visited, stack = [], set(), [(self, False)]
        while stack:
            v, processed = stack.pop()
            if processed:
                topo.append(v)
                continue
            if v in visited:
                continue
            visited.add(v)
            stack.append((v, True))
            for child in getattr(v, '_prev', ()):
                if child not in visited:
                    stack.append((child, False))

        # Intermediate nodes must not carry stale grads from a previous pass
        for v in topo:
            if getattr(v, '_prev', None):
                v.grad = None

        if grad is None:
            self.grad = np.ones_like(self.data)
        else:
            self.grad = np.array(grad, dtype=self.data.dtype)

        for v in reversed(topo):
            v._backward()

    # --- Addition ---

    def __add__(self, other):
        other = _to_variable(other)
        out = Variable(self.data + other.data, requires_grad=self.requires_grad or other.requires_grad)
        if out.requires_grad:
            def _backward():
                if out.grad is None:
                    return
                if self.requires_grad:
                    _accum(self, out.grad)
                if other.requires_grad:
                    _accum(other, out.grad)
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
                if out.grad is None:
                    return
                if self.requires_grad:
                    _accum(self, out.grad * other.data)
                if other.requires_grad:
                    _accum(other, out.grad * self.data)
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
                if out.grad is None:
                    return
                _accum(self, out.grad * p_val * (self.data ** (p_val - 1)))
            out._backward = _backward
            out._prev = {self}
        return out

    # --- Matrix Multiplication ---

    def __matmul__(self, other):
        other = _to_variable(other)
        out = Variable(np.matmul(self.data, other.data), requires_grad=self.requires_grad or other.requires_grad)
        if out.requires_grad:
            def _backward():
                if out.grad is None:
                    return
                if self.requires_grad:
                    _accum(self, np.matmul(out.grad, np.swapaxes(other.data, -1, -2)))
                if other.requires_grad:
                    _accum(other, np.matmul(np.swapaxes(self.data, -1, -2), out.grad))
            out._backward = _backward
            out._prev = {self, other}
        return out

    def __rmatmul__(self, other):
        other = _to_variable(other)
        return other.__matmul__(self)

    # --- Reductions & Transformations ---

    def mean(self, axis=None, keepdims=False):
        out = Variable(np.mean(self.data, axis=axis, keepdims=keepdims), requires_grad=self.requires_grad)
        if self.requires_grad:
            nd = self.data.ndim
            if axis is None:
                axes = tuple(range(nd))
            elif isinstance(axis, int):
                axes = (axis % nd,)
            else:
                axes = tuple(sorted(a % nd for a in axis))
            N = int(np.prod([self.data.shape[a] for a in axes]))

            def _backward():
                if out.grad is None:
                    return
                g = out.grad
                if not keepdims:
                    for a in axes:
                        g = np.expand_dims(g, axis=a)
                _accum(self, np.broadcast_to(g / N, self.data.shape))
            out._backward = _backward
            out._prev = {self}
        return out

    def reshape(self, *shape):
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            shape = tuple(shape[0])
        out = Variable(self.data.reshape(shape), requires_grad=self.requires_grad)
        if self.requires_grad:
            def _backward():
                if out.grad is None:
                    return
                _accum(self, out.grad.reshape(self.data.shape))
            out._backward = _backward
            out._prev = {self}
        return out

    def transpose(self, *axes):
        if len(axes) == 1 and isinstance(axes[0], (tuple, list)):
            axes = tuple(axes[0])
        axes = axes if len(axes) > 0 else None
        out = Variable(self.data.transpose(axes), requires_grad=self.requires_grad)
        if self.requires_grad:
            def _backward():
                if out.grad is None:
                    return
                g = out.grad.transpose() if axes is None else out.grad.transpose(np.argsort(axes))
                _accum(self, g)
            out._backward = _backward
            out._prev = {self}
        return out

    def softmax(self, axis=-1):
        max_val = np.max(self.data, axis=axis, keepdims=True)
        exp_data = np.exp(self.data - max_val)
        out_data = exp_data / np.sum(exp_data, axis=axis, keepdims=True)
        out = Variable(out_data, requires_grad=self.requires_grad)
        if self.requires_grad:
            def _backward():
                if out.grad is None:
                    return
                sum_dp_p = np.sum(out.grad * out_data, axis=axis, keepdims=True)
                _accum(self, out_data * (out.grad - sum_dp_p))
            out._backward = _backward
            out._prev = {self}
        return out