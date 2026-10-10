import numpy as np
from anton.core.tensor import Tensor

class Parameter(Tensor):
    """
    Trainable model parameter extending core Tensor.
    Acts as a leaf node in autograd computational graphs.
    """
    def __init__(self, data, dtype=None, requires_grad=True):
        super().__init__(data, dtype=dtype)
        self.requires_grad = requires_grad
        self.grad = np.zeros_like(self.data, dtype=np.float32) if requires_grad else None
        self._backward = lambda: None
        self._prev = set()