import numpy as np


class Variable:
    def __init__(self, data, requires_grad=False):
        self.data = np.asarray(data)
        self.requires_grad = requires_grad
        self.grad = None

    def zero_grad(self):
        self.grad = None

    def __repr__(self):
        return f"Variable({self.data!r}, requires_grad={self.requires_grad})"