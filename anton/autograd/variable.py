import numpy as np

from anton.autograd.graph import create_leaf_node
class Variable:
    def __init__(self, data, requires_grad=False, node=None):
        self.data = np.asarray(data)
        self.requires_grad = requires_grad
        self.grad = None

        if node is not None:
            self.node = node
        else:
            self.node = create_leaf_node(self)

    def zero_grad(self):
        self.grad = None

    def __repr__(self):
        return f"Variable({self.data!r}, requires_grad={self.requires_grad})"