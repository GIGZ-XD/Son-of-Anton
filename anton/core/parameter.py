from anton.core.tensor import Tensor


class Parameter(Tensor):
    def __init__(self, data, dtype=None, requires_grad=True):
        super().__init__(data, dtype=dtype)
        self.requires_grad = requires_grad