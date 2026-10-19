import numpy as np
from anton.core.module import Module
from anton.core.parameter import Parameter
from anton.autograd.variable import Variable

class Embedding(Module):
    """Lookup table mapping integer token or position indices [B, T] to feature vectors [B, T, D]."""
    def __init__(self, num_embeddings: int, embedding_dim: int):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        
        weight_data = np.random.normal(0.0, 0.02, size=(num_embeddings, embedding_dim)).astype(np.float32)
        self.weight = Parameter(weight_data)

    def forward(self, idx: np.ndarray) -> Variable:
        idx_arr = np.asarray(idx, dtype=np.int64)
        out_data = self.weight.data[idx_arr]
        out = Variable(out_data, requires_grad=self.weight.requires_grad)
        
        if self.weight.requires_grad:
            def _backward():
                if out.grad is None:
                    return
                if self.weight.grad is None:
                    self.weight.grad = np.zeros_like(self.weight.data, dtype=np.float32)
                np.add.at(self.weight.grad, idx_arr, out.grad)
            out._backward = _backward
            out._prev = {self.weight}
            
        return out

    def __call__(self, idx: np.ndarray) -> Variable:
        return self.forward(idx)