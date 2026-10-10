import numpy as np
from anton.core.module import Module
from anton.core.parameter import Parameter
from anton.autograd.variable import Variable

class Embedding(Module):
    """
    Lookup table that maps discrete integer token IDs to continuous feature representations.
    Weight matrix shape: [num_embeddings, embedding_dim]
    """
    def __init__(self, num_embeddings: int, embedding_dim: int):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        
        # Standard normal initialization N(0, 0.02)
        weight_data = np.random.normal(0.0, 0.02, size=(num_embeddings, embedding_dim))
        self.weight = Parameter(weight_data)

    def forward(self, idx: np.ndarray) -> Variable:
        data = self.weight.data[idx]
        return Variable(data, requires_grad=True)

    def __call__(self, idx: np.ndarray) -> Variable:
        return self.forward(idx)