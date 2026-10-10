import numpy as np
from anton.core.module import Module
from anton.autograd.variable import Variable
from anton.nn.normalization import LayerNorm
from anton.transformer.attention import CausalSelfAttention
from anton.transformer.feed_forward import FeedForward

class TransformerBlock(Module):
    """
    Son of Anton Custom Transformer Block with 3 Normalization layers
    and dual residual skip connections.
    """
    def __init__(self, d_model: int, num_heads: int, d_ff: int, eps: float = 1e-5):
        super().__init__()
        self.norm1 = LayerNorm(d_model, eps=eps)
        self.attn = CausalSelfAttention(d_model=d_model, num_heads=num_heads)
        self.norm2 = LayerNorm(d_model, eps=eps)
        self.ffn = FeedForward(d_model=d_model, d_ff=d_ff)
        self.norm3 = LayerNorm(d_model, eps=eps)

    def forward(self, x: Variable) -> Variable:
        # Sub-layer 1: Attention with Skip 1
        n1 = self.norm1(x)
        attn_out = self.attn(n1)
        x2 = n1 + attn_out

        # Sub-layer 2: FeedForward with Skip 2
        n2 = self.norm2(x2)
        ffn_out = self.ffn(n2)
        x3 = n2 + ffn_out

        # Final LayerNorm before routing to next block
        return self.norm3(x3)

    def __call__(self, x: Variable) -> Variable:
        return self.forward(x)