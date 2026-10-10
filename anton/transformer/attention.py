import numpy as np
from anton.core.module import Module
from anton.autograd.variable import Variable
from anton.nn.linear import Linear

class CausalSelfAttention(Module):
    """
    Multi-Head Causal Self-Attention block.
    Computes scaled dot-product attention with an upper-triangular causal mask.
    """
    def __init__(self, d_model: int, num_heads: int):
        super().__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_head = d_model // num_heads

        # Key, Query, Value and Output Projections
        self.q_proj = Linear(d_model, d_model)
        self.k_proj = Linear(d_model, d_model)
        self.v_proj = Linear(d_model, d_model)
        self.out_proj = Linear(d_model, d_model)

    def forward(self, x: Variable) -> Variable:
        B, T, D = x.shape

        # 1. Linear Projections -> [B, T, d_model]
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)

        # 2. Reshape & Transpose for Multi-Head Attention -> [B, H, T, d_head]
        q = q.reshape(B, T, self.num_heads, self.d_head).transpose(0, 2, 1, 3)
        k = k.reshape(B, T, self.num_heads, self.d_head).transpose(0, 2, 1, 3)
        v = v.reshape(B, T, self.num_heads, self.d_head).transpose(0, 2, 1, 3)

        # 3. Scaled Dot-Product Scores -> [B, H, T, T]
        scores = (q @ k.transpose(0, 1, 3, 2)) / (self.d_head ** 0.5)

        # 4. Apply Upper-Triangular Causal Mask
        causal_mask = np.triu(np.ones((T, T), dtype=bool), k=1)
        mask_var = Variable(np.where(causal_mask, -1e9, 0.0), requires_grad=False)
        scores = scores + mask_var

        # 5. Softmax & Context Aggregation
        attn_weights = scores.softmax(axis=-1)
        context = attn_weights @ v  # [B, H, T, d_head]

        # 6. Concatenate Heads & Final Projection -> [B, T, d_model]
        context = context.transpose(0, 2, 1, 3).reshape(B, T, D)
        return self.out_proj(context)

    def __call__(self, x: Variable) -> Variable:
        return self.forward(x)