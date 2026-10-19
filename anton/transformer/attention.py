import numpy as np
from anton.core.module import Module
from anton.autograd.variable import Variable, _to_variable, _accum
from anton.nn.linear import Linear

class CausalSelfAttention(Module):
    """
    Multi-Head Causal Self-Attention layer with autoregressive upper-triangular masking.
    """
    def __init__(self, d_model: int, num_heads: int):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_head = d_model // num_heads

        self.c_attn = Linear(d_model, 3 * d_model)
        self.c_proj = Linear(d_model, d_model)

    def forward(self, x: Variable) -> Variable:
        B, T, C = x.shape
        qkv = self.c_attn(x)
        
        # 1. Slice qkv into 3D variables [B, T, d_model]
        q_3d = Variable(qkv.data[..., :self.d_model], requires_grad=qkv.requires_grad)
        k_3d = Variable(qkv.data[..., self.d_model:2*self.d_model], requires_grad=qkv.requires_grad)
        v_3d = Variable(qkv.data[..., 2*self.d_model:], requires_grad=qkv.requires_grad)

        # 2. Connect 3D sliced variables to qkv in autograd graph
        if qkv.requires_grad:
            def _backward_qkv():
                g_q = q_3d.grad if q_3d.grad is not None else np.zeros_like(q_3d.data)
                g_k = k_3d.grad if k_3d.grad is not None else np.zeros_like(k_3d.data)
                g_v = v_3d.grad if v_3d.grad is not None else np.zeros_like(v_3d.data)
                _accum(qkv, np.concatenate([g_q, g_k, g_v], axis=-1))

            q_3d._backward = _backward_qkv
            q_3d._prev = {qkv}
            k_3d._backward = _backward_qkv
            k_3d._prev = {qkv}
            v_3d._backward = _backward_qkv
            v_3d._prev = {qkv}

        # 3. Reshape & transpose through Variable methods to track 4D <-> 3D graph ops
        q = q_3d.reshape(B, T, self.num_heads, self.d_head).transpose(0, 2, 1, 3)
        k = k_3d.reshape(B, T, self.num_heads, self.d_head).transpose(0, 2, 1, 3)
        v = v_3d.reshape(B, T, self.num_heads, self.d_head).transpose(0, 2, 1, 3)

        # 4. Scaled dot-product attention scores [B, num_heads, T, T]
        scores = (q @ k.transpose(0, 1, 3, 2)) / (self.d_head ** 0.5)

        # 5. Causal mask
        causal_mask_data = np.where(np.tril(np.ones((T, T))) == 0, -1e9, 0.0).astype(np.float32)
        causal_mask_var = _to_variable(causal_mask_data)
        
        scores_masked = scores + causal_mask_var
        attn_weights = scores_masked.softmax(axis=-1)

        # 6. Aggregation and output projection
        context = attn_weights @ v
        context = context.transpose(0, 2, 1, 3).reshape(B, T, C)
        
        return self.c_proj(context)

    def __call__(self, x: Variable) -> Variable:
        return self.forward(x)