import numpy as np
from typing import List
from configs.model import ModelConfig
from anton.core.module import Module
from anton.core.parameter import Parameter
from anton.autograd.variable import Variable
from anton.nn.embedding import Embedding
from anton.nn.linear import Linear
from anton.nn.normalization import LayerNorm
from anton.transformer.block import TransformerBlock

class Transformer(Module):
    """Core Transformer Stack producing hidden representations [B, T, d_model]."""
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.token_embedding = Embedding(config.vocab_size, config.d_model)
        self.position_embedding = Embedding(config.max_seq_len, config.d_model)
        
        self.blocks = [
            TransformerBlock(
                d_model=config.d_model,
                num_heads=config.num_heads,
                d_ff=config.d_ff,
                eps=config.layer_norm_eps
            )
            for _ in range(config.num_layers)
        ]
        self.final_norm = LayerNorm(config.d_model, eps=config.layer_norm_eps)

    def forward(self, input_ids: np.ndarray) -> Variable:
        B, T = input_ids.shape
        pos_ids = np.arange(T)[None, :]
        
        tok_emb = self.token_embedding(input_ids)
        pos_emb = self.position_embedding(pos_ids)
        x = tok_emb + pos_emb
        
        for block in self.blocks:
            x = block(x)
            
        return self.final_norm(x)

    def __call__(self, input_ids: np.ndarray) -> Variable:
        return self.forward(input_ids)

    def parameters(self) -> List[Parameter]:
        params = []
        params.extend(self.token_embedding.parameters())
        params.extend(self.position_embedding.parameters())
        for block in self.blocks:
            params.extend(block.parameters())
        params.extend(self.final_norm.parameters())
        return params


class SonOfAntonLM(Module):
    """
    Complete Causal Language Model: Transformer Core + Vocabulary Output Projection.
    Output Shape: [B, T, vocab_size]
    """
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.transformer = Transformer(config)
        self.lm_head = Linear(config.d_model, config.vocab_size, bias=False)

    def forward(self, input_ids: np.ndarray) -> Variable:
        hidden = self.transformer(input_ids)
        logits = self.lm_head(hidden)
        return logits

    def __call__(self, input_ids: np.ndarray) -> Variable:
        return self.forward(input_ids)

    def parameters(self) -> List[Parameter]:
        params = []
        params.extend(self.transformer.parameters())
        params.extend(self.lm_head.parameters())
        return params