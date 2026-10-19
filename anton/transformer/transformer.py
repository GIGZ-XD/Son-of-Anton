import numpy as np
from anton.core.module import Module
from anton.autograd.variable import Variable
from anton.nn.embedding import Embedding
from anton.nn.normalization import LayerNorm
from anton.transformer.block import TransformerBlock
from configs.model import ModelConfig

class Transformer(Module):
    """
    Phase 11: Full Transformer Stack.
    Combines Embeddings, N Custom Transformer Blocks, and Final LayerNorm.
    """
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        
        # 1. Embeddings
        self.token_embedding = Embedding(config.vocab_size, config.d_model)
        self.position_embedding = Embedding(config.max_seq_len, config.d_model)
        
        # 2. N Custom Transformer Blocks
        self.blocks = [
            TransformerBlock(
                d_model=config.d_model, 
                num_heads=config.num_heads, 
                d_ff=config.d_ff, 
                eps=config.layer_norm_eps
            ) for _ in range(config.num_layers)
        ]
        
        # 3. Final Normalization
        self.final_norm = LayerNorm(config.d_model, eps=config.layer_norm_eps)
        
    def forward(self, input_ids: np.ndarray) -> Variable:
        B, T = input_ids.shape
        
        # Generate position indices [0, 1, ..., T-1]
        pos_indices = np.arange(T)[None, :]
        
        # Combine Embeddings
        tok_emb = self.token_embedding(input_ids)
        pos_emb = self.position_embedding(pos_indices)
        x = tok_emb + pos_emb
        
        # Pass sequentially through N transformer blocks
        for block in self.blocks:
            x = block(x)
            
        # Final norm before logits projection
        return self.final_norm(x)
        
    def __call__(self, input_ids: np.ndarray) -> Variable:
        return self.forward(input_ids)