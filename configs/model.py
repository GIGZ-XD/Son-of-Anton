from dataclasses import dataclass

@dataclass
class ModelConfig:
    """Model hyperparameter topology for Son of Anton."""
    vocab_size: int = 50257
    max_seq_len: int = 1024
    d_model: int = 768
    num_layers: int = 12
    num_heads: int = 12
    d_ff: int = 3072  # 4 * d_model
    dropout_rate: float = 0.1
    layer_norm_eps: float = 1e-5
    
    # Custom residual architecture toggle
    use_custom_residual: bool = True  # Activates the explicit 3-norm 2-skip block topology
    
    @property
    def d_head(self) -> int:
        assert self.d_model % self.num_heads == 0, "d_model must be divisible by num_heads"
        return self.d_model // self.num_heads