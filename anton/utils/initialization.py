import numpy as np
from typing import Tuple, Optional

def xavier_uniform(shape: Tuple[int, ...], gain: float = 1.0) -> np.ndarray:
    """
    Xavier / Glorot Uniform Initialization.
    Draws samples from U(-a, a) where a = gain * sqrt(6 / (fan_in + fan_out)).
    """
    if len(shape) < 2:
        fan_in, fan_out = shape[0], shape[0]
    else:
        fan_in, fan_out = shape[0], shape[1]
        
    bound = gain * np.sqrt(6.0 / (fan_in + fan_out))
    return np.random.uniform(-bound, bound, size=shape)

def xavier_normal(shape: Tuple[int, ...], gain: float = 1.0) -> np.ndarray:
    """
    Xavier / Glorot Normal Initialization.
    Draws samples from N(0, std^2) where std = gain * sqrt(2 / (fan_in + fan_out)).
    """
    if len(shape) < 2:
        fan_in, fan_out = shape[0], shape[0]
    else:
        fan_in, fan_out = shape[0], shape[1]
        
    std = gain * np.sqrt(2.0 / (fan_in + fan_out))
    return np.random.normal(0.0, std, size=shape)

def gpt2_init(shape: Tuple[int, ...], std: float = 0.02, num_layers: Optional[int] = None) -> np.ndarray:
    """
    Standard GPT-2 normal initialization N(0, std^2).
    If num_layers is provided, scales residual projection weights by 1 / sqrt(2 * N_layers).
    """
    if num_layers is not None:
        std = std / np.sqrt(2.0 * num_layers)
    return np.random.normal(0.0, std, size=shape)