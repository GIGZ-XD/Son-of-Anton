import random
import numpy as np

def set_seed(seed: int = 42) -> None:
    """Sets deterministic seed across Python random and NumPy RNG generators."""
    random.seed(seed)
    np.random.seed(seed)