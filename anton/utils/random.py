import random
import numpy as np

def set_seed(seed: int = 42) -> None:
    """Sets deterministic seed across Python random and NumPy RNG generators."""
    random.seed(seed)
    np.random.seed(seed)
def get_rng(seed: int = 42) -> np.random.Generator:
    """Returns an isolated NumPy random generator instance for reproducible local operations."""
    return np.random.default_rng(seed)