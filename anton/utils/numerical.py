import numpy as np
from typing import List, Callable

def clip_grad_norm_(parameters: List, max_norm: float, norm_type: float = 2.0) -> float:
    """
    Clips gradient norms of an iterable of parameters in-place.
    Computes total norm across all parameter gradients and scales them down if total_norm > max_norm.
    """
    grads = [p.grad for p in parameters if hasattr(p, 'grad') and p.grad is not None]
    if not grads:
        return 0.0

    if norm_type == 2.0:
        total_norm = float(np.sqrt(sum(np.sum(g ** 2) for g in grads)))
    else:
        total_norm = float(np.linalg.norm([np.linalg.norm(g, norm_type) for g in grads], norm_type))

    # Protect against division by zero without altering scaling for positive norms
    clip_coef = max_norm / np.maximum(total_norm, 1e-6)
    if clip_coef < 1.0:
        for p in parameters:
            if hasattr(p, 'grad') and p.grad is not None:
                p.grad *= clip_coef

    return total_norm


def check_gradient(
    func: Callable[[np.ndarray], float],
    x: np.ndarray,
    analytical_grad: np.ndarray,
    eps: float = 1e-5,
    tol: float = 1e-4
) -> bool:
    """
    Verifies analytical autograd gradients against central finite differences numerical gradients.
    """
    numerical_grad = np.zeros_like(x)
    it = np.nditer(x, flags=['multi_index'], op_flags=['readwrite'])
    
    while not it.finished:
        idx = it.multi_index
        original_val = x[idx]
        
        # f(x + eps)
        x[idx] = original_val + eps
        pos_val = func(x)
        
        # f(x - eps)
        x[idx] = original_val - eps
        neg_val = func(x)
        
        # Reset original value
        x[idx] = original_val
        
        # Central difference formula
        numerical_grad[idx] = (pos_val - neg_val) / (2.0 * eps)
        it.iternext()
        
    # Relative difference error metric
    denom = np.maximum(np.abs(analytical_grad) + np.abs(numerical_grad), 1e-8)
    rel_error = np.max(np.abs(analytical_grad - numerical_grad) / denom)
    
    return float(rel_error) < tol