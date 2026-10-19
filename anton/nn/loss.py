import numpy as np
from anton.core.module import Module
from anton.autograd.variable import Variable, _accum

class CrossEntropyLoss(Module):
    """
    Phase 13: Numerically Stable Cross-Entropy Loss.
    Computes loss between unnormalized logits [B, T, V] or [N, V]
    and target class indices [B, T] or [N].
    """
    def __init__(self, ignore_index: int = -100):
        super().__init__()
        self.ignore_index = ignore_index

    def forward(self, logits: Variable, targets: np.ndarray) -> Variable:
        logits_data = logits.data
        orig_shape = logits_data.shape
        vocab_size = orig_shape[-1]
        
        flat_logits = logits_data.reshape(-1, vocab_size)
        flat_targets = np.asarray(targets).reshape(-1)

        # Filter out ignored indices (e.g. padding tokens)
        valid_mask = (flat_targets != self.ignore_index)
        valid_logits = flat_logits[valid_mask]
        valid_targets = flat_targets[valid_mask]

        if valid_targets.size == 0:
            out = Variable(np.array(0.0, dtype=np.float32), requires_grad=logits.requires_grad)
            if logits.requires_grad:
                out._backward = lambda: None
                out._prev = {logits}
            return out

        # Numerically stable log-softmax
        max_logits = np.max(valid_logits, axis=-1, keepdims=True)
        shifted_logits = valid_logits - max_logits
        log_sum_exp = np.log(np.sum(np.exp(shifted_logits), axis=-1, keepdims=True))
        log_probs = shifted_logits - log_sum_exp

        # Cross-entropy NLL evaluation
        num_samples = valid_targets.shape[0]
        sample_losses = -log_probs[np.arange(num_samples), valid_targets]
        mean_loss = np.mean(sample_losses)

        out = Variable(np.array(mean_loss, dtype=np.float32), requires_grad=logits.requires_grad)

        if logits.requires_grad:
            def _backward():
                if out.grad is None:
                    return
                
                probs = np.exp(log_probs)
                probs[np.arange(num_samples), valid_targets] -= 1.0
                
                grad_flat = np.zeros_like(flat_logits, dtype=np.float32)
                grad_flat[valid_mask] = (probs / num_samples) * out.grad

                grad_logits = grad_flat.reshape(orig_shape)
                _accum(logits, grad_logits)

            out._backward = _backward
            out._prev = {logits}

        return out

    def __call__(self, logits: Variable, targets: np.ndarray) -> Variable:
        return self.forward(logits, targets)