import numpy as np
from typing import List, Optional
from anton.transformer.transformer import SonOfAntonLM
from anton.nn.loss import CrossEntropyLoss
from anton.optimization.optimizer import Optimizer
from anton.utils.numerical import clip_grad_norm_

class Trainer:
    """
    Trainer engine for the Son of Anton GPT architecture.
    Handles forward/backward training steps, gradient norm clipping,
    loss logging, and overfitting verification loops.
    """
    def __init__(
        self,
        model: SonOfAntonLM,
        optimizer: Optimizer,
        loss_fn: Optional[CrossEntropyLoss] = None,
        max_grad_norm: Optional[float] = 1.0
    ):
        self.model = model
        self.optimizer = optimizer
        self.loss_fn = loss_fn if loss_fn is not None else CrossEntropyLoss()
        self.max_grad_norm = max_grad_norm

    def train_step(self, x: np.ndarray, y: np.ndarray) -> float:
        """
        Executes a single training iteration: zero_grad, forward, loss, backward, clip, and step.
        """
        self.optimizer.zero_grad()
        
        # Forward pass
        logits = self.model(x)
        
        # Evaluate loss
        loss_var = self.loss_fn(logits, y)
        loss_val = float(loss_var.data)
        
        # Seed scalar gradient and initiate topological backpropagation
        loss_var.grad = np.array(1.0, dtype=np.float32)
        loss_var.backward()
        
        # Gradient norm clipping
        if self.max_grad_norm is not None:
            clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
            
        # Parameter update step
        self.optimizer.step()
        
        return loss_val

    def fit(self, dataloader, steps: int, log_interval: int = 10) -> List[float]:
        """
        Runs optimization iterations over the dataloader for a specified number of steps.
        """
        history = []
        data_iter = iter(dataloader)
        
        for step in range(1, steps + 1):
            try:
                x, y = next(data_iter)
            except StopIteration:
                data_iter = iter(dataloader)
                x, y = next(data_iter)
                
            loss_val = self.train_step(x, y)
            history.append(loss_val)
            
            if step % log_interval == 0 or step == steps:
                print(f"[Step {step:03d}/{steps:03d}] Loss: {loss_val:.6f}")
                
        return history