from dataclasses import dataclass

@dataclass
class TrainingConfig:
    """Hyperparameters for training, optimization, and hardware reproducibility."""
    batch_size: int = 32
    learning_rate: float = 3e-4
    min_lr: float = 3e-5
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    max_steps: int = 10000
    warmup_steps: int = 1000
    seed: int = 42
    log_interval: int = 10
    eval_interval: int = 100
    checkpoint_dir: str = "checkpoints"