import numpy as np
from typing import Tuple

class TextDataset:
    """
    Dataset wrapper for causal language modeling.
    Extracts sequence chunks and generates target sequences shifted by 1 token position.
    """
    def __init__(self, token_ids: list, seq_len: int):
        self.token_ids = np.array(token_ids, dtype=np.int64)
        self.seq_len = seq_len

    def __len__(self) -> int:
        if len(self.token_ids) <= self.seq_len:
            return 0
        return len(self.token_ids) - self.seq_len

    def __getitem__(self, idx: int) -> Tuple[np.ndarray, np.ndarray]:
        # Input sequence: [idx : idx + seq_len]
        x = self.token_ids[idx : idx + self.seq_len]
        # Target sequence: [idx + 1 : idx + seq_len + 1] (shifted by +1)
        y = self.token_ids[idx + 1 : idx + self.seq_len + 1]
        return x, y