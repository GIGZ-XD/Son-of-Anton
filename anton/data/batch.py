import numpy as np
from anton.data.dataset import TextDataset

class DataLoader:
    """
    Mini-batch iterator for TextDataset.
    Generates [Batch, Seq_Len] input and target arrays.
    """
    def __init__(self, dataset: TextDataset, batch_size: int, shuffle: bool = True):
        self.dataset = dataset
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.indices = np.arange(len(dataset))

    def __iter__(self):
        if self.shuffle:
            np.random.shuffle(self.indices)
        
        for i in range(0, len(self.indices), self.batch_size):
            batch_idx = self.indices[i : i + self.batch_size]
            if len(batch_idx) < self.batch_size:
                continue  # Drop trailing partial batch for fixed batch shape guarantees
            
            x_list, y_list = [], []
            for idx in batch_idx:
                x, y = self.dataset[idx]
                x_list.append(x)
                y_list.append(y)
                
            yield np.array(x_list, dtype=np.int64), np.array(y_list, dtype=np.int64)

    def __len__(self) -> int:
        return len(self.dataset) // self.batch_size