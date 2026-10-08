import unittest
import numpy as np
from anton.data.dataset import TextDataset
from anton.data.batch import DataLoader

class TestDatasetAndBatching(unittest.TestCase):

    def setUp(self):
        self.tokens = list(range(100))
        self.seq_len = 10
        self.batch_size = 4
        self.dataset = TextDataset(self.tokens, self.seq_len)

    def test_dataset_length(self):
        self.assertEqual(len(self.dataset), 100 - 10)

    def test_causal_shifting(self):
        x, y = self.dataset[0]
        self.assertEqual(x.shape, (10,))
        self.assertEqual(y.shape, (10,))
        # Target array y must be x shifted right by 1 position
        np.testing.assert_array_equal(x[1:], y[:-1])
        self.assertEqual(y[-1], x[-1] + 1)

    def test_dataloader_batch_shapes(self):
        loader = DataLoader(self.dataset, batch_size=self.batch_size, shuffle=False)
        for x_batch, y_batch in loader:
            self.assertEqual(x_batch.shape, (4, 10))
            self.assertEqual(y_batch.shape, (4, 10))
            np.testing.assert_array_equal(x_batch[:, 1:], y_batch[:, :-1])
            break

if __name__ == "__main__":
    unittest.main()