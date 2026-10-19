import unittest
import numpy as np
from configs.model import ModelConfig
from anton.transformer.transformer import SonOfAntonLM
from anton.data.tokenizer import Tokenizer
from anton.data.dataset import TextDataset
from anton.data.batch import DataLoader
from anton.optimization.adam import AdamW
from anton.trainer.trainer import Trainer
from anton.utils.random import set_seed

class TestPhase15Trainer(unittest.TestCase):

    def setUp(self):
        set_seed(42)
        # Concise corpus (34 characters) to ensure high epoch iteration count
        self.corpus = "Son of Anton GPT overfits cleanly!"
        self.tokenizer = Tokenizer()
        self.tokenizer.build_vocab_from_text(self.corpus)
        
        token_ids = self.tokenizer.encode(self.corpus)
        self.seq_len = 16
        self.dataset = TextDataset(token_ids, seq_len=self.seq_len)
        self.dataloader = DataLoader(self.dataset, batch_size=2, shuffle=False)
        
        self.config = ModelConfig(
            vocab_size=self.tokenizer.vocab_size,
            max_seq_len=self.seq_len,
            d_model=32,
            num_layers=2,
            num_heads=2,
            d_ff=64,
            layer_norm_eps=1e-5
        )
        self.model = SonOfAntonLM(self.config)
        self.optimizer = AdamW(self.model.parameters(), lr=5e-3, weight_decay=0.0)
        self.trainer = Trainer(self.model, self.optimizer, max_grad_norm=1.0)

    def test_single_train_step(self):
        x, y = next(iter(self.dataloader))
        initial_loss = self.trainer.train_step(x, y)
        self.assertIsInstance(initial_loss, float)
        self.assertFalse(np.isnan(initial_loss))

    def test_overfit_tiny_dataset(self):
        history = self.trainer.fit(self.dataloader, steps=200, log_interval=50)
        initial_loss = history[0]
        final_loss = history[-1]
        
        # Verify loss decays significantly to near zero
        self.assertLess(final_loss, initial_loss * 0.1)
        self.assertLess(final_loss, 0.2)

if __name__ == "__main__":
    unittest.main()