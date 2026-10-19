import unittest
import numpy as np
from configs.model import ModelConfig
from anton.transformer.transformer import SonOfAntonLM

class TestLMHead(unittest.TestCase):

    def setUp(self):
        self.config = ModelConfig(
            vocab_size=100,
            max_seq_len=32,
            d_model=32,
            num_layers=2,
            num_heads=2,
            d_ff=64
        )
        self.model = SonOfAntonLM(self.config)

    def test_lm_head_output_logits_shape(self):
        batch_size, seq_len = 2, 8
        input_ids = np.random.randint(0, self.config.vocab_size, size=(batch_size, seq_len))
        
        logits = self.model(input_ids)
        self.assertEqual(logits.shape, (batch_size, seq_len, self.config.vocab_size))

    def test_lm_head_autograd_backpropagation(self):
        batch_size, seq_len = 2, 4
        input_ids = np.random.randint(0, self.config.vocab_size, size=(batch_size, seq_len))
        
        logits = self.model(input_ids)
        loss = logits.sum()
        loss.backward()
        
        # Verify gradient reached output head weights
        self.assertIsNotNone(self.model.lm_head.weight.grad)
        self.assertEqual(self.model.lm_head.weight.grad.shape, (self.config.d_model, self.config.vocab_size))
        self.assertTrue(np.any(self.model.lm_head.weight.grad != 0.0))

if __name__ == "__main__":
    unittest.main()