import unittest
import numpy as np
from configs.model import ModelConfig
from anton.transformer.transformer import Transformer

class TestTransformerStack(unittest.TestCase):
    def setUp(self):
        # Miniature config for fast test execution
        self.config = ModelConfig(
            vocab_size=100,
            max_seq_len=16,
            d_model=32,
            num_layers=2,
            num_heads=2,
            d_ff=128
        )
        self.model = Transformer(self.config)

    def test_transformer_forward_shape(self):
        # [Batch=2, Seq=10]
        input_ids = np.random.randint(0, self.config.vocab_size, size=(2, 10))
        out = self.model(input_ids)
        
        # Expected output shape: [B, T, d_model]
        self.assertEqual(out.shape, (2, 10, self.config.d_model))

    def test_transformer_gradient_flow(self):
        input_ids = np.random.randint(0, self.config.vocab_size, size=(2, 5))
        out = self.model(input_ids)
        
        # Trigger full graph backpropagation 
        out.backward(np.ones_like(out.data))
        
        # Verify gradient successfully reached the token embedding weights
        self.assertIsNotNone(self.model.token_embedding.weight.grad)
        self.assertTrue(np.any(self.model.token_embedding.weight.grad != 0.0))

if __name__ == "__main__":
    unittest.main()