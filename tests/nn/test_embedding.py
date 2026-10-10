import unittest
import numpy as np
from anton.nn.embedding import Embedding
from anton.autograd.variable import Variable

class TestEmbedding(unittest.TestCase):

    def test_embedding_forward_shape(self):
        emb = Embedding(num_embeddings=100, embedding_dim=64)
        tokens = np.array([[1, 2, 3, 4], [5, 6, 7, 8]])
        out = emb(tokens)
        self.assertEqual(out.shape, (2, 4, 64))

    def test_combined_token_and_positional_embeddings(self):
        vocab_size = 1000
        max_seq_len = 128
        d_model = 64
        
        tok_emb = Embedding(vocab_size, d_model)
        pos_emb = Embedding(max_seq_len, d_model)
        
        # Batch of 2 sequences of length 8
        tokens = np.array([[10, 20, 30, 40, 50, 60, 70, 80],
                           [15, 25, 35, 45, 55, 65, 75, 85]])
        positions = np.arange(8)[None, :]  # Shape: [1, 8]
        
        x_tok = tok_emb(tokens)
        x_pos = pos_emb(positions)
        x_combined = x_tok + x_pos
        
        self.assertEqual(x_combined.shape, (2, 8, 64))
        
        # Backpropagate loss to verify gradient accumulation in embedding weights
        loss = x_combined.mean()
        x_combined.backward(np.ones_like(x_combined.data))
        
        self.assertIsNotNone(tok_emb.weight.grad)
        self.assertIsNotNone(pos_emb.weight.grad)
        self.assertTrue(np.any(tok_emb.weight.grad != 0.0))
        self.assertTrue(np.any(pos_emb.weight.grad != 0.0))

if __name__ == "__main__":
    unittest.main()