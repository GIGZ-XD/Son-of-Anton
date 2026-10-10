import unittest
import numpy as np
from anton.transformer.attention import CausalSelfAttention
from anton.autograd.variable import Variable

class TestCausalAttention(unittest.TestCase):

    def test_attention_forward_shape(self):
        attn = CausalSelfAttention(d_model=64, num_heads=4)
        x = Variable(np.random.randn(2, 8, 64))
        out = attn(x)
        self.assertEqual(out.shape, (2, 8, 64))

    def test_causal_mask_property(self):
        attn = CausalSelfAttention(d_model=32, num_heads=2)
        x_data = np.random.randn(1, 6, 32)
        
        # Pass full sequence
        x1 = Variable(x_data.copy())
        out1 = attn(x1)
        
        # Mutate future token at t=5
        x_data_mod = x_data.copy()
        x_data_mod[0, 5, :] += 10.0
        x2 = Variable(x_data_mod)
        out2 = attn(x2)
        
        # Verify positions t < 5 are completely unaffected by token modifications at t=5
        np.testing.assert_allclose(out1.data[:, :5, :], out2.data[:, :5, :], atol=1e-5)

if __name__ == "__main__":
    unittest.main()