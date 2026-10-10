import unittest
import numpy as np
from anton.nn.normalization import LayerNorm, RMSNorm
from anton.autograd.variable import Variable

class TestNormalization(unittest.TestCase):

    def test_layernorm_forward_shape_and_stats(self):
        ln = LayerNorm(normalized_shape=16)
        x = Variable(np.random.randn(4, 10, 16))
        out = ln(x)
        
        self.assertEqual(out.shape, (4, 10, 16))
        
        # Verify normalized tensor mean ~ 0.0 and std ~ 1.0 along normalized dim
        out_data = out.data
        mean_along_dim = np.mean(out_data, axis=-1)
        std_along_dim = np.std(out_data, axis=-1)
        
        np.testing.assert_allclose(mean_along_dim, 0.0, atol=1e-5)
        np.testing.assert_allclose(std_along_dim, 1.0, atol=1e-3)

    def test_rmsnorm_forward_shape(self):
        rms = RMSNorm(normalized_shape=16)
        x = Variable(np.random.randn(4, 10, 16))
        out = rms(x)
        self.assertEqual(out.shape, (4, 10, 16))

if __name__ == "__main__":
    unittest.main()