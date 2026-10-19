import unittest
import numpy as np
from anton.core.parameter import Parameter
from anton.optimization.sgd import SGD
from anton.optimization.adam import AdamW

class TestOptimizer(unittest.TestCase):

    def test_sgd_step_and_zero_grad(self):
        w = Parameter(np.array([1.0, 2.0], dtype=np.float32))
        w.grad = np.array([0.1, 0.2], dtype=np.float32)
        
        opt = SGD([w], lr=0.1, momentum=0.0, weight_decay=0.0)
        opt.step()
        
        np.testing.assert_allclose(w.data, [0.99, 1.98], atol=1e-5)
        
        opt.zero_grad()
        self.assertIsNone(w.grad)

    def test_adamw_step_parameter_update(self):
        w = Parameter(np.array([1.0, -1.0], dtype=np.float32))
        w.grad = np.array([0.5, -0.5], dtype=np.float32)
        
        opt = AdamW([w], lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01)
        
        initial_data = w.data.copy()
        opt.step()
        
        # Verify update moved weights opposite to the gradient direction
        self.assertTrue(w.data[0] < initial_data[0])
        self.assertTrue(w.data[1] > initial_data[1])
        
        opt.zero_grad()
        self.assertIsNone(w.grad)

if __name__ == "__main__":
    unittest.main()