import unittest
import numpy as np
from anton.utils.random import set_seed
from anton.utils.initialization import xavier_uniform, xavier_normal, gpt2_init
from anton.utils.numerical import clip_grad_norm_, check_gradient

class TestUtils(unittest.TestCase):

    def test_seed_reproducibility(self):
        set_seed(123)
        a = np.random.randn(5, 5)
        set_seed(123)
        b = np.random.randn(5, 5)
        np.testing.assert_array_equal(a, b)

    def test_xavier_uniform_bounds(self):
        shape = (100, 200)
        bound = np.sqrt(6.0 / (100 + 200))
        weights = xavier_uniform(shape)
        self.assertTrue(np.all(weights >= -bound))
        self.assertTrue(np.all(weights <= bound))

    def test_gpt2_residual_scaling(self):
        set_seed(42)
        w_base = gpt2_init((100, 100), std=0.02, num_layers=None)
        set_seed(42)
        w_scaled = gpt2_init((100, 100), std=0.02, num_layers=12)
        
        expected_scale = 1.0 / np.sqrt(2.0 * 12)
        np.testing.assert_allclose(w_scaled, w_base * expected_scale)

    def test_clip_grad_norm(self):
        class DummyParam:
            def __init__(self, grad):
                self.grad = grad
                
        params = [DummyParam(np.array([3.0, 4.0]))]  # Norm is 5.0
        total_norm = clip_grad_norm_(params, max_norm=2.5)
        
        self.assertAlmostEqual(total_norm, 5.0)
        np.testing.assert_allclose(params[0].grad, np.array([1.5, 2.0]))

    def test_gradient_checker(self):
        # f(x) = sum(x^2) => df/dx = 2*x
        x = np.array([[1.0, 2.0], [3.0, 4.0]])
        analytical_grad = 2.0 * x
        func = lambda arr: float(np.sum(arr ** 2))
        
        is_correct = check_gradient(func, x, analytical_grad, eps=1e-5, tol=1e-4)
        self.assertTrue(is_correct)

if __name__ == "__main__":
    unittest.main()