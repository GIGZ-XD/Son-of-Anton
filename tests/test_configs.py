import unittest
import numpy as np
from configs.model import ModelConfig
from configs.training import TrainingConfig
from anton.utils.random import set_seed

class TestPhase1Configs(unittest.TestCase):
    
    def test_head_dimension_calculation(self):
        config = ModelConfig(d_model=512, num_heads=8)
        self.assertEqual(config.d_head, 64)
        
    def test_invalid_head_dimension(self):
        config = ModelConfig(d_model=512, num_heads=7)
        with self.assertRaises(AssertionError):
            _ = config.d_head

    def test_reproducibility(self):
        set_seed(1337)
        a = np.random.randn(3, 3)
        set_seed(1337)
        b = np.random.randn(3, 3)
        np.testing.assert_array_equal(a, b)

if __name__ == "__main__":
    unittest.main()