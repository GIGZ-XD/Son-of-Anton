import unittest
import numpy as np
from anton.transformer.feed_forward import FeedForward
from anton.autograd.variable import Variable

class TestFeedForward(unittest.TestCase):

    def test_feedforward_forward_shape(self):
        ffn = FeedForward(d_model=64, d_ff=256)
        x = Variable(np.random.randn(2, 8, 64))
        out = ffn(x)
        self.assertEqual(out.shape, (2, 8, 64))

    def test_feedforward_gradient_flow(self):
        ffn = FeedForward(d_model=32, d_ff=128)
        x = Variable(np.random.randn(2, 4, 32), requires_grad=True)
        out = ffn(x)

        # Full backward pass through w2 -> GELU -> w1 back to the input
        out.backward(np.ones_like(out.data))

        self.assertIsNotNone(x.grad)
        self.assertEqual(x.grad.shape, (2, 4, 32))
        self.assertTrue(np.any(x.grad != 0.0))
        self.assertTrue(np.any(ffn.w1.weight.grad != 0.0))
        self.assertTrue(np.any(ffn.w2.weight.grad != 0.0))

if __name__ == "__main__":
    unittest.main()