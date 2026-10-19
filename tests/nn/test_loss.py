import unittest
import numpy as np
from anton.nn.loss import CrossEntropyLoss
from anton.autograd.variable import Variable

class TestCrossEntropyLoss(unittest.TestCase):

    def test_loss_forward_value(self):
        # Uniform logits over 4 classes should yield loss = ln(4) approx 1.38629
        logits_data = np.zeros((2, 5, 4), dtype=np.float32)
        targets = np.random.randint(0, 4, size=(2, 5))
        
        logits = Variable(logits_data, requires_grad=True)
        criterion = CrossEntropyLoss()
        loss = criterion(logits, targets)
        
        expected_loss = np.log(4.0)
        np.testing.assert_allclose(loss.data, expected_loss, rtol=1e-5)

    def test_loss_gradient_backpropagation(self):
        batch_size, seq_len, vocab_size = 2, 4, 10
        logits = Variable(np.random.randn(batch_size, seq_len, vocab_size), requires_grad=True)
        targets = np.random.randint(0, vocab_size, size=(batch_size, seq_len))
        
        criterion = CrossEntropyLoss()
        loss = criterion(logits, targets)
        loss.backward()
        
        self.assertIsNotNone(logits.grad)
        self.assertEqual(logits.grad.shape, (batch_size, seq_len, vocab_size))
        
        # Verify gradient sum over classes for log-softmax cross entropy equals 0
        sum_grad_per_sample = np.sum(logits.grad, axis=-1)
        np.testing.assert_allclose(sum_grad_per_sample, 0.0, atol=1e-5)

if __name__ == "__main__":
    unittest.main()