from anton.core.module import Module
from anton.autograd.variable import Variable
from anton.nn.linear import Linear
from anton.nn.activation import GELU

class FeedForward(Module):
    """
    Two-layer Position-Wise Feed-Forward Network (MLP).
    Projects activations from d_model -> d_ff -> d_model with GELU non-linearity.
    """
    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.w1 = Linear(d_model, d_ff)
        self.act = GELU()
        self.w2 = Linear(d_ff, d_model)

    def forward(self, x: Variable) -> Variable:
        return self.w2(self.act(self.w1(x)))

    def __call__(self, x: Variable) -> Variable:
        return self.forward(x)