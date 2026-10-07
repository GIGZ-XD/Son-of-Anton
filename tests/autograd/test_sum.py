import numpy as np

from anton.autograd.variable import Variable
from anton.core.operations import sum


def test_sum_forward():
    x = Variable(
        [1.0, 2.0, 3.0],
        requires_grad=True
    )

    y = sum(x)

    assert y.data == 6.0


def test_sum_axis():
    x = Variable(
        [[1.0, 2.0],
         [3.0, 4.0]],
        requires_grad=True
    )

    y = sum(x, axis=0)

    np.testing.assert_array_equal(
        y.data,
        np.array([4.0, 6.0])
    )


def test_sum_keepdims():
    x = Variable(
        [[1.0, 2.0],
         [3.0, 4.0]],
        requires_grad=True
    )

    y = sum(x, axis=1, keepdims=True)

    np.testing.assert_array_equal(
        y.data,
        np.array([
            [3.0],
            [7.0]
        ])
    )


def test_sum_node():
    x = Variable(
        [1.0, 2.0, 3.0],
        requires_grad=True
    )

    y = sum(x)

    assert y.node is not None
    assert y.node.operation == "sum"
    assert len(y.node.parents) == 1


def test_sum_numpy_array():
    x = np.array([1.0, 2.0, 3.0])

    result = sum(x)

    assert result == 6.0