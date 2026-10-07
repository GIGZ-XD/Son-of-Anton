import numpy as np

from anton.autograd.variable import Variable
from anton.core.operations import matmul


def test_matmul_forward():
    x = Variable(
        [[1.0, 2.0],
         [3.0, 4.0]],
        requires_grad=True
    )

    y = Variable(
        [[5.0, 6.0],
         [7.0, 8.0]],
        requires_grad=True
    )

    z = matmul(x, y)

    np.testing.assert_array_equal(
        z.data,
        np.array([
            [19.0, 22.0],
            [43.0, 50.0]
        ])
    )


def test_matmul_requires_grad():
    x = Variable(
        [[1.0, 2.0]],
        requires_grad=True
    )

    y = Variable(
        [[3.0],
         [4.0]]
    )

    z = matmul(x, y)

    assert z.requires_grad is True


def test_matmul_node():
    x = Variable(
        [[1.0, 2.0]],
        requires_grad=True
    )

    y = Variable(
        [[3.0],
         [4.0]],
        requires_grad=True
    )

    z = matmul(x, y)

    assert z.node is not None
    assert z.node.operation == "matmul"
    assert len(z.node.parents) == 2


def test_matmul_numpy_arrays():
    x = np.array([[1.0, 2.0]])
    y = np.array([
        [3.0],
        [4.0]
    ])

    result = matmul(x, y)

    np.testing.assert_array_equal(
        result,
        np.array([[11.0]])
    )