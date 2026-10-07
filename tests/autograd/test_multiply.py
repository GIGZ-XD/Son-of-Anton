import numpy as np

from anton.autograd.variable import Variable
from anton.core.operations import multiply


def test_multiply_variables():
    x = Variable([2.0, 3.0], requires_grad=True)
    y = Variable([4.0, 5.0], requires_grad=True)

    z = multiply(x, y)

    np.testing.assert_array_equal(
        z.data,
        np.array([8.0, 15.0])
    )


def test_multiply_result_requires_grad():
    x = Variable([2.0, 3.0], requires_grad=True)
    y = Variable([4.0, 5.0])

    z = multiply(x, y)

    assert z.requires_grad is True


def test_multiply_result_has_node():
    x = Variable([2.0, 3.0], requires_grad=True)
    y = Variable([4.0, 5.0], requires_grad=True)

    z = multiply(x, y)

    assert z.node is not None
    assert z.node.operation == "multiply"


def test_multiply_node_has_parents():
    x = Variable([2.0, 3.0], requires_grad=True)
    y = Variable([4.0, 5.0], requires_grad=True)

    z = multiply(x, y)

    assert len(z.node.parents) == 2
    assert z.node.parents[0] is x.node
    assert z.node.parents[1] is y.node


def test_multiply_numpy_arrays_still_works():
    x = np.array([2.0, 3.0])
    y = np.array([4.0, 5.0])

    result = multiply(x, y)

    np.testing.assert_array_equal(
        result,
        np.array([8.0, 15.0])
    )