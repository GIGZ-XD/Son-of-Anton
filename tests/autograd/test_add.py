import numpy as np

from anton.autograd.variable import Variable
from anton.core.operations import add


def test_add_variables():
    x = Variable([1.0, 2.0], requires_grad=True)
    y = Variable([3.0, 4.0], requires_grad=True)

    z = add(x, y)

    np.testing.assert_array_equal(
        z.data,
        np.array([4.0, 6.0])
    )


def test_add_result_requires_grad():
    x = Variable([1.0, 2.0], requires_grad=True)
    y = Variable([3.0, 4.0])

    z = add(x, y)

    assert z.requires_grad is True


def test_add_result_has_node():
    x = Variable([1.0, 2.0], requires_grad=True)
    y = Variable([3.0, 4.0], requires_grad=True)

    z = add(x, y)

    assert z.node is not None
    assert z.node.operation == "add"


def test_add_node_has_parents():
    x = Variable([1.0, 2.0], requires_grad=True)
    y = Variable([3.0, 4.0], requires_grad=True)

    z = add(x, y)

    assert len(z.node.parents) == 2
    assert z.node.parents[0] is x.node
    assert z.node.parents[1] is y.node


def test_add_numpy_arrays_still_works():
    x = np.array([1.0, 2.0])
    y = np.array([3.0, 4.0])

    result = add(x, y)

    np.testing.assert_array_equal(
        result,
        np.array([4.0, 6.0])
    )