from anton.autograd.graph import Node
from anton.core.operations import add, multiply, matmul, sum
from anton.autograd.backward import topological_sort
from anton.core.operations import multiply
from anton.core.operations import matmul
import numpy as np

from anton.autograd.variable import Variable
from anton.autograd.graph import Node
from anton.autograd.backward import topological_sort, backward
from anton.core.operations import add
def test_single_node():
    x = Node(5)

    result = topological_sort(x)

    assert result == [x]


def test_parent_before_child():
    x = Node(2)
    y = Node(3)

    z = Node(
        5,
        parents=[x, y],
        operation="add"
    )

    result = topological_sort(z)

    assert result[0] is z
    assert set(result[1:]) == {x, y}


def test_multi_level_graph():
    x = Node(2)
    y = Node(3)

    z = Node(
        5,
        parents=[x, y],
        operation="add"
    )

    w = Node(
        10,
        parents=[z],
        operation="multiply"
    )

    result = topological_sort(w)

    assert result[0] is w
    assert result[1] is z
    assert set(result[2:]) == {x, y}


def test_shared_parent():
    x = Node(2)
    y = Node(
        3,
        parents=[x],
        operation="square"
    )

    z = Node(
        5,
        parents=[x, y],
        operation="add"
    )

    result = topological_sort(z)

    assert result[0] is z
    assert len(result) == 3
    assert set(result) == {x, y, z}

def test_backward_add():
    x = Variable([1.0, 2.0], requires_grad=True)
    y = Variable([3.0, 4.0], requires_grad=True)

    z = add(x, y)

    backward(z)

    np.testing.assert_array_equal(
        x.grad,
        np.array([1.0, 1.0])
    )

    np.testing.assert_array_equal(
        y.grad,
        np.array([1.0, 1.0])
    )


def test_backward_add_output_gradient():
    x = Variable([1.0, 2.0], requires_grad=True)
    y = Variable([3.0, 4.0], requires_grad=True)

    z = add(x, y)

    backward(z)

    np.testing.assert_array_equal(
        z.grad,
        np.array([1.0, 1.0])
    )   
def test_backward_accumulates_gradients():
    x = Variable([2.0, 3.0], requires_grad=True)
    y = Variable([4.0, 5.0], requires_grad=True)

    first = add(x, y)
    result = add(first, x)

    backward(result)

    np.testing.assert_array_equal(
        x.grad,
        np.array([2.0, 2.0])
    )

    np.testing.assert_array_equal(
        y.grad,
        np.array([1.0, 1.0])
    )
def test_backward_multiply():
    x = Variable([2.0, 3.0], requires_grad=True)
    y = Variable([4.0, 5.0], requires_grad=True)

    z = multiply(x, y)

    backward(z)

    np.testing.assert_array_equal(
        x.grad,
        np.array([4.0, 5.0])
    )

    np.testing.assert_array_equal(
        y.grad,
        np.array([2.0, 3.0])
    )


def test_backward_multiply_with_constant():
    x = Variable([2.0, 3.0], requires_grad=True)
    y = Variable([4.0, 5.0])

    z = multiply(x, y)

    backward(z)

    np.testing.assert_array_equal(
        x.grad,
        np.array([4.0, 5.0])
    )

    assert y.grad is None

def test_backward_matmul():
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

    backward(z)

    np.testing.assert_array_equal(
        x.grad,
        np.array([
            [11.0, 15.0],
            [11.0, 15.0]
        ])
    )

    np.testing.assert_array_equal(
        y.grad,
        np.array([
            [4.0, 4.0],
            [6.0, 6.0]
        ])
    )
def test_backward_sum():
    x = Variable(
        [1.0, 2.0, 3.0],
        requires_grad=True
    )

    y = sum(x)

    backward(y)

    np.testing.assert_array_equal(
        x.grad,
        np.array([1.0, 1.0, 1.0])
    )


def test_backward_sum_axis():
    x = Variable(
        [[1.0, 2.0],
         [3.0, 4.0]],
        requires_grad=True
    )

    y = sum(x, axis=0)

    backward(y)

    np.testing.assert_array_equal(
        x.grad,
        np.array([
            [1.0, 1.0],
            [1.0, 1.0]
        ])
    )


def test_backward_sum_keepdims():
    x = Variable(
        [[1.0, 2.0],
         [3.0, 4.0]],
        requires_grad=True
    )

    y = sum(x, axis=1, keepdims=True)

    backward(y)

    np.testing.assert_array_equal(
        x.grad,
        np.array([
            [1.0, 1.0],
            [1.0, 1.0]
        ])
    )