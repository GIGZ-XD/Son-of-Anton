import numpy as np

from anton.autograd.variable import Variable
from anton.core.operations import (
    mean,
    exp,
    log,
    sqrt,
    softmax,
)


def test_mean_forward():
    x = Variable(
        [1.0, 2.0, 3.0],
        requires_grad=True
    )

    y = mean(x)

    assert y.data == 2.0
    assert y.node.operation == "mean"


def test_exp_forward():
    x = Variable(
        [0.0, 1.0, 2.0],
        requires_grad=True
    )

    y = exp(x)

    np.testing.assert_allclose(
        y.data,
        np.exp(x.data)
    )

    assert y.node.operation == "exp"


def test_log_forward():
    x = Variable(
        [1.0, 2.0, 4.0],
        requires_grad=True
    )

    y = log(x)

    np.testing.assert_allclose(
        y.data,
        np.log(x.data)
    )

    assert y.node.operation == "log"


def test_sqrt_forward():
    x = Variable(
        [1.0, 4.0, 9.0],
        requires_grad=True
    )

    y = sqrt(x)

    np.testing.assert_array_equal(
        y.data,
        np.array([1.0, 2.0, 3.0])
    )

    assert y.node.operation == "sqrt"


def test_softmax_forward():
    x = Variable(
        [1.0, 2.0, 3.0],
        requires_grad=True
    )

    y = softmax(x)

    expected = np.exp(x.data) / np.sum(np.exp(x.data))

    np.testing.assert_allclose(
        y.data,
        expected
    )

    np.testing.assert_allclose(
        np.sum(y.data),
        1.0
    )

    assert y.node.operation == "softmax"


def test_softmax_axis():
    x = Variable(
        [[1.0, 2.0],
         [3.0, 4.0]],
        requires_grad=True
    )

    y = softmax(x, axis=1)

    row_sums = np.sum(y.data, axis=1)

    np.testing.assert_allclose(
        row_sums,
        np.ones(2)
    )


def test_softmax_numerical_stability():
    x = Variable(
        [1000.0, 1001.0, 1002.0],
        requires_grad=True
    )

    y = softmax(x)

    assert np.all(np.isfinite(y.data))

    np.testing.assert_allclose(
        np.sum(y.data),
        1.0
    )


def test_numpy_arrays_still_work():
    x = np.array([1.0, 2.0, 3.0])

    assert mean(x) == 2.0

    np.testing.assert_allclose(
        exp(x),
        np.exp(x)
    )

    np.testing.assert_allclose(
        log(x),
        np.log(x)
    )

    np.testing.assert_allclose(
        sqrt(x),
        np.sqrt(x)
    )

    np.testing.assert_allclose(
        np.sum(softmax(x)),
        1.0
    )