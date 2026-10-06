import numpy as np

from anton.core.operations import (
    add,
    subtract,
    multiply,
    divide,
    matmul,
    transpose,
    reshape,
    sum,
    mean,
    exp,
    log,
    sqrt,
    softmax,
)


def test_add():
    a = np.array([1, 2, 3])
    b = np.array([4, 5, 6])

    result = add(a, b)

    assert np.array_equal(result, np.array([5, 7, 9]))


def test_subtract():
    a = np.array([5, 7, 9])
    b = np.array([1, 2, 3])

    result = subtract(a, b)

    assert np.array_equal(result, np.array([4, 5, 6]))


def test_multiply():
    a = np.array([1, 2, 3])
    b = np.array([4, 5, 6])

    result = multiply(a, b)

    assert np.array_equal(result, np.array([4, 10, 18]))


def test_divide():
    a = np.array([4, 10, 18])
    b = np.array([2, 2, 3])

    result = divide(a, b)

    assert np.array_equal(result, np.array([2, 5, 6]))


def test_matmul():
    a = np.array([[1, 2], [3, 4]])
    b = np.array([[5, 6], [7, 8]])

    result = matmul(a, b)

    expected = np.array([
        [19, 22],
        [43, 50],
    ])

    assert np.array_equal(result, expected)


def test_transpose():
    a = np.array([[1, 2, 3], [4, 5, 6]])

    result = transpose(a)

    expected = np.array([
        [1, 4],
        [2, 5],
        [3, 6],
    ])

    assert np.array_equal(result, expected)


def test_reshape():
    a = np.array([1, 2, 3, 4, 5, 6])

    result = reshape(a, (2, 3))

    expected = np.array([
        [1, 2, 3],
        [4, 5, 6],
    ])

    assert np.array_equal(result, expected)


def test_sum():
    a = np.array([1, 2, 3, 4])

    assert sum(a) == 10


def test_mean():
    a = np.array([1, 2, 3, 4])

    assert mean(a) == 2.5


def test_exp():
    a = np.array([0])

    result = exp(a)

    assert np.allclose(result, np.array([1.0]))


def test_log():
    a = np.array([1.0])

    result = log(a)

    assert np.allclose(result, np.array([0.0]))


def test_sqrt():
    a = np.array([1.0, 4.0, 9.0])

    result = sqrt(a)

    assert np.allclose(result, np.array([1.0, 2.0, 3.0]))


def test_softmax():
    a = np.array([1.0, 2.0, 3.0])

    result = softmax(a)

    assert np.allclose(np.sum(result), 1.0)
    assert np.all(result >= 0.0)
    assert result[2] > result[1] > result[0]


def test_softmax_numerical_stability():
    a = np.array([1000.0, 1001.0, 1002.0])

    result = softmax(a)

    assert np.all(np.isfinite(result))
    assert np.allclose(np.sum(result), 1.0)