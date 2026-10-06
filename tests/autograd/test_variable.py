import numpy as np

from anton.autograd.variable import Variable


def test_variable_stores_data():
    variable = Variable([1.0, 2.0, 3.0])

    assert isinstance(variable.data, np.ndarray)

    np.testing.assert_array_equal(
        variable.data,
        np.array([1.0, 2.0, 3.0])
    )


def test_variable_requires_grad():
    variable = Variable([1.0, 2.0], requires_grad=True)

    assert variable.requires_grad is True


def test_variable_defaults_to_no_grad():
    variable = Variable([1.0, 2.0])

    assert variable.requires_grad is False


def test_variable_starts_without_gradient():
    variable = Variable([1.0, 2.0], requires_grad=True)

    assert variable.grad is None


def test_zero_grad():
    variable = Variable([1.0, 2.0], requires_grad=True)

    variable.grad = np.array([5.0, 5.0])

    variable.zero_grad()

    assert variable.grad is None