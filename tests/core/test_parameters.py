import numpy as np

from anton.core.parameter import Parameter


def test_parameter_is_tensor():
    parameter = Parameter([1, 2, 3])

    assert parameter.shape == (3,)
    assert parameter.size == 3


def test_parameter_data():
    parameter = Parameter([1, 2, 3])

    np.testing.assert_array_equal(
        parameter.data,
        np.array([1, 2, 3])
    )


def test_parameter_requires_grad_default():
    parameter = Parameter([1, 2, 3])

    assert parameter.requires_grad is True


def test_parameter_requires_grad_false():
    parameter = Parameter([1, 2, 3], requires_grad=False)

    assert parameter.requires_grad is False


def test_parameter_dtype():
    parameter = Parameter([1, 2, 3], dtype=np.float32)

    assert parameter.dtype == np.float32