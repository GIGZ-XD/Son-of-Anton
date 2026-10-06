import numpy as np

from anton.core.tensor import Tensor


def test_tensor_from_list():
    tensor = Tensor([[1, 2], [3, 4]])

    assert isinstance(tensor.data, np.ndarray)
    assert tensor.shape == (2, 2)
    assert tensor.ndim == 2
    assert tensor.size == 4


def test_tensor_values():
    tensor = Tensor([1, 2, 3])

    np.testing.assert_array_equal(
        tensor.data,
        np.array([1, 2, 3])
    )


def test_tensor_from_numpy():
    array = np.array([[1.0, 2.0], [3.0, 4.0]])

    tensor = Tensor(array)

    np.testing.assert_array_equal(
        tensor.numpy(),
        array
    )


def test_tensor_dtype():
    tensor = Tensor([1, 2, 3], dtype=np.float32)

    assert tensor.dtype == np.float32


def test_tensor_from_tensor():
    original = Tensor([1, 2, 3])
    copy = Tensor(original)

    np.testing.assert_array_equal(
        copy.data,
        original.data
    )