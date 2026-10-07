import numpy as np


def add(a, b):
    from anton.autograd.graph import Node
    from anton.autograd.variable import Variable

    if isinstance(a, Variable) or isinstance(b, Variable):
        a_variable = a if isinstance(a, Variable) else Variable(a)
        b_variable = b if isinstance(b, Variable) else Variable(b)

        result_data = np.add(
            a_variable.data,
            b_variable.data
        )

        requires_grad = (
            a_variable.requires_grad
            or b_variable.requires_grad
        )

        result = Variable(
            result_data,
            requires_grad=requires_grad
        )

        node = Node(
            value=result,
            parents=[
                a_variable.node,
                b_variable.node
            ],
            operation="add"
        )

        result.node = node

        return result

    return np.add(a, b)


def subtract(a, b):
    return np.subtract(a, b)


def multiply(a, b):
    from anton.autograd.graph import Node
    from anton.autograd.variable import Variable

    if isinstance(a, Variable) or isinstance(b, Variable):
        a_variable = a if isinstance(a, Variable) else Variable(a)
        b_variable = b if isinstance(b, Variable) else Variable(b)

        result_data = np.multiply(
            a_variable.data,
            b_variable.data
        )

        requires_grad = (
            a_variable.requires_grad
            or b_variable.requires_grad
        )

        result = Variable(
            result_data,
            requires_grad=requires_grad
        )

        node = Node(
            value=result,
            parents=[
                a_variable.node,
                b_variable.node
            ],
            operation="multiply"
        )

        result.node = node

        return result

    return np.multiply(a, b)


def divide(a, b):
    return np.divide(a, b)


def matmul(a, b):
    from anton.autograd.graph import Node
    from anton.autograd.variable import Variable

    if isinstance(a, Variable) or isinstance(b, Variable):
        a_variable = a if isinstance(a, Variable) else Variable(a)
        b_variable = b if isinstance(b, Variable) else Variable(b)

        result_data = np.matmul(
            a_variable.data,
            b_variable.data
        )

        requires_grad = (
            a_variable.requires_grad
            or b_variable.requires_grad
        )

        result = Variable(
            result_data,
            requires_grad=requires_grad
        )

        node = Node(
            value=result,
            parents=[
                a_variable.node,
                b_variable.node
            ],
            operation="matmul"
        )

        result.node = node

        return result

    return np.matmul(a, b)


def transpose(a, axes=None):
    return np.transpose(a, axes=axes)


def reshape(a, shape):
    return np.reshape(a, shape)


def sum(a, axis=None, keepdims=False):
    from anton.autograd.graph import Node
    from anton.autograd.variable import Variable

    if isinstance(a, Variable):
        result_data = np.sum(
            a.data,
            axis=axis,
            keepdims=keepdims
        )

        result = Variable(
            result_data,
            requires_grad=a.requires_grad
        )

        node = Node(
            value=result,
            parents=[a.node],
            operation="sum"
        )

        node.axis = axis
        node.keepdims = keepdims

        result.node = node

        return result

    return np.sum(
        a,
        axis=axis,
        keepdims=keepdims
    )


def mean(a, axis=None, keepdims=False):
    from anton.autograd.graph import Node
    from anton.autograd.variable import Variable

    if isinstance(a, Variable):
        result_data = np.mean(
            a.data,
            axis=axis,
            keepdims=keepdims
        )

        result = Variable(
            result_data,
            requires_grad=a.requires_grad
        )

        node = Node(
            value=result,
            parents=[a.node],
            operation="mean"
        )

        node.axis = axis
        node.keepdims = keepdims

        result.node = node

        return result

    return np.mean(
        a,
        axis=axis,
        keepdims=keepdims
    )


def exp(a):
    from anton.autograd.graph import Node
    from anton.autograd.variable import Variable

    if isinstance(a, Variable):
        result_data = np.exp(a.data)

        result = Variable(
            result_data,
            requires_grad=a.requires_grad
        )

        node = Node(
            value=result,
            parents=[a.node],
            operation="exp"
        )

        result.node = node

        return result

    return np.exp(a)


def log(a):
    from anton.autograd.graph import Node
    from anton.autograd.variable import Variable

    if isinstance(a, Variable):
        result_data = np.log(a.data)

        result = Variable(
            result_data,
            requires_grad=a.requires_grad
        )

        node = Node(
            value=result,
            parents=[a.node],
            operation="log"
        )

        result.node = node

        return result

    return np.log(a)


def sqrt(a):
    from anton.autograd.graph import Node
    from anton.autograd.variable import Variable

    if isinstance(a, Variable):
        result_data = np.sqrt(a.data)

        result = Variable(
            result_data,
            requires_grad=a.requires_grad
        )

        node = Node(
            value=result,
            parents=[a.node],
            operation="sqrt"
        )

        result.node = node

        return result

    return np.sqrt(a)


def softmax(a, axis=-1):
    from anton.autograd.graph import Node
    from anton.autograd.variable import Variable

    if isinstance(a, Variable):
        shifted = a.data - np.max(
            a.data,
            axis=axis,
            keepdims=True
        )

        exp_values = np.exp(shifted)

        result_data = (
            exp_values /
            np.sum(
                exp_values,
                axis=axis,
                keepdims=True
            )
        )

        result = Variable(
            result_data,
            requires_grad=a.requires_grad
        )

        node = Node(
            value=result,
            parents=[a.node],
            operation="softmax"
        )

        node.axis = axis

        result.node = node

        return result

    shifted = a - np.max(
        a,
        axis=axis,
        keepdims=True
    )

    exp_values = np.exp(shifted)

    return exp_values / np.sum(
        exp_values,
        axis=axis,
        keepdims=True
    )