import numpy as np


def topological_sort(node):
    visited = set()
    order = []

    def visit(current):
        if current in visited:
            return

        visited.add(current)

        for parent in current.parents:
            visit(parent)

        order.append(current)

    visit(node)

    return order[::-1]


def backward(variable):
    if not variable.requires_grad:
        return

    variable.grad = np.ones_like(variable.data)

    nodes = topological_sort(variable.node)

    for node in nodes:

        if node.operation == "add":
            output = node.value
            output_grad = output.grad

            for parent in node.parents:
                if not parent.value.requires_grad:
                    continue

                if parent.value.grad is None:
                    parent.value.grad = output_grad.copy()
                else:
                    parent.value.grad += output_grad

        if node.operation == "multiply":
            output = node.value
            output_grad = output.grad

            left = node.parents[0]
            right = node.parents[1]

            left_grad = (
                output_grad *
                right.value.data
            )

            right_grad = (
                output_grad *
                left.value.data
            )

            if left.value.requires_grad:
                if left.value.grad is None:
                    left.value.grad = left_grad.copy()
                else:
                    left.value.grad += left_grad

            if right.value.requires_grad:
                if right.value.grad is None:
                    right.value.grad = right_grad.copy()
                else:
                    right.value.grad += right_grad

        if node.operation == "matmul":
            output = node.value
            output_grad = output.grad

            left = node.parents[0]
            right = node.parents[1]

            left_grad = np.matmul(
                output_grad,
                np.transpose(right.value.data)
            )

            right_grad = np.matmul(
                np.transpose(left.value.data),
                output_grad
            )

            if left.value.requires_grad:
                if left.value.grad is None:
                    left.value.grad = left_grad.copy()
                else:
                    left.value.grad += left_grad

            if right.value.requires_grad:
                if right.value.grad is None:
                    right.value.grad = right_grad.copy()
                else:
                    right.value.grad += right_grad

        if node.operation == "sum":
            output = node.value
            output_grad = output.grad

            parent = node.parents[0]
            input_data = parent.value.data

            axis = getattr(node, "axis", None)
            keepdims = getattr(node, "keepdims", False)

            if axis is None:
                parent_grad = (
                    np.ones_like(input_data) *
                    output_grad
                )

            else:
                if not keepdims:
                    expanded_grad = np.expand_dims(
                        output_grad,
                        axis=axis
                    )
                else:
                    expanded_grad = output_grad

                parent_grad = (
                    np.ones_like(input_data) *
                    expanded_grad
                )

            if parent.value.requires_grad:
                if parent.value.grad is None:
                    parent.value.grad = parent_grad.copy()
                else:
                    parent.value.grad += parent_grad

        if node.operation == "mean":
            output = node.value
            output_grad = output.grad

            parent = node.parents[0]
            input_data = parent.value.data

            axis = getattr(node, "axis", None)
            keepdims = getattr(node, "keepdims", False)

            if axis is None:
                count = input_data.size

                parent_grad = (
                    np.ones_like(input_data) *
                    output_grad /
                    count
                )

            else:
                count = input_data.shape[axis]

                if not keepdims:
                    expanded_grad = np.expand_dims(
                        output_grad,
                        axis=axis
                    )
                else:
                    expanded_grad = output_grad

                parent_grad = (
                    np.ones_like(input_data) *
                    expanded_grad /
                    count
                )

            if parent.value.requires_grad:
                if parent.value.grad is None:
                    parent.value.grad = parent_grad.copy()
                else:
                    parent.value.grad += parent_grad

        if node.operation == "exp":
            output = node.value
            output_grad = output.grad

            parent = node.parents[0]

            parent_grad = (
                output_grad *
                output.data
            )

            if parent.value.requires_grad:
                if parent.value.grad is None:
                    parent.value.grad = parent_grad.copy()
                else:
                    parent.value.grad += parent_grad

        if node.operation == "log":
            output = node.value
            output_grad = output.grad

            parent = node.parents[0]

            parent_grad = (
                output_grad /
                parent.value.data
            )

            if parent.value.requires_grad:
                if parent.value.grad is None:
                    parent.value.grad = parent_grad.copy()
                else:
                    parent.value.grad += parent_grad

        if node.operation == "sqrt":
            output = node.value
            output_grad = output.grad

            parent = node.parents[0]

            parent_grad = (
                output_grad /
                (2.0 * output.data)
            )

            if parent.value.requires_grad:
                if parent.value.grad is None:
                    parent.value.grad = parent_grad.copy()
                else:
                    parent.value.grad += parent_grad

        if node.operation == "softmax":
            output = node.value
            output_grad = output.grad

            parent = node.parents[0]

            axis = getattr(node, "axis", -1)

            weighted_sum = np.sum(
                output_grad *
                output.data,
                axis=axis,
                keepdims=True
            )

            parent_grad = (
                output.data *
                (output_grad - weighted_sum)
            )

            if parent.value.requires_grad:
                if parent.value.grad is None:
                    parent.value.grad = parent_grad.copy()
                else:
                    parent.value.grad += parent_grad