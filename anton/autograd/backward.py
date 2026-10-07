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
        if node.operation != "add":
            continue

        output = node.value
        output_grad = output.grad

        for parent in node.parents:
            if parent.value.grad is None:
                parent.value.grad = output_grad.copy()
            else:
                parent.value.grad += output_grad