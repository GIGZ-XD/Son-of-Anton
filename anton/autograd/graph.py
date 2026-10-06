class Node:
    def __init__(self, value, parents=None, operation=None):
        self.value = value
        self.parents = parents if parents is not None else []
        self.operation = operation

    def __repr__(self):
        return (
            f"Node("
            f"value={self.value!r}, "
            f"parents={len(self.parents)}, "
            f"operation={self.operation!r}"
            f")"
        )


def create_leaf_node(variable):
    return Node(
        value=variable,
        parents=[],
        operation=None
    )