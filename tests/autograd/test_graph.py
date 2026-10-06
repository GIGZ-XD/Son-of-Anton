from anton.autograd.graph import Node


def test_node_stores_value():
    node = Node(5)

    assert node.value == 5


def test_node_starts_without_parents():
    node = Node(5)

    assert node.parents == []


def test_node_stores_parents():
    parent_a = Node(2)
    parent_b = Node(3)

    node = Node(
        5,
        parents=[parent_a, parent_b]
    )

    assert len(node.parents) == 2
    assert node.parents[0] is parent_a
    assert node.parents[1] is parent_b


def test_node_stores_operation():
    node = Node(
        5,
        operation="add"
    )

    assert node.operation == "add"


def test_node_with_parents_and_operation():
    x = Node(2)
    y = Node(3)

    z = Node(
        5,
        parents=[x, y],
        operation="add"
    )

    assert z.value == 5
    assert z.parents == [x, y]
    assert z.operation == "add"