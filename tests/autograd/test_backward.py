from anton.autograd.graph import Node
from anton.autograd.backward import topological_sort


def test_single_node():
    x = Node(5)

    result = topological_sort(x)

    assert result == [x]


def test_parent_before_child():
    x = Node(2)
    y = Node(3)

    z = Node(
        5,
        parents=[x, y],
        operation="add"
    )

    result = topological_sort(z)

    assert result[0] is z
    assert set(result[1:]) == {x, y}


def test_multi_level_graph():
    x = Node(2)
    y = Node(3)

    z = Node(
        5,
        parents=[x, y],
        operation="add"
    )

    w = Node(
        10,
        parents=[z],
        operation="multiply"
    )

    result = topological_sort(w)

    assert result[0] is w
    assert result[1] is z
    assert set(result[2:]) == {x, y}


def test_shared_parent():
    x = Node(2)
    y = Node(
        3,
        parents=[x],
        operation="square"
    )

    z = Node(
        5,
        parents=[x, y],
        operation="add"
    )

    result = topological_sort(z)

    assert result[0] is z
    assert len(result) == 3
    assert set(result) == {x, y, z}