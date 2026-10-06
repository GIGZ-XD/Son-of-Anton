from anton.core.module import Module
from anton.core.parameter import Parameter


def test_module_starts_empty():
    module = Module()

    assert module.parameters() == []


def test_module_add_parameter():
    module = Module()
    weight = Parameter([1, 2, 3])

    module.add_parameter("weight", weight)

    parameters = module.parameters()

    assert len(parameters) == 1
    assert parameters[0] is weight


def test_module_add_multiple_parameters():
    module = Module()

    weight = Parameter([1, 2, 3])
    bias = Parameter([1, 2, 3])

    module.add_parameter("weight", weight)
    module.add_parameter("bias", bias)

    parameters = module.parameters()

    assert len(parameters) == 2
    assert parameters[0] is weight
    assert parameters[1] is bias


def test_module_add_child_module():
    parent = Module()
    child = Module()
    weight = Parameter([1, 2, 3])

    child.add_parameter("weight", weight)
    parent.add_module("child", child)

    parameters = parent.parameters()

    assert len(parameters) == 1
    assert parameters[0] is weight


def test_module_rejects_invalid_parameter():
    module = Module()

    try:
        module.add_parameter("weight", [1, 2, 3])
        assert False
    except TypeError:
        assert True


def test_module_rejects_invalid_child():
    module = Module()

    try:
        module.add_module("child", "not a module")
        assert False
    except TypeError:
        assert True