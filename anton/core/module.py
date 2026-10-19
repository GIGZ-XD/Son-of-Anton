from typing import List, Optional
from anton.core.parameter import Parameter


class Module:
    """
    Base neural network module for Son of Anton.
    Tracks parameters across direct attributes, child modules, lists, tuples, and dictionaries,
    and provides explicit parameter and submodule registration methods.
    """

    def __init__(self):
        pass

    def add_parameter(self, name: str, param: Parameter) -> None:
        """Registers a Parameter instance to the module with type validation."""
        if param is not None and not isinstance(param, Parameter):
            raise TypeError(f"Expected Parameter object, got {type(param).__name__}")
        setattr(self, name, param)

    def add_module(self, name: str, module: "Module") -> None:
        """Registers a child Module instance to the module with type validation."""
        if module is not None and not isinstance(module, Module):
            raise TypeError(f"Expected Module object, got {type(module).__name__}")
        setattr(self, name, module)

    def parameters(self) -> List[Parameter]:
        """Recursively collects all Parameter objects registered under this module."""
        params = []
        for name, value in self.__dict__.items():
            if isinstance(value, Parameter):
                params.append(value)
            elif isinstance(value, Module):
                params.extend(value.parameters())
            elif isinstance(value, (list, tuple)):
                for item in value:
                    if isinstance(item, Parameter):
                        params.append(item)
                    elif isinstance(item, Module):
                        params.extend(item.parameters())
            elif isinstance(value, dict):
                for item in value.values():
                    if isinstance(item, Parameter):
                        params.append(item)
                    elif isinstance(item, Module):
                        params.extend(item.parameters())
        return params

    def forward(self, *args, **kwargs):
        raise NotImplementedError("Subclasses must implement forward()")

    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)