from anton.core.parameter import Parameter


class Module:
    def __init__(self):
        self._parameters = {}
        self._modules = {}

    def add_parameter(self, name, parameter):
        if not isinstance(parameter, Parameter):
            raise TypeError("parameter must be a Parameter")

        self._parameters[name] = parameter

    def add_module(self, name, module):
        if not isinstance(module, Module):
            raise TypeError("module must be a Module")

        self._modules[name] = module

    def parameters(self):
        params = []

        for parameter in self._parameters.values():
            params.append(parameter)

        for module in self._modules.values():
            params.extend(module.parameters())

        return params