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