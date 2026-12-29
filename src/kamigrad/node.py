
from kamigrad.utils.gradients.addition import Addition
from kamigrad.utils.gradients.multiplication import Multiplication
class Node:

    def __init__(self, value, children=None, op=None):
        self.value = value
        self._children = [] if not children else children
        self.grad = 0
        self.op = op
        self._backward = lambda: None

    def topo_sort(self, sorted=[], visited=set()):
        for child in self._children:
            if child not in visited:
                visited.add(child)
                child.topo_sort(sorted, visited)
                sorted.append(child)
        return list(reversed(sorted))

    def backward(self):
        self.grad = 1
        sorted_deps = self.topo_sort()  # topologically sort graph
        sorted_deps = [self] + sorted_deps
        print(list(sorted_deps))
        for deps in sorted_deps:
            print("starting autograd on : " + str(deps))
            deps.op._backward() if deps.op else None


    def __mul__(self, other):
        return Multiplication(self, other).forward() # generate op

    def __add__(self, other):
        return Addition(self, other).forward()

    def __repr__(self):
        return str(self.value)

