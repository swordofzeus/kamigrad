from abc import ABC, abstractmethod


class Operator(ABC):
    def __init__(self, node, other):
        self.node = node
        self.other = other
        self._context = None
        self.parent_node = None

    def forward(self):
        self.parent_node.op = self
        self.parent_node._children = [self.node, self.other]
        return self.parent_node

    @abstractmethod
    def _backward(self):
        pass
