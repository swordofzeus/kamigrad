from kamigrad.utils.gradients.operator import Operator

MULTIPLICATION_OPERATOR = "*"


class Multiplication(Operator):
    def __init__(self, node, other):
        super().__init__(node, other)
        self.symbol = MULTIPLICATION_OPERATOR


    def forward(self):
        from kamigrad.node import Node

        parent_node = Node(self.node.value * self.other.value)
        self._context = {
            self.node: self.other.value,  # gradient for each child computer on forward pass
            self.other: self.node.value,
        }
        self.parent_node = parent_node
        return super().forward()

    def _backward(self):
        for child, local_grad in self._context.items():
            child.grad += local_grad * self.parent_node.grad
