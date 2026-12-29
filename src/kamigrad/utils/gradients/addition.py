from kamigrad.utils.gradients.operator import Operator
from typing import Any

ADDITION_OPERATOR = "+"

class Addition(Operator):
    def __init__(self, node, other ,*args: Any, **kwargs: Any) -> None:
        super().__init__(node, other, *args, **kwargs)
        self.symbol = ADDITION_OPERATOR
        self.parent_node = None
        self.context = { }

    def forward(self):
        from kamigrad.node import Node
        self.parent_node = Node(self.node.value + self.other.value)
        self.context = {  # store local gradients for each child
            self.node: 1,
            self.other: 1
        }
        return super().forward()

    def _backward(self):
        for child, child_gradient in self.context.items():
            child.grad += child_gradient * self.parent_node.grad

