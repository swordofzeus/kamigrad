from turtle import forward
from kamigrad.utils.gradients.operator import Operator
from typing import Any
import math

class Exponent(Operator):
    def __init__(self, node, other):
        super().__init__()
        self.symbol = "^"

    def forward(self):
        from kamigrad.node import Node

        self.parent = Node(self.node**self.other)
        self._context = {
            self.node: self.other.value * self.node.value ** (self.other.value - 1),
            self.other: self.node.value ** self.other.value * math.log(self.node.value) * 1
        }
        pass

    def backward():
        pass
