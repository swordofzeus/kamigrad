from graphviz import Digraph

def trace(root):
    nodes = set()
    edges = set()

    def build(v):
        if v not in nodes:
            nodes.add(v)
            for child in v._children:
                edges.add((child, v))
                build(child)

    build(root)
    return nodes, edges


def visualize(root):
    dot = Digraph(graph_attr={"rankdir": "LR"})

    nodes, edges = trace(root)

    for n in nodes:
        uid = str(id(n))

        label = f"value={n.value}\ngrad={n.grad}"
        dot.node(
            name=uid,
            label=label,
            shape="record",
            style="filled",
            fillcolor="#E8F0FE"
        )

        if n.op:
            op_id = uid + n.op.symbol
            dot.node(
                name=op_id,
                label=n.op.symbol,
                shape="circle",
                style="filled",
                fillcolor="#FFD580"
            )
            dot.edge(op_id, uid)

    for src, dst in edges:
        dst_op = str(id(dst)) + dst.op.symbol if dst.op else str(id(dst))
        dot.edge(str(id(src)), dst_op)

    return dot