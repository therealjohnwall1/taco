"""Example: build the paper's fusion workloads in the DSL.

Run from the repo root:

    python -m DSL.examples.basic
"""
import numpy as np
from DSL import Tensor, relu, gelu

# graph just for example
def graph(t):
    """Leaves-first walk of the value DAG, deduped by identity (a diamond visits once)."""
    order, seen = [], set()
    def visit(n):
        if id(n) in seen:
            return
        seen.add(id(n))
        for i in n.inputs:
            visit(i)
        order.append(n)
    visit(t)
    return order

def show(name, t):
    ops = graph(t)
    chain = [str(n.op) for n in ops if n.op is not None]
    leaves = [n.shape for n in ops if n.op is None]
    print(f"{name:26s} out={str(t.shape):8s} ops={chain}  leaves={leaves}")

M, K, N = 4, 3, 5
A = Tensor(np.zeros((M, K), np.float32))
B = Tensor(np.zeros((K, N), np.float32))
b = Tensor(np.zeros((N,), np.float32))

show("MatMul",                 A @ B)
show("MatMul->BiasAdd",        A @ B + b)
show("MatMul->ReLU",           relu(A @ B))
show("MatMul->BiasAdd->ReLU",  relu(A @ B + b))
show("MatMul->BiasAdd->GELU",  gelu(A @ B + b))

C = A @ B
show("diamond: C + relu(C)",   C + relu(C))
