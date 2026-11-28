"""
DSL <-> IR contract: the tensor value node and its op tags
"""
import numpy as np
from enum import StrEnum

# only support for fp32
F32 = np.dtype(np.float32)

class OpType(StrEnum):
    MATMUL = "matmul"
    ADD = "add"
    MUL = "mul"
    RELU = "relu"
    GELU = "gelu"

def _check_shape(shape):
    """
    TODO: change for n-dim matrix + flatten in future iterations, keep 1-2d for now

    dynamic shape checking for matmul will be done in the IR
    """
    if len(shape) not in (1, 2) or not all(type(d) is int and d > 0 for d in shape):
        raise ValueError(f"shape must be 1D/2D with positive int dims, got {shape}")

def _matmul_shape(a, b):
    _check_shape(a); _check_shape(b)
    if len(a) != 2 or len(b) != 2 or a[1] != b[0]:
        raise ValueError(f"bad matmul {a} @ {b}")
    return (a[0], b[1])

def _ewise_shape(a, b):
    _check_shape(a); _check_shape(b)
    n = max(len(a), len(b))
    a = (1,) * (n - len(a)) + a
    b = (1,) * (n - len(b)) + b
    out = []
    for x, y in zip(a, b):
        if x != y and x != 1 and y != 1:
            raise ValueError(f"cannot broadcast {a} with {b}")
        out.append(max(x, y))
    return tuple(out)

class Tensor:
    """Leaf: op None, inputs (). Computed: op set, data None."""
    __slots__ = ("shape", "dtype", "data", "op", "inputs")
    __array_ufunc__ = None  # keep numpy from swallowing `ndarray @ Tensor`

    def __init__(self, data):
        if not isinstance(data, np.ndarray):
            raise TypeError(f"Tensor expects np.ndarray, got {type(data).__name__}")
        if data.dtype != F32:
            raise TypeError(f"only float32, got {data.dtype}")
        buf = np.array(data, dtype=F32, copy=True, order="C")  # own the memory; no caller aliasing
        buf.setflags(write=False)
        self.shape = buf.shape
        _check_shape(self.shape)
        self.dtype = F32
        self.data = buf
        self.op = None
        self.inputs = ()

    @classmethod
    def _from_op(cls, op, inputs, shape):
        _check_shape(shape)
        t = cls.__new__(cls)
        t.shape, t.dtype, t.data, t.op, t.inputs = shape, F32, None, op, inputs
        return t

    def _binary(self, other, op, shape_fn):
        if not isinstance(other, Tensor):
            raise TypeError(f"expected Tensor, got {type(other).__name__}")
        return Tensor._from_op(op, (self, other), shape_fn(self.shape, other.shape))

    def __matmul__(self, other): return self._binary(other, OpType.MATMUL, _matmul_shape)
    def __add__(self, other):    return self._binary(other, OpType.ADD, _ewise_shape)
    def __mul__(self, other):    return self._binary(other, OpType.MUL, _ewise_shape)

    def __rmatmul__(self, other): raise TypeError(f"expected Tensor, got {type(other).__name__}")
    def __radd__(self, other):    raise TypeError(f"expected Tensor, got {type(other).__name__}")
    def __rmul__(self, other):    raise TypeError(f"expected Tensor, got {type(other).__name__}")

def _unary(x, op):
    if not isinstance(x, Tensor):
        raise TypeError(f"expected Tensor, got {type(x).__name__}")
    return Tensor._from_op(op, (x,), x.shape)


def infer_shape(x):
    """Return the statically inferred shape of an intermediate DSL tensor."""
    if not isinstance(x, Tensor):
        raise TypeError(f"infer_shape expects Tensor, got {type(x).__name__}")
    return tuple(x.shape)

def relu(x): return _unary(x, OpType.RELU)
def gelu(x): return _unary(x, OpType.GELU)


class Sequential:
    """Minimal sequential container for composing Tensor graph layers."""

    def __init__(self, *layers):
        if not layers:
            raise ValueError("Sequential requires at least one layer")
        self.layers = tuple(layers)

    def __call__(self, x):
        for layer in self.layers:
            x = layer(x)
        return x

def linear(x, weight, bias):
    """Convenience helper for a dense layer: x @ weight + bias."""
    if not isinstance(bias, Tensor):
        raise TypeError(f"linear bias must be Tensor, got {type(bias).__name__}")
    return x @ weight + bias

def ffn_block(x, weight1, bias1, weight2, bias2, activation=gelu):
    """Dropout-free feed-forward block: Linear -> activation -> Linear."""
    return linear(activation(linear(x, weight1, bias1)), weight2, bias2)
