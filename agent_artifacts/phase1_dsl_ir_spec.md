# Phase 1 Specification: Python DSL + Graph IR (Updated Post `plan-check`)

> **Review Reference:** Audited by Codex (`gpt-5.6-sol`) in `/tmp/plan-check-20261018-150412-158402/VERDICT.md` against actual Python 3.14 / NumPy 2.5.4 behavior. All 8 required changes from `VERDICT.md` are incorporated below.

---

## 1. Environment & Dependency Baseline
- **Python:** 3.14+ (verified in environment: `Python 3.14.8`, `numpy 2.5.4`).
- **Test Runner:** Built-in `python -m unittest discover -s tests` (works out of the box with zero external packages; `pytest` is not installed in the system Python environment).
- **Phase 1 Dependencies:** `numpy` (stdlib `math`, `dataclasses`, `enum`).

---

## 2. Scope & Invariants

1. **Data Type:** Strictly `np.dtype(np.float32)`.
2. **Allowed Tensor Shapes:**
   - `2D` matrices `(M, N)` where `type(d) is int and d > 0`.
   - `1D` vectors `(N,)` where `type(d) is int and d > 0`.
3. **Strict `Tensor`-Only Operands (Both LHS and RHS):**
   - All operands to `@`, `+`, `*`, `relu()`, `gelu()`, and `realize()` must be `Tensor`.
   - Set `__array_ufunc__ = None` on `Tensor` and define `__rmatmul__`, `__radd__`, `__rmul__` to raise `TypeError` immediately. (Without `__array_ufunc__ = None`, `np_arr @ tensor` delegates to NumPy and raises a confusing `ValueError: Input operand 1 does not have enough dimensions` instead of `TypeError`).
4. **Defensive Buffer Copying (Immutability):**
   - `np.ascontiguousarray(arr, dtype=np.float32)` aliases the input if `arr` is already C-contiguous `float32`, allowing external caller mutations to corrupt the lazy graph.
   - Instead, `check_buffer` must copy and freeze leaf data: `buf = np.array(arr, dtype=np.float32, copy=True, order="C"); buf.setflags(write=False)`.

---

## 3. Graph IR Specification (`src/ir.py`)

### A. Operator Enum (`Op`)
```python
from enum import Enum, auto

class Op(Enum):
    BUFFER = auto()  # Leaf tensor backed by a read-only C-contiguous float32 np.ndarray
    MATMUL = auto()  # 2D matrix multiplication: (M, K) @ (K, N) -> (M, N)
    ADD    = auto()  # Elementwise addition
    MUL    = auto()  # Elementwise multiplication
    RELU   = auto()  # Unary ReLU: max(x, 0)
    GELU   = auto()  # Unary GELU (tanh approximation in FP32)
```

### B. Validated, Immutable `IRNode` (`__post_init__` Enforced)
```python
from dataclasses import dataclass
import numpy as np

FLOAT32 = np.dtype(np.float32)

@dataclass(frozen=True, eq=False)  # Immutable attributes + identity-based __hash__ / __eq__
class IRNode:
    op: Op
    src: tuple["IRNode", ...]
    shape: tuple[int, ...]
    dtype: np.dtype = FLOAT32
    data: np.ndarray | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.op, Op):
            raise TypeError(f"op must be Op, got {type(self.op).__name__}")
        if not isinstance(self.src, tuple) or not all(isinstance(s, IRNode) for s in self.src):
            raise TypeError("src must be a tuple of IRNode")
        if self.dtype != FLOAT32:
            raise TypeError(f"Only float32 dtype is supported, got {self.dtype}")
        validate_shape(self.shape)

        if self.op is Op.BUFFER:
            if len(self.src) != 0:
                raise ValueError("BUFFER node cannot have src inputs")
            if not isinstance(self.data, np.ndarray) or self.data.dtype != FLOAT32:
                raise TypeError("BUFFER node requires a float32 np.ndarray")
            if not self.data.flags.c_contiguous:
                raise ValueError("BUFFER data must be C-contiguous")
            if self.data.shape != self.shape:
                raise ValueError(f"BUFFER data shape {self.data.shape} != node shape {self.shape}")
        else:
            if self.data is not None:
                raise ValueError(f"{self.op.name} node cannot hold raw buffer data")
            if self.op in (Op.RELU, Op.GELU):
                if len(self.src) != 1 or self.src[0].shape != self.shape:
                    raise ValueError(f"Invalid unary src/shape for {self.op.name}")
            elif self.op is Op.MATMUL:
                if len(self.src) != 2:
                    raise ValueError("MATMUL requires 2 src nodes")
                expected = infer_matmul_shape(self.src[0].shape, self.src[1].shape)
                if self.shape != expected:
                    raise ValueError(f"MATMUL shape {self.shape} != expected {expected}")
            elif self.op in (Op.ADD, Op.MUL):
                if len(self.src) != 2:
                    raise ValueError(f"{self.op.name} requires 2 src nodes")
                expected = infer_elementwise_shape(self.src[0].shape, self.src[1].shape)
                if self.shape != expected:
                    raise ValueError(f"{self.op.name} shape {self.shape} != expected {expected}")
```

### C. Shape Validation & Inference Helpers
1. **`validate_shape(shape: tuple[int, ...]) -> None`**:
   - Must be a `tuple` of length `1` or `2`.
   - Every element `d` must satisfy `type(d) is int and d > 0` (rejects `bool`, `0`, negatives, non-ints).
2. **`check_buffer(arr: np.ndarray) -> np.ndarray`**:
   - Rejects non-`np.ndarray` or `arr.dtype != FLOAT32` with `TypeError`.
   - Calls `validate_shape(tuple(int(d) for d in arr.shape))`.
   - Returns a defensive read-only C-contiguous copy:
     `buf = np.array(arr, dtype=np.float32, copy=True, order="C"); buf.setflags(write=False); return buf`.
3. **`infer_matmul_shape(lhs: tuple[int, ...], rhs: tuple[int, ...]) -> tuple[int, int]`**:
   - Calls `validate_shape(lhs)` and `validate_shape(rhs)`.
   - Requires `len(lhs) == 2 and len(rhs) == 2` and `lhs[1] == rhs[0]` (else `ValueError`).
   - Returns `(lhs[0], rhs[1])`.
4. **`infer_elementwise_shape(lhs: tuple[int, ...], rhs: tuple[int, ...]) -> tuple[int, ...]`**:
   - Calls `validate_shape(lhs)` and `validate_shape(rhs)`.
   - Standard NumPy right-aligned broadcasting restricted to 1D/2D: prepends `1` to a 1D shape when paired with a 2D shape (`(N,)` -> `(1, N)`), checks `d1 == d2 or d1 == 1 or d2 == 1` per axis, and returns `tuple(max(d1, d2) for d1, d2 in zip(aligned_lhs, aligned_rhs))`.

### D. Deterministic Left-to-Right `toposort`
```python
def toposort(root: IRNode) -> tuple[list[IRNode], dict[IRNode, int]]:
    """
    Deterministic post-order DFS visiting `node.src` in left-to-right index order (src[0], src[1], ...).
    Raises ValueError if a cycle is detected.
    Returns:
      - order: list[IRNode] with leaves/dependencies before consumers and `root` last.
      - user_counts: dict[IRNode, int] mapping each node in `order` to how many times it is
        referenced in `n.src` across all unique nodes `n` in `order`.
    """
```

---

## 4. Python DSL & Evaluator Specification (`src/dsl.py`)

### A. `Tensor` Class
```python
class Tensor:
    __slots__ = ("node",)
    __array_ufunc__ = None  # Prevents NumPy from intercepting `ndarray @ Tensor` or `ndarray + Tensor`

    def __init__(self, data: np.ndarray | IRNode):
        if isinstance(data, IRNode):
            self.node = data
        elif isinstance(data, np.ndarray):
            buf = check_buffer(data)
            self.node = IRNode(op=Op.BUFFER, src=(), shape=buf.shape, data=buf)
        else:
            raise TypeError(f"Tensor() expects float32 np.ndarray or IRNode, got {type(data).__name__}")

    @property
    def shape(self) -> tuple[int, ...]: return self.node.shape
    @property
    def dtype(self) -> np.dtype: return self.node.dtype

    def __matmul__(self, other: "Tensor") -> "Tensor": ...
    def __rmatmul__(self, other: object) -> "Tensor":
        raise TypeError(f"Expected Tensor for @, got {type(other).__name__}")

    def __add__(self, other: "Tensor") -> "Tensor": ...
    def __radd__(self, other: object) -> "Tensor":
        raise TypeError(f"Expected Tensor for +, got {type(other).__name__}")

    def __mul__(self, other: "Tensor") -> "Tensor": ...
    def __rmul__(self, other: object) -> "Tensor":
        raise TypeError(f"Expected Tensor for *, got {type(other).__name__}")
```

### B. Purely Functional Operations & Exact FP32 `realize()`
- **`relu(x: Tensor) -> Tensor`**:
  - Evaluates in `realize()` as `np.maximum(val, np.float32(0.0))`.
- **`gelu(x: Tensor) -> Tensor`**:
  - Uses the standard tanh approximation in strict `np.float32` arithmetic (avoiding Python `float` promotion to `float64` in NumPy 2.x, and not requiring `scipy` or `np.erf` which does not exist in base NumPy):
    \[
    \mathrm{GELU}(x) = 0.5 x \left(1 + \tanh\left(\sqrt{\frac{2}{\pi}} \left(x + 0.044715 x^3\right)\right)\right)
    \]
    with all constants typed as `np.float32(...)`.
- **`realize(x: Tensor, cache: dict[IRNode, np.ndarray] | None = None) -> np.ndarray`**:
  - Walks `order, _ = toposort(x.node)` in topological order.
  - Evaluates each `IRNode` once into an internal `values: dict[IRNode, np.ndarray]` table, ensuring every result is C-contiguous `np.float32`.
  - Replaces `x.node` with `IRNode(Op.BUFFER, src=(), shape=x.shape, data=result_readonly)` so calling `realize(x)` or building new expressions on `x` after `realize(x)` reuses the realized buffer.
  - Returns a writable copy `result.copy()` to the caller so user mutations on the returned NumPy array cannot corrupt `x.node.data`.
  - *Note on pre-existing consumers:* If `C = A @ B` and `D = relu(C)` are both constructed *before* `realize(C)` is called, `D.node.src[0]` still references the original `MATMUL` `IRNode` (unless `C` was realized before `D = relu(C)` was constructed).

---

## 5. Verification Suite (`tests/test_dsl_ir.py` via `unittest`)

1. **Check 1 (Leaf Validation & Immutability):**
   - `Tensor(np.zeros((4, 8), dtype=np.float32))` succeeds.
   - `float64`, `0D`, `3D`, `0`-dim, and list inputs raise `TypeError` / `ValueError`.
   - Mutating the caller's original `np.ndarray` after `t = Tensor(arr)` does **not** alter `t.node.data`.
2. **Check 2 (Contiguity):**
   - `Tensor(np.zeros((8, 4), dtype=np.float32).T)` stores a `C_CONTIGUOUS` buffer of shape `(4, 8)`.
3. **Check 3 (Direct `IRNode` Invariant Enforcement):**
   - Constructing malformed `IRNode`s directly (e.g. `IRNode(Op.ADD, src=(), shape=(4, 8))`, `shape=(-1, 4)`, `dtype=np.dtype(np.float64)`, or `Op.MATMUL` with `data=...`) raises `TypeError` / `ValueError` via `__post_init__`, and mutating attributes on an existing `IRNode` raises `FrozenInstanceError`.
4. **Check 4 (MatMul Shape Validation):**
   - `(M, K) @ (K, N)` produces `IRNode(Op.MATMUL, shape=(M, N))`; mismatched `K` or 1D operand raises `ValueError`.
5. **Check 5 (Elementwise & Bias Broadcast Symmetry):**
   - `(A @ B) + b` and `b + (A @ B)` with `b.shape == (N,)` or `(1, N)` produce `IRNode(Op.ADD, shape=(M, N))`; wrong bias length `(N+1,)` raises `ValueError`.
6. **Check 6 (Strict LHS & RHS Type Guards):**
   - `A + 1.0`, `1.0 + A`, `A @ np_arr`, `np_arr @ A`, `np_arr + A`, `relu(np_arr)`, `realize(np_arr)` all raise `TypeError`.
7. **Check 7 (Deterministic `toposort` & Structural Equivalence):**
   - `Y1 = relu(A @ B + b)` and `C = A @ B + b; Y2 = relu(C)` produce identical left-to-right `toposort()` op sequences `[Op.BUFFER, Op.BUFFER, Op.MATMUL, Op.BUFFER, Op.ADD, Op.RELU]`, matching node shapes, and matching parent-child edge indices.
8. **Check 8 (Diamond Multi-Consumer & Realization Caching):**
   - For `C = A @ B; Y = C + relu(C)`, `toposort(Y.node)` visits `C.node` once and reports `user_counts[C.node] == 2`.
   - `out = realize( gelu(A @ B + b) )` returns a C-contiguous `float32` `np.ndarray` matching reference math within `rtol=1e-5, atol=1e-6`, and updates the root tensor's `.node` to `Op.BUFFER`.
