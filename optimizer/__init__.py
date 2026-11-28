"""Graph IR optimizer: shape-preserving passes over the existing IR."""

from .manager import PassManager, optimize
from .passes import (
    AlgebraicSimplification,
    CommonSubexpressionElimination,
    ConstantFolding,
    DeadCodeElimination,
    Pass,
)

__all__ = [
    "Pass",
    "AlgebraicSimplification",
    "PassManager",
    "DeadCodeElimination",
    "ConstantFolding",
    "CommonSubexpressionElimination",
    "optimize",
]
