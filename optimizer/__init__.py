"""Graph IR optimizer: shape-preserving passes over the existing IR."""

from .manager import PassManager, PassStats, optimize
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
    "PassStats",
    "DeadCodeElimination",
    "ConstantFolding",
    "CommonSubexpressionElimination",
    "optimize",
]
