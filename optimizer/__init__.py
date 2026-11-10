"""Graph IR optimizer: shape-preserving passes over the existing IR."""

from .manager import PassManager, optimize
from .passes import ConstantFolding, DeadCodeElimination, Pass

__all__ = ["Pass", "PassManager", "DeadCodeElimination", "ConstantFolding", "optimize"]
