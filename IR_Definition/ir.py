from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional


class Device(Enum):
    HOST = "host"
    CUDA = "cuda"


class OpType(Enum):
    MATMUL = "matmul"
    BIAS_ADD = "bias_add"
    ADD = "add"
    MULTIPLY = "multiply"
    RELU = "relu"
    GELU = "gelu"
    RESHAPE = "reshape"


@dataclass
class Storage:
    name: str
    device: Device


@dataclass
class TensorValue:
    name: str
    shape: tuple[int, ...]
    dtype: str = "float32"
    storage: Optional[Storage] = None
    producer: Optional["OpNode"] = None


@dataclass
class OpNode:
    op_type: OpType
    inputs: list[TensorValue]
    outputs: list[TensorValue]
    attrs: dict[str, Any] = field(default_factory=dict)


@dataclass
class Graph:
    inputs: list[TensorValue] = field(default_factory=list)
    nodes: list[OpNode] = field(default_factory=list)
    outputs: list[TensorValue] = field(default_factory=list)