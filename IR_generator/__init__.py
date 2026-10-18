"""IR_generator: lowering boundary between the DSL frontend and the Graph IR."""

from .lower import lower_to_ir

__all__ = ["lower_to_ir"]
