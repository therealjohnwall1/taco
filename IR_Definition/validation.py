"""Central validation exception hierarchy for graph construction."""

class ValidationError(ValueError):
    """Base class for static graph validation failures."""


class ShapeMismatchError(ValidationError):
    """Raised when tensor ranks or dimensions are incompatible."""


class DTypeError(ValidationError):
    """Raised when a tensor uses an unsupported dtype."""
