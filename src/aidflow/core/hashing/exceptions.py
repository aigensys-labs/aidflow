class ObjectHashError(Exception):
    """Base exception for object fingerprinting errors."""


class UnsupportedTypeError(ObjectHashError, TypeError):
    """Raised when an object has no supported deterministic representation."""


class CyclicObjectError(ObjectHashError, ValueError):
    """Raised when the object graph contains a cycle."""
