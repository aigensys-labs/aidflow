"""
Type factory providing high-performance, immutable schema definitions for ML worker
arguments and results.

Dataclass synthesizes Python's `dataclasses` with `__slots__`, the `Mapping`
interface and custom metaclasses into frozen, slot-based, keyword-only dataclasses
with type enforcement on construction. `MappingDataclass` maps flow parameters onto
a source dataclass through an explicit setup, and `MemoryCell` provides shared,
mutable reference cells for dynamic parameters.

Dict provides the dictionary-based counterpart. `DictClass` declares a schema
as class attributes and exposes it dict-like on the class itself - attribute and
item access, iteration, `keys()`/`values()`/`items()`, `to_dict()` - frozen and
non-instantiable by default. `DotDict` is a runtime `dict` subclass with dot
resolution (`d.key` == `d["key"]`) and write-then-lock control: populate first,
then `lock()` (reversible, raises `RuntimeError` on mutation) or `freeze()`
(one-way, raises `TypeError`). Nested plain dicts are wrapped as `DotDict`s;
lists, tuples and other values are stored as-is.

Both families exist so worker arguments and results stay immutable once they
cross a pipeline boundary.
"""

from .dataclass import (
    MemoryCell,
    DictDataclass,
    ValidationDataclass,
    MappingDataclass,
    Dataclass,
)

from .dict import DictClass, DotDict
