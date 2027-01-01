"""
Dictionary-based schema definitions for ML worker arguments and results.

Two forms of dictionary-shaped schema live here. At declaration time, a schema
is declared as plain class attributes and read back dict-like on the class
itself - attribute or item access, iteration, keys/values/items, conversion
to a plain dictionary. Nested declarations become nested mappings, and
because the fields are ordinary class attributes, editors complete them. By
default such declarations are frozen and cannot be instantiated: they are
static placeholders for the structure, not data holders. A derived schema
form makes each field resolve to its own name.

At runtime, payloads are plain dictionaries with dot resolution - attribute
and item access read the same storage, and nested dictionaries are wrapped
recursively. Lists, tuples and other values are stored as-is. Payloads are
write-then-lock: populate first, then lock them (reversible; mutation raises
RuntimeError) or freeze them (one-way; mutation raises TypeError). Locking
and freezing recurse into nested dictionaries, and pickle, copy and deepcopy
preserve lock/freeze state, cycles and shared references.

The point of both forms is the same: worker arguments and results stay
immutable once they cross a pipeline boundary.
"""

from ...deps.common import inspect, copy
from ...deps.types import (
    Any,
    Mapping,
    TypeVar,
    ClassVar,
    Iterator,
    Iterable,
    MappingProxyType,
)

T = TypeVar("T", bound=type)


class MappingMeta(type):
    """Metaclass to provide class-level dict-like behavior (including nested dicts)."""

    def _helper_steps(cls) -> str:
        return "► Keys to continue in the structure:\n" + "\n".join(cls.keys())

    def __repr__(cls):
        return cls._helper_steps()

    def __new__(mcls, name, bases, namespace, **kw):
        cls = super().__new__(mcls, name, bases, namespace)
        cls._values = dict(getattr(cls, "_values", {}))
        forbid_init = kw.get("forbid_init", True)
        frozen = kw.get("frozen", True)
        cls._forbid_init = forbid_init
        cls._frozen = frozen
        return cls

    def __call__(cls, *args, **kwargs):
        if getattr(cls, "_forbid_init", False):
            raise TypeError(
                f"{cls.__name__} is a static placeholder - dict-like with IDE support - and cannot be instantiated."
            )
        return super().__call__(*args, **kwargs)

    def __setattr__(cls, name, value):
        if not name.startswith("_"):
            if getattr(cls, "_frozen", False):
                raise TypeError(
                    f"{cls.__name__} is frozen — cannot modify attribute '{name}'"
                )
            cls._values[name] = value
        super().__setattr__(name, value)

    def __setitem__(cls, key, value):
        if getattr(cls, "_frozen", False):
            raise TypeError(f"Cannot modify frozen DictClass: {cls.__name__}")
        cls._values[key] = value
        setattr(cls, key, value)

    def __getitem__(cls: T, key: str) -> T | Any:
        if isinstance(key, int):
            return cls.keys()[key]  # tuple-like access
        return cls._values[key]

    def __len__(cls) -> int:
        return len(cls._values)

    def __iter__(cls) -> Iterator[str]:
        return iter(cls._values)

    def keys(cls) -> Iterable[str]:
        return tuple(cls._values.keys())

    def values(cls) -> Iterable[Any]:
        return tuple(cls._values.values())

    def items(cls) -> Iterable[tuple[str, Any]]:
        return cls._values.items()

    def get(cls, key: str, default=None):
        return cls._values.get(key, default)

    def list(cls) -> list[Any]:
        """Returns list of values."""
        return list(cls.values())

    def key(cls) -> str:
        """Returns the first key."""
        return next(iter(cls.keys()))

    def value(cls) -> Any:
        """Returns the first value."""
        return next(iter(cls.values()))

    def item(cls) -> tuple[str, Any]:
        """Returns the first item."""
        return next(iter(cls.items()))

    def to_dict(cls) -> dict[str, Any]:
        """Return a shallow-copy `dict repr of the full structure`."""

        def scan(d):
            if not inspect.isclass(d) or not issubclass(d, DictClass):
                return d
            result = {}
            for k, v in d.items():
                result[k] = scan(v)
            return result

        return scan(cls)

    def schema(cls: T) -> T:
        """Helper to create dynamic class from the DictClass where param returns its name (key)."""
        p = cls.keys()
        return type(
            f"dynamic_schema_of_{cls.__name__}",
            (cls,),
            dict(__cls__=cls) | dict(zip(p, p)),
        )


class DictClass(metaclass=MappingMeta):
    """Base for class-level mapping behavior. Supports nested DictClass as nested dicts."""

    _values: ClassVar[dict[str, Any]] = {}
    __order__: ClassVar[list[str]] = []

    def __init_subclass__(cls, forbid_init=None, frozen=None, **kwargs):
        super().__init_subclass__(**kwargs)

        if forbid_init is None:
            forbid_init = getattr(cls, "_forbid_init", True)
        if frozen is None:
            frozen = getattr(cls, "_frozen", True)

        cls._forbid_init = forbid_init
        cls._frozen = frozen

        # Start from merged parent values (preserve parent ordering)
        merged: dict[str, Any] = {}
        for base in reversed(
            cls.__mro__[1:]
        ):  # from top-most base down to immediate parent
            base_vals = getattr(base, "_values", None)
            if isinstance(base_vals, dict):
                # make shallow copy to avoid shared references
                for k, v in base_vals.items():
                    merged[k] = v.copy() if isinstance(v, dict) else v

        # Collect this class's attributes in definition order
        for name, attr in cls.__dict__.items():
            if name.startswith("_"):
                continue

            # If the attribute is a nested DictClass subclass -> use its _values as nested dict
            if isinstance(attr, type) and issubclass(attr, DictClass):
                merged[name] = getattr(attr, "_values", {}).copy()
                continue

            # Skip callables (methods, functions) and descriptors
            if callable(attr):
                continue

            # Regular class attribute -> include/override
            merged[name] = attr

        # Apply optional explicit ordering (__order__) if provided
        order = getattr(cls, "__order__", None) or []
        if order:
            ordered = {}
            for k in order:
                if k in merged:
                    ordered[k] = merged[k]
            # append any remaining keys in their insertion/collection order
            for k, v in merged.items():
                if k not in ordered:
                    ordered[k] = v
            merged = ordered

        cls._values = MappingProxyType(merged) if frozen else merged


# ▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬


class DotDict(dict):
    """
    A dictionary that enforces strict immutability when locked while supporting
    dot resolution. Designed for write-then-lock operations: populate, then
    lock() or freeze().

    Keys that collide with methods/properties (e.g. `keys`, `locked`,
    `freeze`) are reachable via `d["keys"]` but shadowed on dot access.
    Lists, tuples and other non-dict values are stored as-is: lock/freeze
    guard direct `DotDict` values only, not contents inside sequences.
    As a `dict` subclass, it cannot provide absolute immutability against
    deliberate bypass via `dict.__setitem__(d, ...)`; it protects against
    ordinary attribute/item access.

    Parameters
    ----------
    data : dict or iterable of (key, value) pairs, optional
        Initial contents. Nested plain dicts are wrapped as DotDicts;
        lists, tuples and all other values are stored as-is.
    locked : bool, default=False
        If True, the dict (and nested DotDicts) are locked after
        population; mutating calls raise RuntimeError.
    frozen : bool, default=False
        If True, the dict (and nested DotDicts) are frozen after
        population; mutating calls raise TypeError. One-way: there
        is no unfreeze.

    Additional keyword arguments are treated as key/value pairs.
    """

    __slots__ = ("_locked", "_frozen")

    def __init__(self, data=None, locked=False, *, frozen=False, **kwargs):
        # initialization-only: re-calling __init__ must not reset state
        for name in ("_locked", "_frozen"):
            try:
                object.__getattribute__(self, name)
            except AttributeError:
                continue
            raise RuntimeError("DotDict is already initialized")

        object.__setattr__(self, "_locked", False)
        object.__setattr__(self, "_frozen", False)
        super().__init__()

        if data is not None:
            # seed: the input mapping itself represents `self`
            memo = {id(data): self} if isinstance(data, dict) else {}
            self._update_from(data, memo)
        if kwargs:
            self._update_from(kwargs, {})
        if locked:
            self.lock()
        if frozen:
            self.freeze()

    def _update_from(self, source, memo):
        """Shared core of __init__ and update(): stage pairs, wrap with one memo."""
        self._check("update")
        pairs = []
        if isinstance(source, Mapping):
            pairs.extend(source.items())
        elif hasattr(source, "keys"):
            pairs.extend((k, source[k]) for k in source.keys())
        else:
            pairs.extend(source)
        for k, v in pairs:
            if v is self:
                dict.__setitem__(self, k, self)
            else:
                dict.__setitem__(self, k, self._wrap(v, memo))

    def __getattr__(self, name: str):
        """Resolve `d.key` to `d["key"]` when no real attribute exists."""
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        try:
            if isinstance(name, int):
                return tuple(self)[name]  # tuple-like access
            return self[name]
        except KeyError:
            raise AttributeError(
                f"{type(self).__name__!r} object has no attribute {name!r}"
            ) from None

    def __setattr__(self, name: str, value):
        """Assign `d.key = value` as `d["key"] = value` (except _locked/_frozen)."""
        if name in ("_locked", "_frozen"):
            raise AttributeError(f"{name!r} is internal state")
        self._check(f"set attribute {name!r}")
        self[name] = value

    def __delattr__(self, name: str):
        """Delete `d.key` as `del d["key"]` (except _locked/_frozen)."""
        if name in ("_locked", "_frozen"):
            raise AttributeError(f"{name!r} is internal state")
        self._check(f"delete attribute {name!r}")
        try:
            del self[name]
        except KeyError:
            raise AttributeError(
                f"{type(self).__name__!r} object has no attribute {name!r}"
            ) from None

    def __dir__(self):
        return sorted(set(super().__dir__()) | {k for k in self if isinstance(k, str)})

    def __setitem__(self, key, value):
        self._check("set an item")
        if value is self:
            super().__setitem__(key, self)
        else:
            super().__setitem__(key, self._wrap(value))

    def __delitem__(self, key):
        self._check("delete an item")
        super().__delitem__(key)

    def __ior__(self, other):
        self.update(other)
        return self

    def __getstate__(self):
        # Items are serialized separately by the native dict reduction;
        # only the flags live here.
        return {"_locked": self._is_locked(), "_frozen": self._is_frozen()}

    def __setstate__(self, state):
        # Initialization-only (unpickling). Probe the slots directly -
        # hasattr() would also match dictionary keys via __getattr__.
        for name in ("_locked", "_frozen"):
            try:
                object.__getattribute__(self, name)
            except AttributeError:
                continue
            raise RuntimeError(
                "__setstate__ is for unpickling only; instance already initialized"
            )
        object.__setattr__(self, "_locked", state.get("_locked", False))
        object.__setattr__(self, "_frozen", state.get("_frozen", False))

    def __deepcopy__(self, memo):
        existing = memo.get(id(self))
        if existing is not None:
            return existing
        new = type(self).__new__(type(self))
        memo[id(self)] = new  # register BEFORE recursing, so cycles resolve to `new`
        dict.__init__(new)
        object.__setattr__(new, "_locked", self._is_locked())
        object.__setattr__(new, "_frozen", self._is_frozen())
        for k, v in self.items():
            dict.__setitem__(new, k, copy.deepcopy(v, memo))
        return new

    def __copy__(self):
        return self.copy()

    # helpers ────────────────────────────────────────
    @classmethod
    def _wrap(cls, value, _memo=None):
        """
        Wrap a plain dict value (or a DotDict of a different class) as cls,
        memoized so shared references and cycles are preserved; return
        anything else unchanged.
        """
        if _memo is None:
            _memo = {}
        if isinstance(value, dict):
            key = id(value)
            if key in _memo:
                return _memo[key]
            if isinstance(value, cls):
                return value
            new = cls.__new__(cls)
            object.__setattr__(new, "_locked", False)
            object.__setattr__(new, "_frozen", False)
            _memo[key] = new  # register BEFORE recursing, so cycles resolve to `new`
            dict.__init__(new)
            for k, v in value.items():
                dict.__setitem__(new, k, cls._wrap(v, _memo))
            if isinstance(
                value, DotDict
            ):  # preserve source state, no recursive re-lock
                object.__setattr__(new, "_locked", value._is_locked())
                object.__setattr__(new, "_frozen", value._is_frozen())
            return new
        return value

    # state checks ────────────────────────────────────────
    def _is_locked(self) -> bool:
        try:
            return bool(object.__getattribute__(self, "_locked"))
        except AttributeError:
            return False

    def _is_frozen(self) -> bool:
        try:
            return bool(object.__getattribute__(self, "_frozen"))
        except AttributeError:
            return False

    def _check(self, action: str):
        if self._is_frozen():
            raise TypeError(f"DotDict is frozen - cannot {action}")
        if self._is_locked():
            a = f"Cannot {action} ► " if action else ""
            raise RuntimeError(f"{a}DotDict is locked and immutable.")

    def _lock_recursive(self, seen):
        if id(self) in seen:
            return
        seen.add(id(self))
        object.__setattr__(self, "_locked", True)
        for v in self.values():
            if isinstance(v, DotDict):
                v._lock_recursive(seen)

    def _freeze_recursive(self, seen):
        if id(self) in seen or self._is_frozen():
            return
        seen.add(id(self))
        object.__setattr__(self, "_frozen", True)
        for v in self.values():
            if isinstance(v, DotDict):
                v._freeze_recursive(seen)

    # public API ────────────────────────────────────────
    def lock(self):
        """
        Lock this dict and all nested DotDicts, in place (cycle-safe).

        While locked, mutating calls (item/attribute assignment,
        pop, update, clear, ...) raise RuntimeError. Use unlock() to
        reverse on this instance only.
        """
        self._lock_recursive(set())

    def unlock(self):
        """
        Unlock this dict only.

        Note: nested DotDicts stay locked; call unlock() on them
        individually if they need to be writable again.
        """
        object.__setattr__(self, "_locked", False)

    @property
    def locked(self) -> bool:
        """True if this dict is locked (mutating calls raise RuntimeError)."""
        return self._is_locked()

    @property
    def is_locked(self) -> bool:
        """Alias for `locked`."""
        return self._is_locked()

    def freeze(self) -> "DotDict":
        """
        Freeze this dict and all nested DotDicts, in place (cycle-safe).
        Returns self for chaining.

        While frozen, mutating calls raise TypeError. Freezing is
        one-way and idempotent; there is no unfreeze.
        """
        self._freeze_recursive(set())
        return self

    @property
    def frozen(self) -> bool:
        """True if this dict is frozen (mutating calls raise TypeError)."""
        return self._is_frozen()

    @property
    def is_frozen(self) -> bool:
        """Alias for `frozen`."""
        return self._is_frozen()

    def copy(self) -> "DotDict":
        """Return a shallow copy of the same class, preserving lock/freeze state."""
        new = type(self).__new__(type(self))
        dict.__init__(new)
        object.__setattr__(new, "_locked", self._is_locked())
        object.__setattr__(new, "_frozen", self._is_frozen())
        for k, v in self.items():
            dict.__setitem__(new, k, v)
        return new

    @classmethod
    def fromkeys(cls, iterable, value=None):
        """Create a DotDict with all keys mapped to the same (wrapped) value."""
        new = cls()
        wrapped = cls._wrap(value, {})

        for key in iterable:
            dict.__setitem__(new, key, wrapped)

        return new

    def pop(self, *args, **kwargs):
        """Remove and return an item; raises RuntimeError/TypeError if locked/frozen."""
        self._check("pop an item")
        return super().pop(*args, **kwargs)

    def popitem(self):
        """Remove and return the last (key, value) pair; raises RuntimeError/TypeError if locked/frozen."""
        self._check("pop an item")
        return super().popitem()

    def clear(self):
        """Remove all items; raises RuntimeError/TypeError if locked/frozen."""
        self._check("clear")
        super().clear()

    def setdefault(self, key, default=None):
        """
        Return the value for key, inserting `default` if key is missing.
        A hit on an existing key is read-only and works while locked/frozen.

        Raises RuntimeError/TypeError only when an insertion is needed.
        """
        if key in self:
            return self[key]
        self._check("set an item")
        self[key] = default
        return self[key]

    def update(self, *args, **kwargs):
        """
        Update from a mapping, an iterable of (key, value) pairs, and/or
        keyword arguments. At most one positional argument, matching
        `dict.update`. Nested plain dicts are wrapped as DotDicts.

        Raises RuntimeError/TypeError if locked/frozen.
        """
        if len(args) > 1:
            raise TypeError(f"update expected at most 1 argument, got {len(args)}")
        self._check("update")
        if args:
            self._update_from(args[0], {})
        if kwargs:
            self._update_from(kwargs, {})
