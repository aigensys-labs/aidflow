"""
Deterministic content and structural-schema fingerprints for Python objects.

`ObjectHasher.hash(value)` - strategy = `schema`:
    - fingerprints structure and type metadata under its documented rules.

Schema hashing describes supported object structure without hashing native numeric
or Arrow cell buffers. It retains meaningful dimensions, field/column names, dtypes,
nullability, categorical domains, index structure and caller-supplied metadata.

Python mappings, sets, sequences, dataclasses, inspectable object state and custom
schema hooks are traversed deterministically. Object-backed NumPy/Pandas values can
be inspected to determine their nested structural schema. NumPy object arrays are
classified by final-axis columns so heterogeneous DataFrame-derived arrays do not
require a flattened per-element schema traversal.
"""

from ...deps.common import (
    os,
    inspect,
    uuid,
    struct,
    decimal,
    datetime,
    date,
    dt_time,
    timedelta,
)
from ...deps.structure import Enum
from ...deps.types import (
    Any,
    Mapping,
    Set as AbstractSet,
    Annotated,
    ForwardRef,
    get_origin,
    get_args,
)
from ...deps.data import pa, np, pd
from ..factory import Dataclass
from .canonical import (
    CanonicalEncoder,
    HasherConfig,
    HasherUtils,
)
from .exceptions import UnsupportedTypeError


class SchemaStrategy:
    """Structural-schema fingerprint strategy: structure and type metadata only.

    Builds a complete structural representation of a value and returns
    ``aig-object-hash:schema-idx{0|1}-cfg<hash>:blake3:<hex>``. The ``cfg`` marker
    is the first 12 hex digits of the digest of the identity-relevant metadata
    (``include_index`` and the ``complete-structural-recursion-v1`` marker),
    so schema fingerprints are bound to the exact contract they were computed
    under. Execution-only settings (``chunk_bytes``, ``write_buffer_bytes``,
    ``blake3_max_threads``) do not enter the metadata and never change the
    fingerprint.

    Schema hashing never reads native numeric or Arrow cell buffers. It
    retains meaningful dimensions, field/column names, dtypes, nullability,
    categorical domains, index structure and caller-supplied metadata.
    Python mappings, sets, sequences, dataclasses, inspectable ``__dict__`` /
    ``__slots__`` state, annotations and custom ``__aig_schema__()`` hooks are
    traversed deterministically. Object-backed NumPy/Pandas values are
    inspected to determine their nested structural schema; NumPy object
    arrays are classified by final-axis columns so heterogeneous
    DataFrame-derived arrays do not require a flattened per-element
    traversal. Homogeneous scalar sequences and sets use a complete
    scalar-family representation; other sequences use lossless run-length
    encoding of their child schemas.

    Some value-level parameters are deliberately excluded and do not affect
    the fingerprint: a Python ``range`` and a Pandas ``RangeIndex`` retain
    their type and length but not start/stop/step; an ``Enum`` member
    retains its qualified ``Enum`` type but not the selected member; a
    ``PathLike`` retains its concrete type but not its path string; Arrow
    scalars remain distinct from one-element arrays. The
    ``complete-structural-recursion-v1`` marker denotes complete traversal
    of the supported structural representation, not inclusion of every
    content value.

    Unlike ``ContentStrategy``, a one-column Arrow ``Table`` or
    ``RecordBatch`` does not share identity with its extracted column: the
    schema strategy retains the table and field descriptors. Row indexes
    participate only when ``HasherConfig.include_index`` is set; otherwise
    an ``index-excluded`` marker is written.

    Unsupported values raise :class:`UnsupportedTypeError`. Routines and
    opaque custom objects require a deterministic ``__aig_schema__()`` hook.

    Parameters
    ----------
    config : HasherConfig
        ``include_index``, ``chunk_bytes`` (at least 4096),
        ``write_buffer_bytes`` (at least 0) and ``blake3_max_threads``
        (a positive integer or ``"auto"``). Execution settings affect only
        how bytes are processed, never which bytes are hashed.
    """

    __slots__ = ("config", "active", "encoder")

    def __init__(self, config: HasherConfig = HasherConfig()) -> None:
        self.config = config
        self.active: set[int] = set()
        self.encoder = CanonicalEncoder(config)

    def build(self, value: Any) -> Any:
        """Build the complete structural representation for `value`."""
        return self._build(value)

    def hash(self, value: Any) -> str:
        """Return the schema fingerprint for `value`."""
        structure = self.build(value)
        metadata = self.metadata()
        config_id = self.encoder.digest(metadata).hex()[:12]
        digest = self.encoder.digest(("aig-schema", metadata, structure)).hex()
        return (
            f"aig-object-hash:schema"
            f"-idx{int(bool(self.config.include_index))}-cfg{config_id}"
            f":blake3:{digest}"
        )

    def metadata(self) -> tuple[Any, ...]:
        return (
            "schema",
            bool(self.config.include_index),
            "complete-structural-recursion-v1",
        )

    def _key(self, value: Any) -> bytes:
        return HasherUtils.order_token(
            value, self.config, self.active, encoder=self.encoder
        )

    def _schema_token(self, value: Any) -> bytes:
        return self.encoder.digest(value, active=self.active)

    def _schema_key(self, value: Any) -> tuple[str, Any]:
        try:
            hash(value)
        except TypeError:
            return ("digest", self._schema_token(value))
        return ("value", value)

    def _build(self, value: Any) -> Any:
        if value is None or value is NotImplemented or value is Ellipsis:
            return ("scalar", HasherUtils.type_name(value))

        module = type(value).__module__.partition(".")[0]
        if module == "numpy":
            result = self._numpy(value)
        elif module == "pandas":
            result = self._pandas(value)
        elif module == "pyarrow":
            result = self._arrow(value)
        else:
            result = HasherUtils.UNSUPPORTED
        if result is not HasherUtils.UNSUPPORTED:
            return result
        if module in {"numpy", "pandas", "pyarrow"}:
            raise UnsupportedTypeError(
                f"No deterministic schema for {HasherUtils.type_name(value)}; "
                "provide an explicit __aig_schema__() hook if this is intentional."
            )

        if isinstance(value, Enum):
            return ("enum", HasherUtils.type_name(value))
        if isinstance(value, (bytes, bytearray)):
            return ("buffer-schema", HasherUtils.type_name(value), len(value), 1)
        if isinstance(value, (bool, int, float, complex, str)):
            return ("scalar", HasherUtils.type_name(value))
        if isinstance(
            value,
            (uuid.UUID, decimal.Decimal, date, dt_time, datetime, timedelta),
        ):
            return self._temporal(value)
        if isinstance(value, range):
            return ("range", len(value), "builtins.int")
        if isinstance(value, slice):
            parts = (
                self._build(part) for part in (value.start, value.stop, value.step)
            )
            return ("slice", *parts)
        if isinstance(value, os.PathLike):
            return ("path", HasherUtils.type_name(value))

        schema_method = getattr(value, "__aig_schema__", None)
        if callable(schema_method):
            with HasherUtils.tracking(self.active, value):
                child_schema = self._build(schema_method())
                return ("custom-schema", HasherUtils.type_name(value), child_schema)
        if Dataclass.is_dataclass(value) and not isinstance(value, type):
            return self._dataclass(value)
        if isinstance(value, Mapping):
            return self._mapping(value)
        if isinstance(value, (list, tuple)):
            return self._sequence(value)
        if isinstance(value, AbstractSet):
            return self._set(value)
        try:
            view = memoryview(value)
        except TypeError:
            return self._python_object(value)
        return (
            "buffer-schema",
            HasherUtils.type_name(value),
            self._buffer_schema(view),
        )

    @staticmethod
    def _timezone_schema(value: Any) -> Any:
        zone = value.tzinfo
        if zone is None:
            return None
        key = getattr(zone, "key", None) or getattr(zone, "zone", None)
        if key is not None:
            return ("named-timezone", key)
        try:
            offset = zone.utcoffset(None)
        except (AttributeError, TypeError, ValueError):
            offset = None
        return ("fixed-timezone", HasherUtils.type_name(zone), offset)

    def _temporal(self, value: Any) -> Any:
        if isinstance(value, (datetime, dt_time)):
            return (
                "scalar",
                HasherUtils.type_name(value),
                self._timezone_schema(value),
            )
        return ("scalar", HasherUtils.type_name(value))

    def _annotation(self, value: Any) -> Any:
        if isinstance(value, str):
            return ("forward", value)
        if isinstance(value, ForwardRef):
            return ("forward", value.__forward_arg__)
        if value is Any:
            return ("typing-special", "Any")

        origin, args = get_origin(value), get_args(value)
        if origin is Annotated:
            return (
                "annotated",
                self._annotation(args[0]),
                tuple(self._schema_token(item) for item in args[1:]),
            )
        if origin is not None:
            return (
                "generic",
                HasherUtils.type_name(origin),
                tuple(self._annotation(item) for item in args),
            )
        if isinstance(value, type):
            return ("type", HasherUtils.type_name(value))
        if value is None:
            return ("none",)
        if value is Ellipsis:
            return ("ellipsis",)
        return ("annotation-value", self._schema_token(value))

    def _dataclass(self, value: Any) -> Any:
        with HasherUtils.tracking(self.active, value):
            fields = []
            for field in Dataclass.fields(value):
                item = HasherUtils.dataclass_value(value, field)
                child_schema = (
                    ("unset",) if item is HasherUtils.UNSET else self._build(item)
                )
                fields.append(
                    (
                        field.name,
                        self._annotation(field.type),
                        field.init,
                        field.kw_only,
                        child_schema,
                    )
                )
            return ("dataclass-schema", HasherUtils.type_name(value), tuple(fields))

    def _mapping(self, value: Mapping[Any, Any]) -> Any:
        with HasherUtils.tracking(self.active, value):
            entries = (
                (self._key(key), key, self._build(item)) for key, item in value.items()
            )
            items = HasherUtils.ordered_mapping_entries(
                entries, value_token=self._schema_token
            )
            encoded = tuple(items)
            return ("mapping-schema", HasherUtils.type_name(value), len(value), encoded)

    @staticmethod
    def _run_length_encode(schemas: list[Any], token: Any) -> tuple[Any, ...]:
        """Losslessly compress adjacent identical structural schemas."""
        runs: list[tuple[Any, Any, int]] = []
        for schema in schemas:
            key = token(schema)
            if runs and runs[-1][0] == key:
                previous_key, previous_schema, count = runs[-1]
                runs[-1] = (previous_key, previous_schema, count + 1)
            else:
                runs.append((key, schema, 1))
        return tuple((schema, count) for _, schema, count in runs)

    def _sequence(self, value: list[Any] | tuple[Any, ...]) -> Any:
        with HasherUtils.tracking(self.active, value):
            family, detail = HasherUtils.classify_collection(value)
            # Temporal collections intentionally use recursive, lossless RLE;
            # the compact family form is reserved for uniformly structured scalars.
            if family in ("date", "datetime", "duration", "time"):
                family = None
            if family is not None:
                return (
                    "sequence-schema",
                    HasherUtils.type_name(value),
                    len(value),
                    ("complete-scalar-family", family, detail),
                )
            children = [self._build(item) for item in value]
            runs = self._run_length_encode(children, self._schema_key)
            return (
                "sequence-schema",
                HasherUtils.type_name(value),
                len(value),
                "complete-rle-v1",
                runs,
            )

    def _set(self, value: AbstractSet[Any]) -> Any:
        with HasherUtils.tracking(self.active, value):
            family, detail = HasherUtils.classify_collection(value)
            # Temporal collections intentionally use recursive, lossless RLE;
            # the compact family form is reserved for uniformly structured scalars.
            if family in ("date", "datetime", "duration", "time"):
                family = None
            if family is not None:
                return (
                    "set-schema",
                    HasherUtils.type_name(value),
                    len(value),
                    ("complete-scalar-family", family, detail),
                )
            entries: dict[Any, tuple[Any, int]] = {}
            for item in value:
                child_schema = self._build(item)
                token = self._schema_key(child_schema)
                previous = entries.get(token)
                entries[token] = (
                    child_schema,
                    1 if previous is None else previous[1] + 1,
                )
            ordered_items = sorted(
                entries.values(), key=lambda entry: self._schema_token(entry[0])
            )
            return (
                "set-schema",
                HasherUtils.type_name(value),
                len(value),
                tuple(ordered_items),
            )

    def _python_object(self, value: Any) -> Any:
        if inspect.isroutine(value):
            raise UnsupportedTypeError(
                f"No deterministic schema for routine {HasherUtils.type_name(value)}; "
                "provide an explicit __aig_schema__() hook."
            )
        if isinstance(value, type):
            return ("python-type", HasherUtils.type_name(value))
        cls = type(value)
        state, slots = HasherUtils.object_state(value)
        if state is None and not slots:
            raise UnsupportedTypeError(
                f"No deterministic schema for {HasherUtils.type_name(value)}; "
                "expose __aig_schema__() returning supported structure."
            )
        with HasherUtils.tracking(self.active, value):
            attributes = []
            if state is not None:
                attributes.extend(
                    (name, self._build(item)) for name, item in sorted(state.items())
                )
            slot_values = []
            for owner, name, item in HasherUtils.slot_values(value, slots):
                child_schema = (
                    ("unset",) if item is HasherUtils.UNSET else self._build(item)
                )
                slot_values.append((owner, name, child_schema))
            annotations = []
            for owner_type in reversed(cls.__mro__):
                declared = owner_type.__dict__.get("__annotations__", {})
                if declared:
                    annotations.append(
                        (
                            HasherUtils.type_name(owner_type),
                            tuple(
                                (name, self._annotation(annotation))
                                for name, annotation in sorted(declared.items())
                            ),
                        )
                    )
            return (
                "python-object-schema",
                HasherUtils.type_name(value),
                tuple(annotations),
                tuple(attributes),
                tuple(slot_values),
            )

    @staticmethod
    def _buffer_schema(view: memoryview) -> tuple[Any, ...]:
        return (
            view.format,
            view.itemsize,
            view.ndim,
            tuple(view.shape or ()),
            view.nbytes,
        )

    def _numpy_dtype(self, dtype: Any) -> Any:
        return HasherUtils.numpy_dtype(dtype)

    def _object_values_node(self, values: Any) -> Any:
        family, detail = HasherUtils.classify_collection(values)
        # Match sequence/set handling: temporal values use recursive, lossless RLE.
        if family in ("date", "datetime", "duration", "time"):
            family = None
        if family is not None:
            return (
                "object-values-schema",
                len(values),
                "complete-scalar-family",
                family,
                detail,
            )
        children = [self._build(item) for item in values]
        runs = self._run_length_encode(children, self._schema_key)
        return (
            "object-values-schema",
            len(children),
            "complete-recursive-rle-v1",
            runs,
        )

    def _object_array_schema_node(self, values: np.ndarray) -> Any:
        """Classify object-array columns independently instead of flattening them."""
        if values.ndim <= 1:
            return self._object_values_node(values.reshape(-1))
        columns = tuple(
            self._object_values_node(values[..., index].reshape(-1, order="C"))
            for index in range(values.shape[-1])
        )
        return ("object-array-columns-schema-v1", columns)

    def _numpy(self, value: Any) -> Any:
        if isinstance(value, np.dtype):
            return ("numpy-dtype-schema", self._numpy_dtype(value))
        if isinstance(value, np.ma.MaskedArray):
            with HasherUtils.tracking(self.active, value):
                result = (
                    "numpy-masked-schema",
                    self._numpy_dtype(value.dtype),
                    tuple(value.shape),
                    (
                        self._numpy_dtype(value.mask.dtype)
                        if isinstance(value.mask, np.ndarray)
                        else HasherUtils.type_name(value.mask)
                    ),
                    (
                        tuple(value.mask.shape)
                        if isinstance(value.mask, np.ndarray)
                        else None
                    ),
                )
                if value.dtype.fields:
                    result += (
                        (
                            "structured-fields",
                            tuple(
                                (name, self._numpy(value[name]))
                                for name in value.dtype.names or ()
                            ),
                        ),
                    )
                elif value.dtype.hasobject:
                    data = np.asarray(value.data, dtype=object).copy()
                    data[np.ma.getmaskarray(value)] = None
                    result += (("object-values", self._object_array_schema_node(data)),)
                return result
        if isinstance(value, np.ndarray):
            result = (
                "numpy-array-schema",
                self._numpy_dtype(value.dtype),
                tuple(value.shape),
            )
            if value.dtype.fields:
                fields = tuple(
                    (name, self._numpy(value[name])) for name in value.dtype.names or ()
                )
                result += (("structured-fields", fields),)
            elif value.dtype.hasobject:
                result += (("object-values", self._object_array_schema_node(value)),)
            return result
        if isinstance(value, np.generic):
            return ("numpy-scalar-schema", self._numpy_dtype(value.dtype))
        return HasherUtils.UNSUPPORTED

    def _complete_index_token(self, value: Any) -> bytes:
        """Digest every Index label with a compact canonical string fast path."""

        if not isinstance(value, pd.Index) or not (
            pd.api.types.is_object_dtype(value.dtype)
            or isinstance(value.dtype, pd.StringDtype)
        ):
            return self._schema_token(value)

        encoded = bytearray(b"aig-index-labels-v2\x00")
        encoded.extend(struct.pack(">Q", len(value)))
        for label in value.array:
            if type(label) is str:
                raw = label.encode("utf-8")
                encoded.extend(b"s")
            elif type(label) is bytes:
                raw = label
                encoded.extend(b"y")
            else:
                return self._schema_token(value)
            encoded.extend(struct.pack(">Q", len(raw)))
            encoded.extend(raw)
        return self._schema_token(bytes(encoded))

    def _pandas_dtype(self, dtype: Any) -> Any:
        if isinstance(dtype, pd.api.extensions.ExtensionDtype):
            result = HasherUtils.pandas_extension_dtype(dtype, include_categories=False)
            if isinstance(dtype, pd.CategoricalDtype):
                categories = dtype.categories
                result += (
                    (
                        "complete-category-domain-digest-v2",
                        self._complete_index_token(categories),
                    ),
                )
            return result
        return ("pandas-dtype", HasherUtils.type_name(dtype), str(dtype))

    def _label(self, value: Any) -> tuple[str, Any]:
        return (HasherUtils.type_name(value), value)

    def _index(self, value: Any, *, labels: bool = False) -> Any:
        name = (
            tuple(self._label(item) for item in value.names)
            if isinstance(value, pd.MultiIndex)
            else self._label(value.name)
        )
        dtype = (
            tuple(self._pandas_dtype(level.dtype) for level in value.levels)
            if isinstance(value, pd.MultiIndex)
            else self._pandas_dtype(value.dtype)
        )
        result: tuple[Any, ...] = (
            "pandas-index-schema",
            HasherUtils.type_name(value),
            len(value),
            name,
            dtype,
        )
        if isinstance(value, pd.MultiIndex):
            result += (value.nlevels,)
        if labels:
            result += (
                ("complete-index-labels-digest-v2", self._complete_index_token(value)),
            )
        return result

    def _pandas(self, value: Any) -> Any:
        if value is pd.NA or value is pd.NaT:
            return ("pandas-scalar-schema", HasherUtils.type_name(value))
        if isinstance(value, pd.Timestamp):
            return (
                "pandas-timestamp-schema",
                HasherUtils.type_name(value),
                getattr(value, "unit", None),
                self._timezone_schema(value),
            )
        if isinstance(value, pd.Timedelta):
            return (
                "pandas-timedelta-schema",
                HasherUtils.type_name(value),
                getattr(value, "unit", None),
            )
        if isinstance(value, pd.Period):
            return (
                "pandas-period-schema",
                HasherUtils.type_name(value),
                str(value.freq),
            )
        if isinstance(value, pd.Interval):
            return (
                "pandas-interval-schema",
                HasherUtils.type_name(value),
                self._build(value.left),
                value.closed,
            )
        if isinstance(value, pd.api.extensions.ExtensionDtype):
            return self._pandas_dtype(value)
        if isinstance(value, pd.DataFrame):
            with HasherUtils.tracking(self.active, value):
                dtypes = tuple(self._pandas_dtype(dtype) for dtype in value.dtypes)
                index = (
                    self._index(value.index)
                    if self.config.include_index
                    else ("index-excluded",)
                )
                attrs = self._build(value.attrs)
                object_values = []
                for position, dtype in enumerate(value.dtypes):
                    if pd.api.types.is_object_dtype(dtype):
                        object_values.append(
                            (
                                position,
                                self._object_values_node(value.iloc[:, position].array),
                            )
                        )
                return (
                    "pandas-dataframe-schema",
                    HasherUtils.type_name(value),
                    tuple(value.shape),
                    self._index(value.columns, labels=True),
                    dtypes,
                    index,
                    attrs,
                    tuple(object_values),
                )
        if isinstance(value, pd.Series):
            with HasherUtils.tracking(self.active, value):
                index = (
                    self._index(value.index)
                    if self.config.include_index
                    else ("index-excluded",)
                )
                attrs = self._build(value.attrs)
                result = (
                    "pandas-series-schema",
                    HasherUtils.type_name(value),
                    len(value),
                    self._label(value.name),
                    self._pandas_dtype(value.dtype),
                    index,
                    attrs,
                )
                if pd.api.types.is_object_dtype(value.dtype):
                    object_schema = self._object_values_node(value.array)
                    result += (("object-values", object_schema),)
                return result
        if isinstance(value, pd.Index):
            with HasherUtils.tracking(self.active, value):
                return self._index(value)
        if isinstance(value, pd.api.extensions.ExtensionArray):
            with HasherUtils.tracking(self.active, value):
                result = (
                    "pandas-extension-schema",
                    HasherUtils.type_name(value),
                    len(value),
                    self._pandas_dtype(value.dtype),
                )
                if pd.api.types.is_object_dtype(value.dtype):
                    result += (("object-values", self._object_values_node(value)),)
                return result
        return HasherUtils.UNSUPPORTED

    def _arrow(self, value: Any) -> Any:
        if isinstance(value, pa.DataType):
            return ("arrow-data-type-schema", HasherUtils.arrow_type(value))
        if isinstance(value, pa.Field):
            return ("arrow-field-schema", HasherUtils.arrow_field(value))
        if isinstance(value, pa.Schema):
            return ("arrow-schema", HasherUtils.arrow_schema(value))
        if isinstance(value, (pa.Table, pa.RecordBatch)):
            return (
                "arrow-table-schema",
                value.num_rows,
                value.num_columns,
                HasherUtils.arrow_schema(value.schema),
            )
        if isinstance(value, (pa.Array, pa.ChunkedArray)):
            return (
                "arrow-array-schema",
                len(value),
                HasherUtils.arrow_type(value.type),
            )
        if isinstance(value, pa.Scalar):
            return ("arrow-scalar-schema", HasherUtils.arrow_type(value.type))
        if isinstance(value, pa.Buffer):
            return ("arrow-buffer-schema", len(value))
        return HasherUtils.UNSUPPORTED
