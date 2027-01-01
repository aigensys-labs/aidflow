"""
Deterministic content and structural-schema fingerprints for Python objects.

**Explicitly typed data remains representation-aware.** Native NumPy arrays and
Pandas/Arrow columns with declared dtypes are encoded using those declared dtype
semantics. Repeated hashing of unchanged data under the same dependency semantics
produces the same fingerprint. No automatic numeric promotion is applied to those
explicitly typed inputs.

**Object-backed data is treated as weakly typed input.** An `object` dtype commonly
comes from database connectors, extraction pipelines or transport conversions and
does not reliably describe the logical values. For supported all-valid primitive
object columns, the content encoder uses PyArrow type inference to select an
efficient common physical representation. In particular, a mixed Python integer /
float column may be normalized to `float64`; values such as `1` and `1.0` can then
produce the same column content fingerprint. This intentionally prioritizes practical
numeric content and bulk performance over preserving each scalar's original Python
numeric class inside an object column.

**Floating-point NaN identity is representation-aware.** Python ``float`` scalar NaNs
use one canonical representation. Explicit NumPy and Arrow floating-point arrays retain
their native NaN payload bits as content, just as they retain signed-zero distinctions.
NumPy floating scalars follow the NumPy scalar path rather than Python ``float``
canonicalization.

**Arrow wrapper equivalences are intentional.** A one-column Arrow ``Table`` or
``RecordBatch`` has the same content identity as its extracted column; its field name,
nullability and field metadata are not part of that content identity. The schema
strategy retains those table/field descriptors. Arrow scalars remain distinct from
one-element arrays in both strategies.

Object-column inference is limited to supported Arrow primitive types. Null-bearing or
unsupported columns use the established missing-value-aware or recursive fallback paths.
When Arrow accepts a common primitive representation, its inference and conversion
semantics define the normalized object-column content. Dependency upgrades can therefore
change inferred types or fingerprints. Pin dependency versions when reproducibility
across environments is required.

Fingerprints exclude package and runtime version identifiers. Custom objects with
inspectable `__dict__` or `__slots__` state are supported by both strategies. Routine
objects (functions, methods and built-in routines) require the strategy-specific hook:
`__aig_signature__()` for content or `__aig_schema__()` for schema. Their executable
behavior is not inferred from function attributes, annotations, defaults or closures.
Opaque custom objects also require the corresponding hook; otherwise they are rejected.
"""

from ...deps.common import (
    os,
    inspect,
    blake3,
    uuid,
    struct,
    json,
    math,
    decimal,
    datetime,
    date,
    dt_time,
    timedelta,
    contextmanager,
)
from ...deps.structure import Enum
from ...deps.types import (
    Any,
    Mapping,
    Literal,
    Callable,
    Iterable,
    Iterator,
    Set as AbstractSet,
    Final,
)
from ...deps.data import pa, pa_pc, np, pd
from ..factory import Dataclass
from .exceptions import CyclicObjectError, UnsupportedTypeError


@Dataclass.base
class HasherConfig:
    """Execution and identity settings for the hashing strategies.

    Only ``include_index`` is identity-relevant: it changes which bytes are
    hashed and therefore changes the fingerprint. The remaining settings are
    execution-only -- they control how the canonical byte stream is processed
    (block sizes, buffering, BLAKE3 threading) and never change the digest
    for the same input and ``include_index`` value.

    Validation is performed by ``ObjectHasher`` at construction, not by this
    dataclass itself. Passing an invalid config directly to a strategy or
    encoder bypasses those checks.

    Attributes
    ----------
    include_index : bool | int
        Whether Pandas row indexes participate in the fingerprint. When
        truthy, the index is encoded as content (``content``) or as index
        structure (``schema``); when falsy, an ``index-excluded`` marker is
        written instead. Both strategies embed an ``idx0``/``idx1`` marker in
        the fingerprint string, so the two settings never collide.
        Defaults to ``True``.
    chunk_bytes : int
        Maximum number of bytes processed per streamed block. Bounds the
        NumPy ``nditer`` buffers, Arrow primitive/interval block sizes and
        masked-array streaming. Must be at least 4096. Defaults to
        4 * 1024 * 1024 (4 MiB).
    blake3_max_threads : int | Literal["auto"]
        Thread limit passed to BLAKE3. ``"auto"`` selects BLAKE3's automatic
        thread count; a positive integer pins the limit explicitly. Must be
        ``"auto"`` or a positive ``int``. Defaults to ``"auto"``.
    write_buffer_bytes : int
        Size of the intermediate accumulation buffer in bytes. ``0``
        disables buffering and writes go straight to the hasher. A positive
        value accumulates small writes up to this limit before flushing, to
        amortize ``hasher.update`` calls. Must be at least 0. Defaults to
        ``0``.
    """

    include_index: bool | int = True
    chunk_bytes: int = 4 * 1024 * 1024
    blake3_max_threads: int | Literal["auto"] = "auto"
    write_buffer_bytes: int = 0


# ▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬


class CanonicalEncoder:
    """Encode supported Python values as canonical, typed BLAKE3 streams."""

    __slots__ = ("config", "hasher", "active", "write_buffer")

    def __init__(self, config: HasherConfig) -> None:
        self.config = config
        self.hasher: Any = None
        self.active: set[int] = set()
        self.write_buffer = bytearray()

    def _new_hasher(self) -> Any:
        threads = (
            blake3.blake3.AUTO
            if self.config.blake3_max_threads == "auto"
            else self.config.blake3_max_threads
        )
        return blake3.blake3(max_threads=threads)

    def digest(self, value: Any, *, active: set[int] | None = None) -> bytes:
        """Digest one value; reset state and optionally inherit parent cycle IDs."""
        inherited_active = set(active) if active else set()
        self.hasher = self._new_hasher()
        self.active.clear()
        self.active.update(inherited_active)
        self.write_buffer.clear()
        self._tag("aig-object-hash")
        self._feed(value)
        self._flush()
        return self.hasher.digest()

    # Framing ────────────────────────────────────────────────────────────

    def _write(self, data: bytes | bytearray | memoryview) -> None:
        limit = self.config.write_buffer_bytes
        if not limit:
            self.hasher.update(data)
            return

        view = memoryview(data)
        if not view.c_contiguous:
            view = memoryview(view.tobytes())
        elif view.format != "B" or view.ndim != 1:
            view = view.cast("B")

        size = view.nbytes
        if size >= limit:
            self._flush()
            self.hasher.update(view)
            return
        if len(self.write_buffer) + size > limit:
            self._flush()
        self.write_buffer.extend(view)
        if len(self.write_buffer) == limit:
            self._flush()

    def _flush(self) -> None:
        if self.write_buffer:
            self.hasher.update(self.write_buffer)
            self.write_buffer.clear()

    def _tag(self, value: str) -> None:
        data = value.encode("utf-8")
        self._write(b"T" + struct.pack(">I", len(data)) + data)

    def _uint(self, value: int) -> None:
        self._write(b"U" + struct.pack(">Q", value))

    def _write_buffer(self, value: Any) -> None:
        """Write contiguous buffers in one update; normalize strided views once."""
        view = memoryview(value)
        if not view.nbytes:
            return
        if not view.c_contiguous:
            view = memoryview(view.tobytes())
        if view.format != "B" or view.ndim != 1:
            view = view.cast("B")
        self._write(view)

    def _blob(self, value: bytes | bytearray | memoryview) -> None:
        self._tag("bytes")
        self._uint(memoryview(value).nbytes)
        self._write_buffer(value)

    def _text(self, value: str) -> None:
        self._blob(value.encode("utf-8"))

    # Dispatch ────────────────────────────────────────────────────────────

    def _feed(self, value: Any) -> None:
        value_type = type(value)
        if value is None:
            self._tag("none")
            return
        if value_type is bool:
            self._tag("bool")
            self._write(b"\x01" if value else b"\x00")
            return
        if value_type is int:
            self._tag("int")
            self._text(str(value))
            return
        if value_type is float:
            self._tag("float")
            self._blob(HasherUtils.float_bytes(value))
            return
        if value_type is str:
            self._tag("str")
            self._text(value)
            return
        module = value_type.__module__.partition(".")[0]
        if module in {"numpy", "pandas", "pyarrow"}:
            if self._feed_library(value):
                return
            raise UnsupportedTypeError(
                f"No deterministic encoder for {HasherUtils.type_name(value)}"
            )
        if self._feed_scalar(value):
            return
        if self._feed_custom(value):
            return
        if Dataclass.is_dataclass(value) and not isinstance(value, type):
            self._dataclass(value)
        elif isinstance(value, Mapping):
            self._mapping(value)
        elif isinstance(value, (list, tuple)):
            self._sequence(value)
        elif isinstance(value, AbstractSet):
            self._set(value)
        elif self._feed_buffer(value):
            return
        elif not self._python_object(value):
            raise UnsupportedTypeError(
                f"No deterministic encoder for {HasherUtils.type_name(value)}; "
                "implement __aig_signature__() returning supported values."
            )

    def _feed_scalar(self, value: Any) -> bool:
        if value is NotImplemented:
            self._tag("not-implemented")
        elif value is Ellipsis:
            self._tag("ellipsis")
        elif isinstance(value, Enum):
            self._tag("enum")
            self._text(HasherUtils.type_name(value))
            self._text(value.name)
        elif isinstance(value, int):
            self._tag("int")
            self._text(str(value))
        elif isinstance(value, float):
            self._tag("float")
            self._blob(HasherUtils.float_bytes(value))
        elif isinstance(value, complex):
            self._tag("complex")
            self._blob(
                HasherUtils.float_bytes(value.real)
                + HasherUtils.float_bytes(value.imag)
            )
        elif isinstance(value, str):
            self._tag("str")
            self._text(value)
        elif isinstance(value, (bytes, bytearray, memoryview)):
            self._tag(HasherUtils.type_name(value))
            if isinstance(value, memoryview):
                self._feed((value.format, value.ndim, value.shape))
            self._blob(value)
        elif isinstance(value, os.PathLike):
            self._tag("path")
            self._text(HasherUtils.type_name(value))
            self._feed(os.fspath(value))
        elif isinstance(value, uuid.UUID):
            self._tag("uuid")
            self._blob(value.bytes)
        elif isinstance(value, decimal.Decimal):
            self._tag("decimal")
            self._feed(value.as_tuple())
        elif isinstance(value, datetime):
            self._tag("datetime")
            self._feed(
                (
                    value.isoformat(timespec="microseconds"),
                    HasherUtils.timezone(value),
                    value.fold,
                )
            )
        elif isinstance(value, date):
            self._tag("date")
            self._text(value.isoformat())
        elif isinstance(value, dt_time):
            self._tag("time")
            self._feed(
                (
                    value.isoformat(timespec="microseconds"),
                    HasherUtils.timezone(value),
                    value.fold,
                )
            )
        elif isinstance(value, timedelta):
            self._tag("timedelta")
            self._feed((value.days, value.seconds, value.microseconds))
        elif isinstance(value, (range, slice)):
            self._tag(HasherUtils.type_name(value))
            self._feed((value.start, value.stop, value.step))
        else:
            return False
        return True

    def _feed_library(self, value: Any) -> bool:
        module = type(value).__module__.partition(".")[0]
        if module == "numpy":
            return self._numpy(value)
        if module == "pandas":
            return self._pandas(value)
        if module == "pyarrow":
            return self._arrow(value)
        return False

    def _feed_custom(self, value: Any) -> bool:
        method = getattr(value, "__aig_signature__", None)
        if not callable(method):
            return False
        with HasherUtils.tracking(self.active, value):
            self._tag("custom-object")
            self._text(HasherUtils.type_name(value))
            self._feed(method())
        return True

    def _feed_buffer(self, value: Any) -> bool:
        try:
            view = memoryview(value)
        except TypeError:
            return False
        self._tag("buffer-object")
        self._text(HasherUtils.type_name(value))
        self._feed((view.format, view.itemsize, view.ndim, view.shape))
        self._blob(view)
        return True

    # Python objects ────────────────────────────────────────────────────────────

    def _dataclass(self, value: Any) -> None:
        with HasherUtils.tracking(self.active, value):
            fields = Dataclass.fields(value)
            self._tag("dataclass")
            self._text(HasherUtils.type_name(value))
            self._uint(len(fields))
            for field in fields:
                item = HasherUtils.dataclass_value(value, field)
                self._text(field.name)
                if item is HasherUtils.UNSET:
                    self._tag("unset")
                else:
                    self._tag("set")
                    self._feed(item)

    def _python_object(self, value: Any) -> bool:
        if inspect.isroutine(value):
            raise UnsupportedTypeError(
                f"No deterministic encoding for routine {HasherUtils.type_name(value)}; "
                "provide an explicit __aig_signature__() hook."
            )
        if isinstance(value, type):
            return False
        state, slots = HasherUtils.object_state(value)
        if state is None and not slots:
            return False

        with HasherUtils.tracking(self.active, value):
            self._tag("python-object")
            self._text(HasherUtils.type_name(value))
            self._feed({} if state is None else state)
            for owner, name, item in HasherUtils.slot_values(value, slots):
                self._text(owner)
                self._text(name)
                if item is HasherUtils.UNSET:
                    self._tag("unset-slot")
                else:
                    self._tag("slot")
                    self._feed(item)
        return True

    # Containers ────────────────────────────────────────────────────────────

    def _mapping(self, value: Mapping[Any, Any]) -> None:
        with HasherUtils.tracking(self.active, value):
            entries = (
                (
                    HasherUtils.order_token(key, self.config, self.active),
                    key,
                    item,
                )
                for key, item in value.items()
            )
            items = HasherUtils.ordered_mapping_entries(
                entries,
                value_token=lambda item: HasherUtils.order_token(
                    item, self.config, self.active
                ),
            )

            self._tag("mapping")
            self._text(HasherUtils.type_name(value))
            self._uint(len(items))
            for key, item in items:
                self._tag("key")
                self._feed(key)
                self._tag("value")
                self._feed(item)

    def _sequence(self, value: list[Any] | tuple[Any, ...]) -> None:
        with HasherUtils.tracking(self.active, value):
            self._tag("sequence")
            self._text(HasherUtils.type_name(value))
            self._uint(len(value))
            for item in value:
                self._feed(item)

    def _set(self, value: AbstractSet[Any]) -> None:
        with HasherUtils.tracking(self.active, value):
            items = sorted(
                (
                    (HasherUtils.order_token(item, self.config, self.active), item)
                    for item in value
                ),
                key=lambda entry: entry[0],
            )
            self._tag("set")
            self._text(HasherUtils.type_name(value))
            self._uint(len(items))
            for _, item in items:
                self._feed(item)

    # NumPy ────────────────────────────────────────────────────────────

    def _numpy(self, value: Any) -> bool:
        if isinstance(value, np.dtype):
            self._tag("numpy-dtype")
            self._dtype(value)
        elif isinstance(value, np.ma.MaskedArray):
            self._tag("numpy-masked-array")
            self._text(HasherUtils.type_name(value))
            mask = np.ma.getmaskarray(value)
            self._feed(value.fill_value)
            self._feed(mask)
            if value.dtype.fields:
                for name in value.dtype.names or ():
                    self._text(name)
                    self._feed(value[name])
            else:
                self._write_masked_numpy_values(value, mask)
        elif isinstance(value, np.ndarray):
            self._array(value)
        elif isinstance(value, np.generic):
            self._tag("numpy-scalar")
            self._dtype(value.dtype)
            if value.dtype.fields:
                for name in value.dtype.names or ():
                    self._text(name)
                    self._feed(value[name])
            elif value.dtype.hasobject:
                self._feed(value.item())
            else:
                self._write_numpy_values(np.asarray(value))
        else:
            return False
        return True

    def _dtype(self, dtype: Any) -> None:
        """Write a compact canonical descriptor for common NumPy dtypes."""
        kind = dtype.kind
        extended = (kind == "f" and dtype.itemsize > 8) or (
            kind == "c" and dtype.itemsize > 16
        )
        simple = not dtype.fields and not dtype.subdtype and not dtype.metadata
        if simple and not extended:
            descriptor = bytearray(b"numpy-dtype-v2\x00")
            descriptor.extend(kind.encode("ascii"))
            descriptor.extend(struct.pack(">q", -1 if kind == "O" else dtype.itemsize))
            if kind in "Mm":
                unit, multiplier = np.datetime_data(dtype)
                encoded_unit = unit.encode("ascii")
                descriptor.extend(struct.pack(">I", len(encoded_unit)))
                descriptor.extend(encoded_unit)
                descriptor.extend(struct.pack(">q", multiplier))
            self._blob(descriptor)
            return
        self._feed(HasherUtils.numpy_dtype(dtype))

    def _array(self, value: Any) -> None:
        with HasherUtils.tracking(self.active, value):
            self._tag("ndarray")
            self._text(HasherUtils.type_name(value))
            self._dtype(value.dtype)
            self._feed(tuple(value.shape))
            if value.dtype.fields:
                for name in value.dtype.names or ():
                    self._text(name)
                    self._array(value[name])
            elif value.dtype.hasobject:
                self._write_object_array(value)
            else:
                self._uint(value.size)
                kind = value.dtype.kind
                itemsize = value.dtype.itemsize
                direct = (
                    value.flags.c_contiguous
                    and np.little_endian
                    and value.dtype.isnative
                    and kind not in {"b", "M", "m"}
                    and not (kind == "f" and itemsize > 8)
                    and not (kind == "c" and itemsize > 16)
                )
                if direct:
                    self._write_buffer(value)
                else:
                    self._write_numpy_values(value)

    def _write_object_array(self, value: np.ndarray) -> None:
        """Encode an object array in final-axis columns.

        Object arrays from database connectors and DataFrame transport conversions
        commonly contain homogeneous or numerically compatible columns despite their
        generic object dtype. Each column is passed to the shared Arrow-inference
        encoder, which selects a supported common primitive representation where
        possible and otherwise uses the established fallback.
        """
        self._tag("object-array-columns-v1")
        if value.ndim == 0:
            self._uint(1)
            self._write_object_array_column(value.reshape(1))
            return

        column_count = 1 if value.ndim == 1 else value.shape[-1]
        self._uint(column_count)
        for column_index in range(column_count):
            column = (
                value
                if value.ndim == 1
                else value[..., column_index].reshape(-1, order="C")
            )
            self._write_object_array_column(column)

    def _write_object_array_column(self, column: np.ndarray) -> None:
        """Encode one weakly typed object column using inferred common types.

        Supported all-valid primitive values are inferred by Arrow and encoded
        from its native buffers. Mixed integer/float values may be promoted to
        float64; object-column scalar class identity is intentionally not guaranteed
        to survive this normalization. Null-bearing or unsupported values retain
        the established missing-aware or recursive fallback behavior.
        """
        self._uint(len(column))
        if not len(column):
            self._tag("empty-object-column")
            return

        # Timestamp columns have a narrower, lossless bulk representation.
        # Check this before generic Arrow inference so their unit/fold/timezone
        # semantics remain governed by the established datetime encoder.
        if self._write_object_datetime_column(column):
            return

        # Let Arrow infer supported primitive columns and build their native
        # buffers in one operation. Mixed Python int/float values may be promoted
        # to Arrow double and share the float64 representation of an all-float column.
        if self._write_arrow_inferred_object_column(column):
            return

        inferred = pd.api.types.infer_dtype(column, skipna=False)

        missing_mask = None
        missing_kind = None
        numeric_families = {
            "integer",
            "floating",
            "boolean",
            "complex",
            "string",
            "unicode",
        }
        if inferred not in numeric_families:
            # Nullable object columns are common after DataFrame.to_numpy(). Recover
            # the valid-value family and retain the concrete missing sentinel kind.
            missing_mask = np.asarray(pd.isna(column), dtype=np.bool_)
            if missing_mask.any():
                missing_kind = self._object_missing_kind(column, missing_mask)
                if missing_kind is not None:
                    if missing_mask.all():
                        self._tag("object-all-missing-v1")
                        self._tag(missing_kind)
                        return
                    inferred = pd.api.types.infer_dtype(
                        column[~missing_mask], skipna=False
                    )

        if inferred == "integer":
            values = self._object_numeric_values(column, missing_mask, np.int64)
            encoding = "object-integer-int64-v1"
            if values is None:
                values = self._object_numeric_values(column, missing_mask, np.uint64)
                encoding = "object-integer-uint64-v1"
            if values is not None:
                self._tag(encoding)
                self._tag(missing_kind or "all-valid")
                if missing_mask is not None and missing_mask.any():
                    self._write_numpy_values(missing_mask)
                self._write_numpy_values(values)
                return

        elif inferred == "floating":
            values = self._object_numeric_values(column, missing_mask, np.float64)
            if values is not None:
                self._tag("object-floating-float64-v1")
                self._tag(missing_kind or "all-valid")
                if missing_mask is not None and missing_mask.any():
                    self._write_numpy_values(missing_mask)
                self._write_numpy_values(values)
                return

        elif inferred == "boolean":
            values = self._object_numeric_values(column, missing_mask, np.bool_)
            if values is not None:
                self._tag("object-boolean-v1")
                self._tag(missing_kind or "all-valid")
                if missing_mask is not None and missing_mask.any():
                    self._write_numpy_values(missing_mask)
                self._write_numpy_values(values)
                return

        elif inferred == "complex":
            values = self._object_numeric_values(column, missing_mask, np.complex128)
            if values is not None:
                self._tag("object-complex128-v1")
                self._tag(missing_kind or "all-valid")
                if missing_mask is not None and missing_mask.any():
                    self._write_numpy_values(missing_mask)
                self._write_numpy_values(values)
                return

        elif inferred in {"string", "unicode"}:
            # Arrow performs the Python-object to UTF-8 conversion in native code;
            # its string fast path then hashes validity, offsets and bytes directly.
            values = pa.array(column, type=pa.string(), from_pandas=True)
            self._tag("object-string-column-v1")
            self._tag(missing_kind or "all-valid")
            self._arrow_array(values, pa)
            return

        elif inferred == "bytes":
            values = pa.array(column, type=pa.binary(), from_pandas=True)
            self._tag("object-binary-column-v1")
            self._tag(missing_kind or "all-valid")
            self._arrow_array(values, pa)
            return

        self._tag("object-column-recursive-v1")
        for item in column:
            self._feed(item)

    def _write_arrow_inferred_object_column(self, column: np.ndarray) -> bool:
        """Encode supported all-valid primitive object values through Arrow.

        Arrow determines the common physical type and produces its value buffer
        directly. Mixed integer/float columns inferred as float64 use that promoted
        representation, intentionally treating values such as ``1`` and ``1.0``
        as equivalent numeric content within this object column. If Arrow rejects
        a conversion or infers an unsupported type, the caller uses the established
        missing-aware or recursive fallback.
        """
        try:
            values = pa.array(column, from_pandas=False)
        except MemoryError:
            raise
        except Exception:
            return False

        # Missing sentinels keep the established per-sentinel and recursive
        # handling. This fast path is deliberately limited to all-valid columns.
        if values.null_count:
            return False

        data_type = values.type
        if pa.types.is_integer(data_type) and data_type.bit_width == 64:
            unsigned = pa.types.is_unsigned_integer(data_type)
            dtype = np.dtype("<u8" if unsigned else "<i8")
            buffer = values.buffers()[1]
            if buffer is None:
                return False
            array = np.frombuffer(
                buffer,
                dtype=dtype,
                count=len(values),
                offset=int(values.offset) * 8,
            )
            self._tag(
                "object-integer-uint64-v1" if unsigned else "object-integer-int64-v1"
            )
            self._tag("all-valid")
            self._write_numpy_values(array)
            return True

        if pa.types.is_floating(data_type) and data_type.bit_width == 64:
            buffer = values.buffers()[1]
            if buffer is None:
                return False
            array = np.frombuffer(
                buffer,
                dtype=np.dtype("<f8"),
                count=len(values),
                offset=int(values.offset) * 8,
            )
            self._tag("object-floating-float64-v1")
            self._tag("all-valid")
            self._write_numpy_values(array)
            return True

        if pa.types.is_boolean(data_type):
            array = np.asarray(
                values.to_numpy(zero_copy_only=False),
                dtype=np.bool_,
            )
            self._tag("object-boolean-v1")
            self._tag("all-valid")
            self._write_numpy_values(array)
            return True

        if pa.types.is_string(data_type) or pa.types.is_large_string(data_type):
            self._tag("object-string-column-v1")
            self._tag("all-valid")
            self._arrow_array(values, pa)
            return True

        if pa.types.is_binary(data_type) or pa.types.is_large_binary(data_type):
            self._tag("object-binary-column-v1")
            self._tag("all-valid")
            self._arrow_array(values, pa)
            return True

        return False

    def _write_object_datetime_column(self, column: np.ndarray) -> bool:
        """Bulk-encode homogeneous naive datetime object columns.

        The fast path is deliberately narrow: every value must have one exact
        supported scalar type, one resolution, no timezone and ``fold=0``.
        These constraints make conversion to a native datetime64 array lossless.
        Mixed types, timezone-aware values, NaT and unusual fold values retain
        the general scalar encoder.
        """
        first = column[0]
        scalar_type = type(first)
        if scalar_type is pd.Timestamp:
            unit = first.unit
            tag = "object-pandas-timestamp-column-v1"
        elif scalar_type is datetime:
            unit = "us"
            tag = "object-python-datetime-column-v1"
        else:
            return False

        if unit not in {"s", "ms", "us", "ns"}:
            return False

        for value in column:
            if (
                type(value) is not scalar_type
                or value.tzinfo is not None
                or value.fold != 0
                or (scalar_type is pd.Timestamp and value.unit != unit)
            ):
                return False

        try:
            values = pd.array(column, dtype=f"datetime64[{unit}]")
        except (OverflowError, TypeError, ValueError):
            return False

        if str(values.dtype) != f"datetime64[{unit}]":
            return False

        self._tag(tag)
        self._text(unit)
        self._write_numpy_values(values.asi8)
        return True

    @staticmethod
    def _object_numeric_values(
        column: np.ndarray, missing_mask: np.ndarray | None, dtype: Any
    ) -> np.ndarray | None:
        try:
            if missing_mask is None or not missing_mask.any():
                return np.asarray(column, dtype=dtype)
            values = np.zeros(len(column), dtype=dtype)
            values[~missing_mask] = np.asarray(column[~missing_mask], dtype=dtype)
            return values
        except (OverflowError, TypeError, ValueError):
            return None

    @staticmethod
    def _object_missing_kind(
        column: np.ndarray, missing_mask: np.ndarray
    ) -> str | None:
        missing = column[missing_mask]
        if not len(missing):
            return None
        first = missing[0]

        if first is None:
            if all(item is None for item in missing):
                return "none"
        elif first is pd.NA:
            if all(item is pd.NA for item in missing):
                return "pandas-NA"
        elif first is pd.NaT:
            if all(item is pd.NaT for item in missing):
                return "pandas-NaT"
        elif type(first) is float and math.isnan(first):
            if all(type(item) is float and math.isnan(item) for item in missing):
                return "python-float-NaN"
        elif isinstance(first, np.floating) and np.isnan(first):
            if all(type(item) is type(first) and np.isnan(item) for item in missing):
                return "numpy-floating-NaN"
        return None

    def _write_masked_numpy_values(
        self, value: np.ma.MaskedArray, mask: np.ndarray
    ) -> None:
        """Stream masked values in bounded C-order blocks without a full copy."""
        data = np.asarray(value.data)
        self._tag("ndarray")
        self._text(HasherUtils.type_name(data))
        self._dtype(data.dtype)
        self._feed(tuple(data.shape))
        self._uint(data.size)

        if data.dtype.hasobject:
            for item, masked in zip(data.flat, mask.flat):
                self._feed(None if masked else item)
            return

        size = max(1, self.config.chunk_bytes // max(1, data.dtype.itemsize))
        iterator = np.nditer(
            [data, mask],
            flags=["external_loop", "buffered", "zerosize_ok"],
            op_flags=[["readonly"], ["readonly"]],
            order="C",
            buffersize=size,
        )
        for data_part, mask_part in iterator:
            values = np.array(data_part, copy=True)
            masked = np.asarray(mask_part, dtype=np.bool_)
            if masked.any():
                if data.dtype.kind in "SU":
                    values[masked] = data.dtype.type()
                elif data.dtype.kind == "V":
                    values[masked] = bytes(data.dtype.itemsize)
                else:
                    values[masked] = 0
            self._write_numpy_values(values)

    def _write_numpy_values(self, value: np.ndarray) -> None:
        """Stream C-order values with canonical endian representation.

        Native array NaN payload bits are part of content identity. Avoid scanning
        floating arrays merely to normalize payloads that are already valid data.
        """
        array = np.asarray(value)
        kind = array.dtype.kind
        itemsize = array.dtype.itemsize
        if kind in "Mm":
            integer_dtype = np.dtype("i8").newbyteorder(array.dtype.byteorder)
            array = array.view(integer_dtype)
            kind = "i"
            itemsize = 8

        if kind == "f" and itemsize > 8:
            self._tag("extended-float-values")
            for item in array.flat:
                self._feed(HasherUtils.extended_float(item))
            return
        if kind == "c" and itemsize > 16:
            self._tag("extended-complex-values")
            for item in array.flat:
                self._feed(
                    (
                        HasherUtils.extended_float(item.real),
                        HasherUtils.extended_float(item.imag),
                    )
                )
            return

        canonical_dtype = array.dtype.newbyteorder("<")
        if array.flags.c_contiguous and array.dtype == canonical_dtype:
            if kind not in {"b", "f", "c"}:
                self._write_buffer(array)
                return
            if kind == "b" and not np.any(array.view(np.uint8) > 1):
                self._write_buffer(array)
                return
            if kind in {"f", "c"}:
                # NaN payload bits are part of native array content. No full-data
                # scan is needed before streaming an already canonical buffer.
                self._write_buffer(array)
                return

        size = max(1, self.config.chunk_bytes // max(1, itemsize))
        iterator = np.nditer(
            array,
            flags=["external_loop", "buffered", "zerosize_ok"],
            op_flags=["readonly"],
            order="C",
            buffersize=size,
        )
        for part in iterator:
            chunk = np.asarray(part)
            if kind == "b":
                chunk = np.asarray(chunk != 0, dtype=np.uint8)
            else:
                chunk_dtype = chunk.dtype.newbyteorder("<")
                if chunk.dtype != chunk_dtype:
                    chunk = chunk.astype(chunk_dtype, copy=True)

            self._write_buffer(chunk)

    # Pandas ────────────────────────────────────────────────────────────

    def _pandas(self, value: Any) -> bool:
        if value is pd.NA:
            self._tag("pandas.NA")
        elif value is pd.NaT:
            self._tag("pandas.NaT")
        elif isinstance(value, pd.Timestamp):
            self._tag("pandas.Timestamp")
            self._feed((value.isoformat(), HasherUtils.timezone(value), value.fold))
        elif isinstance(value, pd.Timedelta):
            self._tag("pandas.Timedelta")
            self._feed(int(value.value))
        elif isinstance(value, pd.Period):
            self._tag("pandas.Period")
            self._feed((value.ordinal, str(value.freq)))
        elif isinstance(value, pd.Interval):
            self._tag("pandas.Interval")
            self._feed((value.left, value.right, value.closed))
        elif isinstance(value, pd.api.extensions.ExtensionDtype):
            with HasherUtils.tracking(self.active, value):
                self._tag("pandas-extension-dtype")
                self._feed(HasherUtils.pandas_extension_dtype(value))
        elif isinstance(value, pd.DataFrame):
            self._dataframe(value)
        elif isinstance(value, pd.Series):
            self._series(value)
        elif isinstance(value, pd.Index):
            self._index(value)
        elif isinstance(value, pd.api.extensions.ExtensionArray):
            self._tag("pandas-extension-array")
            self._text(HasherUtils.type_name(value))
            if isinstance(value.dtype, pd.api.extensions.ExtensionDtype):
                self._feed(HasherUtils.pandas_extension_dtype(value.dtype))
            else:
                self._text(str(value.dtype))
            self._pandas_array(value)
        else:
            return False
        return True

    def _dataframe(self, value: Any) -> None:
        with HasherUtils.tracking(self.active, value):
            self._tag("pandas.DataFrame")
            self._text(HasherUtils.type_name(value))
            self._feed(value.shape)
            self._index(value.columns)
            self._row_index(value.index)
            self._feed(value.attrs)

            for array in value._iter_column_arrays():
                if isinstance(array.dtype, pd.api.extensions.ExtensionDtype):
                    self._feed(HasherUtils.pandas_extension_dtype(array.dtype))
                else:
                    self._text(str(array.dtype))
                if isinstance(array, np.ndarray):
                    if array.dtype.hasobject:
                        self._write_object_array_column(array)
                    else:
                        self._array(array)
                else:
                    self._pandas_array(array)

    def _series(self, value: Any) -> None:
        with HasherUtils.tracking(self.active, value):
            self._tag("pandas.Series")
            self._text(HasherUtils.type_name(value))
            if isinstance(value.dtype, pd.api.extensions.ExtensionDtype):
                self._feed(HasherUtils.pandas_extension_dtype(value.dtype))
            else:
                self._text(str(value.dtype))
            self._feed(value.name)
            self._row_index(value.index)
            self._feed(value.attrs)
            self._pandas_array(value.array)

    def _row_index(self, index: Any) -> None:
        if self.config.include_index:
            self._index(index)
        else:
            self._tag("index-excluded")

    def _index(self, index: Any) -> None:
        with HasherUtils.tracking(self.active, index):
            self._tag("pandas.Index")
            self._text(HasherUtils.type_name(index))
            if isinstance(index, pd.MultiIndex):
                dtype = "multi"
            elif isinstance(index.dtype, pd.api.extensions.ExtensionDtype):
                dtype = HasherUtils.pandas_extension_dtype(index.dtype)
            else:
                dtype = str(index.dtype)
            names = (
                tuple(index.names) if isinstance(index, pd.MultiIndex) else index.name
            )
            self._feed((dtype, names))
            if isinstance(index, pd.RangeIndex):
                self._feed((index.start, index.stop, index.step))
            elif isinstance(index, pd.MultiIndex):
                self._feed(tuple(index.levels))
                for codes in index.codes:
                    self._array(np.asarray(codes))
            else:
                self._pandas_array(index.array)

    def _pandas_array(self, array: Any) -> None:
        with HasherUtils.tracking(self.active, array):
            if isinstance(array, pd.Categorical):
                self._tag("categorical")
                self._feed((array.ordered, array.categories))
                self._array(np.asarray(array.codes))
            elif isinstance(array, pd.arrays.SparseArray):
                self._tag("sparse")
                sparse = array.sp_index.to_int_index().indices
                self._feed((len(array), array.fill_value, sparse, array.sp_values))
            elif hasattr(array, "asi8"):
                self._tag("asi8-array")
                self._feed((str(array.dtype), array.asi8))
            else:
                self._pandas_array_values(array)

    def _pandas_array_values(self, array: Any) -> None:
        to_arrow = getattr(array, "__arrow_array__", None)
        if callable(to_arrow):
            try:
                arrow_array = to_arrow()
            except (ImportError, NotImplementedError, TypeError, ValueError):
                pass
            else:
                if self._arrow(arrow_array):
                    return

        try:
            values = np.asarray(array)
        except (TypeError, ValueError):
            values = None
        if values is not None:
            if values.dtype.kind == "O":
                self._write_object_array_column(values.reshape(-1))
            else:
                self._array(values)
            return

        numpy_dtype = getattr(getattr(array, "dtype", None), "numpy_dtype", None)
        if numpy_dtype is not None and np.dtype(numpy_dtype).kind in "biufc":
            mask = np.asarray(array.isna(), dtype=np.bool_)
            values = array.to_numpy(dtype=numpy_dtype, na_value=0, copy=True)
            values[mask] = 0
            self._tag("nullable-numeric")
            self._feed((mask, values))
            return

        self._tag("extension-values")
        self._uint(len(array))
        for item in array:
            self._feed(item)

    # PyArrow ────────────────────────────────────────────────────────────

    def _arrow(self, value: Any) -> bool:
        if isinstance(value, pa.DataType):
            self._tag("arrow-data-type")
            self._feed(HasherUtils.arrow_type(value))
        elif isinstance(value, pa.Field):
            self._tag("arrow-field")
            self._feed(HasherUtils.arrow_field(value))
        elif isinstance(value, pa.Schema):
            self._tag("arrow-schema")
            self._feed(HasherUtils.arrow_schema(value))
        elif isinstance(value, pa.Scalar):
            self._tag("arrow-scalar")
            self._arrow_array(pa.array([value], type=value.type), pa)
        elif isinstance(value, pa.Buffer):
            self._tag("arrow-buffer")
            self._blob(memoryview(value))
        elif isinstance(value, pa.Table):
            if value.num_columns == 1:
                self._arrow_array(value.column(0), pa)
            else:
                self._arrow_table(value, pa)
        elif isinstance(value, pa.RecordBatch):
            if value.num_columns == 1:
                self._arrow_array(value.column(0), pa)
            else:
                self._arrow_table(pa.Table.from_batches([value]), pa)
        elif isinstance(value, (pa.ChunkedArray, pa.Array)):
            self._arrow_array(value, pa)
        else:
            return False
        return True

    def _arrow_array(self, value: Any, pa: Any) -> None:
        """Encode Arrow arrays from logical values, independent of IPC bytes."""
        data_type = value.type

        if pa.types.is_dictionary(data_type):
            self._tag("arrow-dictionary-values")
            self._feed(HasherUtils.arrow_type(data_type.value_type))
            if data_type.ordered:
                self._tag("ordered-dictionary-domain")
                if isinstance(value, pa.ChunkedArray):
                    chunks = value.chunks
                    if chunks:
                        dictionary = chunks[0].dictionary
                        if any(
                            not dictionary.equals(chunk.dictionary)
                            for chunk in chunks[1:]
                        ):
                            raise UnsupportedTypeError(
                                "Ordered dictionary chunks must share one domain"
                            )
                        self._arrow_array(dictionary, pa)
                else:
                    self._arrow_array(value.dictionary, pa)
            if isinstance(value, pa.ChunkedArray):
                decoded_chunks = [chunk.dictionary_decode() for chunk in value.chunks]
                decoded = pa.chunked_array(decoded_chunks, type=data_type.value_type)
            else:
                decoded = value.dictionary_decode()
            self._arrow_array(decoded, pa)
            return

        self._tag("arrow-array")
        self._feed(HasherUtils.arrow_type(data_type))
        self._uint(len(value))

        if isinstance(data_type, pa.ExtensionType):
            self._tag("arrow-extension-storage")
            if isinstance(value, pa.ChunkedArray):
                storage = pa.chunked_array(
                    [chunk.storage for chunk in value.chunks],
                    type=data_type.storage_type,
                )
            else:
                storage = value.storage
            self._arrow_array(storage, pa)
            return
        if HasherUtils.is_arrow_interval(data_type):
            self._arrow_interval(value, pa)
            return
        if self._arrow_string(value, pa):
            return
        if self._arrow_primitive(value, pa):
            return

        # Nested and uncommon values use Arrow's logical-value conversion.
        # It excludes undefined data beneath null slots and is kept off the
        # high-volume primitive/string paths.
        self._tag("arrow-logical-values")
        self._feed(value.to_pylist())

    def _arrow_primitive(self, value: Any, pa: Any) -> bool:
        data_type = value.type
        is_boolean = pa.types.is_boolean(data_type)
        is_numeric = (
            is_boolean
            or pa.types.is_integer(data_type)
            or pa.types.is_floating(data_type)
        )
        is_temporal = (
            pa.types.is_date32(data_type)
            or pa.types.is_date64(data_type)
            or pa.types.is_time32(data_type)
            or pa.types.is_time64(data_type)
            or pa.types.is_timestamp(data_type)
            or pa.types.is_duration(data_type)
        )
        if not (is_numeric or is_temporal):
            return False

        if is_boolean:
            width = 1
            value_dtype = None
        elif is_temporal:
            is_32_bit = pa.types.is_date32(data_type) or pa.types.is_time32(data_type)
            width = 4 if is_32_bit else 8
            value_dtype = np.dtype(f"<i{width}")
        else:
            width = data_type.bit_width // 8
            kind = (
                "u"
                if pa.types.is_unsigned_integer(data_type)
                else "i" if pa.types.is_integer(data_type) else "f"
            )
            value_dtype = np.dtype(f"<{kind}{width}")

        chunks = value.chunks if isinstance(value, pa.ChunkedArray) else (value,)
        has_nulls = value.null_count > 0
        self._tag("validity-bytes-v1" if has_nulls else "all-valid")
        block_rows = max(1, self.config.chunk_bytes // width)

        if has_nulls:
            for chunk in chunks:
                for start in range(0, len(chunk), block_rows):
                    block = chunk.slice(start, min(block_rows, len(chunk) - start))
                    valid = np.asarray(
                        block.is_valid().to_numpy(zero_copy_only=False),
                        dtype=np.bool_,
                    )
                    self._write_buffer(valid)

        for chunk in chunks:
            buffers = chunk.buffers()
            data_buffer = None if is_boolean else buffers[1]
            if not is_boolean and data_buffer is None and len(chunk):
                raise UnsupportedTypeError("Arrow primitive array has no values buffer")

            for start in range(0, len(chunk), block_rows):
                size = min(block_rows, len(chunk) - start)
                block = chunk.slice(start, size)
                if is_boolean:
                    current = (
                        pa_pc.fill_null(block, pa.scalar(False, type=data_type))
                        if block.null_count
                        else block
                    )
                    values = np.asarray(current.to_numpy(zero_copy_only=False))
                else:
                    values = np.frombuffer(
                        data_buffer,
                        dtype=value_dtype,
                        count=size,
                        offset=(int(chunk.offset) + start) * width,
                    )
                    if block.null_count:
                        valid = np.asarray(
                            block.is_valid().to_numpy(zero_copy_only=False),
                            dtype=np.bool_,
                        )
                        values = values.copy()
                        values[~valid] = 0
                self._write_numpy_values(values)
        return True

    def _arrow_interval(self, value: Any, pa: Any) -> None:
        """Encode Arrow interval buffers with null slots normalized to zero."""
        unit = HasherUtils.arrow_interval_unit(value.type)
        layouts = {
            "year_month": (np.dtype("<i4"), 4),
            "day_time": (
                np.dtype([("days", "<i4"), ("milliseconds", "<i4")]),
                8,
            ),
            "month_day_nano": (
                np.dtype(
                    [
                        ("months", "<i4"),
                        ("days", "<i4"),
                        ("nanoseconds", "<i8"),
                    ]
                ),
                16,
            ),
        }
        try:
            dtype, width = layouts[unit]
        except KeyError as exc:
            raise UnsupportedTypeError(
                f"Unsupported Arrow interval unit {unit!r}"
            ) from exc

        chunks = value.chunks if isinstance(value, pa.ChunkedArray) else (value,)
        has_nulls = value.null_count > 0
        block_rows = max(1, self.config.chunk_bytes // width)
        self._tag("arrow-interval-values-v1")
        self._tag("validity-bytes-v1" if has_nulls else "all-valid")

        if has_nulls:
            for chunk in chunks:
                for start in range(0, len(chunk), block_rows):
                    block = chunk.slice(start, min(block_rows, len(chunk) - start))
                    valid = np.asarray(
                        block.is_valid().to_numpy(zero_copy_only=False),
                        dtype=np.bool_,
                    )
                    self._write_buffer(valid)

        zero_record = np.zeros((), dtype=dtype)
        for chunk in chunks:
            buffers = chunk.buffers()
            if len(buffers) < 2 or buffers[1] is None:
                if len(chunk):
                    raise UnsupportedTypeError(
                        "Arrow interval array has no values buffer"
                    )
                continue
            for start in range(0, len(chunk), block_rows):
                size = min(block_rows, len(chunk) - start)
                block = chunk.slice(start, size)
                values = np.frombuffer(
                    buffers[1],
                    dtype=dtype,
                    count=size,
                    offset=(int(chunk.offset) + start) * width,
                )
                if has_nulls and block.null_count:
                    valid = np.asarray(
                        block.is_valid().to_numpy(zero_copy_only=False),
                        dtype=np.bool_,
                    )
                    values = values.copy()
                    values[~valid] = zero_record
                self._write_buffer(values)

    def _arrow_string(self, value: Any, pa: Any) -> bool:
        """Hash Arrow offset/data buffers, normalizing null-owned payloads."""
        if isinstance(value, pa.ChunkedArray):
            array = value.chunk(0) if value.num_chunks == 1 else value.combine_chunks()
        else:
            array = value

        is_string = pa.types.is_string(array.type)
        is_large_string = pa.types.is_large_string(array.type)
        is_binary = pa.types.is_binary(array.type)
        is_large_binary = pa.types.is_large_binary(array.type)
        if not (is_string or is_large_string or is_binary or is_large_binary):
            return False

        width = 8 if is_large_string or is_large_binary else 4
        offset_dtype = np.dtype("<i8" if width == 8 else "<i4")

        def read_buffers(current: Any) -> tuple[Any, Any, np.ndarray] | None:
            buffers = current.buffers()
            if len(buffers) < 3 or buffers[1] is None:
                return None
            try:
                offsets = np.frombuffer(
                    buffers[1],
                    dtype=offset_dtype,
                    count=len(current) + 1,
                    offset=int(current.offset) * width,
                )
            except (TypeError, ValueError, BufferError):
                return None
            return buffers[1], buffers[2], offsets

        read = read_buffers(array)
        if read is None:
            return False
        offsets_buffer, data_buffer, offsets = read

        validity: bytes | None = None
        if array.null_count:
            valid_values = array.is_valid().to_numpy(zero_copy_only=False)
            validity = np.packbits(valid_values, bitorder="little").tobytes()
            has_null_payload = np.any((~valid_values) & (offsets[1:] > offsets[:-1]))
            if has_null_payload:
                empty_value = b"" if is_binary or is_large_binary else ""
                array = pa_pc.fill_null(array, pa.scalar(empty_value, type=array.type))
                read = read_buffers(array)
                if read is None:
                    return False
                offsets_buffer, data_buffer, offsets = read

        first = int(offsets[0]) if len(array) else 0
        last = int(offsets[-1]) if len(array) else 0
        if first < 0 or last < first:
            return False

        if int(array.offset) == 0 and first == 0:
            offset_view = memoryview(offsets_buffer)[: (len(array) + 1) * width]
        else:
            normalized = np.asarray(offsets - first, dtype=offset_dtype)
            offset_view = memoryview(normalized)

        data_view = (
            memoryview(b"")
            if data_buffer is None or last == first
            else memoryview(data_buffer)[first:last]
        )

        self._tag("arrow-offset-values-v2")
        if validity is None:
            self._tag("all-valid")
        else:
            self._tag("validity-bitmap-lsb-v1")
            self._blob(validity)
        self._blob(offset_view)
        self._blob(data_view)
        return True

    def _arrow_table(self, table: Any, pa: Any) -> None:
        """Encode table structure and logical columns without IPC writer bytes."""
        with HasherUtils.tracking(self.active, table):
            self._tag("arrow-table-v2")
            self._uint(table.num_rows)
            self._uint(table.num_columns)
            self._feed(HasherUtils.arrow_schema(table.schema))
            for column in table.columns:
                self._arrow_array(column, pa)


# ▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬


class HasherUtils:
    """Shared traversal, canonicalization and deterministic-token operations."""

    __slots__ = ()
    CANONICAL_NAN: Final = bytes.fromhex("7ff8000000000000")
    UNSUPPORTED: Final = object()
    UNSET: Final = object()

    @classmethod
    def numpy_dtype(cls, dtype: Any) -> tuple[Any, ...]:
        """Describe NumPy dtype semantics without byte order or struct padding."""
        fields = None
        if dtype.names:
            fields = tuple(
                (
                    name,
                    cls.numpy_dtype(dtype.fields[name][0]),
                    dtype.fields[name][2] if len(dtype.fields[name]) > 2 else None,
                )
                for name in dtype.names
            )
        subdtype = None
        if dtype.subdtype:
            subdtype = (
                cls.numpy_dtype(dtype.subdtype[0]),
                tuple(dtype.subdtype[1]),
            )
        temporal = np.datetime_data(dtype) if dtype.kind in "Mm" else None
        precision = None
        if dtype.kind in "fc":
            value_dtype = (
                dtype if dtype.kind == "f" else np.empty((), dtype=dtype).real.dtype
            )
            info = np.finfo(value_dtype)
            precision = (info.nmant, info.maxexp)
        itemsize = None if dtype.kind in "Ofc" or dtype.fields else dtype.itemsize
        metadata = dict(dtype.metadata) if dtype.metadata else None
        return (
            "numpy-dtype-v2",
            dtype.kind,
            itemsize,
            precision,
            temporal,
            fields,
            subdtype,
            metadata,
        )

    @staticmethod
    def extended_float(value: Any) -> tuple[Any, ...]:
        """Represent extended-precision floats without platform padding bytes."""
        if np.isnan(value):
            return ("nan",)
        if np.isposinf(value):
            return ("positive-infinity",)
        if np.isneginf(value):
            return ("negative-infinity",)
        numerator, denominator = value.as_integer_ratio()
        return (
            "finite-ratio",
            bool(np.signbit(value)),
            int(numerator),
            int(denominator),
        )

    @classmethod
    def pandas_extension_dtype(
        cls, dtype: Any, *, include_categories: bool = True
    ) -> tuple[Any, ...]:
        """Return a deterministic descriptor for a Pandas ExtensionDtype value.

        Only documented semantic attributes are included. In particular, StringDtype
        storage and its missing-value sentinel are explicit, so Python- and
        Arrow-backed string dtypes (and different NA policies) remain distinguishable.
        No repr(), pickle or implementation-state traversal is used.
        """
        name = getattr(dtype, "name", None)
        kind = getattr(dtype, "kind", None)
        details: list[tuple[str, Any]] = []

        for attribute in (
            "storage",
            "na_value",
            "type",
            "itemsize",
            "numpy_dtype",
            "pyarrow_dtype",
            "categories",
            "ordered",
            "subtype",
            "fill_value",
            "unit",
            "closed",
        ):
            if attribute == "categories" and not include_categories:
                continue
            try:
                value = getattr(dtype, attribute)
            except (AttributeError, ImportError, NotImplementedError, ValueError):
                continue
            if attribute == "categories" and include_categories:
                value = (
                    cls.type_name(value),
                    str(value.dtype),
                    tuple(value),
                )
            elif attribute == "type" and isinstance(value, type):
                value = cls.type_name(value)
            details.append((attribute, value))

        return (
            "pandas-extension-dtype-v1",
            cls.type_name(dtype),
            name,
            kind,
            tuple(details),
        )

    @classmethod
    def arrow_metadata(
        cls, metadata: Any, *, normalize_pandas: bool = False
    ) -> tuple[tuple[bytes, bytes], ...]:
        """Sort Arrow metadata and remove generated Pandas/PyArrow versions."""
        if not metadata:
            return ()
        normalized: list[tuple[bytes, bytes]] = []
        for key, value in metadata.items():
            if not isinstance(key, bytes) or not isinstance(value, bytes):
                raise UnsupportedTypeError(
                    "Arrow metadata must contain byte keys and values"
                )
            if normalize_pandas and key == b"pandas":
                value = cls.pandas_arrow_metadata(value)
                if value is None:
                    continue
            normalized.append((key, value))
        return tuple(sorted(normalized, key=lambda item: item[0]))

    @staticmethod
    def pandas_arrow_metadata(value: bytes) -> bytes | None:
        """Canonicalize generated Pandas metadata while retaining logical details."""
        try:
            metadata = json.loads(value)
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise UnsupportedTypeError("Invalid Arrow Pandas schema metadata") from exc
        if not isinstance(metadata, dict):
            raise UnsupportedTypeError("Arrow Pandas schema metadata must be an object")

        metadata.pop("pandas_version", None)
        creator = metadata.get("creator")
        if isinstance(creator, dict) and creator.get("library") == "pyarrow":
            metadata.pop("creator", None)
        if not metadata:
            return None
        try:
            return json.dumps(
                metadata,
                ensure_ascii=False,
                allow_nan=False,
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        except (TypeError, ValueError) as exc:
            raise UnsupportedTypeError("Non-canonical Arrow Pandas metadata") from exc

    @classmethod
    def arrow_field(cls, value: Any) -> tuple[Any, ...]:
        return (
            "arrow-field-v1",
            value.name,
            bool(value.nullable),
            cls.arrow_type(value.type),
            cls.arrow_metadata(value.metadata),
        )

    @classmethod
    def arrow_schema(cls, value: Any) -> tuple[Any, ...]:
        return (
            "arrow-schema-v1",
            tuple(cls.arrow_field(field) for field in value),
            cls.arrow_metadata(value.metadata, normalize_pandas=True),
        )

    @staticmethod
    def is_arrow_interval(value: Any) -> bool:
        predicate = getattr(pa.types, "is_interval", None)
        if predicate is not None and predicate(value):
            return True
        return type(value).__name__ in {
            "MonthIntervalType",
            "YearMonthIntervalType",
            "DayTimeIntervalType",
            "MonthDayNanoIntervalType",
        }

    @staticmethod
    def arrow_interval_unit(value: Any) -> str:
        """Return a stable logical Arrow interval unit across PyArrow releases."""
        unit = getattr(value, "unit", None)
        if unit in {"year_month", "day_time", "month_day_nano"}:
            return unit

        # Some PyArrow releases expose these DataTypes through a shared Python
        # extension class and report unit=None. Compare against the public type
        # constructors before relying on implementation-specific class names.
        for factory_name, expected in (
            ("month_interval", "year_month"),
            ("day_time_interval", "day_time"),
            ("month_day_nano_interval", "month_day_nano"),
        ):
            factory = getattr(pa, factory_name, None)
            if callable(factory):
                try:
                    if value == factory():
                        return expected
                except (TypeError, ValueError, NotImplementedError):
                    pass

        type_name = type(value).__name__
        known_names = {
            "MonthIntervalType": "year_month",
            "YearMonthIntervalType": "year_month",
            "DayTimeIntervalType": "day_time",
            "MonthDayNanoIntervalType": "month_day_nano",
        }
        if type_name in known_names:
            return known_names[type_name]

        # String forms are public and have remained stable for these Arrow
        # logical types even where the Python wrapper class name is generic.
        rendered = str(value).lower()
        for marker, expected in (
            ("month_day_nano_interval", "month_day_nano"),
            ("day_time_interval", "day_time"),
            ("month_interval", "year_month"),
            ("year_month_interval", "year_month"),
        ):
            if marker in rendered:
                return expected

        return str(unit)

    @classmethod
    def arrow_type(cls, value: Any) -> tuple[Any, ...]:
        """Describe an Arrow type using its native form and logical child fields."""
        fields = tuple(
            cls.arrow_field(value.field(index)) for index in range(value.num_fields)
        )
        details: tuple[Any, ...] = ()
        types = pa.types

        if types.is_dictionary(value):
            details = ("dictionary", bool(value.ordered))
        elif types.is_map(value):
            details = ("map", bool(value.keys_sorted))
        elif types.is_union(value):
            details = ("union", value.mode, tuple(value.type_codes))
        elif isinstance(value, pa.ExtensionType):
            serialized = value.__arrow_ext_serialize__()
            if not isinstance(serialized, bytes):
                raise UnsupportedTypeError("Arrow extension metadata must be bytes")
            details = (
                "extension",
                value.extension_name,
                cls.arrow_type(value.storage_type),
                serialized,
            )
            return ("arrow-type-v2", "extension", fields, details)

        return ("arrow-type-v2", str(value), fields, details)

    @staticmethod
    def classify_collection(value: Any) -> tuple[str | None, Any]:
        """Return canonical family/detail for homogeneous scalar collections.

        Pandas is the sole inference implementation. NumPy arrays with native dtypes
        use their declared dtype. Integer enums are detected across the complete
        collection so classification cannot depend on iteration order.
        """

        if isinstance(value, np.ndarray) and value.dtype.kind != "O":
            family = {
                "i": "numeric",
                "u": "numeric",
                "f": "numeric",
                "b": "boolean",
                "c": "complex",
                "U": "string",
                "S": "bytes",
                "M": "datetime",
                "m": "duration",
            }.get(value.dtype.kind)
            return family, ("numpy-dtype", value.dtype.str)

        candidate = list(value) if isinstance(value, AbstractSet) else value
        inferred_values = (
            np.asarray(candidate)
            if not isinstance(candidate, (list, tuple))
            else candidate
        )
        try:
            inferred = pd.api.types.infer_dtype(inferred_values, skipna=True)
        except (TypeError, ValueError):
            return None, ("inference-failed",)

        family = {
            "integer": "numeric",
            "floating": "numeric",
            "boolean": "boolean",
            "string": "string",
            "unicode": "string",
            "bytes": "bytes",
            "complex": "complex",
            "date": "date",
            "datetime": "datetime",
            "datetime64": "datetime",
            "timedelta": "duration",
            "timedelta64": "duration",
            "decimal": "decimal",
            "time": "time",
        }.get(inferred)

        detail = ("inferred-family", inferred)
        if family == "numeric":
            scalar_types = set(map(type, candidate))
            if any(issubclass(scalar_type, Enum) for scalar_type in scalar_types):
                return None, (*detail, "contains-enum")
        return family, detail

    @classmethod
    def enter(cls, active: set[int], value: Any) -> None:
        identity = id(value)
        if identity in active:
            raise CyclicObjectError(f"Cycle detected in {cls.type_name(value)}")
        active.add(identity)

    @staticmethod
    def leave(active: set[int], value: Any) -> None:
        active.remove(id(value))

    @classmethod
    @contextmanager
    def tracking(cls, active: set[int], value: Any) -> Iterator[None]:
        """Track an object during recursive traversal and always release it."""
        cls.enter(active, value)
        try:
            yield
        finally:
            cls.leave(active, value)

    @classmethod
    def object_state(
        cls,
        value: Any,
    ) -> tuple[dict[str, Any] | None, list[tuple[str, str, str]]]:
        try:
            state = object.__getattribute__(value, "__dict__")
        except AttributeError:
            state = None
        return state, cls.slots(type(value))

    @classmethod
    def dataclass_value(cls, value: Any, field: Any) -> Any:
        """Return a declared field value or UNSET without custom getters."""
        try:
            return object.__getattribute__(value, field.name)
        except AttributeError:
            return cls.UNSET

    @classmethod
    def slot_values(
        cls, value: Any, slots: Iterable[tuple[str, str, str]]
    ) -> Iterator[tuple[str, str, Any]]:
        """Yield slot values after the caller has entered cycle tracking."""
        for owner, name, storage in slots:
            try:
                item = object.__getattribute__(value, storage)
            except AttributeError:
                item = cls.UNSET
            yield owner, name, item

    @staticmethod
    def ordered_mapping_entries(
        entries: Iterable[tuple[bytes, Any, Any]],
        *,
        value_token: Callable[[Any], bytes],
    ) -> list[tuple[Any, Any]]:
        """Order pre-tokenized entries, resolving key-token collisions."""
        ordered = sorted(entries, key=lambda entry: entry[0])
        start = 0
        while start < len(ordered):
            end = start + 1
            while end < len(ordered) and ordered[end][0] == ordered[start][0]:
                end += 1
            if end - start > 1:
                ordered[start:end] = sorted(
                    ordered[start:end],
                    key=lambda entry: value_token(entry[2]),
                )
            start = end
        return [(key, item) for _, key, item in ordered]

    @classmethod
    def slots(cls, value_type: type[Any]) -> list[tuple[str, str, str]]:
        result: list[tuple[str, str, str]] = []
        for owner in reversed(value_type.__mro__):
            names = owner.__dict__.get("__slots__", ())
            for name in (names,) if isinstance(names, str) else names:
                if name in {"__dict__", "__weakref__"}:
                    continue
                storage = cls.slot_name(owner, name)
                if storage in owner.__dict__:
                    result.append((cls.type_name(owner), name, storage))
        return result

    @staticmethod
    def slot_name(owner: type[Any], name: str) -> str:
        if name.startswith("__") and not name.endswith("__"):
            return f"_{owner.__name__.lstrip('_')}{name}"
        return name

    @classmethod
    def order_token(
        cls,
        value: Any,
        config: HasherConfig,
        active: set[int],
        encoder: CanonicalEncoder | None = None,
    ) -> bytes:
        """Return a deterministic sort key for unordered container members."""
        if value is None:
            return b"n"
        if isinstance(value, Enum):
            return cls.key_part(b"e", f"{cls.type_name(value)}:{value.name}".encode())
        if isinstance(value, bool):
            return b"b1" if value else b"b0"
        if isinstance(value, int):
            return cls.key_part(b"i", str(value).encode())
        if isinstance(value, float):
            return cls.key_part(b"f", cls.float_bytes(value))
        if isinstance(value, str):
            return cls.key_part(b"s", value.encode())
        if isinstance(value, bytes):
            return cls.key_part(b"y", value)
        if isinstance(value, uuid.UUID):
            return cls.key_part(b"u", value.bytes)
        if isinstance(value, decimal.Decimal):
            sign, digits, exponent = value.as_tuple()
            return cls.key_sequence(
                b"d", [str(sign).encode(), bytes(digits), str(exponent).encode()]
            )
        if isinstance(value, (datetime, dt_time)):
            return cls.key_sequence(
                b"z" if isinstance(value, datetime) else b"t",
                [
                    value.isoformat().encode(),
                    cls.order_token(cls.timezone(value), config, active, encoder),
                    str(value.fold).encode(),
                ],
            )
        if isinstance(value, timedelta):
            return cls.key_part(
                b"l",
                struct.pack(">qII", value.days, value.seconds, value.microseconds),
            )
        if isinstance(value, date):
            return cls.key_part(b"a", value.isoformat().encode())
        if isinstance(value, tuple):
            with cls.tracking(active, value):
                parts = [cls.type_name(value).encode()]
                parts.extend(
                    cls.order_token(item, config, active, encoder) for item in value
                )
            return cls.key_sequence(b"q", parts)
        if isinstance(value, frozenset):
            with cls.tracking(active, value):
                parts = [cls.type_name(value).encode()]
                parts.extend(
                    sorted(
                        cls.order_token(item, config, active, encoder) for item in value
                    )
                )
            return cls.key_sequence(b"r", parts)

        encoder = encoder or CanonicalEncoder(config)
        return cls.key_part(b"h", encoder.digest(value, active=active))

    @staticmethod
    def type_name(value: Any) -> str:
        cls = value if isinstance(value, type) else type(value)
        return f"{cls.__module__}.{cls.__qualname__}"

    @classmethod
    def float_bytes(cls, value: float) -> bytes:
        if math.isnan(value):
            return cls.CANONICAL_NAN
        return struct.pack(">d", value)

    @classmethod
    def timezone(cls, value: datetime | dt_time) -> Any:
        zone = value.tzinfo
        if zone is None:
            return None
        key = getattr(zone, "key", None) or getattr(zone, "zone", None)
        offset = value.utcoffset()
        if key is not None:
            return ("named-timezone", key, offset)
        return ("fixed-timezone", cls.type_name(zone), offset)

    @staticmethod
    def key_part(tag: bytes, payload: bytes) -> bytes:
        return tag + struct.pack(">Q", len(payload)) + payload

    @staticmethod
    def key_sequence(tag: bytes, parts: list[bytes]) -> bytes:
        return (
            tag
            + struct.pack(">Q", len(parts))
            + b"".join(struct.pack(">Q", len(part)) + part for part in parts)
        )
