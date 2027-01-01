"""
Deterministic content and structural-schema fingerprints for Python objects.

`ObjectHasher.hash(value)` supports two deliberately separate contracts:

- `content` fingerprints supported values and their canonical logical content.
- `schema` fingerprints structure and type metadata under its documented rules.

# Determinism and compatibility contract

## Core guarantee

For the same supported input representation, the same fingerprint strategy and the
same dependency semantics, the hasher emits the same identifier independently of
process hash randomization, execution chunk sizes, write-buffer size and BLAKE3 thread
selection.

The engine does not inject the AID Object Hasher release version, Python version,
operating-system version, CPU architecture, NumPy version, Pandas version or PyArrow
version as standalone fingerprint inputs.

This is not a promise that every object from every Python library has a universal,
backend-independent meaning. The exact equivalences below define what is normalized;
other representation differences remain part of the input contract.

## Fingerprint formats versus package versions

`content` and `schema` are fingerprint-format identifiers. They change when the
canonical encoding contract changes. The package release version is separate and is
never included in the BLAKE3 input.

Execution settings (`chunk_bytes`, `write_buffer_bytes` and
`blake3_max_threads`) affect how bytes are processed, not which bytes represent the
input. Regression tests exercise their digest invariance.

## Deliberate wrapper and schema equivalences

A one-column Arrow `Table` or `RecordBatch` shares content identity with its extracted
column. For this content equivalence, the table wrapper and its field name, nullability
and field metadata are not content inputs. The schema strategy retains the table and
field descriptors. Arrow scalars are explicitly tagged and remain distinct from
one-element arrays in both strategies.

Python `float` scalar NaNs are canonicalized. NumPy floating scalars follow the NumPy
scalar encoder, while NumPy and Arrow floating arrays preserve native NaN payload bits
as content. These are deliberate representation-aware rules, not dependency-version
inputs.

Schema fingerprints describe supported structure and declared type information, not
all value-level parameters. In particular, a Python `range` and Pandas `RangeIndex`
retain their type and length but not their start/stop/step values; Enum schema identity
retains the qualified Enum type but not the selected member; and PathLike schema identity
retains the concrete path type but not its path string. Content fingerprints do retain
those values. The `complete-structural-recursion-v1` marker refers to complete traversal
of the supported structural representation, not to inclusion of every content value.

## NumPy

NumPy dtype descriptors preserve semantic information such as kind, numeric
precision, temporal unit, field names/types/titles, subarray dimensions and
caller-supplied dtype metadata.

Byte order, structured field offsets, aggregate alignment and padding are excluded.
Content values are emitted in canonical little-endian C order. Native array NaN
payload bits are preserved as content; signed zero remains distinct. Python scalar
NaNs retain their canonical scalar representation. Extended-precision values are
encoded from exact integer ratios rather than platform-specific padding bytes. Masked
values are excluded from value identity while the mask and fill value remain represented.

NumPy itself may evolve dtype interpretation or public conversion semantics. Such a
change can legitimately alter fingerprints; pin NumPy when cross-environment
reproducibility is required.

## Pandas

DataFrame columns use Pandas' `_iter_column_arrays()` path to avoid per-column Series
construction. This is an internal Pandas API retained for throughput. DataFrame object
columns, object-backed Series and NumPy object-array columns share the same object-column
encoder. Object-dtype NumPy arrays are traversed by their final-axis columns.

Explicitly typed native NumPy, Pandas and Arrow inputs retain their declared dtype
semantics. The content hasher does not apply the object-column inference policy to a
native `float64`, `int64`, temporal or other explicitly typed column. Unchanged explicitly
typed data therefore retains a stable fingerprint under the same dependency semantics.

Object-backed data is treated differently: `object` describes a storage container, not
a reliable logical dtype. Database connectors, extraction frameworks and transport
conversions frequently place otherwise homogeneous values into object columns. For
supported all-valid primitive object columns, the content encoder delegates common-type
inference and conversion to PyArrow, then hashes the resulting canonical logical values
through the existing primitive/string encoders. In particular, mixed Python integer and
float values in one object column may be promoted to Arrow `double` / `float64`. Thus
`1` and `1.0` can have identical column content within such an object column. This is an
intentional data-content normalization: object-column scalar class identity is not
preserved for inferred primitive numeric columns.

Null-bearing or unsupported object columns continue through the established
missing-aware or recursive fallback paths. PyArrow's inference and conversion rules are
part of the object-column contract; an upgrade can change inferred types or resulting
fingerprints. Pin PyArrow and validate known fingerprints when reproducibility across
environments or dependency upgrades is required.

Homogeneous naive Pandas Timestamp and Python datetime columns with one common resolution,
no timezone and `fold=0` are converted to native datetime64 buffers and streamed in bulk.
Timezone-aware, mixed-type or otherwise unsupported datetime columns retain recursive
per-element encoding. This accelerates `DataFrame.to_numpy()` results that use
`dtype=object` without treating object-array memory addresses as data. A Pandas upgrade
that changes or removes `_iter_column_arrays()` may require a compatibility update;
supported upgrades must run the regression and performance suite before deployment.

An object-dtype array stores references to Python objects rather than native numeric
buffers. The implementation never hashes object pointers. The object path avoids
per-cell recursive dispatch when Arrow can infer a supported primitive representation,
but it cannot be assumed to match native typed-buffer throughput after a conversion has
discarded the original dtype information. Use
`benchmarks/benchmark_dataframe_numpy_parity.py` on the target machine; it times hashing
separately from DataFrame construction and conversion.

## Apache Arrow

Arrow IPC serialization is not used as the fingerprint byte representation. The
content strategy describes the Arrow schema and encodes logical column values.

- Primitive numeric and temporal arrays use bounded buffer reads with the logical
  offset applied. Validity is emitted as a separate stream before values. Null-owned
  primitive payload bytes are replaced with a canonical zero value. Non-null floating
  NaN payload bits are preserved as content.
- Boolean values are materialized through Arrow's logical conversion, so unused bits
  and values beneath null slots do not affect the fingerprint.
- UTF-8 and binary arrays use validity, normalized offsets and data buffers. Null-owned
  bytes are excluded. Slices are rebased; chunk boundaries are not fingerprint inputs.
  Multi-chunk variable-width arrays currently use `combine_chunks()` to obtain one
  contiguous offset/data view. This can allocate a combined copy for large columns; it
  is a deliberate fast-path trade-off and should be benchmarked for very large strings.
- Interval arrays use their documented fixed-width layouts with null slots normalized.
- Nested and uncommon types use `to_pylist()` as a correctness-first logical fallback.
  This path can allocate Python objects and is slower than primitive/string paths.
- Unordered dictionary arrays are fingerprinted by decoded values, independent of
  dictionary storage order, index width and unused dictionary entries. Their Arrow
  dictionary representation remains type-distinguishable from a plain Array. Chunk-local
  dictionaries are decoded independently before their values are consumed. Ordered
  dictionaries retain their ordered domain; ordered chunks must share the same domain.
- A one-column Table/RecordBatch and its extracted column share the content identity.
  Table/RecordBatch wrappers with the same multi-column schema and rows share identity.

Arrow data types use PyArrow's public type description plus recursive field descriptors
and explicit semantic flags. PyArrow may evolve its type descriptions or conversion
semantics. Such backend changes can change fingerprints; pin PyArrow when cross-version
reproducibility is required.

The reserved root `b"pandas"` schema metadata is parsed and canonicalized. Generated
`pandas_version` and the PyArrow `creator` version record are removed. Logical Pandas
metadata (column descriptors, index descriptors, categorical details and timezone
information) is retained. Other Arrow schema and field metadata are retained and sorted
by key. User-supplied metadata is therefore part of the fingerprint and may itself
contain version strings or other volatile values.

Arrow extension types use their declared extension name, storage type and
`__arrow_ext_serialize__()` bytes. Extension authors are responsible for making that
metadata deterministic.

## Timezones and temporal values

Content fingerprints for aware Python datetimes include their wall-clock ISO value,
fold, named timezone key (when available) and resolved UTC offset. A timezone database
upgrade that changes the resolved offset can therefore change the content fingerprint.
This preserves the represented instant as well as the zone identity. Schema fingerprints
record the named zone key without resolving its current offset.

Pandas timezone-aware arrays use their stored integer UTC ticks and dtype/timezone
representation. Period frequency is retained. Dependency and timezone-database updates
should be treated as compatibility events and tested before deployment.

## Python objects, annotations and paths

Mappings and sets use deterministic ordering; Python's randomized `hash()` values are
not written to the digest. Sequences preserve their order and concrete container type.
Custom classes include their qualified type name and inspected state. Moving or
renaming a class can change its fingerprint. Python functions, methods and built-in
routines are not treated as ordinary state-bearing objects: their behavior cannot be
reconstructed from `__dict__`, annotations, defaults or closures, so they require an
explicit strategy hook. Callable instances remain supported through their inspectable
instance state.

Content hashing routes scalar subclasses (`int`, `float`, `complex` and `str`)
through the corresponding built-in scalar encoder; it does not add the subclass type
or instance attributes. With inherited built-in conversion behavior, their content hash
matches the equivalent base scalar. Schema hashing retains the concrete scalar type.
`Enum` members follow their separate enum rules.

Annotations are encoded structurally. Opaque annotation metadata that has no supported
deterministic representation is rejected instead of falling back to `str()` or `repr()`.

Path-like objects include their concrete type and `os.fspath()` value. Generic buffer
objects include their concrete type, PEP 3118 format/shape and raw bytes. These are
representation-aware contracts: platform-specific path classes or native-endian buffer
formats can differ across operating systems/architectures. Use normalized strings or
explicitly canonical byte representations when cross-platform identity is required.

Custom `__aig_signature__()` and `__aig_schema__()` hooks are caller code. Their return
values must be deterministic and must not depend on clocks, randomness, process state
or external mutable resources. Objects must not be mutated concurrently while being
hashed.

## Supported dependency baseline

The package requires Python 3.12+, NumPy 2.0+, Pandas 3.0+ and PyArrow 18.0+.
The PyArrow floor is intentional: it provides the supported NumPy 2 runtime and
Python 3.13 wheel baseline while retaining Python 3.12 support. A dependency upgrade
can change native dtype, inference, conversion or type-description semantics; such
changes are compatibility events, not package-version inputs to the digest.

## Upgrade policy

A dependency upgrade is not guaranteed to preserve fingerprints. It must be treated as
a data-identity compatibility change and validated against representative fixtures.
For long-lived identifiers, pin Python, NumPy, Pandas, PyArrow and AID Object Hasher
versions together, and retain known reference fingerprints for critical datasets.
"""

from ...deps.types import Any, Literal
from .canonical import HasherConfig
from .content import ContentStrategy
from .schema import SchemaStrategy


class ObjectHasher:
    """Deterministic fingerprinting for Python values, under one of two contracts.

    ``hash(value)`` returns a BLAKE3 hex fingerprint. The strategy selects the
    contract; the two strategies are deliberately not interchangeable:

    - ``"content"`` (default) fingerprints the canonical logical content of a
      value. Explicitly typed NumPy, Pandas and Arrow inputs retain their
      declared dtype semantics. Object-backed (``object`` dtype) columns are
      treated as weakly typed input: supported all-valid primitive values are
      normalized via PyArrow type inference, so a mixed Python ``int``/``float``
      column may become ``float64`` and ``1`` and ``1.0`` can share a fingerprint.
      Null-bearing or unsupported object columns fall back to missing-aware or
      recursive encoders. Native array NaN payload bits and signed zeros are
      preserved as content; Python ``float`` scalar NaNs are canonicalized.

    - ``"schema"`` fingerprints structure and type metadata only: dimensions,
      field/column names, dtypes, nullability, categorical domains, index
      structure and caller-supplied metadata. Value-level parameters that the
      contract explicitly omits (e.g. ``range`` start/stop/step, a selected
      ``Enum`` member) do not affect the fingerprint.

    Both strategies traverse the same supported Python, NumPy, Pandas and Arrow
    surface, including dataclasses, inspectable ``__dict__``/``__slots__``
    objects and deterministic container ordering. Routines and opaque custom
    objects require an explicit hook -- ``__aig_signature__()`` for content,
    ``__aig_schema__()`` for schema -- and are rejected otherwise. Cycles raise
    :class:`CyclicObjectError`; unsupported values raise
    :class:`UnsupportedTypeError`.

    The hasher is immutable after construction: ``strategy`` and ``config``
    cannot be reassigned, and ``__hash__`` is disabled. Fingerprints are
    independent of process hash randomization, chunk sizes and BLAKE3 thread
    selection, and embed no package or runtime version identifiers. They are
    not guaranteed stable across dependency upgrades, which can change dtype,
    inference or type-description semantics -- pin Python, NumPy, Pandas and
    PyArrow together when long-lived identifiers are required.

    Parameters
    ----------
    strategy : Literal["content", "schema"]
        Which contract ``hash`` applies. Defaults to ``"content"``.
    config : HasherConfig
        ``include_index``, ``chunk_bytes`` (at least 4096),
        ``write_buffer_bytes`` (at least 0) and ``blake3_max_threads``
        (a positive integer or ``"auto"``). Execution settings affect only
        how bytes are processed, never which bytes are hashed.
    """

    __hash__ = None
    __slots__ = ("strategy", "config", "_sealed")

    def __init__(
        self,
        strategy: Literal["content", "schema"] = "content",
        config: HasherConfig = HasherConfig(),
    ) -> None:
        self._verify(strategy, config)
        self.strategy = strategy
        self.config = config
        self._sealed = True

    def __setattr__(self, name: str, value: Any) -> None:
        if getattr(self, "_sealed", False):
            raise AttributeError("ObjectHasher configuration is immutable")
        object.__setattr__(self, name, value)

    def __delattr__(self, name: str) -> None:
        if getattr(self, "_sealed", False):
            raise AttributeError("ObjectHasher configuration is immutable")
        object.__delattr__(self, name)

    def hash(self, value: Any) -> str:
        """Return a deterministic content or schema fingerprint for ``value``.

        For content hashing, explicitly typed columns retain their declared dtype.
        Object-backed columns use best-effort Arrow inference for supported
        all-valid primitive values; mixed integer/float values may be promoted
        to float64 so equivalent numeric content can share a fingerprint.
        """
        if self.strategy == "content":
            return ContentStrategy(self.config).hash(value)
        return SchemaStrategy(self.config).hash(value)

    @staticmethod
    def get(value: Any) -> str:
        """
        Helper to provide default aig object hash signature.
        Return a deterministic content fingerprint for ``value``.
        """
        return ContentStrategy(
            HasherConfig(
                include_index=True,
                chunk_bytes=4 * 1024 * 1024,
                blake3_max_threads="auto",
                write_buffer_bytes=0,
            )
        ).hash(value)

    @staticmethod
    def _verify(strategy: str, config: HasherConfig) -> None:
        if not isinstance(config, HasherConfig):
            raise TypeError("config must be a HasherConfig instance")
        if config.chunk_bytes < 4_096:
            raise ValueError("chunk_bytes must be an integer >= 4096")
        if (
            config.blake3_max_threads != "auto"
            and type(config.blake3_max_threads) is not int
        ):
            raise TypeError("blake3_max_threads must be a positive int or 'auto'")
        if type(config.blake3_max_threads) is int and config.blake3_max_threads < 1:
            raise ValueError("blake3_max_threads must be a positive int or 'auto'")
        if config.write_buffer_bytes < 0:
            raise ValueError("write_buffer_bytes must be a non-negative integer")
        if strategy not in ("content", "schema"):
            raise ValueError("strategy must be 'content' or 'schema'")
