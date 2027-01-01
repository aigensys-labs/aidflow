"""
Deterministic content and structural-schema fingerprints for Python objects.

`ObjectHasher.hash(value)` - strategy = `content`:
 - fingerprints supported values and their canonical logical content.

Content hashing is complete: supported values are not sampled, summarized or
statistically profiled. Sequence order and concrete container types are preserved;
mappings and sets use deterministic ordering. Nulls remain distinct from empty
strings and other concrete values.

NumPy arrays are streamed in logical C order. Byte order and structured padding are
not fingerprint inputs; meaningful dtype precision, temporal units, field structure
and caller-supplied dtype metadata are retained. Native array NaN payload bits are
preserved as content; Python scalar NaNs use the scalar canonical representation.
Object-dtype NumPy arrays, Pandas object columns and object-backed Series are treated as
weakly typed inputs, which commonly arise from database connectors, extraction frameworks
and transport conversions. For supported all-valid primitive columns, PyArrow infers a
common physical type and the hasher bulk-encodes its native buffers. A mixed Python
integer/float object column can therefore be normalized to `float64`; values such as `1`
and `1.0` may share the same content fingerprint within that object column. This
intentionally prioritizes practical numeric content and throughput over preserving each
scalar's original Python numeric class in an object-backed column.

Explicitly typed native NumPy, Pandas and Arrow columns do not use this object-column
inference and retain their declared dtype semantics. Null-bearing or unsupported
object-backed columns use the established missing-aware or recursive fallback paths.
PyArrow inference semantics are part of the compatibility contract, so pin PyArrow when
long-lived identifiers must remain reproducible.

Homogeneous naive Pandas Timestamp and Python datetime columns with one resolution use a
lossless datetime64 bulk path; timezone-aware, mixed-type and other special datetime
columns retain scalar encoding. Pandas ExtensionDtype values are explicitly represented
by stable semantic metadata, including string storage and missing-value policy.

Pandas DataFrames are traversed through their column-array iterator to avoid building
an intermediate Series for every column. Homogeneous object-dtype columns use the same
bulk column encoder as NumPy object arrays; object-backed Series use that encoder too.
Index participation is controlled by `include_index`. DataFrame/Series attributes remain
part of the content contract.

Container identity is retained: a DataFrame fingerprint includes its index, column
labels and attributes, while an ndarray fingerprint includes its dtype and shape. The
same logical values wrapped in different containers therefore need not have identical
full fingerprints, but they must not fall through to a slower per-cell implementation
when a shared homogeneous column encoder is available.

Arrow tables are encoded from their schema and logical columns, not from IPC writer
bytes. Primitive arrays use bounded buffer processing; UTF-8/binary arrays use
validity, offsets and data buffers directly; intervals have a canonical physical
encoding; nested and uncommon types use Arrow's logical-value conversion. Null-owned
buffer contents are excluded. Chunk boundaries do not define content identity.
"""

from ...deps.types import Any
from .canonical import (
    CanonicalEncoder,
    HasherConfig,
)


class ContentStrategy:
    """Content fingerprint strategy: canonical logical content, fully traversed.

    Delegates encoding to a shared :class:`CanonicalEncoder` and returns the
    fingerprint as ``aig-object-hash:content-idx{0|1}:blake3:<hex>``. The
    ``idx`` marker encodes whether ``HasherConfig.include_index`` was set, so
    fingerprints computed under the two settings cannot collide.

    The contract is complete: supported values are never sampled, summarized
    or statistically profiled. Sequence order and concrete container types
    are preserved; mappings and sets use deterministic ordering; nulls remain
    distinct from empty strings and other concrete values. Container identity
    is retained: a DataFrame fingerprint includes its index, column labels
    and attributes, while an ndarray fingerprint includes its dtype and
    shape, so identical logical values in different containers need not
    share a fingerprint.

    NumPy arrays are streamed in logical C order. Byte order and structured
    padding are not fingerprint inputs; dtype precision, temporal units,
    field structure and caller-supplied dtype metadata are retained. Native
    array NaN payload bits and signed zeros are preserved; Python ``float``
    scalar NaNs use the canonical scalar representation. NumPy, Pandas and
    Arrow inputs with declared dtypes retain those dtype semantics.

    Object-dtype NumPy arrays, Pandas object columns and object-backed
    Series are treated as weakly typed input. For supported all-valid
    primitive columns, PyArrow infers a common physical type and the column
    is bulk-encoded from native buffers: a mixed Python ``int``/``float``
    column may normalize to ``float64``, so ``1`` and ``1.0`` can share a
    fingerprint. Null-bearing or unsupported columns use missing-aware or
    recursive fallbacks. Arrow one-column ``Table``/``RecordBatch`` values
    share content identity with their extracted column; field name,
    nullability and metadata are not content inputs.

    Unsupported values raise :class:`UnsupportedTypeError`; cycles raise
    :class:`CyclicObjectError`. Routines and opaque custom objects require
    a deterministic ``__aig_signature__()`` hook.

    Parameters
    ----------
    config : HasherConfig
        ``include_index``, ``chunk_bytes`` (at least 4096),
        ``write_buffer_bytes`` (at least 0) and ``blake3_max_threads``
        (a positive integer or ``"auto"``). Execution settings affect only
        how bytes are processed, never which bytes are hashed.
    """

    __slots__ = ("encoder",)

    def __init__(self, config: HasherConfig = HasherConfig()) -> None:
        self.encoder = CanonicalEncoder(config)

    def hash(self, value: Any) -> str:
        """Return the content fingerprint for ``value``."""
        digest = self.encoder.digest(value).hex()
        include_index = self.encoder.config.include_index
        return (
            f"aig-object-hash:content"
            f"-idx{int(bool(include_index))}:"
            f"blake3:{digest}"
        )
