"""
Deterministic content and structural-schema fingerprints for Python objects.

`ObjectHasher.hash(value)` supports two deliberately separate contracts:

- `content` fingerprints supported values and their canonical logical content.
- `schema` fingerprints structure and type metadata under its documented rules.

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

from .hasher import ObjectHasher
