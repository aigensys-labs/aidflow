"""
Input-hash lineage: provenance snapshots of worker-model data inputs
across a project.

`ProjectInputsHashRegistry` stores, per project signature and model, the
content fingerprint of each input field plus its registration timestamp.
This module turns those stored hashes into a single, immutable lineage
record for a fitted model: the sequence of input hashes for every model
fitted up to and including the current one, in pipeline order.

Construction registers the model's data inputs; `create()` snapshots
the lineage. The snapshot is a frozen `DotDict` keyed by model id,
so a lineage captured at one step cannot be altered by later fits,
and `inputs_hash` / `inputs_lineage` on the model read from the same
snapshot.
"""

from ..parameters import AIGMODELS
from ..registry import ProjectInputsHashRegistry
from ..factory import DotDict, Dataclass
from ..hashing import ObjectHasher


@Dataclass.base
class InputsHash:
    """
    Input-hash record for a single model under one project signature.

    Attributes
    ----------
    fingerprint : str
        Aggregated content fingerprint of the model's data input field
        fingerprints (``aig-object-hash:content-idx1:blake3:...``).
    timestamp : str
        ISO 8601 UTC timestamp of registration (``...Z``).
    fields : dict[str, str]
        Per-field content fingerprints, keyed by `ModelInput` field name.
    """

    fingerprint: str
    timestamp: str
    fields: dict[str, str]


class ModelInputHashLineage:
    """
    Registers the given model's inputs in `ProjectInputsHashRegistry`
    and builds a hash lineage snapshot up to and including current model.

    Parameters
    ----------
    processor_instance : ProcessorBase
        ProcessorBase instance of model under inputs hashing.
    inputs : ModelInput
        The resolved inputs of `model` (as passed to the fit).
    """

    def __init__(self, processor_instance: type, inputs: type):
        self._set_ids(processor_instance)
        self._register(processor_instance, inputs)
        self.lineage = DotDict()

    def _set_ids(self, processor_instance: type):
        from ..base import ProcessorBase

        ins: ProcessorBase = processor_instance
        self.project_signature = ins.setup.project_signature
        self.model = ins.MODEL

    @staticmethod
    def _hash_fields(inputs: type) -> dict[str, str]:
        from ..base import ModelConfigOverrides

        cfg = Dataclass.get_names(ModelConfigOverrides)
        names = [x for x in Dataclass.get_names(inputs) if x not in cfg]

        hash = {}
        for x in names:
            hash[x] = ObjectHasher.get(inputs[x])
        return hash

    def _register(self, processor_instance: type, inputs: type) -> None:
        hash = self._hash_fields(inputs)
        ProjectInputsHashRegistry.register(processor_instance, hash)

    def _get_reg(self, model: str, kind: str) -> dict | str | None:
        ar = (self.project_signature, model)
        if kind == "hash":
            return ProjectInputsHashRegistry.get_hash(*ar)
        return ProjectInputsHashRegistry.get_timestamp(*ar)

    @staticmethod
    def _get_fingerprint(hash: dict[str, str]) -> str:
        return ObjectHasher.get(hash)

    def create(self):
        """
        Snapshot the lineage up to and including `model`.

        Walks `AIGMODELS` in order, collects a `InputHash` per
        registered model, and freezes the resulting `DotDict`.
        """
        for m in AIGMODELS:
            hash = self._get_reg(m, "hash")
            if not hash:
                continue
            self.lineage[m] = InputsHash(
                fingerprint=self._get_fingerprint(hash),
                timestamp=self._get_reg(m, "time"),
                fields=hash,
            )
            if self.model == m:
                self.lineage.freeze()
                break
        return self

    def get_lineage(self, model: str = None) -> DotDict | InputsHash | None:
        """
        Return the frozen lineage, or one model's record.

        Parameters
        ----------
        model : str | None, default=None
            Model id to look up. When `None`, the whole frozen
            `DotDict` is returned; when given, the `ModelInputHash`
            for that model, or `None` if it was not part of the
            snapshot.
        """
        if model is None:
            return self.lineage
        return self.lineage.get(model)
