"""
Project Provenance Tracking: Through `ProjectModelRegistry`, the system maintains
a mapping of fitted models tied to specific project signatures, preventing
cross-project state contamination and ensuring absolute auditability.
"""

from ...deps.common import weakref, threading
from ...deps.types import Literal
from ...utils.builtins import Misc
from ..parameters import Parameters
from .verify import _Verify


class ProjectRegistryBase:
    _storage: dict[str, weakref.WeakValueDictionary]
    _lock = threading.Lock()

    @classmethod
    def get_registred(cls, project_sign: str) -> list:
        """Provides registred models under project signature ID."""
        return list(cls._storage[project_sign])

    @classmethod
    def get_setup(cls, project_sign: str) -> Parameters | None:
        """Returns project's setup under project signature ID."""
        with cls._lock:
            if project_sign not in cls._storage:
                return

            registred = cls.get_registred(project_sign)
            if not registred:
                return

            project = cls._storage[project_sign]

            from ..base import ModelBase

            ins: ModelBase = project[registred[0]]

            return ins.setup

    @classmethod
    def _register(cls, instance: type) -> None:
        model, p_sig = cls._set_project(instance)
        cls._storage[p_sig][model] = instance

    @classmethod
    def _set_project(cls, instance: type, is_weakref: bool = True) -> tuple[str, str]:
        from ..base import ModelBase, ModelUIBase, ProcessorBase
        from ..base.worker import WorkerBase

        ins: ModelBase | ModelUIBase | WorkerBase | ProcessorBase = instance

        if not isinstance(ins, (ModelBase, ModelUIBase, WorkerBase, ProcessorBase)):
            raise TypeError(
                "AIG SAFETY ► Project-Registry accepts only "
                "ModelBase | ModelUIBase | WorkerBase | ProcessorBase objects."
            )

        model = ins.MODEL
        _Verify.model(model)

        p_sig = ins.setup.project_signature

        with cls._lock:
            if p_sig not in cls._storage:
                cls._prune()
                if is_weakref:
                    cls._storage[p_sig] = weakref.WeakValueDictionary()
                else:
                    cls._storage[p_sig] = {}

        return model, p_sig

    @classmethod
    def _get_model(cls, project_sign: str, model: str) -> type | None:
        """Provides instantiated model / worker under project signature ID."""
        with cls._lock:
            project_bucket = cls._storage.get(project_sign)
            if project_bucket:
                return project_bucket.get(model)
            return None

    @classmethod
    def _prune(cls) -> None:
        """
        During registering a new project, verifies whether previous
        projects are active. Empty project record is pruned.
        """
        for p in list(cls._storage):
            if not len(cls._storage[p]):
                cls._storage.pop(p)


# ▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬


class ProjectModelRegistry(ProjectRegistryBase):
    """
    AIGFLOW Project Registry of fitted Models → Auto populated by unique
    project ID signature with fitted models during project training.

    Serves as Context Registry / Global State Service (Multiton).
    """

    _storage: dict[str, weakref.WeakValueDictionary] = {}

    @classmethod
    def register(cls, model_instance: type) -> None:
        """Registers model during training under project signature ID."""
        from ..base import ModelBase, ModelUIBase

        model: ModelBase = (
            model_instance
            if not isinstance(model_instance, ModelUIBase)
            else model_instance.model
        )
        cls._register(model)

    @classmethod
    def get_model(cls, project_sign: str, model: str) -> type | None:
        """Provides fitted model under project signature ID."""
        return cls._get_model(project_sign, model)


# ▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬


class ProjectWorkerRegistry(ProjectRegistryBase):
    """
    AIGFLOW Project Registry of instantiated Workers → Auto populated by unique
    project ID signature with fitted models during project training.

    Serves as Context Registry / Global State Service (Multiton).
    """

    _storage: dict[str, weakref.WeakValueDictionary] = {}

    @classmethod
    def register(cls, worker_instance: type) -> None:
        """Registers worker during training under project signature ID."""
        cls._register(worker_instance)

    @classmethod
    def get_worker(cls, project_sign: str, model: str) -> type | None:
        """Provides instantiated model's Worker under project signature ID."""
        return cls._get_model(project_sign, model)


# ▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬


class ProjectInputsHashRegistry(ProjectRegistryBase):
    """
    AIGFLOW Project Registry of inputs hashing → Auto populated by unique
    project ID signature with inputs hash by ObjectHasher during project training.

    Serves as Context Registry / Global State Service (Multiton).
    """

    _storage: dict[str, dict] = {}

    @staticmethod
    def get_setup(project_sign: str) -> Parameters | None:
        """Returns project's setup under project signature ID."""
        return ProjectWorkerRegistry.get_setup(project_sign)

    @classmethod
    def register(cls, processor_instance: type, hash: dict[str, str]) -> None:
        """
        Registers worker-model ModelInput hash signature
        during training under project signature ID.
        """
        cls._register(processor_instance, hash)

    @classmethod
    def get_hash(cls, project_sign: str, model: str) -> dict[str, str] | None:
        """Provides model's inputs hash under project signature ID."""
        return cls._get_io(project_sign, model, "hash")

    @classmethod
    def get_timestamp(cls, project_sign: str, model: str) -> str | None:
        """Provides model's inputs hash timestamp under project signature ID."""
        return cls._get_io(project_sign, model, "time")

    @classmethod
    def _register(cls, processor_instance: type, hash: dict[str, str]) -> None:
        model, p_sig = cls._set_project(processor_instance, False)

        if model not in cls._storage[p_sig]:
            cls._storage[p_sig][model] = {}

        reg = cls._storage[p_sig][model]
        reg["hash"] = hash
        reg["time"] = Misc.timestamp("iso")

    @classmethod
    def _get_io(
        cls, project_sign: str, model: str, kind: Literal["hash", "time"]
    ) -> dict[str, str] | int | str | None:
        reg: dict | None = cls._get_model(project_sign, model)
        if reg is None:
            return
        return reg.get(kind)

    @classmethod
    def _prune(cls) -> None:
        for p in list(cls._storage):
            if not len(ProjectWorkerRegistry._storage.get(p, {})):
                cls._storage.pop(p)
