"""
Integrated Safety Verification: A rigorous internal validation engine
that prevents name collisions and ensures all registered components adhere
to the mandatory AIDflow architectural contracts.
"""

from ..foundation import AigStop
from ..structure import AIGMODELS


class _Verify:

    _V = "FIT REGISTRY ►"
    _D = "DASH REGISTRY ►"

    @classmethod
    def _get_reg(cls, is_dash=False) -> tuple[type, str]:
        if is_dash:
            from .model import DashRegistry

            return DashRegistry, cls._D
        else:
            from .model import ModelRegistry

            return ModelRegistry, cls._V

    @classmethod
    def model(cls, MODEL: str) -> None:
        if MODEL in AIGMODELS:
            return
        AigStop.custom(
            f"{cls._V} To register MODEL's fitting options, the MODEL has to be defined in AIGFLOW general package structure prior → ./core/structure\n\n"
            + f"Defined Main Models (Flow-Steps):\n► { '\n► '.join(AIGMODELS) }"
        )

    @classmethod
    def new_name(cls, MODEL: str, name: str, is_dash=False) -> None:
        REG, _v = cls._get_reg(is_dash)
        if name not in REG[MODEL]:
            return
        AigStop.custom(
            f"{_v} {MODEL} ► '{name}' is already registred fit function, please define new name for new option under the same MODEL."
        )

    @classmethod
    def has_name(cls, MODEL: str, name: str, is_dash=False) -> None:
        REG, _v = cls._get_reg(is_dash)
        if name in REG[MODEL]:
            return

        from .model import ModelRegistry

        AigStop.custom(
            f"{_v} {MODEL} ► '{name}' has not been registred as fit function, please define new fit option prior calling it."
            + f"\nAvailable fit options under {MODEL}:\n{ModelRegistry[MODEL].keys()}"
        )
