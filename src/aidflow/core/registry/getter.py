"""
Helper to allow various ways to obtain chosen model from Model/Dash registry.
"""

from ..factory import Dataclass


class RegGet:
    """Helper to allow various ways to obtain chosen model from Model/Dash registry."""

    @Dataclass.base
    class Choice:
        """Placeholder of chosen fitter by its name and config."""

        name: str
        config: dict = None

    @classmethod
    def choice(cls, name: str, config: dict = None) -> Choice:
        """
        Params standard API → name-config → FitRegister/FitOptions.get(**choice) from registry.

        Fitter first param is always fx → can be provided as:
         - str (name) → fitter uses default config values
         - dict {'name', 'config'}
         - Choice instance
        """
        match name:
            case cls.Choice() | dict() as d:
                config = config or d.get("config")
                name = d["name"]
            case str():
                pass
            case _:
                raise ValueError(
                    f"Valid choice params can be provided in various ways:\n"
                    " - str (name) → fitter uses default config values\n"
                    " - dict {'name':str, 'config':dict} \n"
                    " - instance of Choice(name, config)"
                )
        config = cls.config(name, config)
        return cls.Choice(name=name, config=config)

    @staticmethod
    def config(name: str, config: dict = None) -> dict:
        """
        Config can be provided either as:
        - per fit option (name):
        >>> config = dict(
                name1: dict(verbose=0), 
                name2: ...
            )
            
        - general setting for all options:
        >>> config = dict(verbose=0)
        """
        match config:
            case None:
                return {}
            case dict() as d:
                return d.get(name) or d
            case _:
                return dict(config)
