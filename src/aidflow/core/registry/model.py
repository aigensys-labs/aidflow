"""
Model & Dash Registries: Automated discovery systems that populate all available
main MODELs and Fitter options upon package import, enabling a "Plug-and-Play"
experience for new ML components.
"""

from ...deps.types import Any
from ...display.rgb import RgbANSI
from ...utils.builtins import List

from ..factory import DictClass, Dataclass
from ..foundation import AigParam
from ..display.dash import DashMixin, DashInterface

from .fitter import FitConfig
from .getter import RegGet
from .verify import _Verify


class ModelRegistry(DictClass, frozen=False):
    """
    AIGFLOW Models Registry → Auto populated by all used models and their 
    fitter options during the AID package import.

    >>> Models Registry Overview via AID UI:
    ctx = PipelineContext()
    reg = ctx.registry

    ► reg.list()
      → provides all available main MODELs linked to their modules
      → each main MODEL may have several fit options (Fitters) given their "name"    

    Get Fitter from Registry:
    >>> reg.get(MODEL, name)
    <or>
    >>> reg.MODEL.name

    Help for Fitter from Registry:
    >>> reg.get(MODEL, name).help()
    <or>
    >>> reg.MODEL.name.help() 
    """

    @classmethod
    def _get_model(cls, MODEL: str, name: str, config: dict | None):
        """Helper to obtain chosen model by name under the given MODEL module."""
        _Verify.model(MODEL)
        fitters = cls[MODEL]
        if name is None:
            name = list(fitters)[0]
        if name not in fitters:
            raise ValueError(
                f"No fitter '{name}' in {fitters.__name__}. Available: {list(fitters)}"
            )
        name, config = RegGet.choice(name, config).values()
        fitter: FitConfig = fitters[name]
        if not config:
            return fitter()
        return fitter(config=config)

    @classmethod
    def list(cls) -> dict[str, dict]:
        return {
            k: {name: type(f) for name, f in fitters.items()}
            for k, fitters in cls.to_dict().items()
            if k not in ["list", "build", "get", "help"]
        }

    @classmethod
    def build(cls, MODEL: str, name: str = None, config: dict = None, **kwargs) -> Any:
        fitter: FitConfig = cls._get_model(MODEL, name, config)
        return fitter.build(**kwargs)

    @classmethod
    def get(cls, MODEL: str, name: str = None, config: dict = None) -> Any:
        return cls._get_model(MODEL, name, config)

    @classmethod
    def help(cls) -> None:
        print(f"""
    ► {RgbANSI.bold('Models Registry Overview:')}
        CTX = PipelineContext()
        r = CTX.registry

    ► {RgbANSI.bold('r.list()')}
      → provides all available main MODELs linked to their modules
      → each main MODEL may have several fit options (Fitters) given their "name"          

    ► Get Fitter from Registry with default params:
      {RgbANSI.bold('reg_fitter = r.get(MODEL, name)')}
      <or>
      {RgbANSI.bold('reg_fitter = r.MODEL.name')}

    ► Help for Fitter from Registry:
      {RgbANSI.bold('reg_fitter.help()')}

    ► Build Fitter to create internal model for fit/transform:
      (opt: use custom params/config)
      {RgbANSI.bold('fx_instance = reg_fitter(params=params, config=config)')}
      <or>
      {RgbANSI.bold('fx_instance = r.build(MODEL, name, params=params, config=config)')}

    ► View built fitter model in detail:
      {RgbANSI.bold('fx_instance.model')}

    ► Fit built fitter model:
      {RgbANSI.bold('fx_instance.fit(data,...)')}
    """)


# ▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬


class DashRegistry(DictClass, frozen=False):
    """
    AIGFLOW Models Dashboard Registry → Auto populated by all used Models
    during the AID package import.
    """

    ...

    @classmethod
    def list(cls) -> dict[str, dict]:
        return {k: m for k, m in cls.to_dict().items() if k not in ["list", "help"]}


# ▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬


class DashRegister:
    """Register a dashboard option of given *MODEL* to **DashRegistry**."""

    def __init__(self, MODEL: str):
        _Verify.model(MODEL)
        self.MODEL = MODEL

        if MODEL not in DashRegistry:
            DashRegistry[MODEL] = type(MODEL, (DictClass,), {}, frozen=False)

    def register(self, name: str | list):
        """Register Model's Fitter Dash."""
        names = List.ensure(name)
        for name in names:
            _Verify.new_name(self.MODEL, name, is_dash=True)

        def decorator(cls: DashInterface):
            for name in names:
                DashRegistry[self.MODEL][name] = cls
            return cls

        return decorator

    def get(self, name: str) -> DashInterface:
        """Retrieve Model's Fitter Dash."""
        name, _ = RegGet.choice(name).values()
        _Verify.has_name(self.MODEL, name, is_dash=True)
        return DashRegistry[self.MODEL][name]

    def init(self, name: str, fitter_instance: DashMixin, **kwargs) -> None:
        """Instantiate=Build Model's Fitter Dash to Fitter instance → activates: self.dashboard."""
        dash: DashInterface = self.get(name)
        fitter_instance._init_dashboard(dash, **kwargs)


# ▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬


class FitRegister:
    """Register a fitter option of given *MODEL* to **ModelRegistry**."""

    def __init__(self, MODEL: str):
        _Verify.model(MODEL)
        self.MODEL = MODEL

        if MODEL not in ModelRegistry:
            ModelRegistry[MODEL] = type(MODEL, (DictClass,), {}, frozen=False)

    def register(self, name: str):
        """
        Register a Fitter option under chosen name of the main MODEL (flow-step) to REGISTRY.

        Base class `FitConfig` provides standard API for end-users with methods/properties as below.
            
        Architecture of Layer 1 - Layer 2 - Layer 3:
        - Layer 1: Public API → Framework-Controlled, Cannot Be Overridden → build / fit / model / estimator / params / help
        - Layer 2: Defining   → Subclass-Controlled, Must Be Implemented   → `_build` / _fit / _transform / _model /...
        - Layer 3: Custom     → Free Extensions, Any Custom Public methods → get_result / get_extra / extract_features /...
        \n─────────────────────────────────────────────────────────────\n   

        - Fitter `Defining Methods at Layer 2` (below public API):
            - _build()     → mandatory: constructs internal model (ChosenFitter)
            - _model       → recommended: when using custom _fit/_transform/etc (IDE support)
            - _fit()       → optional: overrides default fit routing
            - _process()   → optional: overrides default process routing
            - _update()    → optional: overrides default update routing
            - _transform() → optional: overrides default transform routing
        \n─────────────────────────────────────────────────────────────\n   
        - NOTE Fitter must define _build not build \n
        \n─────────────────────────────────────────────────────────────\n   

        - `_build()`:
            - the only `mandatory` construction block
            - defines `ChosenFitter` and how parameters are processed and propagated to it
            - the ._build() is used when calling `Fitter API via .build()` :
                - e.g. fx = Fitter(config=config).build(params=params) 
                    ► this builds internal ► `self.model = self._build(...) ◄` of targeted ChosenFitter
                - once fx is built, we can operate on it as other defining methods show  

        >>> def _build(self, params:FitParams, config:dict) -> ChosenFitter:
        >>>     ...
        >>>     setup  = dict(params) | config
        >>>     return ChosenFitter(**setup) # builds internal self.model inside Fitter (Fitter holds ChosenFitter state)

        ▼ ──────────── built self.model (ChosenFitter) usage ─────────── ▼

        - `_model`:
            - when custom _fit() / _transform() / _update() / _process() is used `_model` should be defined
            - define _model to obtain IDE support as a simple property link and use in custom _fit/_transform: 

        >>> @property
        >>> def _model(self) -> ChosenFitter: 
        >>>   return self.model
        \n─────────────────────────────────────────────────────────────\n   

        - `_fit()`:
            - if defined it `provides full control` of ChosenFitter fit behavior
            - not defining falls back to execute `default` when calling fx.fit(...): self.model.fit(*args, **kwargs)    
            - `returns self`
            - fit/_fit always `returns self of the Fitter` (not ChosenFitter) 
            - thus other custom methods of Fitter can be chained

        >>> def _fit(self, ar1, ..., kw1=1, ...) -> ChosenFitter:
        >>>     return self._model.fit_custom(ar1,...)
        NOTE that we are operating on built self.model its own api..thus any `ChosenFitter method` can be used.\n
        Thus, we can standardize call to various libraries/packages to our API neeeds.
        \n─────────────────────────────────────────────────────────────\n   

        - `_transform()`:
            - if defined it `provides full control` of ChosenFitter transform/predict etc.
            - not defining falls back to execute `default` when calling fx.transform(...): self.model.transform(*args, **kwargs)   
            - returns fx(*args, **kwargs)

        >>> def _transform(self, data:pDF) -> np.ndarray:
        >>>     pred = self._model.predict(data)
        >>>     return np.where(pred == -1, 1, 0) # standard to 0 / 1        
        NOTE that we are operating on built self.model its own api..thus any `ChosenFitter method` can be used.\n
        Thus, we can standardize call output of various libraries/packages to our API neeeds.
        \n─────────────────────────────────────────────────────────────\n   

        - `_update()`:
            - if defined it runs custom logic of _update otherwise tries to call ChosenFitter.update()
            - returns fx(*args,**kwargs)

        - `_process()`:
            - if defined it runs custom logic of _result otherwise tries to call ChosenFitter.result()
            - returns fx(*args,**kwargs)
            
        \n─────────────────────────────────────────────────────────────\n   
        - Any `Custom Methods` can be defined in Fitter and called directly:
            - e.g. `get_result()`, `get_extra()`, ...
            - serves as helpers to obtain any custom output from ChosenFitter fitted state
            - for convenience get_result() is linked to `result` property

        >>> def get_result(self):
        >>>     return {k: self._model.result[k] for k in Dataclass.get_names(FitResult)}

        >>> def get_extra(self, data: pDF) -> np.ndarray:            
        >>>     return scale(self._model.decision_function(data))             

        \n─────────────────────────────────────────────────────────────\n   
        - `Built model's Methods at Layer 1` (public API) to use registred fitter with:
            - help():       provides guidelines about parameters and usage of fitter
            - build():      executes `_build()` defined in fitter and creates internal `self.model` of ChosenFitter
            - fit():        default executes self.model.fit(...)       | or custom defined _fit()
            - process():    default executes self.model.process(...)   | or custom defined _process()
            - update():     default executes self.model.update(...)    | or custom defined _update()
            - transform():  default executes self.model.transform(...) | or custom defined _transform()        
            
        - `Built model's Custom Methods at Layer 1` defined directly in Fitter (goes to Layer 1 directly), e.g.:
            - get_result(): define if custom result of self.model is required → direct link to property `result`
            - get_extra():  define if custom extras (any custom output) from self.model is required

        \n─────────────────────────────────────────────────────────────\n   
        - `Built model's standard properties at Layer 1`:
            - model:     provides built internal self.model once .build() is executed → mutable state given fit() etc.
            - estimator: provides built internal self.estimator once .build() is executed → non-mutable state, i.e. orig self.model
            - params:    provides default or built params of Fitter
            - `result`:  default provides built model | or returns custom `get_result() if defined in Fitter`  
        """
        _Verify.new_name(self.MODEL, name)

        def decorator(cls):
            cls = Dataclass.base(cls, base=FitConfig, top_base=False)
            ModelRegistry[self.MODEL][name] = cls()
            return cls

        return decorator

    def get(self, name: str, config: dict = None) -> FitConfig:
        """Retrieve a fitter instance by chosen name of the main MODEL (flow-step)."""
        name, config = RegGet.choice(name, config).values()
        _Verify.has_name(self.MODEL, name)
        fx: FitConfig = type(ModelRegistry[self.MODEL][name])
        if not config:
            return (
                fx()
            )  # default config design of the chosen fitter - from the register point
        return fx(config=config)  # custom config from the API-user


# ▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬


class FitOptionsRepr(type):
    def __repr__(cls):
        return cls.help(show=False)


class FitOptionsBase(metaclass=FitOptionsRepr):
    """
    Base class of Model-to-Fitter Registration Layer. 
    MODEL Module → Instantiate and build a fitter model.

    FitOptions.build() is present for consistency and convenience.
    FitOptions operates on nameFitter inside given MODEL module.
    We can obtain chosen fitter by various ways:

        >>> FitOptions.build(nameFitter, params=params, config=config)
        >>> FitOptions.get(nameFitter).build(params=params, config=config)
        >>> FitOptions.get(nameFitter, config).build(params=params)

        >>> FitRegistry(MODEL).get(name).build(params=params, config=config)
        >>> FitRegistry(MODEL).get(name, config).build(params=params)

        >>> REGISTRY.build(MODEL, name, params=params, config=config)
        >>> REGISTRY.get(MODEL, name, config).build(params=params)

        >>> REGISTRY.MODEL.name(config=config).build(params=params)
        >>> REGISTRY.MODEL.name().build(params=params, config=config)
        >>> REGISTRY.MODEL.name(**params, config=config).build()
    """

    @classmethod
    def _fitters(cls) -> dict[str, type]:
        """Return a dict of all fitter classes defined inside this registry."""
        return {
            name: obj
            for name, obj in vars(cls).items()
            if (AigParam.issubclass(obj, FitConfig) or isinstance(obj, FitConfig))
        }

    @classmethod
    def _get_model(cls, name: str, config: dict) -> FitConfig:
        """Helper to obtain chosen model by name under the given MODEL module."""
        fitters = cls._fitters()
        if name is None:
            name = list(fitters)[0]
        if name not in fitters:
            raise ValueError(
                f"No fitter '{name}' in {cls.__name__}. Available: {list(fitters)}"
            )
        name, config = RegGet.choice(name, config).values()
        fitter: FitConfig = fitters[name]
        if not config:
            return fitter()
        return fitter(config=config)

    @classmethod
    def list(cls, short: bool = True) -> list[str]:
        """List names of all fitters available in this registry."""
        fitters = cls._fitters()
        if short:
            return list(fitters.keys())
        return [
            f"{name}: {getattr(obj, '__doc__', '').strip() or '(no doc)'}"
            for name, obj in fitters.items()
        ]

    @classmethod
    def help(cls, name: str = None, show: bool = True):
        """Show help for all or one specific fitter."""
        h = []
        if name is None:
            h.append(
                RgbANSI.bold(
                    f"{cls.__name__} Registry \nChoose model by name and obtain it via "
                    ".get(name, config:Optional) <or> .build(name, config:Optional, **kwargs):\n"
                )
            )
            for n, c in cls._fitters().items():
                h.append(f"\n• {n}\n{getattr(c, '__doc__', '').strip() or '(no doc)'}")
        else:
            fcls = cls._fitters().get(name)
            if not fcls:
                raise ValueError(f"No fitter named '{name}' found in {cls.__name__}")
            h.append(f"Help for {name}:")
            h.append(fcls.__doc__ or "(no docstring)")
            h.append("\nDefault config:\n", getattr(fcls, "config", None))

        h = "".join(h)
        if not show:
            return h
        print(h)

    @classmethod
    def build(cls, nameFitter: str = None, config: dict = None, **kwargs) -> Any:
        """
        Helper of the MODEL Module → Instantiate and build a fitter model.

        FitOptions.build() is present for consistency and convenience.
        FitOptions operates on nameFitter inside given MODEL module.
        We can obtain chosen fitter by various ways:

            >>> FitOptions.build(nameFitter, params=params, config=config)
            >>> FitOptions.get(nameFitter).build(params=params, config=config)
            >>> FitOptions.get(nameFitter, config).build(params=params)

            >>> FitRegistry(MODEL).get(name).build(params=params, config=config)
            >>> FitRegistry(MODEL).get(name, config).build(params=params)
            
            >>> REGISTRY.build(MODEL, name, params=params, config=config)
            >>> REGISTRY.get(MODEL, name, config).build(params=params)

            >>> REGISTRY.MODEL.name(config=config).build(params=params)
            >>> REGISTRY.MODEL.name().build(params=params, config=config)
            >>> REGISTRY.MODEL.name(**params, config=config).build()
        """
        fitter = cls._get_model(nameFitter, config)
        return fitter.build(**kwargs)

    @classmethod
    def get(cls, nameFitter: str = None, config: dict = None) -> FitConfig:
        """Helper to obtain chosen model by name under the given MODEL module."""
        return cls._get_model(nameFitter, config)
