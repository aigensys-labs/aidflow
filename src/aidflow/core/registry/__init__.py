"""
Global Model and Dashboard Registry: The Central Service Locator for AIDflow.

This module implements the core registration and discovery mechanisms that
allow AIDflow to dynamically manage models, fitters, and dashboards throughout
the pipeline lifecycle. It acts as a high-performance Global State Service (Multiton),
providing seamless access to fitted model instances and their corresponding
configuration options via unique project signatures.

Key architectural components:
1. Model & Dash Registries: Automated discovery systems that populate all available
   main MODELs and Fitter options upon package import, enabling a "Plug-and-Play"
   experience for new ML components.

2. Three-Layer API Architecture: A strict structural enforcement for `FitConfig`
   that decouples the Public API (Framework-Controlled), the Defining Layer
   (Subclass-Implemented), and Custom Extensions, ensuring absolute stability
   regardless of user customizations.

3. Dynamic Proxying & Building: Utilizes a lazy-loading proxy pattern to handle
   the transition from a "Registered Fitter" (config) to a "Built Fitter"
   (mutable instance with an internal estimator), optimizing memory usage and
   initialization speed.

4. Project Provenance Tracking: Through `ProjectModelRegistry`, the system maintains
   a mapping of fitted models tied to specific project signatures, preventing
   cross-project state contamination and ensuring absolute auditability.

5. Integrated Safety Verification: A rigorous internal validation engine (`_Verify`)
   that prevents name collisions and ensures all registered components adhere
   to the mandatory AIDflow architectural contracts.
"""

from .project import (
    ProjectModelRegistry,
    ProjectWorkerRegistry,
    ProjectInputsHashRegistry,
)
from .model import (
    ModelRegistry,
    DashRegistry,
    DashRegister,
    FitRegister,
    FitOptionsBase,
)
from .fitter import FitConfig
from .getter import RegGet
from .lineage import InputsHash, ModelInputHashLineage
