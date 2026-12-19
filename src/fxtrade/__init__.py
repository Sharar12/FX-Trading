"""FX research package: GPU-only training pipeline for FX forecasting."""

from . import env as _env  # noqa: F401  (sets project-local cache dirs before torch loads)

__all__ = ["__version__"]
__version__ = "0.1.0"
