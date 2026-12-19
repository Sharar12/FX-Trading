"""Project-local paths, cache redirection and CUDA-only device policy.

Everything this package writes (data, checkpoints, logs, plots, caches, temporary
files) must live under the project root (D:\\Thesis\\FX Trading).  The numerical
workload (feature computation, training, evaluation, backtest) runs on the GPU
only; there is no CPU fallback anywhere in the pipeline.
"""

from __future__ import annotations

import os
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = ROOT / ".cache"
DATA_DIR = ROOT / "data"
ARTIFACT_DIR = ROOT / "artifacts"

# Cache / temp redirection (mirrors activate.ps1 so that Python imports are safe
# even when the shell was not activated first, e.g. when launched from PyCharm).
_CACHE_ENV: dict[str, Path] = {
    "UV_CACHE_DIR": CACHE_DIR / "uv",
    "PIP_CACHE_DIR": CACHE_DIR / "pip",
    "XDG_CACHE_HOME": CACHE_DIR / "xdg",
    "XDG_CONFIG_HOME": CACHE_DIR / "xdg-config",
    "XDG_DATA_HOME": CACHE_DIR / "xdg-data",
    "TORCH_HOME": CACHE_DIR / "torch",
    "TORCH_EXTENSIONS_DIR": CACHE_DIR / "torch-extensions",
    "TORCHINDUCTOR_CACHE_DIR": CACHE_DIR / "torchinductor",
    "TRITON_CACHE_DIR": CACHE_DIR / "triton",
    "HF_HOME": CACHE_DIR / "huggingface",
    "MPLCONFIGDIR": CACHE_DIR / "matplotlib",
    "NUMBA_CACHE_DIR": CACHE_DIR / "numba",
    "JOBLIB_TEMP_FOLDER": CACHE_DIR / "joblib",
    "JUPYTER_CONFIG_DIR": CACHE_DIR / "jupyter" / "config",
    "JUPYTER_DATA_DIR": CACHE_DIR / "jupyter" / "data",
    "JUPYTER_RUNTIME_DIR": CACHE_DIR / "jupyter" / "runtime",
    "IPYTHONDIR": CACHE_DIR / "ipython",
    "PYTHONPYCACHEPREFIX": CACHE_DIR / "pycache",
    "TMP": CACHE_DIR / "tmp",
    "TEMP": CACHE_DIR / "tmp",
}


def ensure_local_dirs() -> None:
    """Force cache/temp variables into the project folder (overrides any C: defaults)."""
    for var, path in _CACHE_ENV.items():
        os.environ[var] = str(path)
        Path(os.environ[var]).mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)


ensure_local_dirs()

# Import torch only after the cache env vars exist.
import torch  # noqa: E402


def local_path(*parts: str | Path, base: Path = ROOT) -> Path:
    """Resolve a path and refuse anything outside the project folder."""
    path = (base / Path(*parts)).resolve() if parts else base.resolve()
    if not path.is_relative_to(ROOT.resolve()):
        raise ValueError(f"Refusing to touch path outside project root: {path}")
    return path


def require_cuda() -> torch.device:
    """Return the GPU device or stop.  The project is CUDA-only."""
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is not available - this project refuses to run on CPU. "
            "Check the NVIDIA driver / torch+cu132 build."
        )
    if torch.cuda.device_count() < 1:
        raise RuntimeError("No CUDA device visible (CUDA_VISIBLE_DEVICES).")
    return torch.device("cuda", 0)


def assert_cuda(tensor: torch.Tensor, name: str = "tensor") -> torch.Tensor:
    """Guard used at every pipeline boundary to guarantee GPU-only numerics."""
    if tensor.device.type != "cuda":
        raise RuntimeError(f"{name} is on {tensor.device}; GPU-only policy violated.")
    return tensor


def set_seed(seed: int) -> None:
    """Seed Python / NumPy / PyTorch / cuDNN for reproducible runs."""
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except Exception:
        pass
    if os.environ.get("FX_DISABLE_CUDNN") == "1":
        torch.backends.cudnn.enabled = False
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    # TensorFloat-32 matmuls on Ampere+ (speed, negligible precision impact here)
    torch.backends.cuda.matmul.allow_tf32 = True
