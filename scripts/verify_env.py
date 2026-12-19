"""Verify that the project environment is local (D:) and GPU-only.

Run after `setup_env.ps1`:
    . .\activate.ps1 ; python scripts\verify_env.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

# Importing fxtrade redirects all cache/temp variables into the project folder
# (this is what makes the script work from PyCharm without activate.ps1).
import fxtrade.env  # noqa: E402,F401


def fail(msg: str) -> None:
    print(f"[FAIL] {msg}")
    raise SystemExit(1)


def ok(msg: str) -> None:
    print(f"[ OK ] {msg}")


def main() -> None:
    # 1. Interpreter must live inside the project.
    if Path(sys.executable).resolve().is_relative_to(ROOT):
        ok(f"python: {sys.executable}")
    else:
        fail(f"python is not the project interpreter: {sys.executable}")

    # 2. Caches must point inside the project.
    cache_vars = [
        "UV_CACHE_DIR", "PIP_CACHE_DIR", "XDG_CACHE_HOME", "TORCH_HOME",
        "HF_HOME", "MPLCONFIGDIR", "NUMBA_CACHE_DIR", "TMP", "TEMP",
        "PYTHONPYCACHEPREFIX", "JUPYTER_CONFIG_DIR", "IPYTHONDIR",
    ]
    for var in cache_vars:
        value = os.environ.get(var)
        if not value:
            print(f"[warn] {var} is not set (activate.ps1 not sourced?)")
            continue
        if not Path(value).resolve().is_relative_to(ROOT):
            fail(f"{var}={value} is outside the project root {ROOT}")
    ok("cache / temp env vars point inside the project")

    # 3. GPU-only check.
    import torch

    ok(f"torch {torch.__version__} (built for CUDA {torch.version.cuda})")
    if not torch.cuda.is_available():
        fail("CUDA is not available. This project refuses to run on CPU.")
    if torch.version.cuda is None or not torch.version.cuda.startswith("13"):
        fail(f"unexpected torch CUDA build: {torch.version.cuda}")

    name = torch.cuda.get_device_name(0)
    cap = torch.cuda.get_device_capability(0)
    props = torch.cuda.get_device_properties(0)
    ok(f"GPU: {name}  sm_{cap[0]}{cap[1]}  {props.total_memory / 1024**3:.1f} GiB")

    # 4. A real kernel on the GPU (also compiles CUDA kernels if needed).
    a = torch.randn(1024, 1024, device="cuda")
    b = a @ a.T
    torch.cuda.synchronize()
    ok(f"GPU matmul works (sum={b.sum().item():.3f})")

    # 5. Ensure CPU tensors cannot sneak into the training code.
    #    (Convention enforced in fxtrade/env.py: every tensor is created on cuda.)
    print("\nEnvironment verified: project-local Python, project-local caches, CUDA-only.")


if __name__ == "__main__":
    main()
