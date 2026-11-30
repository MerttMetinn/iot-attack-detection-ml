"""Record package versions and hardware so the run is reproducible.

Assignment section 4 item 9: "Record package versions and the computational
environment."
"""
from __future__ import annotations

import json
import platform
import sys
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

PACKAGES = [
    "pandas", "numpy", "scikit-learn", "scipy", "pyarrow", "xgboost",
    "imbalanced-learn", "matplotlib", "seaborn", "joblib", "tqdm", "psutil",
    "notebook", "ipykernel",
]


def _version(pkg: str) -> str:
    try:
        return metadata.version(pkg)
    except metadata.PackageNotFoundError:
        return "NOT INSTALLED"


def collect() -> dict:
    info: dict = {
        "recorded_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "python": {
            "version": sys.version.split()[0],
            "implementation": platform.python_implementation(),
            "executable": sys.executable,
        },
        "os": {
            "system": platform.system(),
            "release": platform.release(),
            "version": platform.version(),
            "machine": platform.machine(),
        },
        "cpu": {"processor": platform.processor()},
        "packages": {p: _version(p) for p in PACKAGES},
    }

    try:
        import psutil

        info["cpu"]["physical_cores"] = psutil.cpu_count(logical=False)
        info["cpu"]["logical_cores"] = psutil.cpu_count(logical=True)
        freq = psutil.cpu_freq()
        if freq:
            info["cpu"]["max_mhz"] = freq.max
        vm = psutil.virtual_memory()
        info["memory"] = {
            "total_gb": round(vm.total / 1024**3, 2),
            "available_gb": round(vm.available / 1024**3, 2),
        }
        disk = psutil.disk_usage(str(Path.cwd().anchor or "."))
        info["disk"] = {
            "total_gb": round(disk.total / 1024**3, 2),
            "free_gb": round(disk.free / 1024**3, 2),
        }
    except ImportError:
        info["psutil"] = "NOT INSTALLED"

    # GPU: only reported if a vendor tool answers. No GPU is a valid record.
    info["gpu"] = _detect_gpu()
    info["gpu_xgboost"] = _xgboost_gpu()
    return info


def _xgboost_gpu() -> str:
    """Confirm XGBoost can actually fit on the GPU (device="cuda")."""
    try:
        import numpy as np
        import xgboost as xgb
    except ImportError:
        return "xgboost NOT INSTALLED"
    try:
        X = np.random.default_rng(0).random((256, 4), dtype=np.float32)
        y = (X[:, 0] > 0.5).astype(int)
        xgb.XGBClassifier(device="cuda", tree_method="hist",
                          n_estimators=2, verbosity=0).fit(X, y)
        return "available (xgboost %s, device=cuda)" % xgb.__version__
    except Exception as exc:  # noqa: BLE001 - any failure means "no GPU path"
        return "unavailable: %s" % str(exc).splitlines()[0][:160]


def _detect_gpu() -> str:
    import subprocess

    for cmd in (
        ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
        ["wmic", "path", "win32_VideoController", "get", "name"],
    ):
        try:
            out = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
            continue
        if out.returncode == 0 and out.stdout.strip():
            lines = [ln.strip() for ln in out.stdout.splitlines() if ln.strip()]
            lines = [ln for ln in lines if ln.lower() != "name"]
            if lines:
                return "; ".join(lines)
    return "none detected"


def save(path: Path | str, info: dict | None = None) -> dict:
    info = info or collect()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(info, indent=2), encoding="utf-8")
    return info


def summary_line(info: dict) -> str:
    cpu = info.get("cpu", {})
    mem = info.get("memory", {})
    return (
        f"Python {info['python']['version']} | {info['os']['system']} "
        f"{info['os']['release']} | {cpu.get('physical_cores', '?')}C/"
        f"{cpu.get('logical_cores', '?')}T | RAM {mem.get('total_gb', '?')} GB | "
        f"GPU: {info.get('gpu')}"
    )


if __name__ == "__main__":
    import config

    i = save(config.RESULTS_DIR / "environment.json")
    print(summary_line(i))
    print(json.dumps(i, indent=2))
