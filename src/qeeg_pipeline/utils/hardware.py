"""Hardware and environment report (stored with every run)."""
from __future__ import annotations

import importlib.metadata as md
import importlib.util
import os
import platform
import sys
from typing import Any

CORE_PACKAGES = ("numpy", "scipy", "pandas", "mne", "scikit-learn", "torch", "torch-geometric",
                 "pydantic", "fastapi")


def package_versions(names: tuple[str, ...] = CORE_PACKAGES) -> dict[str, str | None]:
    out: dict[str, str | None] = {}
    for name in names:
        try:
            out[name] = md.version(name)
        except md.PackageNotFoundError:
            out[name] = None
    return out


def _ram_gb() -> float | None:
    try:
        import psutil

        return round(psutil.virtual_memory().total / 1e9, 1)
    except Exception:  # psutil missing or unsupported
        pass
    try:
        with open("/proc/meminfo", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("MemTotal"):
                    return round(int(line.split()[1]) / 1e6, 1)
    except OSError:
        pass
    return None


def hardware_report() -> dict[str, Any]:
    report: dict[str, Any] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
        "ram_gb": _ram_gb(),
        "cuda_available": False,
        "gpu": None,
    }
    if importlib.util.find_spec("torch") is not None:
        import torch

        report["cuda_available"] = bool(torch.cuda.is_available())
        if report["cuda_available"]:
            report["gpu"] = torch.cuda.get_device_name(0)
    report["packages"] = package_versions()
    return report
