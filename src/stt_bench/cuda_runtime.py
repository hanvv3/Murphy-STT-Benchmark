from __future__ import annotations

import os
import sysconfig
from pathlib import Path

_DLL_HANDLES: list[object] = []


def discover_nvidia_cuda12_dll_dirs(site_packages: str | Path | None = None) -> list[Path]:
    root = Path(site_packages) if site_packages is not None else Path(sysconfig.get_paths()["purelib"])
    candidates = [
        root / "nvidia" / "cublas" / "bin",
        root / "nvidia" / "cudnn" / "bin",
        root / "nvidia" / "cuda_nvrtc" / "bin",
    ]
    required_markers = {
        "cublas": "cublas64_12.dll",
        "cudnn": "cudnn64_9.dll",
        "cuda_nvrtc": "nvrtc64_120_0.dll",
    }

    discovered: list[Path] = []
    for candidate in candidates:
        marker = required_markers.get(candidate.parent.name)
        if marker and (candidate / marker).exists():
            discovered.append(candidate)
    return discovered


def ensure_project_cuda12_runtime() -> list[Path]:
    dll_dirs = discover_nvidia_cuda12_dll_dirs()
    if not dll_dirs:
        return []

    path_entries = [str(path) for path in dll_dirs]
    current_path = os.environ.get("PATH", "")
    missing_entries = [entry for entry in path_entries if entry not in current_path.split(os.pathsep)]
    if missing_entries:
        os.environ["PATH"] = os.pathsep.join(missing_entries + [current_path])

    add_dll_directory = getattr(os, "add_dll_directory", None)
    if add_dll_directory:
        for path in dll_dirs:
            _DLL_HANDLES.append(add_dll_directory(str(path)))

    return dll_dirs
