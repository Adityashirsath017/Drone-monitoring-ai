"""Runtime health diagnostics (FR-26, NFR-04).

Reports CPU/memory/disk, Python and library versions, the compute
device, and the reachability of the model file and MongoDB. Nothing
here is estimated: every value is read from the live system.
"""
from __future__ import annotations

import platform
import shutil
import sys
from pathlib import Path

import psutil


def health_snapshot(mongo_ping=None, model_status: str = "unknown",
                    model_error: str | None = None,
                    weights_path: str | Path | None = None) -> dict:
    """Collect a diagnostics snapshot.

    Args:
        mongo_ping: callable returning True when MongoDB answers, or
            None to skip the MongoDB check.
    """
    cpu = psutil.cpu_percent(interval=0.1)
    mem = psutil.virtual_memory()
    disk = shutil.disk_usage(str(Path(__file__).resolve().parents[2]))
    device = "cpu"
    torch_version = None
    try:
        import torch
        torch_version = torch.__version__
        if torch.cuda.is_available():
            device = f"cuda ({torch.cuda.get_device_name(0)})"
    except Exception:  # noqa: BLE001 - torch may be absent
        pass
    mongo_ok = None
    if mongo_ping is not None:
        try:
            mongo_ok = bool(mongo_ping())
        except Exception:  # noqa: BLE001
            mongo_ok = False
    weights_exists = None
    if weights_path is not None:
        weights_exists = Path(str(weights_path)).exists()
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "cpu_percent": round(float(cpu), 1),
        "cpu_count": psutil.cpu_count(),
        "memory": {
            "total_mb": round(mem.total / 1024 / 1024),
            "used_mb": round(mem.used / 1024 / 1024),
            "percent": round(float(mem.percent), 1),
        },
        "disk": {
            "total_gb": round(disk.total / 1024**3, 1),
            "free_gb": round(disk.free / 1024**3, 1),
        },
        "torch": torch_version,
        "device": device,
        "model": {"status": model_status, "error": model_error,
                  "weights_exists": weights_exists},
        "mongodb": {"reachable": mongo_ok},
    }
