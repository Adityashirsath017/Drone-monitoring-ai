"""Single entry point for Drone Monitoring AI.

First run: creates .venv, installs pinned requirements, tries to start
a local MongoDB (scripts/start_mongo.sh when mongod is installed).
Then starts the operator dashboard on http://127.0.0.1:5000/ and
opens it in the default browser.

Usage:
    python run.py            # dashboard (default source: data/raw/demo_eo.mp4)
    python run.py --no-browser
    python run.py --port 5001
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VENV = ROOT / ".venv"
IS_WINDOWS = sys.platform.startswith("win")


def venv_python() -> Path:
    if IS_WINDOWS:
        return VENV / "Scripts" / "python.exe"
    return VENV / "bin" / "python"


def ensure_venv() -> Path:
    py = venv_python()
    if not py.exists():
        print("[run] creating virtual environment ...")
        subprocess.check_call([sys.executable, "-m", "venv", str(VENV)])
    marker = VENV / ".deps-installed"
    if not marker.exists():
        print("[run] installing dependencies (first run, a few minutes) ...")
        subprocess.check_call([str(py), "-m", "pip", "install", "--upgrade", "pip"])
        subprocess.check_call([str(py), "-m", "pip", "install", "-r",
                               str(ROOT / "requirements.txt")])
        marker.write_text("ok")
    return py


def ensure_mongo(py: Path) -> None:
    """Try to start a local mongod; warn (do not fail) if unavailable."""
    check = (
        "from pymongo import MongoClient;"
        "MongoClient('mongodb://127.0.0.1:27017',"
        " serverSelectionTimeoutMS=1500).admin.command('ping');"
        "print('mongo-ok')"
    )
    try:
        out = subprocess.run([str(py), "-c", check], capture_output=True,
                             text=True, timeout=20)
        if "mongo-ok" in out.stdout:
            print("[run] MongoDB is already running on 127.0.0.1:27017")
            return
    except Exception:
        pass
    script = ROOT / "scripts" / "start_mongo.sh"
    if script.exists() and not IS_WINDOWS:
        print("[run] starting local MongoDB ...")
        try:
            subprocess.Popen(["bash", str(script)],
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            time.sleep(2)
        except Exception as exc:  # noqa: BLE001 - bash may not exist
            print(f"[run] WARNING: could not start mongod automatically ({exc}); "
                  "start MongoDB yourself or the dashboard runs without storage.")
    else:
        print("[run] NOTE: start MongoDB yourself (Windows: the MongoDB service, "
              "or mongod.exe --dbpath data\\mongodb); the dashboard runs "
              "without session storage until it is up.")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=5000)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()
    py = ensure_venv()
    ensure_mongo(py)
    url = f"http://{args.host}:{args.port}/"
    print(f"[run] dashboard at {url}  (localhost only by default)")
    if not args.no_browser:
        try:
            webbrowser.open(url)
        except Exception:
            pass
    sys.exit(subprocess.call([
        str(py), "-m", "src.dashboard.app",
        "--host", args.host, "--port", str(args.port),
    ], cwd=str(ROOT)))


if __name__ == "__main__":
    main()
