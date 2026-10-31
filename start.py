#!/usr/bin/env python3
"""Start the whole qEEG decision-support application with one command.

    python start.py

What it does, in order:
  1. finds a Python that has the project installed (this one, %USERPROFILE%\\.venvs\\eeg-minor, .venv, venv);
  2. finds the served model: the bundle named in experiments/ACTIVE (set when a data set is trained), else the
     newest results bundle under experiments/ (else the newest trained run), with its reference statistics and
     the profile it was trained with;
  3. starts the FastAPI server (web UI + run API + stage endpoints) with the matching montage, and shows that
     bundle on the Experiments screen;
  4. waits for /health, then opens http://127.0.0.1:8000/ in the browser;
  5. with --watch, also runs the watch-folder automation (scripts/watch_folder.py) against that server.

Useful flags:
    --install        create/populate the virtual environment first (pip install -r ... -e .)
    --setup          build the synthetic protocol cohort and run the experiment bundle first (~25 min on CPU)
    --train NAME     check + train data/datasets/NAME (docs/DATA_INTEGRATION_GUIDE.md), then serve the new model
    --setup-anatomy  one-time download of the fsaverage template (~430 MB) for cortical nodes on a NEW montage
    --watch [DIR]    also watch DIR (default data/watched) and analyse every new recording dropped there
    --profile NAME   configuration profile (default: the one the served run was trained with)
    --api-key KEY    require X-API-Key on /api/* and the stage endpoints (the page shows a key field)
    --port 8100      serve on another port            --host 0.0.0.0   listen on all interfaces
    --run <dir>      use this experiments/<run> instead of the newest one
    --no-model       start without a checkpoint (UI loads, analysis is unavailable)
    --no-browser     do not open a browser           --check   print what would happen and exit

Everything it serves is AI-generated clinical decision support for qualified clinician review.
The shipped knowledge base is a DRAFT (not clinically verified) and the server watermarks all output.
"""
from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
import webbrowser
from pathlib import Path

REPO = Path(__file__).resolve().parent
VENV_CANDIDATES = [
    Path.home() / ".venvs" / "eeg-minor",
    REPO / ".venv",
    REPO / "venv",
]
IMPORT_CHECK = "import qeeg_pipeline, uvicorn, fastapi"
CHECKPOINT_SUFFIX = "_final_best.pt"
STATS_NAME = "reference_stats.json"
RUN_CONFIG = "config.json"
BUNDLE = "bundle.json"
DEFAULT_PROFILE = "synthetic_protocol32"
RESTART_CODE = 3        # the server asks to be restarted on a newly activated model (api/datasets.py)


# ---------------------------------------------------------------- interpreter

def venv_python(venv: Path) -> Path:
    """Path of the interpreter inside a virtual environment."""
    return venv / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def has_project(py: Path) -> bool:
    """True when the project and the web stack import in that interpreter."""
    try:
        r = subprocess.run([str(py), "-c", IMPORT_CHECK], capture_output=True, timeout=180)
        return r.returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def find_interpreter() -> tuple[Path | None, list[Path]]:
    """Return (interpreter with the project installed, environments that were tried)."""
    tried: list[Path] = []
    here = Path(sys.executable)
    if has_project(here):
        return here, tried
    for venv in VENV_CANDIDATES:
        py = venv_python(venv)
        tried.append(venv)
        if py.exists() and has_project(py):
            return py, tried
    return None, tried


def install(target: Path) -> Path:
    """Create the virtual environment if needed and install the project into it."""
    py = venv_python(target)
    if not py.exists():
        print(f"[setup] creating virtual environment at {target}")
        subprocess.run([sys.executable, "-m", "venv", str(target)], check=True)
    reqs = ["-r", str(REPO / "requirements.txt")]
    optional = REPO / "requirements-optional.txt"
    if optional.exists():
        reqs += ["-r", str(optional)]
    print("[setup] installing dependencies (several minutes on a first run)")
    subprocess.run([str(py), "-m", "pip", "install", "--upgrade", "pip"], check=True)
    subprocess.run([str(py), "-m", "pip", "install", *reqs, "-e", str(REPO)], check=True)
    return py


# ------------------------------------------------------------------ the model

def active_run() -> Path | None:
    """The bundle named in experiments/ACTIVE (written by onboarding and the UI's "Serve this model")."""
    f = REPO / "experiments" / "ACTIVE"
    try:
        run = REPO / "experiments" / f.read_text(encoding="utf-8").strip()
    except OSError:
        return None
    return run if (run / BUNDLE).is_file() and any(run.glob(f"*{CHECKPOINT_SUFFIX}")) else None


def run_dirs() -> list[Path]:
    """Experiment runs that hold a usable final checkpoint: the ACTIVE bundle, then results bundles, newest first."""
    root = REPO / "experiments"
    if not root.is_dir():
        return []
    active = active_run()
    runs = [d for d in root.iterdir() if d.is_dir() and any(d.glob(f"*{CHECKPOINT_SUFFIX}"))]
    return sorted(runs, key=lambda d: (d == active, (d / BUNDLE).is_file(), d.stat().st_mtime), reverse=True)


def run_profile(run: Path) -> str | None:
    """Profile the run was made with (results bundles record it)."""
    try:
        return json.loads((run / BUNDLE).read_text(encoding="utf-8")).get("profile")
    except (OSError, ValueError):
        return None


def pick_checkpoint(run: Path) -> Path | None:
    """The fusion checkpoint of a run: the one with the most branches in its name."""
    files = sorted(run.glob(f"*{CHECKPOINT_SUFFIX}"))
    if not files:
        return None
    return max(files, key=lambda p: (p.name.count("+"), p.stat().st_mtime))


def run_montage(run: Path) -> str | None:
    """Montage the run was trained on, read from its saved config."""
    cfg = run / RUN_CONFIG
    if not cfg.is_file():
        return None
    try:
        return json.loads(cfg.read_text(encoding="utf-8")).get("data", {}).get("montage")
    except (OSError, ValueError):
        return None


def build_cohort_and_train(py: Path, profile: str) -> None:
    """Demo 1: synthetic cohort (generate, validate, preprocess, features), then the experiment bundle, which
    trains every model, fits the biomarker reference statistics and writes RESULTS.md."""
    cohort = profile if profile.startswith("synthetic_") else "synthetic_cohort"
    steps = [
        ["scripts/build_cohort.py", "--profile", profile, "--cohort", cohort],
        ["scripts/run_experiments.py", "--profile", profile, "--cohort", cohort],
    ]
    for i, step in enumerate(steps, 1):
        print(f"\n[setup {i}/{len(steps)}] {' '.join(step)}")
        subprocess.run([str(py), *step], cwd=REPO, check=True)
    if not run_dirs():
        sys.exit("[setup] training finished but no checkpoint was found under experiments/")


# ---------------------------------------------------------------- the server

def port_is_free(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind(("127.0.0.1" if host == "0.0.0.0" else host, port))
            return True
        except OSError:
            return False


def wait_for_health(url: str, proc: subprocess.Popen, timeout: float = 180.0) -> dict | None:
    """Poll /health until the server answers, it dies, or the timeout passes."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        if proc.poll() is not None:
            return None
        try:
            with urllib.request.urlopen(url + "/health", timeout=2) as r:
                return json.loads(r.read().decode("utf-8"))
        except (urllib.error.URLError, OSError, ValueError):
            time.sleep(0.5)
    return None


def main() -> int:
    ap = argparse.ArgumentParser(description="Start the qEEG decision-support application.")
    ap.add_argument("--install", action="store_true", help="create/populate the virtual environment first")
    ap.add_argument("--setup", action="store_true", help="build the synthetic cohort and train a model first")
    ap.add_argument("--train", metavar="DATASET", help="check and train data/datasets/DATASET first, then serve it")
    ap.add_argument("--setup-anatomy", action="store_true", help="download the fsaverage template (one-time, ~430 MB)")
    ap.add_argument("--profile", default=os.environ.get("QEEG_PROFILE"),
                    help=f"configuration profile (default: the served run's, else {DEFAULT_PROFILE})")
    ap.add_argument("--watch", nargs="?", const="data/watched", default=None, metavar="DIR",
                    help="also analyse every recording dropped into DIR (default data/watched)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--run", help="experiments/<run> to serve instead of the newest one")
    ap.add_argument("--api-key", help="require this key in the X-API-Key header")
    ap.add_argument("--no-model", action="store_true", help="start without a checkpoint")
    ap.add_argument("--no-browser", action="store_true", help="do not open a browser")
    ap.add_argument("--check", action="store_true", help="print the plan and exit")
    ap.add_argument("--reload", action="store_true", help="restart the server when the source changes")
    args = ap.parse_args()

    try:    # keep our own messages in step with the server's when the output is redirected to a file
        sys.stdout.reconfigure(line_buffering=True)
    except (AttributeError, OSError):
        pass

    print("qEEG decision support - AI-generated support for qualified clinician review")
    print(f"repository: {REPO}")

    # 1. interpreter
    py, tried = find_interpreter()
    if py is None and args.install:
        py = install(VENV_CANDIDATES[0])
    if py is None:
        envs = "\n  ".join(str(v) for v in tried)
        print("\nNo Python with the project installed was found. Tried:\n  " + envs)
        print("\nFix it with one command:\n  python start.py --install")
        return 1
    print(f"python:     {py}")

    # 2. optional anatomy, data + training
    if args.setup_anatomy:
        print("[anatomy] fetching the MNE fsaverage template (one-time, ~430 MB) and checking nibabel")
        r = subprocess.run([str(py), "-c", "import nibabel, mne; print(mne.datasets.fetch_fsaverage(verbose='ERROR'))"], cwd=REPO)
        if r.returncode != 0:
            print("[anatomy] failed: install nibabel (pip install -r requirements-optional.txt) and retry")
            return 1
    if args.setup:
        build_cohort_and_train(py, args.profile or DEFAULT_PROFILE)
    if args.train:
        print(f"\n[train] python scripts/onboard_dataset.py train {args.train}")
        if subprocess.run([str(py), "scripts/onboard_dataset.py", "train", args.train], cwd=REPO).returncode != 0:
            print("[train] not done - the readiness report above says what to fix")
            return 2
        args.profile = None                      # serve the new bundle with its own profile

    # 3-5. serve; the UI's "Serve this model" (restart) makes the server exit with RESTART_CODE and we start again on
    #      the newly activated bundle (experiments/ACTIVE), keeping the watcher
    user_profile, first = args.profile, True
    watcher: subprocess.Popen | None = None
    try:
        while True:
            code, watcher = serve(py, args, first, watcher)
            if code != RESTART_CODE:
                return code
            print("-" * 70 + "\nrestarting on the newly activated model\n" + "-" * 70)
            args.run, args.profile, first = None, user_profile, False
    finally:
        if watcher is not None and watcher.poll() is None:
            watcher.terminate()


def serve(py: Path, args: argparse.Namespace, first: bool, watcher: subprocess.Popen | None,
          ) -> tuple[int, subprocess.Popen | None]:
    """Pick the model, start the server, wait for it; returns (exit code, watcher)."""
    # 3. model
    overrides = []
    checkpoint = stats = None
    montage = None
    if not args.no_model:
        run = Path(args.run) if args.run else None
        if run is not None and not run.is_absolute():
            run = REPO / run
        if run is None:
            runs = run_dirs()
            run = runs[0] if runs else None
        if run is None:
            print("\nNo trained model found under experiments/.")
            print("Build one with:   python start.py --setup        (synthetic cohort + training, ~15 min)")
            print("Or train your data set:   python start.py --train <name>   (docs/DATA_INTEGRATION_GUIDE.md)")
            print("Or start the UI without analysis:   python start.py --no-model")
            return 1, watcher
        checkpoint = pick_checkpoint(run)
        if checkpoint is None:
            print(f"\n{run} holds no *{CHECKPOINT_SUFFIX} checkpoint.")
            return 1, watcher
        overrides.append(f"api.checkpoint_path={checkpoint.relative_to(REPO).as_posix()}")
        if (run / STATS_NAME).is_file():
            stats = run / STATS_NAME
            overrides.append(f"api.reference_stats_path={stats.relative_to(REPO).as_posix()}")
        montage = run_montage(run)
        if montage:
            overrides.append(f"data.montage={montage}")
        if (run / BUNDLE).is_file():
            overrides.append(f"api.results_dir={run.relative_to(REPO).as_posix()}")
            args.profile = args.profile or run_profile(run)
        print(f"run:        {run.name}{'   (experiments/ACTIVE)' if run == active_run() else ''}")
        print(f"checkpoint: {checkpoint.name}")
        print(f"biomarkers: {STATS_NAME if stats else 'none fitted - every biomarker reports not_evaluable'}")
        print(f"montage:    {montage or 'from the profile'}")
    else:
        print("model:      none (--no-model): the page loads, analysis is unavailable")

    profile = args.profile or DEFAULT_PROFILE
    url = f"http://{'127.0.0.1' if args.host == '0.0.0.0' else args.host}:{args.port}"
    env = dict(os.environ, QEEG_PROFILE=profile, QEEG_SUPERVISED="1")
    if overrides:
        env["QEEG_OVERRIDES"] = ";".join(overrides)
    if args.api_key:
        env["QEEG_API_KEY"] = args.api_key
    cmd = [str(py), "-m", "uvicorn", "qeeg_pipeline.api.main:app",
           "--host", args.host, "--port", str(args.port)]
    if args.reload:
        cmd += ["--reload", "--reload-dir", str(REPO / "src")]

    print(f"profile:    {profile}")
    print(f"auth:       {'X-API-Key required on /api/* and the stage endpoints' if args.api_key else 'open (no API key)'}")
    print(f"url:        {url}/")
    if args.check:
        print("\n[--check] would run:\n  " + " ".join(cmd))
        print("  QEEG_OVERRIDES=" + env.get("QEEG_OVERRIDES", ""))
        return 0, watcher
    for _ in range(1 if first else 40):          # after a restart the old server may need a moment to free the port
        if port_is_free(args.host, args.port):
            break
        time.sleep(0.5)
    else:
        print(f"\nPort {args.port} is already in use. Stop that server or pass --port 8100.")
        return 1, watcher

    (REPO / "reports").mkdir(exist_ok=True)
    print("\nstarting the server (Ctrl+C to stop)\n" + "-" * 70)
    proc = subprocess.Popen(cmd, cwd=REPO, env=env)
    try:
        health = wait_for_health(url, proc)
        if health is None:
            proc.wait()
            print("-" * 70 + "\nThe server stopped before it became healthy; the log above says why.")
            return proc.returncode or 1, watcher
        kb = health.get("knowledge_base_status", "unknown")
        print("-" * 70)
        print(f"ready: montage {health.get('montage')} ({health.get('n_channels')} channels), "
              f"model {'loaded' if health.get('checkpoint_loaded') else 'NOT loaded'}, knowledge base {kb}")
        if kb != "VERIFIED":
            print(f"{kb} knowledge base: subtype definitions and treatment statements are NOT clinically verified.\n"
                  "Every output is watermarked; this is decision support for clinician review, not a diagnosis.")
        print(f"open: {url}/   (run history and reports are served from the same address)")
        if args.watch and watcher is None:
            folder = Path(args.watch) if Path(args.watch).is_absolute() else REPO / args.watch
            wenv = dict(os.environ, QEEG_API_URL=url, **({"QEEG_API_KEY": args.api_key} if args.api_key else {}))
            watcher = subprocess.Popen([str(py), "scripts/watch_folder.py", "--folder", str(folder)], cwd=REPO, env=wenv)
            out = os.environ.get("QEEG_OUTPUT_FOLDER") or "reports/n8n"
            print(f"watch:      drop recordings (.edf .bdf .gdf .vhdr .set .fif .csv) into {folder}; summaries and "
                  f"reports go to {out}/")
        print("-" * 70)
        if first and not args.no_browser:
            webbrowser.open(url + "/")
        proc.wait()
    except KeyboardInterrupt:
        print("\nstopping the server")
        for p_ in (watcher, proc):
            if p_ is None:
                continue
            p_.terminate()
            try:
                p_.wait(timeout=15)
            except subprocess.TimeoutExpired:
                p_.kill()
        return 0, None
    return proc.returncode or 0, watcher

if __name__ == "__main__":
    sys.exit(main())
