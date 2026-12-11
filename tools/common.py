"""Shared by the command-line tools: where Infinigen is, and how to run a Blender job with its Python."""
from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def infinigen_dir() -> Path:
    """$INFINIGEN_DIR, else the folder recorded by tools/install.sh, else ~/infinigen."""
    d = os.environ.get("INFINIGEN_DIR")
    rec = ROOT / ".infinigen_dir"
    if not d and rec.exists():
        d = rec.read_text().strip()
    d = Path(d or "~/infinigen").expanduser().resolve()
    if not (d / ".venv/bin/python").exists():
        sys.exit(f"Infinigen not found in {d}: run tools/install.sh, or set INFINIGEN_DIR to its folder.")
    return d


def default_mem() -> str:
    """RAM limit for heavy jobs: 36 GB, or 85 % of the machine's RAM if that is less."""
    total_gb = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30
    return f"{int(min(36, 0.85 * total_gb))}G"


def clean_env(**extra) -> dict:
    env = dict(os.environ, **extra)
    env.pop("PYTHONPATH", None)          # e.g. a sourced ROS workspace would leak its packages into Blender
    return env


def run_blender(script: Path, args: list, log: Path, mem: str | None = None, timeout: int = 7200) -> str:
    """Run a script with Infinigen's Python, from Infinigen's folder, under tools/capped.sh. Output goes to `log`.
    Returns the output; stops the program with a readable message if the job fails."""
    ig = infinigen_dir()
    cmd = [str(ROOT / "tools/capped.sh"), str(ig / ".venv/bin/python"), str(script), *[str(a) for a in args]]
    return _run(cmd, ig, log, clean_env(MEM=mem or default_mem(), TIMEOUT=str(timeout)))


def run_python(args: list, log: Path) -> str:
    """Run the project's own Python from the project folder."""
    return _run([sys.executable, *[str(a) for a in args]], ROOT, log, clean_env())


class JobFailed(RuntimeError):
    pass


def _run(cmd, cwd, log: Path, env) -> str:
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "w") as f:
        rc = subprocess.run(cmd, cwd=cwd, env=env, stdout=f, stderr=subprocess.STDOUT).returncode
    out = log.read_text(errors="replace")
    if rc != 0:
        why = {137: " (killed: it needed more memory than the limit, see --mem)", 124: " (timed out)"}.get(rc, "")
        tail = "\n    ".join(out.strip().splitlines()[-12:])
        raise JobFailed(f"failed with exit code {rc}{why}. Full log: {log}\n    {tail}")
    return out


class step:
    """with step("text"): prints the text, then the time it took."""
    def __init__(self, text):
        self.text = text

    def __enter__(self):
        self.t = time.time()
        print(f"{self.text} ...", end=" ", flush=True)

    def __exit__(self, et, *_):
        s = time.time() - self.t
        print(("FAILED" if et else "done") + f" ({s / 60:.1f} min)" if s >= 90 else
              ("FAILED" if et else "done") + f" ({s:.0f} s)", flush=True)
