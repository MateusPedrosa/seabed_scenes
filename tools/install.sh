#!/usr/bin/env bash
# Install what the scenes need: this project's Python environment, and Infinigen (the exact version used here).
#   tools/install.sh [INFINIGEN_FOLDER]          default folder: ~/infinigen
# Safe to run again: finished parts are skipped.
set -euo pipefail

COMMIT=53033dd55c7191cbc436be6ffbb63c026935a509    # Infinigen 1.26.0
ROOT=$(cd "$(dirname "$0")/.." && pwd)
IG=${1:-${INFINIGEN_DIR:-$HOME/infinigen}}
unset PYTHONPATH VIRTUAL_ENV          # packages of another environment (e.g. ROS) must not leak in

for c in git uv g++ make; do
    command -v "$c" >/dev/null || { echo "'$c' is not installed: see 'Install' in README.md"; exit 1; }
done

echo "== 1/2  Project environment ($ROOT/.venv)"
[ -x "$ROOT/.venv/bin/python" ] || uv venv --python 3.12 "$ROOT/.venv"
uv pip install --python "$ROOT/.venv/bin/python" -r "$ROOT/requirements.txt"

echo "== 2/2  Infinigen ($IG)"
if [ ! -e "$IG" ]; then
    git clone https://github.com/princeton-vl/infinigen.git "$IG"
    git -C "$IG" checkout --quiet "$COMMIT"
elif [ "$(git -C "$IG" rev-parse HEAD 2>/dev/null)" != "$COMMIT" ]; then
    echo "$IG already exists but is not Infinigen at commit ${COMMIT:0:7}."
    echo "Give another folder: tools/install.sh <folder>"
    exit 1
fi
IG=$(cd "$IG" && pwd)
git -C "$IG" submodule update --init --recursive
[ -x /usr/local/cuda/bin/nvcc ] || echo "note: no CUDA compiler in /usr/local/cuda, so terrain will be made on the CPU (slower)"
[ -x "$IG/.venv/bin/python" ] || uv venv --python 3.11 "$IG/.venv"
if ! (cd "$IG" && .venv/bin/python -c "import bpy, infinigen.terrain" >/dev/null 2>&1 && ls src/infinigen/terrain/lib/cpu/elements/ground.so >/dev/null 2>&1); then
    (cd "$IG" && INFINIGEN_MINIMAL_INSTALL=False INFINIGEN_INSTALL_TERRAIN=True INFINIGEN_INSTALL_PERF=True \
        uv pip install --python .venv/bin/python -c "$ROOT/tools/infinigen_versions.txt" -e ".[terrain,vis]")
fi
(cd "$IG" && .venv/bin/python -c "import bpy, infinigen.terrain; from infinigen.infinigen_gpl.extras.diff_growth import build_diff_growth" >/dev/null)
echo "$IG" > "$ROOT/.infinigen_dir"
echo
echo "Installed. Next: .venv/bin/python tools/setup_assets.py"
