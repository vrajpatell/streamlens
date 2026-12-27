#!/usr/bin/env bash
# Install a wheel in clean environments and use it the way a new user would.
#   scripts/check_wheel.sh dist/streamlens_ml-*.whl
set -euo pipefail
wheel=$(realpath "$1")
python=${PYTHON_VERSION:-3.12}
work=$(mktemp -d)
server=
cleanup() { [ -z "$server" ] || kill "$server" 2>/dev/null || true; rm -rf "$work"; }
trap cleanup EXIT
cd "$work"   # so that the checkout cannot be imported by accident
export STREAMLENS_HOME="$work/store"

echo "== core only"
uv venv -q --python "$python" core
uv pip install -q --python core "$wheel"
core/bin/python - <<'PY'
import sys
import streamlens as sl
from streamlens.demo import classify_shapes, classify_shapes_fixed, regression_scene

heavy = {"fastapi", "torch", "gradio", "transformers", "PIL", "av"} & set(sys.modules)
assert not heavy, heavy
with sl.record("wheel") as recording:
    session = recording.run(classify_shapes, source=regression_scene(150), output="predictions")
assert session.replay(classify_shapes_fixed).first_divergence == 120
PY
if core/bin/streamlens demo --no-browser 2> err; then echo "demo must fail without [ui]"; exit 1; fi
grep -q 'streamlens-ml\[ui\]' err

echo "== with [ui]"
uv venv -q --python "$python" ui
uv pip install -q --python ui "$wheel[ui]"
for template in webcam audio text benchmark custom; do
    ui/bin/streamlens init "$template" --template "$template" > /dev/null
done
ui/bin/streamlens doctor
ui/bin/streamlens demo --no-browser --port 7979 > demo.log 2>&1 &
server=$!
for _ in $(seq 60); do
    if curl -fsS localhost:7979/api/health > /dev/null 2>&1; then break; fi
    sleep 0.5
done
curl -fsS localhost:7979/ | grep -q '<div id="root">'
asset=$(curl -fsS localhost:7979/ | grep -o 'assets/[^"]*\.js' | head -1)
curl -fsS -o /dev/null "localhost:7979/$asset"
curl -fsS localhost:7979/api/sessions | grep -q demo-regression
ui/bin/streamlens compare demo-regression "demo-regression / shapes-candidate" --json > /dev/null && exit 1 || [ $? = 3 ]
echo "The wheel works."
