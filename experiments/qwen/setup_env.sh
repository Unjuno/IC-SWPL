#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mode="$1"
backend="$2"
if [[ "$backend" == "cuda" ]]; then
  input="requirements.in"; lock="requirements.lock"; wheel_index="https://download.pytorch.org/whl/cu124"
elif [[ "$backend" == "cpu" ]]; then
  input="requirements-cpu.in"; lock="requirements-cpu.lock"; wheel_index="https://download.pytorch.org/whl/cpu"
else
  echo "Usage: bash setup_env.sh resolve|install cuda|cpu" >&2; exit 2
fi
python3 -c 'import platform; assert platform.system()=="Linux" and platform.machine()=="x86_64"'
if [[ "$mode" == "resolve" ]]; then
  [[ ! -e "$lock" ]] || { echo "Existing lock; review before replacing" >&2; exit 2; }
  python3 -m venv ".resolver-$backend"
  ".resolver-$backend/bin/python" -m pip install 'pip-tools==7.4.1'
  ".resolver-$backend/bin/pip-compile" --generate-hashes --allow-unsafe --resolver=backtracking \
      --index-url https://pypi.org/simple --extra-index-url "$wheel_index" \
      --output-file "$lock" "$input"
  {
    echo "# Generated in current runtime; do not reuse across Python/CUDA platforms."
    python3 --version
    python3 -c 'import platform; print(platform.platform(), platform.machine())'
    python3 -c 'import importlib.util; s=importlib.util.find_spec("torch"); t=__import__("torch") if s else None; print("torch",t.__version__ if t else "unavailable"); print("torch_cuda_build",t.version.cuda if t else "unavailable")'
  } > "$lock.runtime.txt"
elif [[ "$mode" == "install" ]]; then
  [[ -s "$lock" ]] || { echo "Resolve and review lock first" >&2; exit 2; }
  [[ -s "$lock.runtime.txt" ]] || { echo "Missing runtime provenance; resolve lock in this environment first" >&2; exit 2; }
  recorded_python=$(awk 'NR==2 {print $2}' "$lock.runtime.txt")
  current_python=$(python3 -c 'import platform; print(platform.python_version())')
  [[ "$recorded_python" == "$current_python" ]] || { echo "Lock Python runtime mismatch; resolve again in this environment" >&2; exit 2; }
  python3 -m venv ".venv-$backend"
  ".venv-$backend/bin/python" -m pip install --require-hashes -r "$lock"
  ".venv-$backend/bin/python" -m pip check
else
  echo "Unknown operation; use resolve or install" >&2; exit 2
fi
