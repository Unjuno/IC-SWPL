#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mode="$1"
backend="$2"
if [[ "$backend" == "cuda" ]]; then
  input="requirements-colab.in"; lock="requirements.lock"; wheel_index=""
elif [[ "$backend" == "cpu" ]]; then
  input="requirements-cpu.in"; lock="requirements-cpu.lock"; wheel_index="https://download.pytorch.org/whl/cpu"
else
  echo "Usage: bash setup_env.sh resolve|install cuda|cpu" >&2; exit 2
fi
python3 -c 'import platform; assert platform.system()=="Linux" and platform.machine()=="x86_64"'
write_runtime_record() {
  {
    echo "# Observed in the current runtime; regenerated on every install."
    python3 --version
    python3 -c 'import platform; print(platform.platform(), platform.machine())'
    python3 -c 'import importlib.util; s=importlib.util.find_spec("torch"); t=__import__("torch") if s else None; print("torch",t.__version__ if t else "unavailable"); print("torch_cuda_build",t.version.cuda if t else "unavailable")'
  } > "$lock.runtime.txt"
}
current_python=$(python3 -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')
if [[ "$mode" == "resolve" ]]; then
  for artifact in "$lock" "$lock.python.txt" "$lock.runtime.txt"; do
    [[ ! -e "$artifact" ]] || {
      echo "Existing or partial lock set ($artifact); inspect/archive and remove the complete three-file set before resolving again" >&2
      exit 2
    }
  done
  python3 -m venv ".resolver-$backend"
  if [[ "$backend" == "cuda" ]]; then
    ".resolver-$backend/bin/python" -m pip install 'uv==0.10.0'
    ".resolver-$backend/bin/uv" pip compile --generate-hashes --python-version "$current_python" \
        --python-platform x86_64-manylinux_2_28 --index-url https://pypi.org/simple \
        --output-file "$lock" "$input"
  else
    ".resolver-$backend/bin/python" -m pip install 'pip-tools==7.6.1' 'pip==26.2.2'
    ".resolver-$backend/bin/pip-compile" --generate-hashes --allow-unsafe --resolver=backtracking \
        --index-url https://pypi.org/simple --extra-index-url "$wheel_index" --output-file "$lock" "$input"
  fi
  printf '%s\n' "$current_python" > "$lock.python.txt"
  write_runtime_record
elif [[ "$mode" == "install" ]]; then
  [[ -s "$lock" ]] || { echo "Resolve and review lock first" >&2; exit 2; }
  [[ -s "$lock.python.txt" ]] || { echo "Missing lock Python provenance; resolve lock in a supported runtime first" >&2; exit 2; }
  lock_python=$(cat "$lock.python.txt")
  [[ "$lock_python" == "$current_python" ]] || { echo "Lock Python runtime mismatch; resolve again for this Python minor" >&2; exit 2; }
  if [[ "$backend" == "cuda" ]]; then
    [[ -s "$lock.runtime.txt" ]] || { echo "Missing CUDA runtime provenance; resolve lock in the target runtime first" >&2; exit 2; }
    for key in torch torch_cuda_build; do
      expected=$(awk -v key="$key" '$1 == key {print $2}' "$lock.runtime.txt")
      actual=$(python3 -c 'import importlib.util; s=importlib.util.find_spec("torch"); t=__import__("torch") if s else None; print((t.__version__ if t else "unavailable") if __import__("sys").argv[1]=="torch" else (t.version.cuda if t else "unavailable"))' "$key")
      [[ -n "$expected" && "$actual" == "$expected" ]] || { echo "Base $key differs from resolved lock runtime; resolve in this runtime" >&2; exit 2; }
    done
  fi
  if [[ "$backend" == "cuda" ]]; then
    python3 -m venv --system-site-packages ".venv-$backend"
  else
    python3 -m venv ".venv-$backend"
  fi
  ".venv-$backend/bin/python" -m pip install --require-hashes -r "$lock"
  ".venv-$backend/bin/python" -m pip check
  write_runtime_record
else
  echo "Unknown operation; use resolve or install" >&2; exit 2
fi
