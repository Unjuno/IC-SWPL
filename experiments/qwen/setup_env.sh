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
python3.11 -c 'import sys,platform; assert sys.version_info[:2]==(3,11); assert platform.system()=="Linux" and platform.machine()=="x86_64"'
if [[ "$mode" == "resolve" ]]; then
  [[ ! -e "$lock" ]] || { echo "Existing lock; review before replacing" >&2; exit 2; }
  python3.11 -m venv ".resolver-$backend"
  ".resolver-$backend/bin/python" -m pip install 'pip-tools==7.4.1'
  ".resolver-$backend/bin/pip-compile" --generate-hashes --allow-unsafe --resolver=backtracking \
      --index-url https://pypi.org/simple --extra-index-url "$wheel_index" \
      --output-file "$lock" "$input"
elif [[ "$mode" == "install" ]]; then
  [[ -s "$lock" ]] || { echo "Resolve and review lock first" >&2; exit 2; }
  python3.11 -m venv ".venv-$backend"
  ".venv-$backend/bin/python" -m pip install --require-hashes -r "$lock"
  ".venv-$backend/bin/python" -m pip check
else
  echo "Unknown operation; use resolve or install" >&2; exit 2
fi
