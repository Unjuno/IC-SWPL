#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mode="$1"
backend="$2"
if [[ "$backend" == "cuda" ]]; then
  input="requirements-colab.in"; lock="requirements.lock"; wheel_index=""
elif [[ "$backend" == "local-cuda" ]]; then
  input="requirements-local-cuda.in"; lock="requirements-local-cuda.lock"; wheel_index="https://download.pytorch.org/whl/cu124"
elif [[ "$backend" == "cpu" ]]; then
  input="requirements-cpu.in"; lock="requirements-cpu.lock"; wheel_index="https://download.pytorch.org/whl/cpu"
else
  echo "Usage: bash setup_env.sh resolve|install|check cuda|local-cuda|cpu" >&2; exit 2
fi
python3 -c 'import platform; assert platform.system()=="Linux" and platform.machine()=="x86_64"'
write_runtime_record() {
  runtime_python="${1:-python3}"
  {
    echo "# Observed in the current runtime; regenerated on every install."
    "$runtime_python" --version
    "$runtime_python" -c 'import platform; print(platform.platform(), platform.machine())'
    "$runtime_python" -c 'import importlib.util; s=importlib.util.find_spec("torch"); t=__import__("torch") if s else None; print("torch",t.__version__ if t else "unavailable"); print("torch_cuda_build",t.version.cuda if t else "unavailable")'
  } > "$lock.runtime.txt"
}
uv_tool_dir=""
uv_bin=""
system_site_cfg=""
restore_system_site_cfg=0
restore_system_site_packages() {
  if [[ "$restore_system_site_cfg" == "1" && -s "$system_site_cfg" ]]; then
    python3 - "$system_site_cfg" <<'PY'
from pathlib import Path
import sys

path = Path(sys.argv[1])
lines = path.read_text().splitlines()
key = "include-system-site-packages = "
matches = [i for i, line in enumerate(lines) if line.startswith(key)]
if len(matches) != 1:
    raise SystemExit("Expected one include-system-site-packages setting")
lines[matches[0]] = key + "true"
path.write_text("\n".join(lines) + "\n")
PY
    restore_system_site_cfg=0
  fi
}
cleanup_uv_tool() {
  restore_system_site_packages
  if [[ -n "$uv_tool_dir" && -d "$uv_tool_dir" ]]; then
    rm -rf -- "$uv_tool_dir"
  fi
}
trap cleanup_uv_tool EXIT
bootstrap_pinned_uv() {
  uv_tool_dir=$(mktemp -d "${TMPDIR:-/tmp}/ic-swpl-uv.XXXXXX")
  python3 -m pip install --disable-pip-version-check --no-deps --target "$uv_tool_dir" 'uv==0.10.0'
  uv_bin="$uv_tool_dir/bin/uv"
  [[ -x "$uv_bin" ]] || { echo "Pinned uv bootstrap did not create its executable" >&2; exit 2; }
  "$uv_bin" --version | grep -Fq 'uv 0.10.0' || { echo "Pinned uv bootstrap version mismatch" >&2; exit 2; }
}
check_cuda_overlay() {
  system_site_cfg="$venv_dir/pyvenv.cfg"
  [[ -s "$system_site_cfg" ]] || { echo "Missing CUDA virtual-environment configuration" >&2; exit 2; }
  # Colab's base image contains unrelated, conflicting package metadata. Check the
  # hash-locked project overlay without those inherited distributions, then restore
  # the base Torch visibility required for CUDA execution.
  restore_system_site_cfg=1
  python3 - "$system_site_cfg" false <<'PY'
from pathlib import Path
import sys

path = Path(sys.argv[1])
lines = path.read_text().splitlines()
key = "include-system-site-packages = "
matches = [i for i, line in enumerate(lines) if line.startswith(key)]
if len(matches) != 1:
    raise SystemExit("Expected one include-system-site-packages setting")
lines[matches[0]] = key + sys.argv[2]
path.write_text("\n".join(lines) + "\n")
PY
  "$uv_bin" pip check --python "$venv_dir/bin/python"
  restore_system_site_packages
}
current_python=$(python3 -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')
if [[ "$backend" == "cpu" && "$current_python" != "3.12" ]]; then
  echo "CPU reference lock pins the official CPython 3.12 Linux x86_64 PyTorch wheel; use Python 3.12" >&2
  exit 2
fi
venv_dir="${QWEN_VENV_DIR:-.venv-$backend}"
if [[ "$backend" == "local-cuda" && "$mode" == "install" ]]; then
  repo_fs=$(stat -f -c '%T' "$PWD")
  venv_probe=$(dirname "$venv_dir")
  while [[ ! -d "$venv_probe" ]]; do venv_probe=$(dirname "$venv_probe"); done
  venv_fs=$(stat -f -c '%T' "$venv_probe")
  if [[ "$repo_fs" == "v9fs" && "$venv_fs" == "v9fs" ]]; then
    echo "Refusing local CUDA environment install on the WSL Windows mount (v9fs); set QWEN_VENV_DIR to the Linux filesystem, e.g. \$HOME/.venvs/ic-swpl-local-cuda" >&2
    exit 2
  fi
fi
if [[ "$mode" == "resolve" ]]; then
  for artifact in "$lock" "$lock.python.txt" "$lock.runtime.txt"; do
    [[ ! -e "$artifact" ]] || {
      echo "Existing or partial lock set ($artifact); inspect/archive and remove the complete three-file set before resolving again" >&2
      exit 2
    }
  done
  if [[ "$backend" == "cuda" ]]; then
    bootstrap_pinned_uv
  elif [[ "$backend" == "local-cuda" || "$backend" == "cpu" ]]; then
    python3 -m venv ".resolver-$backend"
    ".resolver-$backend/bin/python" -m pip install 'uv==0.10.0'
    uv_bin=".resolver-$backend/bin/uv"
  else
    python3 -m venv ".resolver-$backend"
  fi
  if [[ "$backend" == "cuda" ]]; then
    "$uv_bin" pip compile --generate-hashes --python-version "$current_python" \
        --python-platform x86_64-manylinux_2_28 --index-url https://pypi.org/simple \
        --output-file "$lock" "$input"
  elif [[ "$backend" == "local-cuda" ]]; then
    "$uv_bin" pip compile --generate-hashes --python-version "$current_python" \
        --python-platform x86_64-manylinux_2_28 --index-url https://pypi.org/simple \
        --find-links "$wheel_index/torch/" --output-file "$lock" "$input"
      python3 - "$lock" <<'PY'
from pathlib import Path
import sys

lock = Path(sys.argv[1])
text = lock.read_text()
entry = "torch==2.6.0+cu124\n"
hashed_entry = (
    "torch==2.6.0+cu124 \\\n"
    "    --hash=sha256:a393b506844035c0dac2f30ea8478c343b8e95a429f06f3b3cadfc7f53adb597\n"
)
if text.count(entry) != 1:
    raise SystemExit("Expected exactly one pinned torch entry in local CUDA lock")
lock.write_text(text.replace(entry, hashed_entry))
PY
  elif [[ "$backend" == "cpu" ]]; then
    "$uv_bin" pip compile --generate-hashes --python-version "$current_python" \
        --python-platform x86_64-manylinux_2_28 --index-url https://pypi.org/simple \
        --output-file "$lock" "$input"
  else
    ".resolver-$backend/bin/python" -m pip install 'pip-tools==7.6.1' 'pip==26.2.2'
    ".resolver-$backend/bin/pip-compile" --generate-hashes --allow-unsafe --resolver=backtracking \
        --index-url https://pypi.org/simple --output-file "$lock" "$input"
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
    python3 -m venv --without-pip --system-site-packages "$venv_dir"
  else
    python3 -m venv "$venv_dir"
  fi
  if [[ "$backend" == "cuda" ]]; then
    bootstrap_pinned_uv
    "$uv_bin" pip install --python "$venv_dir/bin/python" --require-hashes -r "$lock"
  elif [[ "$backend" == "local-cuda" ]]; then
    "$venv_dir/bin/python" -m pip install --require-hashes --find-links "$wheel_index/torch/" -r "$lock"
  elif [[ "$backend" == "cpu" ]]; then
    "$venv_dir/bin/python" -m pip install --require-hashes --index-url https://pypi.org/simple \
        --find-links "$wheel_index/torch/" -r "$lock"
  else
    "$venv_dir/bin/python" -m pip install --require-hashes -r "$lock"
  fi
  if [[ "$backend" == "cuda" ]]; then
    check_cuda_overlay
  else
    "$venv_dir/bin/python" -m pip check
  fi
  if [[ "$backend" == "local-cuda" ]]; then
    "$venv_dir/bin/python" -c 'import torch; assert torch.version.cuda and torch.cuda.is_available(), "local CUDA runtime unavailable"'
  elif [[ "$backend" == "cpu" ]]; then
    "$venv_dir/bin/python" -c 'import torch; assert torch.__version__=="2.6.0+cpu" and torch.version.cuda is None, "CPU reference must use the pinned CPU-only PyTorch build"'
  fi
  write_runtime_record "$venv_dir/bin/python"
elif [[ "$mode" == "check" ]]; then
  [[ -x "$venv_dir/bin/python" ]] || { echo "Missing virtual environment: $venv_dir" >&2; exit 2; }
  if [[ "$backend" == "cuda" ]]; then
    bootstrap_pinned_uv
    check_cuda_overlay
  else
    "$venv_dir/bin/python" -m pip check
  fi
else
  echo "Unknown operation; use resolve, install, or check" >&2; exit 2
fi
