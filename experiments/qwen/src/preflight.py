"""Inspect local dependencies and hardware only; never downloads a model or dataset."""
import argparse
import importlib.metadata as im
import json
from pathlib import Path
import platform
import subprocess
import sys
from .run import file_sha


def check_package_environment(backend, root):
    if backend == "cuda":
        subprocess.run(
            ["bash", str(root / "setup_env.sh"), "check", "cuda"],
            cwd=root,
            check=True,
        )
    else:
        subprocess.run([sys.executable, "-m", "pip", "check"], check=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--backend",choices=["cpu","cuda","local-cuda"],required=True)
    a=p.parse_args()
    root=Path(__file__).resolve().parents[1]
    lock_name={"cuda":"requirements.lock","cpu":"requirements-cpu.lock",
               "local-cuda":"requirements-local-cuda.lock"}[a.backend]
    lock=root/lock_name
    if not lock.is_file():
        raise SystemExit("unresolved hash lock: run setup_env.sh resolve then install in target environment")
    if platform.machine()!="x86_64" or platform.system()!="Linux":
        raise SystemExit("target lock requires Linux x86_64")
    runtime_name={"cuda":"requirements.lock.runtime.txt","cpu":"requirements-cpu.lock.runtime.txt",
                  "local-cuda":"requirements-local-cuda.lock.runtime.txt"}[a.backend]
    runtime=root/runtime_name
    runtime_text=runtime.read_text(encoding="utf-8") if runtime.is_file() else ""
    python_name={"cuda":"requirements.lock.python.txt","cpu":"requirements-cpu.lock.python.txt",
                 "local-cuda":"requirements-local-cuda.lock.python.txt"}[a.backend]
    python_record=root/python_name
    current_python=f"{sys.version_info.major}.{sys.version_info.minor}"
    if not python_record.is_file() or python_record.read_text(encoding="utf-8").strip()!=current_python:
        raise SystemExit("lock Python ABI mismatch: resolve a lock for this Python minor")
    if not runtime_text:
        raise SystemExit("runtime provenance mismatch: resolve a lock for this Python environment")
    recorded={}
    for line in runtime_text.splitlines():
        parts=line.split(maxsplit=1)
        if len(parts)==2 and parts[0] in {"torch","torch_cuda_build"}:
            recorded[parts[0]]=parts[1]
    import torch
    packages={name:im.version(name) for name in ("torch","transformers","datasets","numpy","safetensors","pytest","huggingface-hub")}
    from transformers import Qwen3ForCausalLM
    if packages["transformers"]!="4.52.4":
        raise SystemExit("candidate Transformers pin differs; update reviewed pins and lock")
    if a.backend in {"cuda","local-cuda"}:
        if not torch.cuda.is_available():
            raise SystemExit("CUDA unavailable")
        if a.backend=="local-cuda" and packages["torch"]!="2.6.0+cu124":
            raise SystemExit("local CUDA reference requires torch 2.6.0+cu124")
        if recorded.get("torch")!=torch.__version__ or recorded.get("torch_cuda_build")!=str(torch.version.cuda):
            raise SystemExit("PyTorch/CUDA differs from runtime lock record")
    elif packages["torch"]!="2.6.0+cpu":
        raise SystemExit("CPU reference requires torch 2.6.0+cpu")
    if a.backend=="cpu" and (torch.version.cuda is not None or torch.cuda.is_available()):
        raise SystemExit("CPU reference environment must not expose CUDA")
    check_package_environment(a.backend, root)
    report={"packages":packages,"lock_sha256":file_sha(lock),"python":sys.version,"cuda":torch.version.cuda}
    if a.backend in {"cuda","local-cuda"}:
        props=torch.cuda.get_device_properties(0)
        report.update(device=props.name,vram_bytes=props.total_memory,
                      bf16_supported=torch.cuda.is_bf16_supported())
    print(json.dumps(report,indent=2))


if __name__=="__main__":
    main()
