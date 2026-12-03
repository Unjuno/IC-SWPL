"""Inspect local dependencies and hardware only; never downloads a model or dataset."""
import argparse
import importlib.metadata as im
import json
from pathlib import Path
import platform
import subprocess
import sys
from .run import file_sha


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--backend",choices=["cpu","cuda"],required=True)
    a=p.parse_args()
    root=Path(__file__).resolve().parents[1]
    lock=root/("requirements.lock" if a.backend=="cuda" else "requirements-cpu.lock")
    if not lock.is_file():
        raise SystemExit("unresolved hash lock: run setup_env.sh resolve then install in target environment")
    if sys.version_info[:2]!=(3,11) or platform.machine()!="x86_64" or platform.system()!="Linux":
        raise SystemExit("target lock requires Linux x86_64 Python 3.11")
    import torch
    packages={name:im.version(name) for name in ("torch","transformers","datasets","numpy","safetensors","pytest","huggingface-hub")}
    from transformers import Qwen3ForCausalLM
    expected_torch="2.6.0+cu124" if a.backend=="cuda" else "2.6.0+cpu"
    if packages["torch"]!=expected_torch or packages["transformers"]!="4.52.4":
        raise SystemExit("unexpected torch/transformers versions")
    subprocess.run([sys.executable,"-m","pip","check"],check=True)
    report={"packages":packages,"lock_sha256":file_sha(lock),"python":sys.version,"cuda":torch.version.cuda}
    if a.backend=="cuda":
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise SystemExit("CUDA/BF16 unavailable")
        props=torch.cuda.get_device_properties(0)
        report.update(device=props.name,vram_bytes=props.total_memory)
    print(json.dumps(report,indent=2))


if __name__=="__main__":
    main()
