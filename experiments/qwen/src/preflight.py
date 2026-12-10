"""Inspect local dependencies and hardware only; never downloads a model or dataset."""
import argparse
import importlib.metadata as im
import json
from pathlib import Path
import platform
import subprocess
import sys
from .run import file_sha


def cuda_compatibility_probe(torch, device_index=0, *, run_kernel_smoke=False):
    """Check native architecture support; run a CUDA kernel only when explicitly approved."""
    props = torch.cuda.get_device_properties(device_index)
    capability = (int(props.major), int(props.minor))
    expected_arch = f"sm_{capability[0]}{capability[1]}"
    arch_list = sorted(torch.cuda.get_arch_list())
    compatible = sorted(
        (arch for arch in arch_list
         if arch.startswith(f"sm_{capability[0]}")
         and arch[3:].isdigit()
         and int(arch[3:]) <= capability[0] * 10 + capability[1]),
        key=lambda arch: int(arch[3:]),
    )
    if expected_arch not in arch_list and not compatible:
        raise SystemExit(
            f"PyTorch CUDA build has neither native {expected_arch} nor a "
            f"binary-compatible same-major architecture; found {arch_list}"
        )
    if not run_kernel_smoke:
        return expected_arch, arch_list, (
            "not_run" if expected_arch in arch_list else "compatible_cubin_smoke_required"
        )
    try:
        with torch.cuda.device(device_index):
            left = torch.tensor([[1.0, 2.0], [3.0, 4.0]], device=f"cuda:{device_index}")
            product = left @ left.T
            torch.cuda.synchronize(device_index)
            if not torch.equal(product, torch.tensor([[5.0, 11.0], [11.0, 25.0]],
                                                       device=f"cuda:{device_index}")):
                raise RuntimeError("CUDA matrix multiplication returned an unexpected result")
    except Exception as exc:
        raise SystemExit(f"basic CUDA kernel smoke failed: {type(exc).__name__}: {exc}") from exc
    return expected_arch, arch_list, (
        "pass" if expected_arch in arch_list else "pass_compatible_cubin"
    )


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
    p.add_argument("--backend",choices=["cpu","cpu-windows","cuda","local-cuda"],required=True)
    p.add_argument("--cuda-kernel-smoke", action="store_true",
                   help="execute and synchronize a tiny CUDA operation; use only inside a freshly approved GPU scope")
    a=p.parse_args()
    if a.cuda_kernel_smoke and a.backend=="cpu":
        p.error("--cuda-kernel-smoke requires a CUDA backend")
    root=Path(__file__).resolve().parents[1]
    lock_name={"cuda":"requirements.lock","cpu":"requirements-cpu.lock",
               "cpu-windows":"requirements-cpu-windows.lock",
               "local-cuda":"requirements-local-cuda.lock"}[a.backend]
    lock=root/lock_name
    if not lock.is_file():
        raise SystemExit("unresolved hash lock: run setup_env.sh resolve then install in target environment")
    expected_system="Windows" if a.backend=="cpu-windows" else "Linux"
    if platform.machine() not in {"x86_64","AMD64"} or platform.system()!=expected_system:
        raise SystemExit(f"target lock requires {expected_system} x86_64")
    runtime_name={"cuda":"requirements.lock.runtime.txt","cpu":"requirements-cpu.lock.runtime.txt",
                  "cpu-windows":"requirements-cpu-windows.lock.runtime.txt",
                  "local-cuda":"requirements-local-cuda.lock.runtime.txt"}[a.backend]
    runtime=root/runtime_name
    runtime_text=runtime.read_text(encoding="utf-8") if runtime.is_file() else ""
    python_name={"cuda":"requirements.lock.python.txt","cpu":"requirements-cpu.lock.python.txt",
                 "cpu-windows":"requirements-cpu-windows.lock.python.txt",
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
    elif a.backend=="cpu" and packages["torch"]!="2.6.0+cpu":
        raise SystemExit("CPU reference requires torch 2.6.0+cpu")
    elif a.backend=="cpu-windows" and packages["torch"]!="2.6.0":
        raise SystemExit("Windows CPU reference requires torch 2.6.0")
    if a.backend in {"cpu","cpu-windows"} and (torch.version.cuda is not None or torch.cuda.is_available()):
        raise SystemExit("CPU reference environment must not expose CUDA")
    check_package_environment(a.backend, root)
    report={"packages":packages,"lock_sha256":file_sha(lock),"python":sys.version,"cuda":torch.version.cuda}
    if a.backend in {"cuda","local-cuda"}:
        props=torch.cuda.get_device_properties(0)
        expected_arch, arch_list, kernel_smoke = cuda_compatibility_probe(
            torch, run_kernel_smoke=a.cuda_kernel_smoke)
        report.update(device=props.name,vram_bytes=props.total_memory,
                      gpu_compute_capability=[int(props.major), int(props.minor)],
                      cuda_arch_list=arch_list, native_cuda_arch=expected_arch,
                      cuda_kernel_smoke=kernel_smoke,
                      bf16_supported=torch.cuda.is_bf16_supported())
    print(json.dumps(report,indent=2))


if __name__=="__main__":
    main()
