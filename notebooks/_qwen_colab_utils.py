"""Small shared helpers for the thin Colab notebooks."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys


REPO_URL = "https://github.com/Unjuno/IC-SWPL.git"
EXPECTED_HANDOFF = "0d149df4063adb6cdfffd3af96b493834c73b3f4"
ROOT = Path(os.environ.get("IC_SWPL_ROOT", "/content/IC-SWPL"))


def run(args, *, cwd=ROOT, check=True):
    return subprocess.run(args, cwd=cwd, check=check, text=True)


def ensure_repo():
    if not (ROOT / ".git").is_dir():
        run(["git", "clone", REPO_URL, str(ROOT)], cwd=ROOT.parent)
    return ROOT


def git_commit():
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()


def assert_clean_checkout():
    """Require committed code/config/lock provenance before research runs."""
    status = subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True)
    if status.strip():
        raise RuntimeError(
            "Repository has uncommitted or untracked files. Review and commit the lock, "
            "configuration, and code, then reload this exact commit before running experiments."
        )
    return git_commit()


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def environment_record(config_path=None):
    import importlib.metadata as metadata
    import torch

    try:
        import psutil
        memory = psutil.virtual_memory()
        ram_total_bytes, ram_available_bytes = memory.total, memory.available
    except ImportError:
        # Colab normally has psutil, but keep the required RAM snapshot available
        # with Python's POSIX interface when the base image omits that package.
        try:
            page_size = os.sysconf("SC_PAGE_SIZE")
            ram_total_bytes = page_size * os.sysconf("SC_PHYS_PAGES")
            ram_available_bytes = page_size * os.sysconf("SC_AVPHYS_PAGES")
        except (AttributeError, OSError, ValueError):
            ram_total_bytes, ram_available_bytes = None, None
    try:
        disk = shutil.disk_usage("/")
    except OSError:
        disk = None
    try:
        driver = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
            text=True,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        driver = None
    record = {
        "git_commit": git_commit(),
        "expected_handoff_commit": EXPECTED_HANDOFF,
        "python": sys.version,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "torch_cuda_build": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "gpu": None,
        "gpu_vram_bytes": None,
        "bf16_supported": False,
        "nvidia_smi": driver,
        "cpu_logical_count": os.cpu_count(),
        "ram_total_bytes": ram_total_bytes,
        "ram_available_bytes": ram_available_bytes,
        "disk_total_bytes": None if disk is None else disk.total,
        "disk_free_bytes": None if disk is None else disk.free,
        "packages": {},
    }
    for name in ("torch", "transformers", "datasets", "numpy", "safetensors", "pytest", "huggingface-hub"):
        try:
            record["packages"][name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            record["packages"][name] = None
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        record.update(gpu=props.name, gpu_vram_bytes=props.total_memory,
                      bf16_supported=torch.cuda.is_bf16_supported())
    if config_path:
        cfg_path = Path(config_path)
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        record["config_sha256"] = sha256(cfg_path)
        record["model"] = cfg["model"]
        record["tokenizer"] = cfg["tokenizer"]
        record["datasets"] = cfg["datasets"]
    return record


def persist_run(run_dir, drive_root):
    """Copy one completed immutable run atomically onto mounted Drive."""
    src = Path(run_dir).resolve()
    dest_root = Path(drive_root).resolve()
    dest_root.mkdir(parents=True, exist_ok=True)
    dest = dest_root / src.name
    temp = dest_root / (src.name + ".uploading")
    if dest.exists():
        raise FileExistsError(dest)
    if temp.exists():
        raise FileExistsError(temp)
    shutil.copytree(src, temp)
    for path in sorted(p for p in temp.rglob("*") if p.is_file()):
        rel = path.relative_to(temp).as_posix()
        original = src / rel
        if sha256(path) != sha256(original):
            shutil.rmtree(temp)
            raise IOError(f"Drive copy checksum mismatch: {rel}")
    temp.replace(dest)
    return dest
