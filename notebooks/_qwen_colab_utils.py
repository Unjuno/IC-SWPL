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
QWEN3_4B_PARAMETER_COUNT_ESTIMATE = 4_030_000_000


def require_profile_runtime(runtime, profile, measured, *, emulated_bf16):
    """Bind the notebook device to the reviewed profile and its own environment."""
    provenance = profile["provenance"]
    for key in ("git_commit", "code_tree_sha"):
        if not provenance.get(key) or provenance[key] != measured.get(key):
            raise ValueError(f"Profile environment lacks matching {key}")
    vram = profile["profile_inputs"]["total_vram_bytes"]
    gpu = measured.get("gpu")
    capability = measured.get("gpu_compute_capability")
    if (measured.get("device") != "cuda" or not isinstance(gpu, str) or not gpu.strip()
            or type(vram) is not int or vram <= 0 or vram != measured.get("vram_bytes")
            or not isinstance(capability, list) or len(capability) != 2
            or any(type(number) is not int or number < 0 for number in capability)
            or runtime.get("gpu") != gpu or runtime.get("gpu_vram_bytes") != vram
            or runtime.get("gpu_compute_capability") != capability):
        raise ValueError("Training hardware differs from the measured profile")
    if profile["profile_config"]["dtype"] == "bfloat16":
        if emulated_bf16:
            if (gpu != "Tesla T4" or capability != [7, 5]
                    or runtime.get("bf16_native_supported") is not False):
                raise ValueError("Emulated BF16 requires the reviewed T4 profile")
        elif capability[0] < 8 or runtime.get("bf16_native_supported") is not True:
            raise ValueError("Native BF16 profile requires native support")
        if measured.get("bf16_supported") is not True or runtime.get("bf16_supported") is not True:
            raise ValueError("BF16 unavailable for the reviewed profile")
    elif emulated_bf16 or profile["profile_config"]["dtype"] != "float32":
        raise ValueError("Precision differs from the reviewed profile")


def verify_snapshot_receipt(snapshot, observed, expected):
    """Match the freshly hashed weight shards and smaller files to a pinned receipt."""
    if any(not expected.get(key) or observed.get(key) != expected[key]
           for key in ("repo_id", "revision")):
        raise ValueError("snapshot model or revision differs from the pinned receipt")
    files = expected["files"]
    shards = observed["shards"]
    indexed = {name for name in files if name.endswith(".safetensors")}
    if (not indexed or len(files) != expected["file_count"]
            or len(shards) != len(indexed) or {item["file"] for item in shards} != indexed
            or observed["weight_index_sha256"] != files["model.safetensors.index.json"]["sha256"]):
        raise ValueError("snapshot index or set of shards differs from the pinned receipt")
    actual = {item["file"]: {"bytes": item["bytes"], "sha256": item["sha256"]} for item in shards}
    for name in files.keys() - indexed:
        if Path(name).name != name or name in (".", "..") or "\\" in name:
            raise ValueError("invalid snapshot receipt filename")
        path = Path(snapshot) / name
        with path.open("rb") as source:
            actual[name] = {"bytes": path.stat().st_size,
                            "sha256": hashlib.file_digest(source, "sha256").hexdigest()}
    if actual != files or sum(item["bytes"] for item in actual.values()) != expected["total_bytes"]:
        raise ValueError("snapshot file size or SHA-256 differs from the pinned receipt")
    return actual


def require_gpu_weight_memory_floor(environment, parameter_count, dtypes):
    """Reject a run when estimated raw model weights exceed currently free GPU VRAM.

    Passing this necessary weight-only floor does not imply enough memory for
    CUDA context, activations, KV cache, logits, or IC-SWPL tensors.
    """
    if not isinstance(environment, dict) or environment.get("cuda_available") is not True:
        raise RuntimeError("Qwen3-4B requires an available CUDA GPU")
    if type(parameter_count) is not int or parameter_count <= 0:
        raise ValueError("parameter_count must be a positive integer estimate")
    dtype_bytes = {"bfloat16": 2, "float32": 4}
    dtypes = tuple(dtypes)
    if not dtypes or any(dtype not in dtype_bytes for dtype in dtypes):
        raise ValueError("weight memory floor requires supported float32/bfloat16 dtypes")
    available = environment.get("gpu_vram_free_bytes")
    if type(available) is not int or available <= 0:
        raise RuntimeError("free CUDA device VRAM is unavailable")
    required = parameter_count * max(dtype_bytes[dtype] for dtype in dtypes)
    if available < required:
        raise RuntimeError(
            f"free GPU VRAM ({available} bytes) is below the estimated weight-only "
            f"floor ({required} bytes for {parameter_count} parameters and {dtypes}); "
            "no model or dataset was loaded. Passing this floor is not sufficient "
            "evidence that F1 fits."
        )
    return {"parameter_count_estimate": parameter_count, "dtypes": list(dtypes),
            "required_weight_bytes_floor": required, "gpu_vram_free_bytes": available,
            "gpu_vram_total_bytes": environment.get("gpu_vram_bytes"),
            "headroom_above_weight_floor_bytes": available - required,
            "weight_floor_passed": True, "execution_fit_proven": False}


def run(args, *, cwd=ROOT, check=True):
    return subprocess.run(args, cwd=cwd, check=check, text=True)


def ensure_repo():
    if not (ROOT / ".git").is_dir():
        run(["git", "clone", REPO_URL, str(ROOT)], cwd=ROOT.parent)
    return ROOT


def git_commit(repo=ROOT):
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()


def assert_clean_checkout(repo=ROOT):
    """Require committed code/config/lock provenance before research runs."""
    repo = Path(repo).resolve()
    status = subprocess.check_output(["git", "status", "--porcelain"], cwd=repo, text=True)
    if status.strip():
        raise RuntimeError(
            "Repository has uncommitted or untracked files. Review and commit the lock, "
            "configuration, and code, then reload this exact commit before running experiments."
        )
    return git_commit(repo)


def archive_and_remove_lock_set(repo, archive_root):
    """Archive and verify committed Colab locks before clearing them for re-resolution."""
    repo = Path(repo).resolve()
    archive_root = Path(archive_root)
    rel_lock_files = (
        "experiments/qwen/requirements.lock",
        "experiments/qwen/requirements.lock.python.txt",
        "experiments/qwen/requirements.lock.runtime.txt",
    )
    sources = {rel: repo / rel for rel in rel_lock_files}
    if any(not path.is_file() or path.is_symlink() for path in sources.values()):
        raise RuntimeError("All three regular lock/provenance files must exist before refresh")
    lock_sha = sha256(sources[rel_lock_files[0]])
    runtime_sha = sha256(sources[rel_lock_files[2]])
    archive_root.mkdir(parents=True, exist_ok=True)
    archive = archive_root / f"pre-refresh-{git_commit(repo)[:12]}-{lock_sha[:12]}-{runtime_sha[:12]}"

    def matches(folder):
        return folder.is_dir() and all(
            (folder / Path(rel).name).is_file()
            and sha256(sources[rel]) == sha256(folder / Path(rel).name)
            for rel in rel_lock_files
        )

    if not archive.exists():
        temporary = archive.with_name(archive.name + ".uploading")
        if temporary.exists():
            raise RuntimeError(f"Incomplete prior lock archive exists; inspect it before retrying: {temporary}")
        temporary.mkdir()
        for rel, source in sources.items():
            shutil.copy2(source, temporary / Path(rel).name)
        if not matches(temporary):
            raise IOError("runtime lock archive checksum verification failed; original lock files kept")
        temporary.replace(archive)
    if not matches(archive):
        raise RuntimeError(f"Existing pre-refresh lock archive differs; original lock files kept: {archive}")
    for source in sources.values():
        source.unlink()
    return {"archive": str(archive), "files": [Path(rel).name for rel in rel_lock_files],
            "lock_sha256": lock_sha, "runtime_sha256": runtime_sha}


def sync_checkout(repo=ROOT, lock_archive_root=None, branch="main"):
    """Fast-forward a Colab clone, preserving generated lock files unless verified safe.

    A first setup resolves three untracked lock/provenance files. After those files
    are archived and committed from another checkout, the existing Colab clone must
    be refreshed. A later runtime-specific re-resolution may modify the tracked lock
    files; those worktree-only edits are reset only when they exactly match both the
    fetched remote commit and a complete archive under the supplied artifact root.
    """
    repo = Path(repo).resolve()
    run(["git", "fetch", "origin", branch], cwd=repo)
    local = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
    remote_ref = f"origin/{branch}"
    remote = subprocess.check_output(["git", "rev-parse", remote_ref], cwd=repo, text=True).strip()
    if local == remote:
        return assert_clean_checkout(repo)
    subprocess.run(["git", "merge-base", "--is-ancestor", local, remote], cwd=repo, check=True)

    status = subprocess.check_output(
        ["git", "status", "--porcelain", "--untracked-files=all"], cwd=repo, text=True
    )
    entries = [(line[:2], line[3:]) for line in status.splitlines()]
    changed = [path for _, path in entries]
    rel_lock_files = [
        "experiments/qwen/requirements.lock",
        "experiments/qwen/requirements.lock.python.txt",
        "experiments/qwen/requirements.lock.runtime.txt",
    ]
    if changed:
        if not set(changed) <= set(rel_lock_files):
            raise RuntimeError("Colab clone has unrelated changes; archive/review them before updating")
        if any(code not in {"??", " M", " D"} for code, _ in entries):
            raise RuntimeError("Staged lock changes are not synchronized; preserve/review them first")
        remote_blob_ids = {}
        for rel in rel_lock_files:
            remote_blob_ids[rel] = subprocess.check_output(
                ["git", "rev-parse", f"{remote_ref}:{rel}"], cwd=repo, text=True
            ).strip()
        for code, rel in entries:
            local_path = repo / rel
            if code == " D":
                if local_path.exists():
                    raise RuntimeError(f"Unexpected lock path state while synchronizing: {rel}")
                continue
            if not local_path.is_file():
                raise RuntimeError(f"Local lock differs from fetched commit: {rel}")
            local_blob_id = subprocess.check_output(
                ["git", "hash-object", f"--path={rel}", str(local_path)],
                cwd=repo, text=True
            ).strip()
            if local_blob_id != remote_blob_ids[rel]:
                raise RuntimeError(f"Local lock differs from fetched commit: {rel}")
        if lock_archive_root is None:
            raise RuntimeError("lock archive root is required before replacing local locks")
        archive_root = Path(lock_archive_root)
        backed_up = False
        if archive_root.is_dir():
            for folder in archive_root.iterdir():
                if not folder.is_dir():
                    continue
                if all(
                    (folder / Path(rel).name).is_file()
                    and subprocess.check_output(
                        ["git", "hash-object", f"--path={rel}",
                         str(folder / Path(rel).name)],
                        cwd=repo, text=True
                    ).strip() == remote_blob_ids[rel]
                    for rel in rel_lock_files
                ):
                    backed_up = True
                    break
        if not backed_up:
            raise RuntimeError("No complete matching lock archive found; local files kept")
        for code, rel in entries:
            if code == "??":
                (repo / rel).unlink()
            else:
                run(["git", "restore", "--worktree", "--", rel], cwd=repo)

    run(["git", "pull", "--ff-only", "origin", branch], cwd=repo)
    return assert_clean_checkout(repo)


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
        "gpu_vram_free_bytes": None,
        "gpu_compute_capability": None,
        "cuda_arch_list": None,
        "bf16_supported": False,
        "bf16_native_supported": False,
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
        free_vram, _ = torch.cuda.mem_get_info(0)
        capability = (getattr(props, "major", None), getattr(props, "minor", None))
        record.update(gpu=props.name, gpu_vram_bytes=props.total_memory,
                      gpu_vram_free_bytes=free_vram,
                      gpu_compute_capability=(None if None in capability else list(capability)),
                      cuda_arch_list=sorted(torch.cuda.get_arch_list()),
                      bf16_supported=torch.cuda.is_bf16_supported(),
                      bf16_native_supported=(capability[0] is not None and capability[0] >= 8))
    if config_path:
        cfg_path = Path(config_path)
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        record["config_sha256"] = sha256(cfg_path)
        record["model"] = cfg["model"]
        record["tokenizer"] = cfg["tokenizer"]
        record["datasets"] = cfg["datasets"]
    return record


def persist_run(run_dir, artifact_root):
    """Copy one completed immutable run atomically into an artifact root."""
    src = Path(run_dir).resolve()
    dest_root = Path(artifact_root).resolve()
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
            raise IOError(f"artifact copy checksum mismatch: {rel}")
    temp.replace(dest)
    return dest
