"""Checksum-bound export of Colab runtime artifacts through the Colab CLI."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import stat
import tempfile
import zipfile


SCHEMA = 1
_INDEX = "colab_artifact_manifest.json"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _safe_name(name: str) -> None:
    if not isinstance(name, str):
        raise ValueError("artifact path must be text")
    path = PurePosixPath(name)
    raw_parts = name.split("/")
    if (not name or path.is_absolute() or "\\" in name or ":" in name
            or any(part in {"", ".", ".."} for part in raw_parts)):
        raise ValueError(f"unsafe artifact path: {name!r}")


def _source_files(root: Path) -> list[Path]:
    result = []
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise ValueError(f"Colab artifact tree contains a symlink: {path}")
        if path.is_file():
            if not path.resolve().is_relative_to(root):
                raise ValueError(f"artifact escapes its root: {path}")
            result.append(path)
        elif not path.is_dir():
            raise ValueError(f"Colab artifact tree contains a special file: {path}")
    if not result:
        raise ValueError("Colab artifact tree is empty")
    return result


def pack_runtime_artifacts(source_root, output_root, tag: str) -> dict:
    """Package complete, partial, or failed run artifacts for local CLI download.

    The output bundle is published by one atomic directory rename. Files are
    stored without compression so large tensor checkpoints are not recompressed.
    """
    if not isinstance(tag, str) or not re.fullmatch(r"[A-Za-z0-9._-]{1,80}", tag):
        raise ValueError("tag must contain only letters, digits, dot, underscore, or hyphen")
    source_input = Path(source_root)
    if source_input.is_symlink():
        raise ValueError("artifact source must not be a symlink")
    source = source_input.resolve(strict=True)
    if not source.is_dir():
        raise ValueError("artifact source must be a regular directory")
    output = Path(output_root).resolve()
    if output == source or output.is_relative_to(source):
        raise ValueError("artifact output must be outside the source tree")
    files = _source_files(source)
    entries = []
    for path in files:
        relative = path.relative_to(source).as_posix()
        _safe_name(relative)
        entries.append({"path": relative, "size_bytes": path.stat().st_size,
                        "sha256": _sha256(path)})
    index = {"schema": SCHEMA, "tag": tag, "source_name": source.name,
             "file_count": len(entries), "total_bytes": sum(x["size_bytes"] for x in entries),
             "files": entries}

    output.mkdir(parents=True, exist_ok=True)
    destination = output / tag
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"artifact bundle already exists; preserve it and choose a new tag: {destination}")
    staging = Path(tempfile.mkdtemp(prefix=f".{tag}.", dir=output))
    try:
        archive = staging / f"{tag}.zip"
        with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_STORED,
                             allowZip64=True) as bundle:
            for path, entry in zip(files, entries):
                bundle.write(path, entry["path"])
            bundle.writestr(_INDEX, json.dumps(index, ensure_ascii=False,
                                               sort_keys=True, indent=2) + "\n")
        manifest = {**index, "archive": archive.name, "archive_sha256": _sha256(archive)}
        manifest_path = staging / f"{tag}.manifest.json"
        with manifest_path.open("w", encoding="utf-8", newline="\n") as stream:
            stream.write(json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        with archive.open("r+b") as stream:
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(staging, destination)
        if os.name != "nt":
            parent_fd = os.open(output, os.O_RDONLY)
            try:
                os.fsync(parent_fd)
            finally:
                os.close(parent_fd)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return {"archive": destination / archive.name,
            "manifest": destination / f"{tag}.manifest.json",
            "archive_sha256": manifest["archive_sha256"],
            "file_count": len(entries), "total_bytes": manifest["total_bytes"]}


def verify_runtime_artifacts(archive_path, manifest_path) -> dict:
    archive = Path(archive_path)
    manifest_path = Path(manifest_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if (not isinstance(manifest, dict) or manifest.get("schema") != SCHEMA
            or manifest.get("archive") != archive.name
            or not re.fullmatch(r"[0-9a-f]{64}", str(manifest.get("archive_sha256", "")))
            or _sha256(archive) != manifest["archive_sha256"]):
        raise ValueError("artifact archive checksum or manifest identity mismatch")
    files = manifest.get("files")
    if not isinstance(files, list) or not files or manifest.get("file_count") != len(files):
        raise ValueError("malformed artifact manifest")
    if (any(not isinstance(item, dict) for item in files)
            or type(manifest.get("total_bytes")) is not int
            or manifest["total_bytes"] != sum(item.get("size_bytes", -1) for item in files)):
        raise ValueError("malformed artifact manifest")
    expected = {}
    for item in files:
        if (not isinstance(item, dict) or type(item.get("size_bytes")) is not int
                or item["size_bytes"] < 0
                or not re.fullmatch(r"[0-9a-f]{64}", str(item.get("sha256", "")))):
            raise ValueError("malformed artifact file record")
        name = item.get("path")
        _safe_name(name)
        if name == _INDEX or name in expected:
            raise ValueError("duplicate or reserved artifact path")
        expected[name] = item
    with zipfile.ZipFile(archive, "r") as bundle:
        infos = bundle.infolist()
        names = [info.filename for info in infos]
        if len(names) != len(set(names)) or set(names) != set(expected) | {_INDEX}:
            raise ValueError("artifact archive members differ from manifest")
        embedded = json.loads(bundle.read(_INDEX).decode("utf-8"))
        comparable = {key: value for key, value in manifest.items()
                      if key not in {"archive", "archive_sha256"}}
        if embedded != comparable:
            raise ValueError("embedded artifact index differs from sidecar manifest")
        for info in infos:
            _safe_name(info.filename)
            mode = info.external_attr >> 16
            if stat.S_ISLNK(mode) or info.is_dir() or info.compress_type != zipfile.ZIP_STORED:
                raise ValueError(f"unsupported artifact member type: {info.filename}")
            if info.filename == _INDEX:
                continue
            record = expected[info.filename]
            if info.file_size != record["size_bytes"]:
                raise ValueError(f"artifact size mismatch: {info.filename}")
            digest = hashlib.sha256()
            with bundle.open(info, "r") as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(block)
            if digest.hexdigest() != record["sha256"]:
                raise ValueError(f"artifact content checksum mismatch: {info.filename}")
    return {"verified": True, "archive": str(archive), "manifest": str(manifest_path),
            "file_count": len(files), "total_bytes": manifest["total_bytes"],
            "archive_sha256": manifest["archive_sha256"]}


def extract_runtime_artifacts(archive_path, manifest_path, destination) -> dict:
    report = verify_runtime_artifacts(archive_path, manifest_path)
    destination = Path(destination).resolve()
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"extraction destination already exists: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{destination.name}.", dir=destination.parent))
    try:
        with zipfile.ZipFile(archive_path, "r") as bundle:
            for info in bundle.infolist():
                if info.filename == _INDEX:
                    continue
                _safe_name(info.filename)
                target = staging.joinpath(*PurePosixPath(info.filename).parts)
                target.parent.mkdir(parents=True, exist_ok=True)
                flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
                fd = os.open(target, flags, 0o600)
                with os.fdopen(fd, "wb") as out, bundle.open(info, "r") as source:
                    shutil.copyfileobj(source, out, 1024 * 1024)
                    out.flush()
                    os.fsync(out.fileno())
        os.replace(staging, destination)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return {**report, "extracted_to": str(destination)}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    verify = sub.add_parser("verify")
    verify.add_argument("--archive", required=True)
    verify.add_argument("--manifest", required=True)
    extract = sub.add_parser("extract")
    extract.add_argument("--archive", required=True)
    extract.add_argument("--manifest", required=True)
    extract.add_argument("--destination", required=True)
    args = parser.parse_args(argv)
    if args.command == "verify":
        result = verify_runtime_artifacts(args.archive, args.manifest)
    else:
        result = extract_runtime_artifacts(args.archive, args.manifest, args.destination)
    print(json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
