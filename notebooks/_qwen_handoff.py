"""Create and verify a compact, checksum-bound local-evaluation handoff."""
import hashlib
import json
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import re
import shutil
import stat
import tempfile
import zipfile


CHECKPOINT_AUDIT_FIELDS = (
    "run_dir", "status", "arm", "seed", "configured_steps", "step", "timestamp",
    "path", "sha256", "metrics_offset", "metrics_sha256", "uncheckpointed_log_bytes",
    "base_sha", "fallback_generation", "inference_artifact_sha256",
)


def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _json(path):
    with Path(path).open(encoding="utf-8") as source:
        return json.load(source)


def _safe_member(name):
    path = PurePosixPath(name)
    windows_path = PureWindowsPath(name)
    if (path.is_absolute() or windows_path.is_absolute() or windows_path.drive
            or "\\" in name or ":" in name or not path.parts
            or any(part in {"", ".", ".."} for part in path.parts)):
        raise ValueError(f"unsafe archive path: {name}")


def _regular_file(root, rel):
    candidate = root / rel
    current = candidate
    while current == root or root in current.parents:
        if current.is_symlink():
            raise ValueError(f"unsafe handoff symlink: {rel}")
        if current == root:
            break
        current = current.parent
    path = candidate.resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError(f"missing or unsafe handoff file: {rel}")
    return path


def _canonical_sha(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                     separators=(",", ":")).encode("utf-8")).hexdigest()


def _metrics_chain_digest(contents):
    previous=hashlib.sha256(b"").hexdigest()
    if contents and not contents.endswith(b"\n"):
        raise ValueError("training metrics prefix is not a complete line")
    for record in contents.splitlines(keepends=True):
        previous=hashlib.sha256(b"IC-SWPL-metrics-v1\0"+
                                bytes.fromhex(previous)+record).hexdigest()
    return previous


def _validate_watcher_audit(watcher, checkpoint_audit):
    """Require the independent checkpoint-watch restore audit to match the CLI audit."""
    if (not isinstance(watcher, dict) or watcher.get("schema") != 1
            or watcher.get("state") != "passed"
            or type(watcher.get("command_exit_code")) is not int
            or watcher["command_exit_code"] != 0
            or not isinstance(watcher.get("final_audit"), dict)):
        raise ValueError("handoff requires a passed checkpoint watcher audit")
    cli_audit = checkpoint_audit.get("result") if isinstance(checkpoint_audit, dict) else None
    final_audit = watcher["final_audit"]
    if (not isinstance(cli_audit, dict)
            or any(final_audit.get(key) != cli_audit.get(key) for key in CHECKPOINT_AUDIT_FIELDS)):
        raise ValueError("handoff checkpoint watcher audit differs from CLI checkpoint audit")


def require_normal_training_budget(report, out, seed, arms, *, t4=False):
    """Bind a fresh ledger audit to every expected normal-training run in order."""
    from src.approval_budget import normal_training_job, normal_training_scope
    expected = [(normal_training_job(arm, seed, t4), "train", "complete",
                 str((Path(out) / "train" / f"{arm}_{seed}").resolve())) for arm in arms]
    jobs = report.get("jobs")
    if (report.get("scope_kind") != normal_training_scope(seed, t4)
            or report.get("job_count") != 5 or len(expected) != 5
            or report.get("failed_jobs") != []
            or any(report.get(key) is not False for key in (
                "command_budget_exceeded", "work_budget_exceeded", "total_scope_exceeded"))
            or not isinstance(jobs, list)
            or [(job.get("approval_job"), job.get("command"), job.get("status"),
                 job.get("run_path")) for job in jobs] != expected):
        raise ValueError("approval ledger must cover the five completed training runs within budget")


def require_normal_training_restore(run_dir, arm, seed, cli, watcher, independent):
    """Compare the notebook's fresh restore with both independently saved receipts."""
    run = Path(run_dir).resolve()
    if _json(run / "status.json").get("state") != "complete" or cli.get("state") != "passed":
        raise ValueError(f"training or CLI checkpoint audit incomplete for {run}")
    _validate_watcher_audit(watcher, cli)
    restored = json.loads(json.dumps(independent, default=os.fspath))
    expected = {"run_dir": str(run), "status": "complete", "arm": arm, "seed": seed,
                "step": 100, "configured_steps": 100, "uncheckpointed_log_bytes": 0}
    if (not set(CHECKPOINT_AUDIT_FIELDS).issubset(restored)
            or any(restored.get(key) != value for key, value in expected.items())
            or restored.get("fallback_generation") is not False
            or restored != cli["result"] or restored != watcher["final_audit"]):
        raise ValueError(f"fresh restore conflicts with training identity, CLI or watcher for {run}")
    return restored


def pack_handoff(run_dir, data_dir, out_dir, tag):
    """Pack evaluation and timing-audit artifacts; verify upstream hashes before writing."""
    run = Path(run_dir).resolve()
    data = Path(data_dir).resolve()
    out = Path(out_dir).resolve()
    if not re.fullmatch(r"[A-Za-z0-9._-]{1,80}", tag):
        raise ValueError("tag must contain only letters, digits, dot, underscore, or hyphen")
    run_record = _json(run / "run.json")
    config = _json(run / "config.json")
    environment = _json(run / "environment.json")
    resource_metrics = _json(run / "resource_metrics.json")
    checkpoint = _json(run / "checkpoint.json")
    status = _json(run / "status.json")
    checkpoint_audit = _json(run / "checkpoint_audit.json")
    checkpoint_watch = _json(run / "checkpoint_watch.json")
    run_data = _json(run / "data_manifest.json")
    if run_record.get("command") != "train" or status.get("state") != "complete":
        raise ValueError("handoff requires a completed training run")
    audit=checkpoint_audit.get("result") if isinstance(checkpoint_audit,dict) else None
    if (not isinstance(checkpoint_audit,dict) or checkpoint_audit.get("state")!="passed"
            or not isinstance(audit,dict)
            or audit.get("run_dir")!=str(run) or audit.get("status")!="complete"
            or audit.get("arm")!=run_record.get("arm") or audit.get("seed")!=run_record.get("seed")
            or audit.get("configured_steps")!=config.get("steps")
            or audit.get("step")!=config.get("steps")
            or audit.get("uncheckpointed_log_bytes")!=0):
        raise ValueError("handoff requires a passed checkpoint audit for this completed run")
    _validate_watcher_audit(checkpoint_watch, checkpoint_audit)
    generation=audit.get("path")
    generation_sha=audit.get("sha256")
    if not isinstance(generation,str):
        raise ValueError("checkpoint audit generation identity is malformed")
    generation_path=Path(generation)
    if not generation_path.is_absolute():
        generation_path=run/generation_path
    generation_path=generation_path.resolve()
    generation=generation_path.name
    generation_match=re.fullmatch(r"training_state\.step(\d{8})\.\d{20}\.pt",generation)
    if (generation_path.parent!=run or generation_match is None
            or int(generation_match.group(1))!=audit.get("step")
            or not isinstance(generation_sha,str) or not re.fullmatch(r"[0-9a-f]{64}",generation_sha)):
        raise ValueError("checkpoint audit generation identity is malformed")
    generation_path=_regular_file(run,generation)
    sidecar_path=_regular_file(run,generation+".sha256")
    sidecar_fields=sidecar_path.read_text(encoding="ascii").split()
    if (sha256_file(generation_path)!=generation_sha or len(sidecar_fields)!=2
            or sidecar_fields!=[generation_sha,generation]):
        raise ValueError("checkpoint audit optimizer generation checksum mismatch")
    metrics_path=_regular_file(run,"train_metrics.jsonl")
    metrics_offset=audit.get("metrics_offset")
    metrics_sha=audit.get("metrics_sha256")
    if (type(metrics_offset) is not int or metrics_offset<0
            or not isinstance(metrics_sha,str) or not re.fullmatch(r"[0-9a-f]{64}",metrics_sha)):
        raise ValueError("checkpoint audit metrics boundary is malformed")
    with metrics_path.open("rb") as stream:
        metrics_prefix=stream.read(metrics_offset)
    if (len(metrics_prefix)!=metrics_offset or _metrics_chain_digest(metrics_prefix)!=metrics_sha
            or audit.get("inference_artifact_sha256")!=checkpoint.get("artifact_sha")
            or audit.get("base_sha")!=run_record.get("base_sha")):
        raise ValueError("checkpoint audit log boundary or inference artifact mismatch")
    if _canonical_sha(config) != run_record.get("config_sha"):
        raise ValueError("run/config checksum mismatch")
    if (run_record.get("arm") not in config.get("arms", [])
            or run_record.get("seed") not in config.get("seeds", [])):
        raise ValueError("run arm/seed falls outside its config")
    if not isinstance(environment, dict) or not isinstance(resource_metrics, dict):
        raise ValueError("handoff lacks environment or resource timing records")
    if run_record.get("arm") != checkpoint.get("arm") or run_record.get("seed") != checkpoint.get("seed"):
        raise ValueError("run/checkpoint arm or seed mismatch")
    for key in ("seed", "config_sha", "git_commit", "code_tree_sha"):
        if run_record.get(key) != checkpoint.get(key):
            raise ValueError(f"run/checkpoint {key} mismatch")
    required = {"run.json", "config.json", "environment.json", "resource_metrics.json",
                "checkpoint.json", "checkpoint_audit.json", "checkpoint_watch.json",
                "status.json", "data_manifest.json"}
    optimization = run_record.get("optimization")
    if not isinstance(optimization, dict) or checkpoint.get("optimization") != optimization:
        raise ValueError("handoff lacks matching optimization evidence metadata")
    profile = _json(run / "optimization_profile.json")
    decision = _json(run / "optimization_decision.json")
    if (_canonical_sha(profile)!=optimization.get("profile_sha256")
            or _canonical_sha(decision)!=optimization.get("decision_sha256")
            or decision.get("profile_results_sha256")!=optimization.get("profile_sha256")
            or profile.get("provenance",{}).get("git_commit")!=optimization.get("profile_commit")
            or (decision.get("selected_chunk"),decision.get("selected_recompute"),
                decision.get("selected_optimizer_backend"),decision.get("selected_attention_backend"))!=
               (optimization.get("selected_chunk"), optimization.get("selected_recompute"),
                optimization.get("selected_optimizer_backend"),optimization.get("selected_attention_backend"))):
        raise ValueError("handoff optimization evidence checksum or selection mismatch")
    required.update({"optimization_profile.json","optimization_decision.json"})
    if checkpoint.get("arm") == "sft":
        model_manifest = _json(run / "model_manifest.json")
        if _canonical_sha(model_manifest) != checkpoint.get("artifact_sha"):
            raise ValueError("SFT manifest checksum does not match checkpoint metadata")
        for rel, expected_sha in model_manifest.get("files", {}).items():
            if sha256_file(_regular_file(run, rel)) != expected_sha:
                raise ValueError(f"SFT file checksum mismatch: {rel}")
        required.add("model_manifest.json")
        required.update(model_manifest.get("files", {}))
    else:
        required.add("controller.safetensors")
        if sha256_file(_regular_file(run, "controller.safetensors")) != checkpoint.get("artifact_sha"):
            raise ValueError("controller checksum does not match checkpoint metadata")
    data_manifest = _json(data / "manifest.json")
    dedup_audit = _json(data / "dedup_audit.json")
    if (not isinstance(dedup_audit,dict)
            or dedup_audit.get("method")!="word trigram Jaccard >= .85"
            or not isinstance(dedup_audit.get("train_dev_pairs"),list)
            or not isinstance(dedup_audit.get("policy"),str)):
        raise ValueError("train/dev deduplication audit is missing or malformed")
    if run_data.get("source") != data_manifest.get("source"):
        raise ValueError("run/data source mismatch")
    for split in ("train", "dev"):
        rel = f"{split}.jsonl"
        if (run_data.get("files", {}).get(split) != data_manifest.get("files", {}).get(split)
                or sha256_file(_regular_file(data, rel)) != data_manifest["files"][split]):
            raise ValueError(f"run/data {split} split checksum mismatch")
    entries = []
    for prefix, root, rels in (("checkpoint", run, sorted(required)),
                               ("data", data, ["manifest.json", "train.jsonl", "dev.jsonl",
                                               "dedup_audit.json"])):
        for rel in rels:
            path = _regular_file(root, rel)
            name = f"{prefix}/{Path(rel).as_posix()}"
            _safe_member(name)
            entries.append({"path": name, "size_bytes": path.stat().st_size, "sha256": sha256_file(path)})
    out.mkdir(parents=True, exist_ok=True)
    archive = out / f"{tag}.zip"
    manifest_path = out / f"{tag}.manifest.json"
    if archive.exists() or manifest_path.exists():
        raise FileExistsError(f"handoff destination already exists; choose a new tag: {tag}")
    fd, archive_tmp_name = tempfile.mkstemp(prefix=f".{tag}.", suffix=".zip.tmp", dir=out)
    os.close(fd)
    fd, manifest_tmp_name = tempfile.mkstemp(prefix=f".{tag}.", suffix=".manifest.tmp", dir=out)
    os.close(fd)
    archive_published = False
    try:
        with zipfile.ZipFile(archive_tmp_name, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as bundle:
            for item in entries:
                prefix, rel = item["path"].split("/", 1)
                bundle.write((run if prefix == "checkpoint" else data) / rel, item["path"])
        with zipfile.ZipFile(archive_tmp_name) as bundle:
            bad = bundle.testzip()
            if bad:
                raise ValueError(f"zip integrity failure: {bad}")
        record = {"schema": 2, "archive": archive.name, "archive_sha256": sha256_file(archive_tmp_name),
              "run": {key: run_record.get(key) for key in
                      ("arm", "seed", "git_commit", "code_tree_sha", "config_sha","base_sha")},
              "entries": entries}
        Path(manifest_tmp_name).write_text(json.dumps(record, sort_keys=True, indent=2) + "\n", encoding="utf-8")
        # Windows requires a write-capable descriptor for fsync; keep the
        # durability barrier explicit on every supported local platform.
        with Path(manifest_tmp_name).open("r+b") as handle:
            os.fsync(handle.fileno())
        os.replace(archive_tmp_name, archive)
        archive_published = True
        os.replace(manifest_tmp_name, manifest_path)
    except Exception:
        # The final destinations were verified absent above. If publishing the
        # manifest fails after the archive rename, remove only this invocation's
        # unpaired archive so the tag can be retried without touching prior data.
        if archive_published:
            archive.unlink(missing_ok=True)
        raise
    finally:
        for temporary in (archive_tmp_name, manifest_tmp_name):
            if os.path.exists(temporary):
                os.unlink(temporary)
    return {"archive": str(archive), "manifest": str(manifest_path),
            "archive_sha256": record["archive_sha256"], "files": len(entries)}


def verify_handoff(archive_path, manifest_path):
    """Verify the downloaded archive and every member without extracting it."""
    archive = Path(archive_path)
    record = _json(manifest_path)
    if (not isinstance(record,dict) or record.get("schema") not in {1, 2}
            or archive.name != record.get("archive")):
        raise ValueError("handoff archive/manifest identity mismatch")
    if not isinstance(record.get("archive_sha256"),str) or not re.fullmatch(
            r"[0-9a-f]{64}",record["archive_sha256"]):
        raise ValueError("invalid handoff archive checksum field")
    if sha256_file(archive) != record.get("archive_sha256"):
        raise ValueError("handoff archive checksum mismatch")
    expected = {}
    entries=record.get("entries")
    if not isinstance(entries,list) or not entries:
        raise ValueError("handoff manifest has no file entries")
    for item in entries:
        if (not isinstance(item,dict) or not isinstance(item.get("path"),str)
                or type(item.get("size_bytes")) is not int or item["size_bytes"]<0
                or not isinstance(item.get("sha256"),str)
                or not re.fullmatch(r"[0-9a-f]{64}",item["sha256"])):
            raise ValueError("invalid handoff file entry")
        _safe_member(item["path"])
        if item["path"] in expected:
            raise ValueError("invalid or duplicate handoff manifest entry")
        expected[item["path"]] = item
    required_data={"data/manifest.json","data/train.jsonl","data/dev.jsonl",
                   "data/dedup_audit.json"}
    if not required_data<=set(expected):
        raise ValueError("handoff lacks train/dev data or its deduplication audit")
    if record["schema"] == 2 and "checkpoint/checkpoint_watch.json" not in expected:
        raise ValueError("schema-2 handoff lacks its checkpoint watcher audit")
    with zipfile.ZipFile(archive) as bundle:
        members=bundle.infolist()
        names=[item.filename for item in members]
        if (len(names)!=len(expected) or len(set(names))!=len(names)
                or set(names)!=set(expected)):
            raise ValueError("handoff archive contents differ from manifest")
        for item in members:
            mode=item.external_attr >> 16
            kind=stat.S_IFMT(mode)
            if item.is_dir() or (item.create_system==3 and kind not in (0,stat.S_IFREG)):
                raise ValueError(f"non-regular handoff archive member: {item.filename}")
        if bundle.testzip() is not None:
            raise ValueError("handoff archive contains a corrupt member")
        for name, item in expected.items():
            h = hashlib.sha256()
            size = 0
            with bundle.open(name) as source:
                for block in iter(lambda: source.read(1024 * 1024), b""):
                    size += len(block)
                    h.update(block)
            if size != item["size_bytes"] or h.hexdigest() != item["sha256"]:
                raise ValueError(f"handoff file checksum mismatch: {name}")
        try:
            run_record=json.loads(bundle.read("checkpoint/run.json").decode("utf-8"))
            checkpoint=json.loads(bundle.read("checkpoint/checkpoint.json").decode("utf-8"))
            status=json.loads(bundle.read("checkpoint/status.json").decode("utf-8"))
            checkpoint_audit=json.loads(bundle.read("checkpoint/checkpoint_audit.json").decode("utf-8"))
            checkpoint_watch=(json.loads(bundle.read("checkpoint/checkpoint_watch.json").decode("utf-8"))
                             if record["schema"] == 2 else None)
            config=json.loads(bundle.read("checkpoint/config.json").decode("utf-8"))
            profile=json.loads(bundle.read("checkpoint/optimization_profile.json").decode("utf-8"))
            decision=json.loads(bundle.read("checkpoint/optimization_decision.json").decode("utf-8"))
            data_manifest=json.loads(bundle.read("data/manifest.json").decode("utf-8"))
            run_data_manifest=json.loads(bundle.read("checkpoint/data_manifest.json").decode("utf-8"))
            dedup_audit=json.loads(bundle.read("data/dedup_audit.json").decode("utf-8"))
        except (KeyError,UnicodeDecodeError,json.JSONDecodeError) as exc:
            raise ValueError("handoff lacks valid run/checkpoint/status metadata") from exc
        if not all(isinstance(item,dict) for item in (run_record,checkpoint,status,
                                                        checkpoint_audit,config,data_manifest,
                                                        profile,decision,run_data_manifest,dedup_audit)):
            raise ValueError("handoff run/checkpoint/status/audit/config metadata must be objects")
        config_sha=_canonical_sha(config)
        if (run_record.get("config_sha")!=config_sha or checkpoint.get("config_sha")!=config_sha):
            raise ValueError("handoff config checksum does not match run/checkpoint provenance")
        optimization=run_record.get("optimization")
        if not isinstance(optimization,dict) or checkpoint.get("optimization")!=optimization:
            raise ValueError("handoff optimization metadata is missing or inconsistent")
        selected=(decision.get("selected_chunk"),decision.get("selected_recompute"),
                  decision.get("selected_optimizer_backend"),decision.get("selected_attention_backend"))
        recorded=(optimization.get("selected_chunk"),optimization.get("selected_recompute"),
                  optimization.get("selected_optimizer_backend"),optimization.get("selected_attention_backend"))
        configured=(config.get("chunk"),config.get("recompute"),
                    config.get("optimizer_backend"),config.get("attention_backend"))
        if (_canonical_sha(profile)!=optimization.get("profile_sha256")
                or _canonical_sha(decision)!=optimization.get("decision_sha256")
                or decision.get("profile_results_sha256")!=optimization.get("profile_sha256")
                or profile.get("provenance",{}).get("git_commit")!=optimization.get("profile_commit")
                or selected!=recorded or configured!=recorded):
            raise ValueError("handoff optimization profile/decision differs from selected training config")
        for component in ("model","tokenizer"):
            identity=config.get(component)
            if (not isinstance(identity,dict) or not isinstance(identity.get("id"),str)
                    or not identity["id"] or not isinstance(identity.get("revision"),str)
                    or not re.fullmatch(r"[0-9a-f]{40}",identity["revision"])):
                raise ValueError(f"handoff lacks a pinned {component} identity")
        expected_source={"datasets":config.get("datasets"),"data_seed":config.get("data_seed"),
                         "train_per_task":config.get("train_per_task"),
                         "dev_per_task":config.get("dev_per_task")}
        if data_manifest.get("source")!=expected_source:
            raise ValueError("handoff dataset revisions/counts differ from the archived training config")
        if (dedup_audit.get("method")!="word trigram Jaccard >= .85"
                or not isinstance(dedup_audit.get("train_dev_pairs"),list)
                or not isinstance(dedup_audit.get("policy"),str)):
            raise ValueError("handoff train/dev deduplication audit is malformed")
        if data_manifest!=run_data_manifest:
            raise ValueError("handoff run/data manifest mismatch")
        for split in ("train","dev"):
            try:
                split_bytes=bundle.read(f"data/{split}.jsonl")
                expected_sha=data_manifest.get("files",{}).get(split)
            except KeyError as exc:
                raise ValueError(f"handoff is missing the {split} data split") from exc
            if not isinstance(expected_sha,str) or hashlib.sha256(split_bytes).hexdigest()!=expected_sha:
                raise ValueError(f"handoff {split} data does not match its manifest")
        if run_record.get("command")!="train" or status.get("state")!="complete":
            raise ValueError("handoff does not contain a completed training run")
        audit=checkpoint_audit.get("result")
        if (checkpoint_audit.get("state")!="passed" or not isinstance(audit,dict)
                or audit.get("status")!="complete" or audit.get("arm")!=run_record.get("arm")
                or audit.get("seed")!=run_record.get("seed")
                or audit.get("step")!=config.get("steps")
                or audit.get("configured_steps")!=config.get("steps")
                or audit.get("uncheckpointed_log_bytes")!=0
                or audit.get("inference_artifact_sha256")!=checkpoint.get("artifact_sha")):
            raise ValueError("handoff checkpoint audit does not match completed model artifacts")
        if record["schema"] == 2:
            _validate_watcher_audit(checkpoint_watch, checkpoint_audit)
        provenance_keys=("arm","seed","git_commit","code_tree_sha","config_sha","base_sha")
        embedded_run={key:run_record.get(key) for key in provenance_keys}
        if record.get("run")!=embedded_run:
            raise ValueError("handoff manifest provenance differs from archived run")
        if any(checkpoint.get(key)!=run_record.get(key) for key in provenance_keys):
            raise ValueError("handoff run/checkpoint provenance mismatch")
        if run_record.get("arm")=="sft":
            model_manifest=json.loads(bundle.read("checkpoint/model_manifest.json").decode("utf-8"))
            if _canonical_sha(model_manifest)!=checkpoint.get("artifact_sha"):
                raise ValueError("handoff SFT manifest differs from checkpoint artifact hash")
            for relative,expected_sha in model_manifest.get("files",{}).items():
                try:
                    payload=bundle.read(f"checkpoint/{relative}")
                except KeyError as exc:
                    raise ValueError(f"handoff SFT artifact is missing: {relative}") from exc
                if hashlib.sha256(payload).hexdigest()!=expected_sha:
                    raise ValueError(f"handoff SFT artifact checksum mismatch: {relative}")
        else:
            controller_sha=hashlib.sha256(bundle.read("checkpoint/controller.safetensors")).hexdigest()
            if controller_sha!=checkpoint.get("artifact_sha"):
                raise ValueError("handoff controller bytes differ from checkpoint artifact hash")
    return {"verified": True, "archive_sha256": record["archive_sha256"],
            "files": len(expected), "run": record.get("run")}


def extract_handoff(archive_path, manifest_path, destination):
    """Verify a handoff, extract it into a new directory, and recheck extracted bytes."""
    archive = Path(archive_path).resolve()
    manifest_path = Path(manifest_path).resolve()
    destination = Path(destination).resolve()
    verification = verify_handoff(archive, manifest_path)
    if destination.exists():
        raise FileExistsError(f"handoff extraction destination already exists: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".{destination.name}.", dir=destination.parent))
    try:
        record = _json(manifest_path)
        with zipfile.ZipFile(archive) as bundle:
            for item in record["entries"]:
                _safe_member(item["path"])
                target = temporary.joinpath(*PurePosixPath(item["path"]).parts)
                target.parent.mkdir(parents=True, exist_ok=True)
                digest = hashlib.sha256()
                size = 0
                with bundle.open(item["path"]) as source, target.open("xb") as output:
                    for block in iter(lambda: source.read(1024 * 1024), b""):
                        output.write(block)
                        digest.update(block)
                        size += len(block)
                    output.flush()
                    os.fsync(output.fileno())
                if size != item["size_bytes"] or digest.hexdigest() != item["sha256"]:
                    raise ValueError(f"extracted handoff member checksum mismatch: {item['path']}")
        os.replace(temporary, destination)
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    return {**verification, "destination": str(destination),
            "checkpoint": str(destination / "checkpoint"),
            "data": str(destination / "data")}
