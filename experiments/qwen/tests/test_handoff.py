import copy
import hashlib
import json
import stat
import sys
from pathlib import Path
import zipfile

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "notebooks"))
import _qwen_handoff as handoff_module
from _qwen_handoff import _safe_member, extract_handoff, pack_handoff, verify_handoff


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make_handoff_inputs(root):
    run = root / "run"
    data = root / "data"
    run.mkdir(); data.mkdir()
    train = data / "train.jsonl"; train.write_text('{"id":"tr"}\n', encoding="utf-8")
    dev = data / "dev.jsonl"; dev.write_text('{"id":"dv"}\n', encoding="utf-8")
    datasets={"gsm8k":{"id":"gsm8k-fixture","subset":"main","revision":"a"*40},
              "arc":{"id":"arc-fixture","subset":"ARC-Challenge","revision":"b"*40}}
    data_source={"datasets":datasets,"data_seed":17,"train_per_task":1,"dev_per_task":1}
    manifest = {"source": data_source, "files": {"train": sha(train), "dev": sha(dev)}}
    (data / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (data / "dedup_audit.json").write_text(json.dumps({
        "method":"word trigram Jaccard >= .85","train_dev_pairs":[],
        "policy":"review before confirmation; no silent exclusion"}),encoding="utf-8")
    (run / "data_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    controller = run / "controller.safetensors"; controller.write_bytes(b"controller-payload")
    profile = {"provenance": {"git_commit": "d" * 40}, "variants": []}
    decision = {"profile_results_sha256": hashlib.sha256(json.dumps(
        profile, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
        "selected_chunk": 65536, "selected_recompute": True,
        "selected_optimizer_backend":"default","selected_attention_backend":"sdpa"}
    optimization = {"profile_sha256": decision["profile_results_sha256"],
                    "decision_sha256": hashlib.sha256(json.dumps(
                        decision, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
                    "profile_commit": "d" * 40, "selected_chunk": 65536,
                    "selected_recompute": True,"selected_optimizer_backend":"default",
                    "selected_attention_backend":"sdpa"}
    (run / "optimization_profile.json").write_text(json.dumps(profile), encoding="utf-8")
    (run / "optimization_decision.json").write_text(json.dumps(decision), encoding="utf-8")
    config = {"stage":"dev","arms":["swpl_corr"],"seeds":[101],"steps":1,
              "model":{"id":"Qwen/Qwen3-0.6B","revision":"c"*40},
              "tokenizer":{"id":"Qwen/Qwen3-0.6B","revision":"c"*40},
              "datasets":datasets,"data_seed":17,"train_per_task":1,"dev_per_task":1,
              "chunk":65536,"recompute":True,"optimizer_backend":"default",
              "attention_backend":"sdpa"}
    (run / "config.json").write_text(json.dumps(config), encoding="utf-8")
    (run / "environment.json").write_text(json.dumps({"device":"cuda:0"}), encoding="utf-8")
    (run / "resource_metrics.json").write_text(json.dumps({"timing_components":{}}), encoding="utf-8")
    record = {"command": "train", "arm": "swpl_corr", "seed": 101,
              "git_commit": "a" * 40, "code_tree_sha": "b" * 64,
              "config_sha": handoff_module._canonical_sha(config),"base_sha":"c"*64,
              "optimization": optimization}
    checkpoint = {"arm": "swpl_corr", "seed": 101, "config_sha": record["config_sha"],
                  "git_commit": "a" * 40, "code_tree_sha": "b" * 64,"base_sha":"c"*64,
                  "artifact_sha": sha(controller), "optimization": optimization}
    (run / "run.json").write_text(json.dumps(record), encoding="utf-8")
    (run / "checkpoint.json").write_text(json.dumps(checkpoint), encoding="utf-8")
    (run / "status.json").write_text('{"state":"complete"}', encoding="utf-8")
    generation_name="training_state.step00000001.00000000000000000001.pt"
    generation=run/generation_name
    generation.write_bytes(b"optimizer-state")
    generation_sha=sha(generation)
    Path(str(generation)+".sha256").write_text(f"{generation_sha}  {generation_name}\n",encoding="ascii")
    metrics=b'{"step":1}\n'
    (run/"train_metrics.jsonl").write_bytes(metrics)
    metrics_sha=hashlib.sha256(b"").hexdigest()
    metrics_sha=hashlib.sha256(b"IC-SWPL-metrics-v1\0"+bytes.fromhex(metrics_sha)+metrics).hexdigest()
    audit={"state":"passed","result":{"run_dir":str(run.resolve()),"status":"complete",
        "arm":"swpl_corr","seed":101,"configured_steps":1,"step":1,
        "path":str(generation.resolve()),"sha256":generation_sha,
        "base_sha":"c"*64,
        "metrics_offset":len(metrics),"metrics_sha256":metrics_sha,
        "uncheckpointed_log_bytes":0,"inference_artifact_sha256":sha(controller)}}
    (run/"checkpoint_audit.json").write_text(json.dumps(audit),encoding="utf-8")
    (run/"checkpoint_watch.json").write_text(json.dumps({
        "schema":1,"state":"passed","command_exit_code":0,
        "final_audit":audit["result"]}),encoding="utf-8")
    return run, data


def test_handoff_packages_only_required_artifacts_and_verifies_hashes(tmp_path):
    run, data = make_handoff_inputs(tmp_path)
    (run / "training_state.pt").write_bytes(b"optimizer-state-must-stay-on-drive")
    (run / "training_state.pt.sha256").write_text("placeholder", encoding="ascii")
    # Preserve the exact LF-terminated bytes bound by checkpoint_audit.json
    # on Windows as well as POSIX; text-mode newline translation changes the
    # audited byte offset on Windows.
    (run / "train_metrics.jsonl").write_bytes(b'{"step":1}\n')
    packed = pack_handoff(run, data, tmp_path / "out", "swpl_corr_101")
    verified = verify_handoff(packed["archive"], packed["manifest"])
    assert verified["verified"] is True
    assert verified["files"] == 16
    assert verified["run"]["git_commit"] == "a" * 40
    with zipfile.ZipFile(packed["archive"]) as bundle:
        names = set(bundle.namelist())
    assert names == {
        "checkpoint/run.json", "checkpoint/config.json", "checkpoint/environment.json",
        "checkpoint/resource_metrics.json", "checkpoint/checkpoint.json",
        "checkpoint/checkpoint_audit.json", "checkpoint/status.json", "checkpoint/data_manifest.json",
        "checkpoint/checkpoint_watch.json",
        "checkpoint/optimization_profile.json", "checkpoint/optimization_decision.json",
        "checkpoint/controller.safetensors", "data/manifest.json", "data/train.jsonl",
        "data/dev.jsonl","data/dedup_audit.json",
    }
    assert not any("training_state" in name or "train_metrics" in name for name in names)



def test_handoff_extract_verifies_and_publishes_new_local_tree(tmp_path):
    run,data=make_handoff_inputs(tmp_path)
    packed=pack_handoff(run,data,tmp_path/"archives","normal_local")
    destination=tmp_path/"extracted"/"normal_local"
    result=extract_handoff(packed["archive"],packed["manifest"],destination)
    assert result["verified"] is True
    assert Path(result["checkpoint"],"controller.safetensors").is_file()
    assert Path(result["data"],"dev.jsonl").read_bytes()==(data/"dev.jsonl").read_bytes()
    with pytest.raises(FileExistsError,match="destination already exists"):
        extract_handoff(packed["archive"],packed["manifest"],destination)


def test_new_handoff_requires_matching_checkpoint_watcher_restore_audit(tmp_path):
    run,data=make_handoff_inputs(tmp_path)
    watcher_path=run/"checkpoint_watch.json"
    watcher=json.loads(watcher_path.read_text(encoding="utf-8"))
    watcher["final_audit"]["sha256"]="0"*64
    watcher_path.write_text(json.dumps(watcher),encoding="utf-8")
    with pytest.raises(ValueError,match="watcher audit differs"):
        pack_handoff(run,data,tmp_path/"out","mismatched_watcher")


def test_schema_one_handoff_without_watcher_remains_readable(tmp_path):
    run,data=make_handoff_inputs(tmp_path)
    packed=pack_handoff(run,data,tmp_path/"out","legacy_source")
    legacy_archive=tmp_path/"out"/"legacy_schema_one.zip"
    watcher_name="checkpoint/checkpoint_watch.json"
    with zipfile.ZipFile(packed["archive"]) as source, zipfile.ZipFile(legacy_archive,"w") as target:
        for name in source.namelist():
            if name!=watcher_name:
                target.writestr(name,source.read(name))
    record=json.loads(Path(packed["manifest"]).read_text(encoding="utf-8"))
    record["schema"]=1
    record["archive"]=legacy_archive.name
    record["archive_sha256"]=hashlib.sha256(legacy_archive.read_bytes()).hexdigest()
    record["entries"]=[item for item in record["entries"] if item["path"]!=watcher_name]
    legacy_manifest=tmp_path/"out"/"legacy_schema_one.manifest.json"
    legacy_manifest.write_text(json.dumps(record),encoding="utf-8")
    assert verify_handoff(legacy_archive,legacy_manifest)["verified"] is True


def test_verified_handoff_directory_is_used_by_local_eval_matrix(tmp_path):
    from src.matrix import commands
    from src.run import read_config

    run,data=make_handoff_inputs(tmp_path)
    packed=pack_handoff(run,data,tmp_path/"out","local_eval")
    assert verify_handoff(packed["archive"],packed["manifest"])["verified"] is True
    unpacked=tmp_path/"unpacked"
    unpacked.mkdir()
    with zipfile.ZipFile(packed["archive"]) as bundle:
        bundle.extractall(unpacked)
    checkpoint=unpacked/"checkpoint"
    assert (checkpoint/"checkpoint.json").is_file()
    assert (checkpoint/"controller.safetensors").is_file()

    config=read_config(Path(__file__).resolve().parents[1]/"configs/f3.minimum.json")
    generated=list(commands(config,"config.json","data","runs/local-eval","cuda",
        arms=["frozen","swpl_corr","swpl_corr_ind_eval","swpl_corr_mean_eval"],
        seeds=[101],phase="eval",approval_job="dev_eval_frozen",
        approval_reference="fixture-review",approved_total_runtime_seconds=13500,
        approved_command_budget_seconds=10800,approval_ledger=tmp_path/"ledger.json",
        approval_scope_started_unix_seconds=1,controller_checkpoint=str(checkpoint)))
    assert len(generated)==4
    assert generated[0][generated[0].index("--arm")+1]=="frozen"
    assert "--checkpoint" not in generated[0]
    assert all(command[command.index("--checkpoint")+1]==str(checkpoint)
               for command in generated[1:])


def test_local_fp32_sensitivity_matrix_is_explicit_and_cpu_only(tmp_path):
    from src.matrix import commands
    from src.run import read_config
    run,data=make_handoff_inputs(tmp_path)
    packed=pack_handoff(run,data,tmp_path/"out","local_eval")
    assert verify_handoff(packed["archive"],packed["manifest"])["verified"] is True
    checkpoint=tmp_path/"unpacked"/"checkpoint"
    checkpoint.mkdir(parents=True)
    (checkpoint/"checkpoint.json").write_text("{}",encoding="utf-8")
    (checkpoint/"controller.safetensors").write_bytes(b"fixture")
    config=read_config(Path(__file__).resolve().parents[1]/"configs/f3.minimum.4b.json")
    generated=list(commands(config,"config.json","data","runs/local-eval-fp32","cpu",
        arms=["frozen","swpl_corr","swpl_corr_ind_eval","swpl_corr_mean_eval"],
        seeds=[101],phase="eval",approval_job="dev_eval_frozen",
        approval_reference="fixture-review",approved_total_runtime_seconds=17100,
        approved_command_budget_seconds=14400,approval_ledger=tmp_path/"ledger.json",
        approval_scope_started_unix_seconds=1,controller_checkpoint=str(checkpoint),
        evaluation_dtype="float32",evaluation_job_seconds=3600))
    assert len(generated)==4
    assert all(command[command.index("--device")+1]=="cpu" for command in generated)
    assert all(command[command.index("--evaluation-dtype")+1]=="float32" for command in generated)
    assert all(command[command.index("--max-job-seconds")+1]=="3600" for command in generated)
    with pytest.raises(ValueError,match="CPU device"):
        list(commands(config,"config.json","data","runs/local-eval-fp32","cuda",
            arms=["frozen","swpl_corr","swpl_corr_ind_eval","swpl_corr_mean_eval"],
            seeds=[101],phase="eval",approval_job="dev_eval_frozen",
            approval_reference="fixture-review",approved_total_runtime_seconds=17100,
            approved_command_budget_seconds=14400,approval_ledger=tmp_path/"ledger.json",
            approval_scope_started_unix_seconds=1,controller_checkpoint=str(checkpoint),
            evaluation_dtype="float32",evaluation_job_seconds=3600))


def test_handoff_refuses_incomplete_run_and_mismatched_data(tmp_path):
    run, data = make_handoff_inputs(tmp_path)
    (run / "status.json").write_text('{"state":"failed"}', encoding="utf-8")
    with pytest.raises(ValueError, match="completed training run"):
        pack_handoff(run, data, tmp_path / "out", "failed")
    (run / "status.json").write_text('{"state":"complete"}', encoding="utf-8")
    (data / "dev.jsonl").write_text('{"id":"changed"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="dev split checksum"):
        pack_handoff(run, data, tmp_path / "out", "mismatch")


def test_handoff_requires_train_dev_dedup_audit(tmp_path):
    run,data=make_handoff_inputs(tmp_path)
    (data/"dedup_audit.json").unlink()
    with pytest.raises(FileNotFoundError,match="dedup_audit"):
        pack_handoff(run,data,tmp_path/"out","missing_audit")


def test_handoff_requires_timing_and_runtime_provenance(tmp_path):
    run, data = make_handoff_inputs(tmp_path)
    (run / "resource_metrics.json").unlink()
    with pytest.raises(FileNotFoundError):
        pack_handoff(run, data, tmp_path / "out", "missing_timing")


def test_handoff_verification_detects_archive_tampering(tmp_path):
    run, data = make_handoff_inputs(tmp_path)
    packed = pack_handoff(run, data, tmp_path / "out", "swpl_corr_101")
    archive = Path(packed["archive"])
    archive.write_bytes(archive.read_bytes() + b"tampered")
    with pytest.raises(ValueError, match="archive checksum"):
        verify_handoff(archive, packed["manifest"])


def test_handoff_verifier_cross_checks_split_bytes_against_archived_manifest(tmp_path):
    run,data=make_handoff_inputs(tmp_path)
    packed=pack_handoff(run,data,tmp_path/"out","manifest_split_mismatch")
    archive=Path(packed["archive"])
    rewritten=tmp_path/"rewritten.zip"
    changed=None
    with zipfile.ZipFile(archive) as source, zipfile.ZipFile(rewritten,"w") as target:
        for original in source.infolist():
            payload=source.read(original)
            if original.filename=="data/train.jsonl":
                payload+=b'{"id":"unaccounted"}\n'
                changed=payload
            target.writestr(original,payload)
    rewritten.replace(archive)
    manifest_path=Path(packed["manifest"])
    record=json.loads(manifest_path.read_text(encoding="utf-8"))
    item=next(entry for entry in record["entries"] if entry["path"]=="data/train.jsonl")
    item["size_bytes"]=len(changed)
    item["sha256"]=hashlib.sha256(changed).hexdigest()
    record["archive_sha256"]=sha(archive)
    manifest_path.write_text(json.dumps(record),encoding="utf-8")
    with pytest.raises(ValueError,match="train data does not match its manifest"):
        verify_handoff(archive,manifest_path)


def test_handoff_rejects_tampered_optimization_evidence(tmp_path):
    run, data = make_handoff_inputs(tmp_path)
    decision_path = run / "optimization_decision.json"
    decision = json.loads(decision_path.read_text(encoding="utf-8"))
    decision["selected_chunk"] = 32768
    decision_path.write_text(json.dumps(decision), encoding="utf-8")
    with pytest.raises(ValueError, match="optimization evidence checksum"):
        pack_handoff(run, data, tmp_path / "out", "tampered_profile")


def test_handoff_requires_current_passed_checkpoint_audit(tmp_path):
    run,data=make_handoff_inputs(tmp_path)
    audit_path=run/"checkpoint_audit.json"
    record=json.loads(audit_path.read_text(encoding="utf-8"))
    record["state"]="failed"
    audit_path.write_text(json.dumps(record),encoding="utf-8")
    with pytest.raises(ValueError,match="passed checkpoint audit"):
        pack_handoff(run,data,tmp_path/"out","failed_audit")

    record=json.loads(audit_path.read_text(encoding="utf-8"))
    record["state"]="passed"
    audit_path.write_text(json.dumps(record),encoding="utf-8")
    generation=Path(record["result"]["path"])
    generation.write_bytes(b"changed")
    with pytest.raises(ValueError,match="optimizer generation checksum"):
        pack_handoff(run,data,tmp_path/"out","changed_checkpoint")


def test_handoff_rejects_path_traversal_in_manifest(tmp_path):
    run, data = make_handoff_inputs(tmp_path)
    packed = pack_handoff(run, data, tmp_path / "out", "swpl_corr_101")
    manifest_path = Path(packed["manifest"])
    record = json.loads(manifest_path.read_text(encoding="utf-8"))
    record["entries"][0]["path"] = "../outside"
    manifest_path.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(ValueError, match="unsafe archive path"):
        verify_handoff(packed["archive"], manifest_path)


def test_handoff_rejects_duplicate_zip_members(tmp_path):
    run, data = make_handoff_inputs(tmp_path)
    packed = pack_handoff(run, data, tmp_path / "out", "duplicate_member")
    archive = Path(packed["archive"])
    with zipfile.ZipFile(archive, "a") as bundle:
        name = bundle.namelist()[0]
        payload = bundle.read(name)
        with pytest.warns(UserWarning, match="Duplicate name"):
            bundle.writestr(name, payload)
    manifest_path = Path(packed["manifest"])
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["archive_sha256"] = sha(archive)
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="archive contents"):
        verify_handoff(archive, manifest_path)


def test_handoff_rejects_symlink_zip_members(tmp_path):
    run, data = make_handoff_inputs(tmp_path)
    packed = pack_handoff(run, data, tmp_path / "out", "symlink_member")
    archive = Path(packed["archive"])
    rewritten = tmp_path / "symlink.zip"
    with zipfile.ZipFile(archive) as source, zipfile.ZipFile(rewritten, "w") as target:
        for original in source.infolist():
            info = copy.copy(original)
            if info.filename == "checkpoint/run.json":
                info.create_system = 3
                info.external_attr = (stat.S_IFLNK | 0o777) << 16
            target.writestr(info, source.read(original))
    rewritten.replace(archive)
    manifest_path = Path(packed["manifest"])
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["archive_sha256"] = sha(archive)
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="non-regular handoff archive member"):
        verify_handoff(archive, manifest_path)


def test_handoff_manifest_commit_must_match_archived_run(tmp_path):
    run, data = make_handoff_inputs(tmp_path)
    packed = pack_handoff(run, data, tmp_path / "out", "provenance_mismatch")
    manifest_path = Path(packed["manifest"])
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["run"]["git_commit"] = "c" * 40
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="manifest provenance differs"):
        verify_handoff(packed["archive"], manifest_path)


def test_handoff_run_and_checkpoint_provenance_must_match(tmp_path):
    run, data = make_handoff_inputs(tmp_path)
    packed = pack_handoff(run, data, tmp_path / "out", "checkpoint_provenance_mismatch")
    archive = Path(packed["archive"])
    rewritten = tmp_path / "checkpoint_provenance_mismatch.zip"
    changed_payload = None
    with zipfile.ZipFile(archive) as source, zipfile.ZipFile(rewritten, "w") as target:
        for original in source.infolist():
            info = copy.copy(original)
            payload = source.read(original)
            if info.filename == "checkpoint/checkpoint.json":
                checkpoint = json.loads(payload.decode("utf-8"))
                checkpoint["git_commit"] = "c" * 40
                payload = json.dumps(checkpoint).encode("utf-8")
                changed_payload = payload
            target.writestr(info, payload)
    rewritten.replace(archive)
    manifest_path = Path(packed["manifest"])
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    item = next(entry for entry in manifest["entries"]
                if entry["path"] == "checkpoint/checkpoint.json")
    item["size_bytes"] = len(changed_payload)
    item["sha256"] = hashlib.sha256(changed_payload).hexdigest()
    manifest["archive_sha256"] = sha(archive)
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="run/checkpoint provenance mismatch"):
        verify_handoff(archive, manifest_path)


@pytest.mark.parametrize("name", [r"..\outside", r"checkpoint\..\outside",
                                   "C:/outside", "C:outside", "checkpoint/file:stream"])
def test_handoff_rejects_windows_paths_and_alternate_streams(name):
    with pytest.raises(ValueError, match="unsafe archive path"):
        _safe_member(name)


def test_handoff_refuses_reused_tag_without_modifying_existing_files(tmp_path):
    run, data = make_handoff_inputs(tmp_path)
    out = tmp_path / "out"
    packed = pack_handoff(run, data, out, "stable_tag")
    archive = Path(packed["archive"])
    manifest = Path(packed["manifest"])
    original = (archive.read_bytes(), manifest.read_bytes())

    with pytest.raises(FileExistsError, match="choose a new tag"):
        pack_handoff(run, data, out, "stable_tag")

    assert (archive.read_bytes(), manifest.read_bytes()) == original


def test_handoff_manifest_publish_failure_leaves_no_partial_destination(tmp_path, monkeypatch):
    run, data = make_handoff_inputs(tmp_path)
    out = tmp_path / "out"
    original_replace = handoff_module.os.replace
    manifest_destination = out / "retryable.manifest.json"

    def fail_manifest_publish(source, destination):
        if Path(destination) == manifest_destination:
            raise OSError("simulated manifest publish failure")
        return original_replace(source, destination)

    monkeypatch.setattr(handoff_module.os, "replace", fail_manifest_publish)
    with pytest.raises(OSError, match="manifest publish failure"):
        pack_handoff(run, data, out, "retryable")
    assert not (out / "retryable.zip").exists()
    assert not manifest_destination.exists()
    assert not list(out.iterdir())

    monkeypatch.setattr(handoff_module.os, "replace", original_replace)
    packed = pack_handoff(run, data, out, "retryable")
    assert verify_handoff(packed["archive"], packed["manifest"])["verified"] is True


def test_sft_handoff_validates_manifest_and_model_file_hashes(tmp_path):
    run, data = make_handoff_inputs(tmp_path)
    (run / "controller.safetensors").unlink()
    (run / "model").mkdir()
    weights = run / "model" / "weights.bin"
    weights.write_bytes(b"sft-weights")
    model_manifest = {"files": {"model/weights.bin": sha(weights)},
                      "model_id": "fixture", "model_revision": "a" * 40}
    (run / "model_manifest.json").write_text(json.dumps(model_manifest), encoding="utf-8")
    record = json.loads((run / "run.json").read_text(encoding="utf-8")); record["arm"] = "sft"
    config = json.loads((run / "config.json").read_text(encoding="utf-8")); config["arms"] = ["sft"]
    (run / "config.json").write_text(json.dumps(config), encoding="utf-8")
    record["config_sha"] = handoff_module._canonical_sha(config)
    checkpoint = json.loads((run / "checkpoint.json").read_text(encoding="utf-8"))
    checkpoint.update(arm="sft", config_sha=record["config_sha"], artifact_sha=hashlib.sha256(
        json.dumps(model_manifest, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest())
    (run / "run.json").write_text(json.dumps(record), encoding="utf-8")
    (run / "checkpoint.json").write_text(json.dumps(checkpoint), encoding="utf-8")
    audit=json.loads((run/"checkpoint_audit.json").read_text(encoding="utf-8"))
    audit["result"]["arm"]="sft"
    audit["result"]["inference_artifact_sha256"]=checkpoint["artifact_sha"]
    (run/"checkpoint_audit.json").write_text(json.dumps(audit),encoding="utf-8")
    watcher=json.loads((run/"checkpoint_watch.json").read_text(encoding="utf-8"))
    watcher["final_audit"]=audit["result"]
    (run/"checkpoint_watch.json").write_text(json.dumps(watcher),encoding="utf-8")
    packed = pack_handoff(run, data, tmp_path / "out", "sft_101")
    assert verify_handoff(packed["archive"], packed["manifest"])["verified"] is True
    weights.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="SFT file checksum"):
        pack_handoff(run, data, tmp_path / "other", "sft_101")
