import hashlib
import subprocess
import json
import os
import sys
from types import SimpleNamespace
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "notebooks"))
import _qwen_colab_utils as colab_utils


LOCK_PATHS = (
    "experiments/qwen/requirements.lock",
    "experiments/qwen/requirements.lock.python.txt",
    "experiments/qwen/requirements.lock.runtime.txt",
)


def test_colab_notebooks_have_unique_cell_ids_and_only_execute_code_cells():
    root = Path(__file__).resolve().parents[3] / "notebooks"
    for name in ("01_setup", "02_validation", "03_development", "04_confirmation",
                 "05_analysis", "06_normal_development", "07_artifact_export"):
        notebook = json.loads((root / (name + ".ipynb")).read_text(encoding="utf-8"))
        assert notebook["nbformat"] == 4
        if notebook["nbformat_minor"] >= 5:
            ids = [cell["id"] for cell in notebook["cells"]]
            assert all(ids) and len(set(ids)) == len(ids), name
        for index, cell in enumerate(notebook["cells"]):
            if cell["cell_type"] != "code":
                assert not ({"execution_count", "outputs"} & cell.keys()), (name, index)


def test_snapshot_matches_pinned_receipt_including_tokenizer_and_shards(tmp_path):
    files = {}
    for name in ("part.safetensors", "model.safetensors.index.json", "tokenizer.json"):
        content = name.encode("ascii")
        (tmp_path / name).write_bytes(content)
        files[name] = {"bytes": len(content), "sha256": hashlib.sha256(content).hexdigest()}
    expected = dict(repo_id="test/model", revision="a"*40, file_count=len(files), files=files,
                    total_bytes=sum(x["bytes"] for x in files.values()))
    observed = dict(repo_id="test/model", revision="a"*40,
                    weight_index_sha256=files["model.safetensors.index.json"]["sha256"],
                    shards=[dict(file="part.safetensors", tensor_count=3, **files["part.safetensors"])])
    verify = colab_utils.verify_snapshot_receipt
    assert verify(tmp_path, observed, expected) == files
    with pytest.raises(ValueError, match="revision"):
        verify(tmp_path, dict(observed, revision="b"*40), expected)
    with pytest.raises(ValueError, match="set of shards"):
        verify(tmp_path, dict(observed, shards=[]), expected)
    with pytest.raises(ValueError, match="SHA-256"):
        verify(tmp_path, dict(observed, shards=[dict(observed["shards"][0], sha256="b"*64)]), expected)
    (tmp_path / "tokenizer.json").write_bytes(b"tokenizer.jsom")
    with pytest.raises(ValueError, match="SHA-256"):
        verify(tmp_path, observed, expected)


def test_setup_notebook_uses_runtime_local_artifacts_and_actual_runtime():
    repo = Path(__file__).resolve().parents[3]
    notebook = json.loads((repo / "notebooks/01_setup.ipynb").read_text(encoding="utf-8"))
    code = "\n".join("".join(cell.get("source", [])) for cell in notebook["cells"]
                     if cell.get("cell_type") == "code")
    markdown = "\n".join("".join(cell.get("source", [])) for cell in notebook["cells"]
                         if cell.get("cell_type") == "markdown")
    assert "google.colab" not in code and "drive.mount(" not in code
    assert "ARTIFACT_ROOT = ROOT/'artifacts'" in code
    assert "LOCK_ARCHIVE = PRESERVED_ARTIFACTS/'locks'" in code
    sync_cell = next("".join(cell.get("source", [])) for cell in notebook["cells"]
                     if cell.get("cell_type") == "code" and "PRESERVED_ARTIFACTS" in "".join(cell.get("source", [])))
    assert sync_cell.index("bootstrap.sync_checkout") < sync_cell.index("ROOT/'artifacts/runs').mkdir")
    assert "/content/drive" not in code
    assert "colab download" in markdown and "07_artifact_export.ipynb" in markdown
    assert "does not select a past runtime version" in markdown
    assert "resolve the overlay lock in that exact runtime" in markdown
    assert "experiments/qwen/configs/f3.minimum.4b.json" in code
    refresh_cells = ["".join(cell.get("source", [])) for cell in notebook["cells"]
                     if cell.get("cell_type") == "code" and
                     "PREPARE_RUNTIME_LOCK_REFRESH" in "".join(cell.get("source", []))]
    assert len(refresh_cells) == 1
    assert "PREPARE_RUNTIME_LOCK_REFRESH = False" in refresh_cells[0]
    assert "archive_and_remove_lock_set" in refresh_cells[0]
    compile(refresh_cells[0], "01_setup_lock_refresh", "exec")


def test_artifact_export_notebook_bundles_partial_runs_without_scoring():
    repo = Path(__file__).resolve().parents[3]
    notebook = json.loads((repo / "notebooks/07_artifact_export.ipynb").read_text(encoding="utf-8"))
    markdown = "\n".join("".join(cell.get("source", [])) for cell in notebook["cells"]
                         if cell.get("cell_type") == "markdown")
    code = "\n".join("".join(cell.get("source", [])) for cell in notebook["cells"]
                     if cell.get("cell_type") == "code")
    assert "complete, partial, and failed run directories" in markdown
    assert "pack_runtime_artifacts" in code
    assert "ROOT/'artifacts'/'runs'" in code
    assert "ROOT/'artifacts'/'exports'" in code
    assert "evaluate" not in code.lower() and "score" not in code.lower()
    compile(code, "07_artifact_export", "exec")


def test_cuda_kernel_smoke_is_not_run_before_approval():
    repo=Path(__file__).resolve().parents[3]
    setup=json.loads((repo/"notebooks/01_setup.ipynb").read_text(encoding="utf-8"))
    validation=json.loads((repo/"notebooks/02_validation.ipynb").read_text(encoding="utf-8"))
    development=json.loads((repo/"notebooks/03_development.ipynb").read_text(encoding="utf-8"))
    setup_code="\n".join("".join(cell.get("source",[])) for cell in setup["cells"]
                          if cell.get("cell_type")=="code")
    validation_code="\n".join("".join(cell.get("source",[])) for cell in validation["cells"]
                               if cell.get("cell_type")=="code")
    assert "--cuda-kernel-smoke" not in setup_code
    assert "--cuda-kernel-smoke" not in validation_code
    assert "src.preflight" not in validation_code
    assert "CUDA_VISIBLE_DEVICES=" in validation_code
    f1_code="".join(development["cells"][3].get("source",[]))
    assert f1_code.index("require_gpu_execution_approval()") < f1_code.index("--cuda-kernel-smoke")
    assert f1_code.index("--cuda-kernel-smoke") < f1_code.index("run_approval_job(")
    assert 'scope["available_setup_seconds"]' in f1_code
    assert "write_json(preflight_path,preflight_record)" in f1_code
    assert "decoder.raw_decode(preflight_process.stdout,offset)" in f1_code
    assert "preflight_report is not None" in f1_code
    assert 'preflight_report.get("cuda_kernel_smoke") not in {"pass","pass_compatible_cubin"}' in f1_code
    assert "A preflight artifact already exists for this approval" in f1_code
    compile(f1_code,"03_approved_f1_preflight","exec")


def test_development_environment_provenance_matches_selected_4b_precision_config():
    repo = Path(__file__).resolve().parents[3]
    notebook = json.loads((repo / "notebooks/03_development.ipynb").read_text(encoding="utf-8"))
    code = "\n".join("".join(cell.get("source", [])) for cell in notebook["cells"]
                     if cell.get("cell_type") == "code")
    assert "RUNTIME=environment_record()" in code
    assert "if RUNTIME.get('bf16_native_supported',False):" in code
    assert "ALLOW_EMULATED_BF16" in code
    assert "ENV=json.loads(subprocess.check_output([str(Q/'.venv-cuda/bin/python')" in code
    assert "F1_WEIGHT_FLOOR=require_gpu_weight_memory_floor" in code
    assert "F1_DTYPES=[SMOKE_CONFIG['dtype']]  # F1 executes only the swpl_corr smoke arm" in code
    assert "F1_DTYPES=[SMOKE_CONFIG['dtype']] +" not in code
    assert "environment_record(Q/'configs/f3.minimum.json')" not in code
    setup_cell = next("".join(cell.get("source", [])) for cell in notebook["cells"]
                      if cell.get("cell_type") == "code" and
                      "RUNTIME=environment_record()" in "".join(cell.get("source", [])))
    compile(setup_cell, "03_development_setup", "exec")


def test_t4_emulated_scope_template_stays_disabled_and_uses_pinned_4b_configs():
    repo = Path(__file__).resolve().parents[3]
    notebook = json.loads((repo / "notebooks/03_development.ipynb").read_text(encoding="utf-8"))
    introduction = "".join(notebook["cells"][0]["source"])
    setup = "".join(notebook["cells"][1]["source"])
    assert "T4/compute-capability 7.5" in introduction
    assert "10-update minimum training" in introduction
    assert "evaluate locally" in introduction
    assert '"approved": False' in setup
    assert "scope_started_unix_seconds\": None" in setup
    assert "ALLOW_EMULATED_BF16=False" in setup
    assert "elif RUNTIME['bf16_supported'] and ALLOW_EMULATED_BF16:" in setup
    smoke = json.loads((repo / "experiments/qwen/configs/f0.4b.t4-emulated.json").read_text(encoding="utf-8"))
    minimum = json.loads((repo / "experiments/qwen/configs/f3.minimum.4b.t4-emulated.json").read_text(encoding="utf-8"))
    assert smoke["model"]["id"] == minimum["model"]["id"] == "Qwen/Qwen3-4B"
    assert smoke["model"]["revision"] == minimum["model"]["revision"]
    assert smoke["dtype"] == minimum["dtype"] == "bfloat16"
    assert smoke["chunk"] == minimum["chunk"] == 65536
    assert smoke["recompute"] is minimum["recompute"] is True
    assert minimum["steps"] == 10 and minimum["grad_accum"] == 4 and minimum["draws"] == 2
    assert minimum["train_per_task"] == 128 and minimum["dev_per_task"] == 32
    profile_review = "".join(notebook["cells"][10]["source"])
    assert "optimization_decision.minimum.t4-emulated.json" in setup
    assert "f3.minimum.4b.t4-emulated.optimized.json" in setup
    assert "configs/f0.json" in setup and "configs/f3.minimum.json" in setup
    assert "f3.minimum.0.6b.optimized.json" in setup
    assert "reference repeat spread" in profile_review


def test_offline_validation_planner_targets_primary_4b_minimum_config():
    repo = Path(__file__).resolve().parents[3]
    notebook = json.loads((repo / "notebooks/02_validation.ipynb").read_text(encoding="utf-8"))
    code = "\n".join("".join(cell.get("source", [])) for cell in notebook["cells"]
                     if cell.get("cell_type") == "code")
    assert "src.planning --config configs/f3.minimum.4b.json" in code
    assert "src.preflight" not in code


def test_gpu_weight_memory_floor_rejects_impossible_fp32_t4_before_model_load():
    with pytest.raises(RuntimeError, match="below the estimated weight-only floor"):
        colab_utils.require_gpu_weight_memory_floor(
            {"cuda_available": True, "gpu_vram_bytes": 16_000_000_000,
             "gpu_vram_free_bytes": 16_000_000_000},
            colab_utils.QWEN3_4B_PARAMETER_COUNT_ESTIMATE,
            ["bfloat16", "float32"],
        )


def test_gpu_weight_memory_floor_pass_is_not_misreported_as_execution_fit():
    result = colab_utils.require_gpu_weight_memory_floor(
        {"cuda_available": True, "gpu_vram_bytes": 24_000_000_000,
         "gpu_vram_free_bytes": 20_000_000_000},
        colab_utils.QWEN3_4B_PARAMETER_COUNT_ESTIMATE,
        ["bfloat16", "float32"],
    )
    assert result["required_weight_bytes_floor"] == 16_120_000_000
    assert result["headroom_above_weight_floor_bytes"] == 3_880_000_000
    assert result["weight_floor_passed"] is True
    assert result["execution_fit_proven"] is False


def test_smoke_memory_floor_uses_only_the_arm_it_loads():
    environment={"cuda_available":True,"gpu_vram_free_bytes":10_000_000_000,
                 "gpu_vram_bytes":16_000_000_000}
    smoke=colab_utils.require_gpu_weight_memory_floor(
        environment,colab_utils.QWEN3_4B_PARAMETER_COUNT_ESTIMATE,["bfloat16"])
    assert smoke["required_weight_bytes_floor"]==8_060_000_000
    with pytest.raises(RuntimeError,match="below the estimated weight-only floor"):
        colab_utils.require_gpu_weight_memory_floor(
            environment,colab_utils.QWEN3_4B_PARAMETER_COUNT_ESTIMATE,["bfloat16","float32"])


def test_gpu_weight_memory_floor_uses_free_not_total_vram():
    with pytest.raises(RuntimeError, match="free GPU VRAM"):
        colab_utils.require_gpu_weight_memory_floor(
            {"cuda_available": True, "gpu_vram_bytes": 24_000_000_000,
             "gpu_vram_free_bytes": 15_000_000_000},
            colab_utils.QWEN3_4B_PARAMETER_COUNT_ESTIMATE,
            ["float32"],
        )


def test_environment_record_captures_free_and_total_gpu_memory(monkeypatch):
    fake_cuda = SimpleNamespace(
        is_available=lambda: True,
        get_device_properties=lambda _: SimpleNamespace(name="Fixture GPU", total_memory=24_000_000_000,
                                                         major=12, minor=0),
        mem_get_info=lambda _: (20_000_000_000, 24_000_000_000),
        is_bf16_supported=lambda: True,
        get_arch_list=lambda: ["sm_120"],
    )
    fake_torch = SimpleNamespace(
        __version__="2.14.1+cu130", version=SimpleNamespace(cuda="13.0"), cuda=fake_cuda
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setattr(colab_utils.subprocess, "check_output",
                        lambda *args, **kwargs: "Fixture GPU, 600.00, 24576 MiB")

    record = colab_utils.environment_record()

    assert record["gpu"] == "Fixture GPU"
    assert record["gpu_vram_bytes"] == 24_000_000_000
    assert record["gpu_vram_free_bytes"] == 20_000_000_000
    assert record["gpu_compute_capability"] == [12, 0]
    assert record["cuda_arch_list"] == ["sm_120"]
    assert record["bf16_supported"] is True


def test_archive_and_remove_lock_set_verifies_complete_drive_copy_first(tmp_path):
    work, _ = prepare_repos(tmp_path)
    archive_root = tmp_path / "preserved-locks"

    result = colab_utils.archive_and_remove_lock_set(work, archive_root)

    archive = Path(result["archive"])
    assert all(not (work / rel).exists() for rel in LOCK_PATHS)
    assert set(path.name for path in archive.iterdir()) == {Path(rel).name for rel in LOCK_PATHS}
    for rel in LOCK_PATHS:
        source = tmp_path / "seed" / rel
        archived = archive / Path(rel).name
        assert hashlib.sha256(source.read_bytes()).digest() == hashlib.sha256(archived.read_bytes()).digest()


def test_archive_and_remove_lock_set_keeps_sources_on_mismatch_or_partial_set(tmp_path):
    work, _ = prepare_repos(tmp_path)
    archive_root = tmp_path / "preserved-locks"
    archive_root.mkdir()
    expected_archive = archive_root / (
        f"pre-refresh-{colab_utils.git_commit(work)[:12]}-"
        f"{colab_utils.sha256(work / LOCK_PATHS[0])[:12]}-"
        f"{colab_utils.sha256(work / LOCK_PATHS[2])[:12]}"
    )
    expected_archive.mkdir()
    for rel in LOCK_PATHS:
        (expected_archive / Path(rel).name).write_text("tampered\n", encoding="utf-8")

    with pytest.raises(RuntimeError, match="archive differs"):
        colab_utils.archive_and_remove_lock_set(work, archive_root)
    assert all((work / rel).is_file() for rel in LOCK_PATHS)

    (expected_archive / Path(LOCK_PATHS[0]).name).unlink()
    (work / LOCK_PATHS[2]).unlink()
    with pytest.raises(RuntimeError, match="All three regular"):
        colab_utils.archive_and_remove_lock_set(work, archive_root)
    assert all((work / rel).is_file() for rel in LOCK_PATHS[:2])


def test_colab_setup_avoids_ensurepip_and_pins_uv_in_an_isolated_target():
    repo = Path(__file__).resolve().parents[3]
    setup = (repo / "experiments/qwen/setup_env.sh").read_text(encoding="utf-8")
    requirements = (repo / "experiments/qwen/requirements-colab.in").read_text(encoding="utf-8")
    assert "python3 -m venv --without-pip --system-site-packages \"$venv_dir\"" in setup
    assert 'mktemp -d "${TMPDIR:-/tmp}/ic-swpl-uv.XXXXXX"' in setup
    assert 'python3 -m pip install --disable-pip-version-check --no-deps --target "$uv_tool_dir" \'uv==0.10.0\'' in setup
    assert '"$uv_bin" pip install --python "$venv_dir/bin/python" --require-hashes -r "$lock"' in setup
    assert '"$uv_bin" pip check --python "$venv_dir/bin/python"' in setup
    assert 'include-system-site-packages = ' not in setup
    notebook = json.loads((repo / "notebooks/01_setup.ipynb").read_text(encoding="utf-8"))
    code = ["".join(cell.get("source", [])) for cell in notebook["cells"]
            if cell.get("cell_type") == "code"]
    assert any("bash setup_env.sh check cuda" in cell for cell in code)
    assert "uv_tool_dir=\"\"" in setup and "trap cleanup_uv_tool EXIT" in setup
    assert "jedi==0.19.2" in requirements


def test_colab_notebooks_have_unique_valid_cell_ids():
    repo = Path(__file__).resolve().parents[3]
    for notebook_path in sorted((repo / "notebooks").glob("0[1-6]_*.ipynb")):
        notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
        ids = [cell.get("id") for cell in notebook["cells"]]
        assert all(isinstance(cell_id, str) and 1 <= len(cell_id) <= 64 and
                   all(char.isalnum() or char in "_-" for char in cell_id)
                   for cell_id in ids), notebook_path
        assert len(ids) == len(set(ids)), notebook_path


@pytest.mark.parametrize("folder,emulated", [
    ("qwen3-4b-stage17-normal-profile-2026-12-12", False),
    ("normal_t4_emulated_r6", True),
    ("normal_t4_emulated_r15", True),
])
def test_notebook_checks_measured_device_before_training(folder, emulated):
    root = Path(__file__).resolve().parents[1] / "results" / folder
    measured = json.loads((root / "environment.json").read_text(encoding="utf-8"))
    profile = json.loads((root / "profile_results.json").read_text(encoding="utf-8"))
    runtime = dict(gpu=measured["gpu"], gpu_vram_bytes=measured["vram_bytes"],
                   gpu_compute_capability=measured["gpu_compute_capability"],
                   bf16_supported=True, bf16_native_supported=not emulated)
    check = colab_utils.require_profile_runtime
    check(runtime, profile, measured, emulated_bf16=emulated)
    for key, value in (("gpu", "foreign device"), ("gpu_vram_bytes", 0),
                       ("gpu_compute_capability", [6, 0]), ("bf16_supported", False),
                       ("bf16_native_supported", emulated)):
        with pytest.raises(ValueError):
            check({**runtime, key: value}, profile, measured, emulated_bf16=emulated)
    for key in ("git_commit", "code_tree_sha", "gpu", "gpu_compute_capability",
                "vram_bytes", "bf16_supported", "device"):
        with pytest.raises(ValueError):
            check(runtime, profile, {**measured, key: None}, emulated_bf16=emulated)
    with pytest.raises(ValueError):
        check(runtime, profile, measured, emulated_bf16=not emulated)
    if not emulated:
        # Simulated new, matching native device records exercise the generic gate.
        new = dict(gpu="synthetic native GPU", gpu_compute_capability=[9, 0])
        check({**runtime, **new}, profile, {**measured, **new}, emulated_bf16=False)


def test_normal_f3_notebook_is_disabled_scoped_and_watcher_audited():
    repo = Path(__file__).resolve().parents[3]
    notebook = json.loads((repo / "notebooks/06_normal_development.ipynb").read_text(encoding="utf-8"))
    cells = notebook["cells"]
    code = ["".join(cell.get("source", [])) for cell in cells if cell.get("cell_type") == "code"]
    config_cell=next(source for source in code if "ALLOW_EMULATED_BF16" in source)
    assert "if RUNTIME.get('bf16_native_supported',False):" in config_cell
    assert "and ALLOW_EMULATED_BF16" in config_cell
    for index, source in enumerate(code):
        compile(source, f"06_normal_development_cell_{index}", "exec")
    joined = "\n".join(code)
    assert "'approved':False" in joined
    assert "RUN_PROFILE=False" in joined and "RUN_NORMAL_TRAINING=False" in joined
    assert "normal_f3_profile" in joined and "normal_training_scope(SEED,T4_TRAINING)" in joined
    assert "T4_TRAINING=STAGE=='train' and TAG.endswith('_emulated')" in joined
    assert "qwen3-4b-stage17-normal-profile-2026-12-12/profile_results.json" in joined
    assert "job_budget_seconds':6300 if STAGE=='profile' else (T4_F3_COMMAND_SECONDS if T4_TRAINING else 36000)" in joined
    assert "total_seconds':14400 if STAGE=='profile' else (T4_F3_TOTAL_SECONDS if T4_TRAINING else 45000)" in joined
    assert "'--max-seconds','3600'" in joined
    assert "RUNS=ROOT/'artifacts'/'runs'" in joined
    assert "DRIVE_MOUNT" not in joined and "/content/drive" not in joined
    assert "require_minimum_setup_headroom(scope)" in joined
    assert "python_executable=str(Q/'.venv-cuda/bin/python')" in joined
    assert "measured=read_json(PROFILE_RESULT.parent/'environment.json')" in joined
    assert "profile['profile_config']['dtype']!=NORMAL_CONFIG['dtype']" in joined
    assert "require_profile_runtime(RUNTIME,profile,measured,emulated_bf16=TAG.endswith('_emulated'))" in joined
    assert "RUNTIME=json.loads(subprocess.check_output([str(Q/'.venv-cuda/bin/python')" in joined
    assert "decoder.raw_decode(preflight_run.stdout,offset)" in joined
    assert "preflight_report.get('cuda_kernel_smoke') not in {'pass','pass_compatible_cubin'}" in joined
    assert "--cuda-kernel-smoke" in joined
    profile = next(source for source in code if "normal-cuda-kernel-" in source)
    snapshot = next(source for source in code if "from huggingface_hub import snapshot_download" in source)
    assert snapshot.index("verify_snapshot_receipt(snapshot,manifest,pinned_receipt)") < snapshot.index("write_json(model_receipt,manifest)")
    assert profile.index("require_verified_snapshot()") < profile.index("--cuda-kernel-smoke")
    assert profile.index("--cuda-kernel-smoke") < profile.index("src.run','data'")
    train = next(source for source in code if "from src.matrix import commands" in source)
    assert train.index("require_profile_runtime(") < train.index("same_profile_hardware(measured,current)") < train.index("save_training_state")
    assert train.index("require_verified_snapshot()") < train.index("save_training_state")
    assert "save_training_state" in train and "load_training_state" in train
    assert train.index("require_stage_approval()") < train.index("save_training_state") < train.index("src.run','data'")
    assert "Runtime-local checkpoint generation failed SHA/size readback" in train
    assert "'backend':'colab_runtime_local'" in train
    assert "arms=['swpl_corr','swpl_ind','swpl_static','det','lora']" in train
    assert "if len(generated)!=5" in train and "src.checkpoint_watch" in train
    assert "milestone_root=ROOT/'artifacts'/'milestones'/TRAIN_KEY" in train
    assert train.index("command[separator:separator]=['--milestone-root',str(milestone_root)]") < train.index("TRAIN_COMMANDS=")
    execute = next(source for source in code if "if RUN_NORMAL_TRAINING:" in source)
    assert "subprocess.run(shlex.split(command),cwd=Q,check=False)" in execute
    audit = next(source for source in code if "audit_training_checkpoint" in source)
    assert "checkpoint_watch.json" in audit and "audit_approval_budget" in audit
    handoff = code[-1]
    assert "pack_handoff" in handoff and "verify_handoff" in handoff
    assert "official test data" in "\n".join("".join(cell.get("source", [])) for cell in cells if cell["cell_type"] == "markdown")


@pytest.mark.parametrize("t4", [False, True])
def test_normal_f3_shutdown_runs_real_notebook_cells_and_rejects_conflicts(tmp_path, monkeypatch, t4):
    from src import run, approval_budget
    from src.data import read_json, write_json
    import shlex

    repo = Path(__file__).resolve().parents[3]
    cells = json.loads((repo / "notebooks/06_normal_development.ipynb").read_text(encoding="utf-8"))["cells"]
    source = {cell["id"]: "".join(cell["source"]) for cell in cells}
    jobs, restores = [], {}
    for arm in approval_budget.NORMAL_F3_ARMS:
        folder = (tmp_path / "train" / f"{arm}_101").resolve()
        folder.mkdir(parents=True)
        jobs.append(dict(command="train", status="complete", run_path=str(folder),
                         approval_job=approval_budget.normal_training_job(arm,101,t4)))
        audit = dict(run_dir=str(folder), arm=arm, seed=101, step=100, configured_steps=100,
                     status="complete", path=str(folder / "training_state.pt.100"), timestamp=45,
                     sha256="a" * 64, base_sha="b" * 64, metrics_offset=75, metrics_sha256="c" * 64,
                     inference_artifact_sha256="d" * 64, uncheckpointed_log_bytes=0, fallback_generation=False)
        write_json(folder / "status.json", {"state": "complete"})
        write_json(folder / "checkpoint_audit.json", dict(state="passed", result=audit))
        write_json(folder / "checkpoint_watch.json", dict(schema=1, state="passed", command_exit_code=0, final_audit=audit))
        restores[folder] = dict(audit, path=Path(audit["path"]))
    report = dict(job_count=5, jobs=jobs, scope_kind=approval_budget.normal_training_scope(101,t4), failed_jobs=[],
                  command_budget_exceeded=False, work_budget_exceeded=False, total_scope_exceeded=False)
    monkeypatch.setattr(run, "audit_training_checkpoint", lambda folder: restores[folder])
    ns = dict(STAGE="train", T4_TRAINING=t4, RUN_NORMAL_TRAINING=True, TRAIN_COMMANDS=["test"] * 5,
              subprocess=SimpleNamespace(run=lambda *a, **kw: SimpleNamespace(returncode=0)),
              shlex=shlex, Q=tmp_path, ledger=tmp_path / "ledger", SEED=101, OUT=tmp_path, COMMIT="f"*40,
              GPU_APPROVAL=dict(reference="fixture", total_seconds=58500 if t4 else 45000,
                                job_budget_seconds=49500 if t4 else 36000),
              audit_approval_budget=lambda *a, **kw: report, json=json, read_json=read_json, write_json=write_json)
    with pytest.raises(RuntimeError, match="independent Notebook"):
        exec(source["normalf3_12"], ns)
    exec(source["normalf3_08"], ns)
    exec(source["normalf3_10"], ns)
    saved = read_json(tmp_path / "notebook_shutdown_audit.json")
    assert saved == ns["shutdown_audit"] and len(saved["audits"]) == 5
    for key, value in [("command_budget_exceeded", True), ("work_budget_exceeded", True),
                       ("total_scope_exceeded", True), ("scope_kind", "normal_f3_seed_102")]:
        original, report[key] = report[key], value
        with pytest.raises(ValueError, match="approval ledger"):
            exec(source["normalf3_10"], ns)
        report[key] = original
        assert ns["shutdown_audit"] is None
    for key, value in [("status", "failed"), ("run_path", jobs[1]["run_path"]), ("approval_job", "wrong")]:
        original, jobs[0][key] = jobs[0][key], value
        with pytest.raises(ValueError, match="approval ledger"):
            exec(source["normalf3_08"], ns)
        jobs[0][key] = original
    first = next(iter(restores))
    restores[first]["sha256"] = "e" * 64
    with pytest.raises(ValueError, match="fresh restore"):
        exec(source["normalf3_10"], ns)
    with pytest.raises(RuntimeError, match="independent Notebook"):
        exec(source["normalf3_12"], ns)
    restores[first]["sha256"] = "a" * 64
    watcher = first / "checkpoint_watch.json"
    result = read_json(watcher)
    result["final_audit"]["step"] = 99
    write_json(watcher, result)
    with pytest.raises(ValueError, match="watcher audit differs"):
        exec(source["normalf3_10"], ns)

def test_colab_cli_notebook_runbook_disables_idle_timeout_without_claiming_hard_cap():
    repo = Path(__file__).resolve().parents[3]
    runbook = (repo / "experiments/qwen/RUNBOOK.md").read_text(encoding="utf-8")
    commands = [line.strip() for line in runbook.splitlines()
                if line.strip().startswith("$COLAB ")
                and " --auth=adc exec -s " in line]
    assert commands and all("--timeout 0" in command for command in commands)
    assert 'pip install google-colab-cli==0.8.1' in runbook
    assert 'exec --help' in runbook
    assert "既定idle timeoutは30秒" in runbook
    assert "Google provider hard-stopではない" in runbook
    setup = runbook.split('~~~bash', 1)[1].split('~~~', 1)[0]
    assert "export REQUEST_TIMEOUT=60" in runbook
    assert 'SESSION=ic-swpl-qwen3-4b-l4-' in runbook
    assert "colab download" in runbook
    assert "src.artifact_transfer verify" in runbook
    assert "src.artifact_transfer extract" in runbook
    assert "Google Drive権限を要求せず" in runbook
    assert "RUNS=/content/IC-SWPL/artifacts/runs" in runbook
    assert "Notebook 07" in runbook and "CLI download後" in runbook
    assert "別の学習sessionを含む全session一覧の取得、既存sessionの状態照会・接続・停止は行わない" in runbook
    assert "可用性が変わるまで再試行しない" in runbook
    assert "最新の`colab --auth=adc whoami`はNo valid default credentialsを返し" in runbook
    assert "完了済みColab Drive authorizationとは別にADC authorizationが必要" in runbook


def test_development_notebook_uses_the_training_data_profile_fingerprint():
    repo = Path(__file__).resolve().parents[3]
    notebook = json.loads((repo / "notebooks/03_development.ipynb").read_text(encoding="utf-8"))
    code = "\n".join("".join(cell.get("source", [])) for cell in notebook["cells"]
                     if cell.get("cell_type") == "code")
    assert "from src.run import code_tree_sha, training_code_sha, training_data_sha" in code
    assert "inputs.get('training_data_sha')==training_data_sha(manifest)" in code
    assert "inputs.get('data_manifest_sha')==digest(manifest)" not in code


def test_gpu_model_and_training_data_cells_require_explicit_approval():
    repo = Path(__file__).resolve().parents[3]
    notebook = json.loads((repo / "notebooks/03_development.ipynb").read_text(encoding="utf-8"))
    cells = notebook["cells"]
    setup = "".join(cells[1]["source"])
    assert '"approved": False' in setup
    assert '"reference": ""' in setup
    assert '"max_total_runtime_seconds": 21600' in setup
    assert '"approved_command_budget_seconds": 7200' in setup
    assert '"scope_started_unix_seconds": None' in setup
    assert 'if type(ceiling) is not int or ceiling not in {14400, 21600}:' in setup
    assert '"--approval-reference"' in setup and '"--approved-total-runtime-seconds"' in setup
    assert '"--approved-command-budget-seconds"' in setup and '"--approval-ledger"' in setup
    assert '"--approval-scope-started-unix-seconds"' in setup
    assert '"--approval-job"' in setup
    assert 'RUNS/"approval_ledgers"' in setup
    expected = "require_gpu_execution_approval()"
    for index in (3, 6, 8):
        source = "".join(cells[index]["source"])
        assert expected in source
        if index in (3, 8):
            stage={3:"f1_smoke",8:"minimum_profile"}[index]
            assert f'*gpu_approval_cli_args("{stage}")' in source
            assert "run_approval_job(" in source
            assert "'-u','-m','src.run'" in source
            if index==3:
                assert source.count("subprocess.run(")==1
                assert source.index("subprocess.run(preflight_command") < source.index("run_approval_job(")
            else:
                assert "subprocess.run(" not in source
        else:
            operation = source.find("subprocess.run(")
            assert operation >= 0 and source.find(expected) < operation
    setup_paths="".join(cells[1]["source"])
    data_cell="".join(cells[6]["source"])
    assert "DATA_ATTEMPT='01'" in setup_paths
    assert "minimum_data_{RUN_TAG}_attempt{DATA_ATTEMPT}" in setup_paths
    assert '"minimum_development"' in setup
    assert '"--approval-scope-kind", "minimum_development"' in setup
    assert "f3_profile" not in setup
    assert "dedup_audit.json" in data_cell
    assert "Malformed train/dev dedup audit" in data_cell
    assert "increment DATA_ATTEMPT" in data_cell
    markdown = "\n".join("".join(cell.get("source", [])) for cell in cells
                         if cell["cell_type"] == "markdown")
    assert '"scope_started_unix_seconds": None' in setup
    assert '"max_total_runtime_seconds": 21600' in setup
    assert '"approved_command_budget_seconds": 7200' in setup
    train_matrix = "".join(cells[12]["source"])
    resume_preview = next("".join(cell["source"]) for cell in cells
                          if cell["cell_type"] == "code" and
                          "def checkpoint_generations" in "".join(cell["source"]))
    assert '*gpu_approval_cli_args("minimum_train")' in train_matrix
    assert 'resume_cli_args=resume_gpu_approval_cli_args("minimum_train")' in resume_preview


def test_development_notebook_profile_workload_matches_current_profile():
    repo = Path(__file__).resolve().parents[3]
    notebook = json.loads((repo / "notebooks/03_development.ipynb").read_text(encoding="utf-8"))
    sources = ["".join(cell.get("source", [])) for cell in notebook["cells"]]
    code = "\n".join(source for cell, source in zip(notebook["cells"], sources)
                      if cell.get("cell_type") == "code")
    markdown = "\n".join(source for cell, source in zip(notebook["cells"], sources)
                         if cell.get("cell_type") == "markdown")
    assert code.count("'--max-seconds','1800'") == 1
    assert "'--max-seconds','900'" not in code
    assert "16 candidates, one warmup and two measured updates per candidate: at most 48 optimizer updates" in markdown
    assert "192 micro-forwards" in markdown
    assert "normal-F3 profile is deliberately deferred" in markdown
    assert "F1 adds 2,700 seconds and the minimum training run adds 2,700 seconds" in markdown
    assert "7,200 seconds of reserved jobs (120 minutes)" in markdown
    assert "if none do, retain the exact reference configuration" in markdown
    train_matrix = next("".join(cell.get("source", [])) for cell in notebook["cells"]
                        if cell["cell_type"] == "code" and
                        "validate_profile_decision(profile,decision)" in "".join(cell.get("source", [])))
    assert "profiles=[('minimum'" in train_matrix
    assert "('f3',PROFILE_F3" not in train_matrix
    assert "os.chdir(Q)" in train_matrix


def test_development_notebook_resume_is_gated_and_preview_only():
    repo = Path(__file__).resolve().parents[3]
    notebook = json.loads((repo / "notebooks/03_development.ipynb").read_text(encoding="utf-8"))
    code = "\n".join("".join(cell.get("source", [])) for cell in notebook["cells"]
                     if cell.get("cell_type") == "code")
    markdown = "\n".join("".join(cell.get("source", [])) for cell in notebook["cells"]
                         if cell.get("cell_type") == "markdown")
    assert "SOURCE_RUNTIME_TERMINATED = False" in code
    assert "if not SOURCE_RUNTIME_TERMINATED:" in code
    assert "status not in {\"failed\",\"running\"}" in code
    assert 'status=="complete"' in code
    assert "checkpoint_generations(source)" in code
    assert "hasher.hexdigest()!=fields[0]" in code
    assert "run.get(\"code_tree_sha\")==code_tree_sha()" in code
    assert '"--resume-from",str(source)' in code
    assert 'training_command=[str(Q/".venv-cuda/bin/python"),"-m","src.run","train"' in code
    assert 'command=[str(Q/".venv-cuda/bin/python"),"-m","src.checkpoint_watch"' in code
    assert '"--run-dir",str(destination),"--deadline-seconds",str(deadline_seconds)' in code
    assert '"--",*training_command' in code
    assert 'deadline_seconds<=resume_approval["approved_command_budget_seconds"]' in code
    assert "validate_profile_decision(profile,decision)" in code
    assert 'profile.get("provenance",{}).get("training_code_sha")==training_code_sha()' in code
    assert '(config.get("chunk"),config.get("recompute"),config.get("optimizer_backend"),config.get("attention_backend"))==(decision.get("selected_chunk"),decision.get("selected_recompute"),decision.get("selected_optimizer_backend"),decision.get("selected_attention_backend"))' in code
    assert "assert not destination.exists()" in code
    assert "print(shlex.join(command))" in code
    assert "subprocess.run(command" not in code
    assert "File fsync, checksums, and atomic rename protect runtime-local state but do not protect it after runtime loss" in markdown
    assert "continue only from a locally downloaded and validated source checkpoint and log prefix" in markdown


def test_development_notebook_requires_pre_shutdown_checkpoint_audit():
    repo = Path(__file__).resolve().parents[3]
    notebook = json.loads((repo / "notebooks/03_development.ipynb").read_text(encoding="utf-8"))
    cells = notebook["cells"]
    training_cell_index = next(index for index, cell in enumerate(cells)
                               if cell["cell_type"] == "code" and
                               "profiles=[('minimum'" in "".join(cell.get("source", [])))
    package_cell_index = next(index for index, cell in enumerate(cells)
                              if cell["cell_type"] == "code" and
                              "pack_handoff" in "".join(cell.get("source", [])))
    audit_markdown_index = next(index for index, cell in enumerate(cells)
                                if cell["cell_type"] == "markdown" and
                                "Verify training checkpoints before stopping the runtime" in
                                "".join(cell.get("source", [])))
    audit_code_index = next(index for index, cell in enumerate(cells)
                            if cell["cell_type"] == "code" and
                            "audit_training_checkpoint" in "".join(cell.get("source", [])))
    audit_markdown = next("".join(cell.get("source", [])) for cell in cells
                          if cell["cell_type"] == "markdown" and
                          "Verify training checkpoints before stopping the runtime" in
                          "".join(cell.get("source", [])))
    audit_code = next("".join(cell.get("source", [])) for cell in cells
                      if cell["cell_type"] == "code" and
                      "audit_training_checkpoint" in "".join(cell.get("source", [])))
    assert "while the Colab runtime is still available" in audit_markdown
    assert "CLI automatically writes `checkpoint_audit.json`" in audit_markdown
    handoff_markdown=next("".join(cell.get("source",[])) for cell in cells
                          if cell["cell_type"]=="markdown" and
                          "Package completed runs for local evaluation" in
                          "".join(cell.get("source",[])))
    assert "requires a passed `checkpoint_audit.json`" in handoff_markdown
    assert "If verification raises an error, keep the Colab runtime and artifacts intact" in audit_markdown
    assert "audit_training_checkpoint(audit_path)" in audit_code
    assert "recover_interrupted_approval_job" in "".join(cells[17].get("source",[]))
    assert "status==\"failed\"" in "".join(cells[17].get("source",[]))
    assert "allow_running" not in audit_code
    resume_code="".join(cells[17].get("source",[]))
    assert resume_code.index("resume_cli_args=resume_gpu_approval_cli_args") < resume_code.index("recover_interrupted_approval_job")
    assert '"--execute"' in resume_code and "subprocess" not in resume_code
    assert "audit_approval_budget(ledger_path" in audit_code
    assert "Approved training ledger jobs and audited checkpoint runs differ" in audit_code
    assert "no model checkpoint exists" in audit_code
    assert 'checkpoint_audit_roots=[F3_MIN_OUT/"train",F3_OUT/"train"]' in audit_code
    assert "for run_dir in sorted(audit_root.iterdir())" in audit_code
    assert 'audit["arm"]+"_"+str(audit["seed"])==audit_path.name' in audit_code
    assert "every run directory" in audit_markdown
    assert training_cell_index < audit_markdown_index < audit_code_index < package_cell_index


def test_nontraining_failures_do_not_request_training_checkpoint_audit():
    repo=Path(__file__).resolve().parents[3]
    notebook=json.loads((repo/"notebooks/03_development.ipynb").read_text(encoding="utf-8"))
    for index in (2,7):
        source="".join(notebook["cells"][index].get("source",[]))
        assert "checkpoint audit" not in source.lower() or "do not apply" in source.lower() or "do not call" in source.lower()
        assert "approval ledger" in source


def test_development_pre_shutdown_cell_audits_every_run_and_rejects_orphans(tmp_path, monkeypatch):
    from src.data import write_json
    import src.run as run_module
    import src.approval_budget as approval_budget_module

    repo=Path(__file__).resolve().parents[3]
    notebook=json.loads((repo/"notebooks/03_development.ipynb").read_text(encoding="utf-8"))
    audit_code=next("".join(cell.get("source",[])) for cell in notebook["cells"]
        if cell["cell_type"]=="code" and "checkpoint_audit_roots" in "".join(cell.get("source",[])))
    minimum_root=tmp_path/"minimum"/"train"
    full_root=tmp_path/"full"/"train"
    expected=[(minimum_root/"swpl_corr_101","swpl_corr",101),
              (full_root/"lora_102","lora",102)]
    ledger=tmp_path/"approval.json"
    ledger.write_text(json.dumps({"entries":[{}]}),encoding="utf-8")
    for run_dir,_,_ in expected:
        run_dir.mkdir(parents=True)
        (run_dir/"status.json").write_text(json.dumps({"state":"failed"}),encoding="utf-8")
        (run_dir/"run.json").write_text(json.dumps({"execution_approval":{
            "ledger_path":str(ledger),"reference":"fixture-approval",
            "approved_total_runtime_seconds":14400,"approved_command_budget_seconds":9000,
            "scope_kind":"development"}}),encoding="utf-8")
    resume_ledger=tmp_path/"resume.json"
    resume_ledger.write_text(json.dumps({"entries":[{}]}),encoding="utf-8")
    resume_run=tmp_path/"runs"/"resume_minimum_fixture_attempt01"/"swpl_corr_101"
    resume_run.mkdir(parents=True)
    (resume_run/"status.json").write_text(json.dumps({"state":"failed"}),encoding="utf-8")
    (resume_run/"run.json").write_text(json.dumps({"execution_approval":{
        "ledger_path":str(resume_ledger),"reference":"resume-fixture",
        "approved_total_runtime_seconds":14400,"approved_command_budget_seconds":2700,
        "scope_kind":"minimum_train_resume"}}),encoding="utf-8")
    recovery_source=minimum_root/"swpl_corr_100"
    recovery_source.mkdir(parents=True)
    (recovery_source/"status.json").write_text(json.dumps({"state":"failed"}),encoding="utf-8")
    (recovery_source/"run.json").write_text(json.dumps({"execution_approval":{
        "ledger_path":str(ledger),"reference":"fixture-approval",
        "approved_total_runtime_seconds":14400,"approved_command_budget_seconds":9000,
        "scope_kind":"development"}}),encoding="utf-8")
    observed=[]
    def fake_audit(path):
        path=Path(path).resolve(); observed.append(path)
        arm,seed=path.name.rsplit("_",1)
        return {"run_dir":str(path),"status":"failed","arm":arm,"seed":int(seed),
            "configured_steps":10,"step":1,"timestamp":1,"path":"fixture.pt",
            "sha256":"a"*64,"metrics_offset":0,"metrics_sha256":"b"*64,
            "uncheckpointed_log_bytes":0,"base_sha":"c"*64,
            "fallback_generation":False,"inference_artifact_sha256":None}
    all_run_dirs=[path for path,_,_ in expected]+[resume_run]
    for run_dir in all_run_dirs:
        result=fake_audit(run_dir)
        write_json(run_dir/"checkpoint_audit.json",{"state":"passed","result":result})
        write_json(run_dir/"checkpoint_watch.json",{"state":"passed","command_exit_code":0,
            "final_audit":result})
    recovery_result=fake_audit(recovery_source)
    write_json(recovery_source/"recovery_audit.json",{"state":"passed","result":recovery_result,
        "source_runtime_termination_confirmed":True})
    observed.clear()
    monkeypatch.setattr(run_module,"audit_training_checkpoint",fake_audit)
    monkeypatch.setattr(approval_budget_module,"audit",lambda *args,**kwargs:{
        "jobs":[{"command":"train","run_path":str(path.resolve())} for path,_,_ in expected]+
               [{"command":"train","run_path":str(recovery_source.resolve())}]+
               [{"command":"train","run_path":str(resume_run.resolve())}],
        "scope_overrun_seconds":0,"work_budget_exceeded":False})
    namespace={"F3_MIN_OUT":minimum_root.parent,"F3_OUT":full_root.parent,
        "RUNS":tmp_path/"runs","RUN_TAG":"fixture","APPROVAL_LEDGER":ledger,
        "GPU_EXECUTION_APPROVAL":{"reference":"fixture","max_total_runtime_seconds":14400,
                                  "approved_command_budget_seconds":9000},
        "RESUME_EXECUTION_APPROVAL":{"reference":"resume-fixture"},
        "resume_approval_ledger_path":lambda:resume_ledger,
        "audit_approval_budget":lambda *args,**kwargs:None,
        "audit_training_checkpoint":fake_audit}
    exec(compile(audit_code,"03_development_checkpoint_audit","exec"),namespace)
    assert set(observed)=={path.resolve() for path,_,_ in expected}|{resume_run.resolve(),recovery_source.resolve()}
    assert len(namespace["checkpoint_audit_results"])==4
    assert not (recovery_source/"checkpoint_audit.json").exists()
    assert not (recovery_source/"checkpoint_watch.json").exists()

    recovery_path=recovery_source/"recovery_audit.json"
    recovery_record=json.loads(recovery_path.read_text(encoding="utf-8"))
    recovery_record["result"]["sha256"]="d"*64
    recovery_path.write_text(json.dumps(recovery_record),encoding="utf-8")
    with pytest.raises(AssertionError,match="recovery checkpoint audit differs from fresh Notebook audit on sha256"):
        exec(compile(audit_code,"03_development_checkpoint_audit","exec"),namespace)
    recovery_record["result"]["sha256"]="a"*64
    recovery_record["source_runtime_termination_confirmed"]=False
    recovery_path.write_text(json.dumps(recovery_record),encoding="utf-8")
    with pytest.raises(AssertionError,match="approved terminal recovery audit"):
        exec(compile(audit_code,"03_development_checkpoint_audit","exec"),namespace)
    recovery_record["source_runtime_termination_confirmed"]=True
    recovery_path.write_text(json.dumps(recovery_record),encoding="utf-8")

    cli_audit=expected[0][0]/"checkpoint_audit.json"
    cli_record=json.loads(cli_audit.read_text(encoding="utf-8"))
    cli_record["state"]="failed"
    cli_audit.write_text(json.dumps(cli_record),encoding="utf-8")
    with pytest.raises(AssertionError,match="CLI checkpoint audit is absent or failed"):
        exec(compile(audit_code,"03_development_checkpoint_audit","exec"),namespace)
    cli_record["state"]="passed"
    cli_record["result"]["sha256"]="d"*64
    cli_audit.write_text(json.dumps(cli_record),encoding="utf-8")
    with pytest.raises(AssertionError,match="CLI checkpoint audit differs from fresh Notebook audit on sha256"):
        exec(compile(audit_code,"03_development_checkpoint_audit","exec"),namespace)
    cli_record["result"]["sha256"]="a"*64
    cli_audit.write_text(json.dumps(cli_record),encoding="utf-8")

    watch_audit=expected[0][0]/"checkpoint_watch.json"
    watch_record=json.loads(watch_audit.read_text(encoding="utf-8"))
    watch_record["final_audit"]["sha256"]="d"*64
    watch_audit.write_text(json.dumps(watch_record),encoding="utf-8")
    with pytest.raises(AssertionError,match="watcher checkpoint audit differs from fresh Notebook audit on sha256"):
        exec(compile(audit_code,"03_development_checkpoint_audit","exec"),namespace)
    watch_record["final_audit"]["sha256"]="a"*64
    watch_audit.write_text(json.dumps(watch_record),encoding="utf-8")
    watch_audit.unlink()
    with pytest.raises(AssertionError,match="Required CLI/watcher audit is missing"):
        exec(compile(audit_code,"03_development_checkpoint_audit","exec"),namespace)
    write_json(watch_audit,watch_record)

    orphan=full_root/"det_103"
    orphan.mkdir()
    with pytest.raises(AssertionError,match="lacks run metadata"):
        exec(compile(audit_code,"03_development_checkpoint_audit","exec"),namespace)

def test_development_notebook_resume_preview_checks_fixture_without_running(tmp_path, capsys, monkeypatch):
    from src.data import digest, write_json
    import src.run as run_module
    import src.profiling as profiling_module

    monkeypatch.setattr(run_module, "code_tree_sha", lambda: "fixture-tree-sha")
    monkeypatch.setattr(run_module, "git_head", lambda: "a" * 40)
    monkeypatch.setattr(run_module, "training_code_sha", lambda: "fixture-training-sha")
    monkeypatch.setattr(profiling_module, "validate_profile_decision", lambda profile, decision: decision)
    import hashlib

    repo = Path(__file__).resolve().parents[3]
    notebook = json.loads((repo / "notebooks/03_development.ipynb").read_text(encoding="utf-8"))
    code_cell = next(cell for cell in notebook["cells"] if
                     cell["cell_type"] == "code" and
                     "def checkpoint_generations" in "".join(cell.get("source", [])))
    def recovery_audit(path):
        path=Path(path)
        checkpoint=next(path.glob("training_state.step00000002.*.pt"))
        return {"run_dir":str(path.resolve()),"status":"failed","arm":"swpl_corr","seed":101,
            "configured_steps":10,"step":2,"path":str(checkpoint.resolve()),
            "sha256":hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
            "metrics_offset":0,"metrics_sha256":"0"*64,"uncheckpointed_log_bytes":0,"base_sha":"c"*64}
    monkeypatch.setattr(run_module,"audit_training_checkpoint",recovery_audit)
    def recover(path,confirmed_stopped):
        assert confirmed_stopped is True
        write_json(Path(path)/"status.json",{"state":"failed"})
        return {"state":"recovered"}
    import src.approval_budget as approval_budget_module
    monkeypatch.setattr(approval_budget_module,"recover_interrupted_approval_job",recover)
    namespace = {"__name__": "resume_preview_test", "Path": Path,
                 "RESUME_EXECUTION_APPROVAL":{"approved":True,"reference":"resume-fixture",
                     "max_total_runtime_seconds":14400,"approved_command_budget_seconds":2700,
                     "scope_started_unix_seconds":1},
                 "resume_gpu_approval_cli_args": lambda approval_job: ["--approval-reference", "resume-fixture",
                     "--approved-total-runtime-seconds", "14400", "--approval-scope-kind",
                     "minimum_train_resume", "--approval-job", approval_job],
                 "audit_approval_budget": lambda *args, **kwargs: {"jobs": [{"command": "train"}]}}
    run_root = tmp_path / "runs"
    qwen_root = tmp_path / "experiments" / "qwen"
    config = {"steps": 10, "dtype": "bfloat16", "chunk": 65536, "recompute": True,
              "optimizer_backend":"default","attention_backend":"sdpa", "max_job_seconds":2700}
    manifest = {"source": "fixture", "files": {"train": "a" * 64, "dev": "b" * 64}}
    profile = {"status": "complete", "provenance": {
        "git_commit": "a" * 40, "training_code_sha": "fixture-training-sha"}}
    decision = {"selected_chunk": 65536, "selected_recompute": True,
                "selected_optimizer_backend":"default","selected_attention_backend":"sdpa"}

    candidates = []
    for label in ("minimum",):
        source = run_root / f"source_{label}"
        source.mkdir(parents=True)
        data_dir = run_root / f"data_{label}"
        data_dir.mkdir()
        write_json(data_dir / "manifest.json", manifest)
        profile_dir = run_root / f"profile_{label}"
        profile_dir.mkdir()
        write_json(profile_dir / "profile_results.json", profile)
        decision_path = qwen_root / "configs" / f"decision_{label}.json"
        decision_path.parent.mkdir(parents=True, exist_ok=True)
        write_json(decision_path, decision)
        config_path = qwen_root / "configs" / f"config_{label}.json"
        write_json(config_path, config)
        write_json(source / "config.json", config)
        write_json(source / "data_manifest.json", manifest)
        import hashlib
        for step, payload in ((2, b"previous-valid-checkpoint"), (3, b"latest-corrupt-checkpoint")):
            state = source / f"training_state.step{step:08d}.{step:020d}.pt"
            state.write_bytes(payload)
            checksum = hashlib.sha256(payload).hexdigest()
            if step == 3:
                sidecar = source / f"{state.name}.sha256"
                if label == "minimum":
                    sidecar.write_bytes(bytes([0xff, 0xfe]))
                else:
                    sidecar.write_text("0" * 64 + f"  {state.name}\n", encoding="ascii")
            else:
                (source / f"{state.name}.sha256").write_text(
                    f"{checksum}  {state.name}\n", encoding="ascii")
        (source / "train_metrics.jsonl").write_text("fixture\n", encoding="utf-8")
        write_json(source / "status.json", {"state": "running"})
        write_json(source / "run.json", {
            "command": "train", "arm": "swpl_corr", "seed": 101,
            "git_commit": "a" * 40, "code_tree_sha": "fixture-tree-sha",
            "config_sha": digest(config),
            "optimization": {"profile_commit": "a" * 40,
                             "profile_sha256": digest(profile),
                             "decision_sha256": digest(decision)},
        })
        candidates.append((source, data_dir, profile_dir, decision_path, config_path))

    namespace.update(
        Q=qwen_root, RUNS=run_root, RUN_TAG="fixture", COMMIT="a" * 40,
        minimum_decision_name="optimization_decision.minimum.json",
        minimum_config_name="f3.minimum.optimized.json",
        F3_MIN_OUT=run_root / "minimum", F3_OUT=run_root / "f3",
        DATA_MIN=candidates[0][1], DATA_F3=run_root/"unused_data_f3",
        PROFILE_MIN=candidates[0][2], PROFILE_F3=run_root/"unused_profile_f3",
        audit_approval_budget=lambda *args,**kwargs:{"jobs":[{"command":"train"}]},
    )
    # Place the synthetic source runs at the exact paths used by the notebook.
    for source, parent in ((candidates[0][0], run_root / "minimum"),):
        target = parent / "train" / "swpl_corr_101"
        target.parent.mkdir(parents=True)
        source.rename(target)

    for label, candidate in (("minimum", candidates[0]),):
        decision_path = candidate[3]
        config_path = candidate[4]
        expected = qwen_root / "configs" / f"optimization_decision.{label}.json"
        expected_config = qwen_root / "configs" / "f3.minimum.optimized.json"
        expected.parent.mkdir(parents=True, exist_ok=True)
        expected_config.parent.mkdir(parents=True, exist_ok=True)
        decision_path.replace(expected)
        config_path.replace(expected_config)

    exec("".join(next(cell for cell in notebook["cells"] if
                      cell["cell_type"] == "code" and
                      "SOURCE_RUNTIME_TERMINATED = False" in "".join(cell.get("source", [])))["source"]), namespace)
    exec("".join(code_cell["source"]), namespace)
    assert "set SOURCE_RUNTIME_TERMINATED=True" in capsys.readouterr().out
    assert not (run_root / "resume_minimum_fixture_attempt01").exists()
    namespace["SOURCE_RUNTIME_TERMINATED"] = True
    bad_config = qwen_root / "configs/f3.minimum.optimized.json"
    original_config = json.loads(bad_config.read_text(encoding="utf-8"))
    changed_config = {**original_config, "chunk": 32768}
    write_json(bad_config, changed_config)
    minimum_run = run_root / "minimum/train/swpl_corr_101"
    write_json(minimum_run / "config.json", changed_config)
    run_record = json.loads((minimum_run / "run.json").read_text(encoding="utf-8"))
    run_record["config_sha"] = digest(changed_config)
    write_json(minimum_run / "run.json", run_record)
    with pytest.raises(AssertionError, match="does not implement the reviewed profile decision"):
        exec("".join(code_cell["source"]), namespace)
    write_json(bad_config, original_config)
    write_json(minimum_run / "config.json", original_config)
    run_record["config_sha"] = digest(original_config)
    write_json(minimum_run / "run.json", run_record)
    exec("".join(code_cell["source"]), namespace)
    output = capsys.readouterr().out
    assert "latest checksum-valid candidate step=2; preview only" in output
    assert output.count("latest checksum-valid candidate step=2; preview only") == 1
    assert "--resume-from" in output and "--execute" in output
    assert "-m src.checkpoint_watch" in output
    assert "--deadline-seconds 2700 --" in output
    assert "-m src.run train" in output
    assert "minimum_train_resume" in output
    assert (minimum_run/"recovery_audit.json").is_file()
    assert "subprocess" not in output
    assert not (run_root / "resume_minimum_fixture_attempt01").exists()


def test_analysis_notebook_previews_and_gates_local_analysis():
    repo = Path(__file__).resolve().parents[3]
    notebook = json.loads((repo / "notebooks/05_analysis.ipynb").read_text(encoding="utf-8"))
    code = "\n".join("".join(cell.get("source", [])) for cell in notebook["cells"]
                     if cell.get("cell_type") == "code")
    assert "RUN_ANALYSIS = False" in code
    assert "'analyze'" in code and "'--execute'" in code
    assert "plan_payload(cfg, DATA)" in code
    assert "digest(expected_plan) == CONFIRM_PLAN_SHA" in code
    assert "if RUN_ANALYSIS:" in code and "subprocess.run(command, cwd=Q, check=True)" in code
    assert "'eval'" not in code and "'train'" not in code and "'smoke'" not in code


def test_confirmation_notebook_builds_only_a_train_dev_candidate_plan():
    repo = Path(__file__).resolve().parents[3]
    notebook = json.loads((repo / "notebooks/04_confirmation.ipynb").read_text(encoding="utf-8"))
    code_cells=["".join(cell.get("source",[])) for cell in notebook["cells"]
                if cell.get("cell_type")=="code"]
    code="\n".join(code_cells)
    assert "import json, os, sys" in code_cells[0]
    assert "plan_payload(cfg,DATA)" in code
    assert 'CONFIG_NAME=os.environ.get("IC_SWPL_CONFIRMATION_CONFIG","").strip()' in code
    assert "no legacy default is selected" in code
    assert 'CFG=Q/"configs/f5.json"' not in code
    assert '"confirmation_model":cfg["model"]' in code
    for index,cell_code in enumerate(code_cells):
        compile(cell_code,f"04_confirmation_cell_{index}","exec")
    assert "require_clean_checkout()" in code
    assert "candidate_sha=digest(candidate)" in code
    assert 'PLAN.open("x"' in code
    assert '"approved":False' in code
    assert "test.jsonl" not in code
    assert "subprocess" not in code and "datasets" not in code
    assert "confirmation_approval.template.json" in "".join(notebook["cells"][2]["source"])


def test_confirmation_notebook_writes_explicit_candidate_plan_offline(tmp_path, monkeypatch):
    repo = Path(__file__).resolve().parents[3]
    notebook = json.loads((repo / "notebooks/04_confirmation.ipynb").read_text(encoding="utf-8"))
    code_cells = ["".join(cell.get("source", [])) for cell in notebook["cells"]
                  if cell.get("cell_type") == "code"]
    data = tmp_path / "train-dev"
    data.mkdir()
    for filename in ("manifest.json", "train.jsonl", "dev.jsonl"):
        (data / filename).write_text("{}\n", encoding="utf-8")
    plan_dir = tmp_path / "plans"
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("IC_SWPL_ROOT", str(repo))
    monkeypatch.setenv("IC_SWPL_CONFIRMATION_CONFIG", "f5.template.json")
    monkeypatch.setenv("IC_SWPL_CONFIRM_DATA", str(data))
    monkeypatch.setenv("IC_SWPL_PLAN_DIR", str(plan_dir))
    import src.run as run
    config = {"stage": "confirm", "model": {"id": "fixture/model", "revision": "a" * 40},
              "tokenizer": {"id": "fixture/tokenizer", "revision": "b" * 40}}
    candidate = {"stage": "confirm", "seeds": [101, 102], "official_test_read": False}
    monkeypatch.setattr(run, "require_clean_checkout", lambda: None)
    monkeypatch.setattr(run, "git_head", lambda: "c" * 40)
    monkeypatch.setattr(run, "read_config", lambda path: config)
    monkeypatch.setattr(run, "plan_payload", lambda cfg, data: candidate)

    scope = {"__name__": "__main__"}
    exec(compile(code_cells[0], "04_confirmation_setup", "exec"), scope)
    exec(compile(code_cells[1], "04_confirmation_plan", "exec"), scope)

    from src.data import digest

    expected_sha = digest(candidate)
    plan = plan_dir / (expected_sha + ".json")
    assert plan.is_file()
    assert json.loads(plan.read_text(encoding="utf-8")) == candidate
    assert scope["CFG"].name == "f5.template.json"
    assert not (data / "test.jsonl").exists()


def test_analysis_notebook_dev_preview_is_read_only_and_test_requires_plan(tmp_path):
    repo = Path(__file__).resolve().parents[3]
    notebook = json.loads((repo / "notebooks/05_analysis.ipynb").read_text(encoding="utf-8"))
    code_cells = ["".join(cell.get("source", [])) for cell in notebook["cells"]
                  if cell.get("cell_type") == "code"]
    assert "verify_confirmation_approval" in "\n".join(code_cells)
    assert "--confirmation-approval" in "\n".join(code_cells)
    data, inputs, output = tmp_path / "data", tmp_path / "eval", tmp_path / "report"
    data.mkdir(); inputs.mkdir()
    (data / "manifest.json").write_text("{}", encoding="utf-8")
    run_dir = inputs / "fixture"
    run_dir.mkdir()
    (run_dir / "run.json").write_text(json.dumps(
        {"arm": "frozen", "seed": 101, "split": "dev"}), encoding="utf-8")
    (run_dir / "status.json").write_text(json.dumps({"state": "complete"}), encoding="utf-8")

    old_cwd, old_path = Path.cwd(), list(sys.path)
    namespace = {}
    try:
        exec(code_cells[0], namespace)
        exec(code_cells[1], namespace)
        namespace.update(CONFIG=namespace["Q"] / "configs/f3.minimum.json", DATA=data,
                         INPUT=inputs, OUT=output, SPLIT="dev", RUN_ANALYSIS=False)
        exec(code_cells[2], namespace)
        exec(code_cells[3], namespace)
        assert namespace["command"][3] == "analyze"
        assert not output.exists()

        namespace.update(CONFIG=namespace["Q"] / "configs/f5.template.json", SPLIT="test",
                         PLAN=None, CONFIRM_PLAN_SHA=None)
        with pytest.raises(AssertionError, match="Approved confirmation plan file is required"):
            exec(code_cells[2], namespace)
    finally:
        os.chdir(old_cwd)
        sys.path[:] = old_path


def git(*args, cwd):
    return subprocess.check_output(["git", *args], cwd=cwd, text=True).strip()


def prepare_repos(tmp_path):
    origin = tmp_path / "origin.git"
    seed = tmp_path / "seed"
    work = tmp_path / "work"
    subprocess.run(["git", "init", "--bare", "--initial-branch=main", str(origin)], check=True,
                   capture_output=True)
    subprocess.run(["git", "init", "--initial-branch=main", str(seed)], check=True,
                   capture_output=True)
    git("config", "user.name", "Colab sync test", cwd=seed)
    git("config", "user.email", "colab-sync@example.invalid", cwd=seed)
    (seed / "README.md").write_text("test\n", encoding="utf-8")
    git("add", "README.md", cwd=seed)
    git("commit", "-m", "initial", cwd=seed)
    git("remote", "add", "origin", str(origin), cwd=seed)
    git("push", "-u", "origin", "main", cwd=seed)
    subprocess.run(["git", "clone", str(origin), str(work)], check=True, capture_output=True)
    git("config", "user.name", "Colab sync test", cwd=work)
    git("config", "user.email", "colab-sync@example.invalid", cwd=work)

    payloads = {}
    for index, rel in enumerate(LOCK_PATHS):
        payload = f"lock-{index}\n"
        path = seed / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(payload, encoding="utf-8")
        payloads[rel] = payload
    git("add", *LOCK_PATHS, cwd=seed)
    git("commit", "-m", "add resolved locks", cwd=seed)
    git("push", "origin", "main", cwd=seed)

    for rel, payload in payloads.items():
        path = work / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(payload, encoding="utf-8")
    archive = tmp_path / "drive-locks" / "archived"
    archive.mkdir(parents=True)
    for rel, payload in payloads.items():
        (archive / Path(rel).name).write_text(payload, encoding="utf-8")
    return work, tmp_path / "drive-locks"


def test_sync_checkout_replaces_only_archived_locks_and_fast_forwards(tmp_path):
    work, archive = prepare_repos(tmp_path)
    expected = git("rev-parse", "HEAD", cwd=tmp_path / "seed")
    updated = colab_utils.sync_checkout(work, archive)
    assert updated == expected == git("rev-parse", "HEAD", cwd=work)
    assert git("status", "--porcelain", cwd=work) == ""
    for rel in LOCK_PATHS:
        assert (work / rel).read_text(encoding="utf-8").startswith("lock-")


def test_sync_checkout_accepts_regenerated_tracked_locks_only_when_remote_and_drive_match(tmp_path):
    work, archive = prepare_repos(tmp_path)
    colab_utils.sync_checkout(work, archive)
    seed = tmp_path / "seed"
    payloads = {rel: f"runtime-refreshed-{index}\n" for index, rel in enumerate(LOCK_PATHS)}
    for rel, payload in payloads.items():
        (seed / rel).write_text(payload, encoding="utf-8")
        (archive / "archived" / Path(rel).name).write_text(payload, encoding="utf-8")
    git("add", *LOCK_PATHS, cwd=seed)
    git("commit", "-m", "resolve locks for updated runtime", cwd=seed)
    git("push", "origin", "main", cwd=seed)
    for rel, payload in payloads.items():
        (work / rel).write_text(payload, encoding="utf-8")

    expected = git("rev-parse", "HEAD", cwd=seed)
    updated = colab_utils.sync_checkout(work, archive)

    assert updated == expected == git("rev-parse", "HEAD", cwd=work)
    assert git("status", "--porcelain", cwd=work) == ""
    for rel, payload in payloads.items():
        assert (work / rel).read_text(encoding="utf-8") == payload


def test_runtime_lock_refresh_archive_resolve_commit_and_sync_end_to_end(tmp_path):
    work, archive_root = prepare_repos(tmp_path)
    colab_utils.sync_checkout(work, archive_root)
    previous = {rel: (work / rel).read_bytes() for rel in LOCK_PATHS}

    archived_old = colab_utils.archive_and_remove_lock_set(work, archive_root)

    old_archive = Path(archived_old["archive"])
    assert all(not (work / rel).exists() for rel in LOCK_PATHS)
    assert all((old_archive / Path(rel).name).read_bytes() == previous[rel] for rel in LOCK_PATHS)

    seed = tmp_path / "seed"
    refreshed = {rel: f"runtime-resolved-{index}\n" for index, rel in enumerate(LOCK_PATHS)}
    for rel, payload in refreshed.items():
        for checkout in (work, seed):
            path = checkout / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(payload, encoding="utf-8")
    git("add", *LOCK_PATHS, cwd=seed)
    git("commit", "-m", "commit refreshed runtime lock", cwd=seed)
    git("push", "origin", "main", cwd=seed)
    new_archive = archive_root / "new-runtime-locks"
    new_archive.mkdir()
    for rel, payload in refreshed.items():
        (new_archive / Path(rel).name).write_text(payload, encoding="utf-8")

    updated = colab_utils.sync_checkout(work, archive_root)

    assert updated == git("rev-parse", "HEAD", cwd=seed)
    assert git("status", "--porcelain", cwd=work) == ""
    assert all((work / rel).read_text(encoding="utf-8") == payload
               for rel, payload in refreshed.items())
    assert all((old_archive / Path(rel).name).read_bytes() == previous[rel]
               for rel in LOCK_PATHS)


def test_sync_checkout_preserves_staged_regenerated_locks(tmp_path):
    work, archive = prepare_repos(tmp_path)
    colab_utils.sync_checkout(work, archive)
    seed = tmp_path / "seed"
    payloads = {rel: f"staged-runtime-lock-{index}\n" for index, rel in enumerate(LOCK_PATHS)}
    for rel, payload in payloads.items():
        (seed / rel).write_text(payload, encoding="utf-8")
        (archive / "archived" / Path(rel).name).write_text(payload, encoding="utf-8")
    git("add", *LOCK_PATHS, cwd=seed)
    git("commit", "-m", "resolve locks for updated runtime", cwd=seed)
    git("push", "origin", "main", cwd=seed)
    for rel, payload in payloads.items():
        (work / rel).write_text(payload, encoding="utf-8")
        git("add", rel, cwd=work)
    before = git("rev-parse", "HEAD", cwd=work)

    with pytest.raises(RuntimeError, match="Staged lock changes"):
        colab_utils.sync_checkout(work, archive)

    assert git("rev-parse", "HEAD", cwd=work) == before
    assert all((work / rel).read_text(encoding="utf-8") == payload
               for rel, payload in payloads.items())
    assert set(git("diff", "--cached", "--name-only", cwd=work).splitlines()) == set(LOCK_PATHS)


def test_sync_checkout_keeps_lock_files_when_drive_backup_is_missing(tmp_path):
    work, archive = prepare_repos(tmp_path)
    for path in archive.rglob("requirements.lock.runtime.txt"):
        path.unlink()
    with pytest.raises(RuntimeError, match="No complete matching lock archive"):
        colab_utils.sync_checkout(work, archive)
    assert all((work / rel).is_file() for rel in LOCK_PATHS)
    assert git("rev-parse", "HEAD", cwd=work) != git("rev-parse", "origin/main", cwd=work)


def test_sync_checkout_stops_without_touching_unrelated_changes(tmp_path):
    work, archive = prepare_repos(tmp_path)
    note = work / "researcher-note.txt"
    note.write_text("keep me\n", encoding="utf-8")
    before = git("rev-parse", "HEAD", cwd=work)
    with pytest.raises(RuntimeError, match="unrelated changes"):
        colab_utils.sync_checkout(work, archive)
    assert note.read_text(encoding="utf-8") == "keep me\n"
    assert all((work / rel).is_file() for rel in LOCK_PATHS)
    assert git("rev-parse", "HEAD", cwd=work) == before


def test_sync_checkout_keeps_staged_lock_edits(tmp_path):
    work, archive = prepare_repos(tmp_path)
    git("add", LOCK_PATHS[0], cwd=work)
    before = git("rev-parse", "HEAD", cwd=work)
    with pytest.raises(RuntimeError, match="Staged lock changes"):
        colab_utils.sync_checkout(work, archive)
    assert (work / LOCK_PATHS[0]).read_text(encoding="utf-8") == "lock-0\n"
    assert git("rev-parse", "HEAD", cwd=work) == before


def test_sync_checkout_requires_clean_tree_when_already_at_remote_head(tmp_path):
    work, _ = prepare_repos(tmp_path)
    for rel in LOCK_PATHS:
        (work / rel).unlink()
    git("pull", "--ff-only", "origin", "main", cwd=work)
    before = git("rev-parse", "HEAD", cwd=work)
    lock = work / LOCK_PATHS[0]
    lock.write_text("unreviewed lock\n", encoding="utf-8")

    with pytest.raises(RuntimeError, match="uncommitted or untracked files"):
        colab_utils.sync_checkout(work, tmp_path / "drive-locks")

    assert lock.read_text(encoding="utf-8") == "unreviewed lock\n"
    assert git("rev-parse", "HEAD", cwd=work) == before


def test_stage17_normal_profile_decision_is_bound_and_prior_artifact_gap_is_explicit():
    repo=Path(__file__).resolve().parents[3]
    root=repo/"experiments/qwen"
    results=json.loads((root/"results/qwen3-4b-stage17-normal-profile-2026-12-12/profile_results.json").read_text(encoding="utf-8"))
    decision=json.loads((root/"results/qwen3-4b-stage17-normal-profile-2026-12-12/optimization_decision.json").read_text(encoding="utf-8"))
    config=json.loads((root/"results/qwen3-4b-stage17-normal-profile-2026-12-12/f3.optimized.json").read_text(encoding="utf-8"))
    audit=json.loads((root/"results/qwen3-4b-stage16-normal-profile-audit-2026-12-11.json").read_text(encoding="utf-8"))
    from src.profiling import validate_profile_decision
    assert results["status"]=="complete" and len(results["variants"])==32
    assert validate_profile_decision(results,decision)==decision
    threshold=decision["selection_evidence"]["required_speedup_strictly_greater_than"]
    assert f"{threshold:.6f}x" in decision["rationale"]
    assert results["provenance"]["git_commit"]==decision["reviewed_commit"]
    assert (config["chunk"],config["recompute"],config["optimizer_backend"],config["attention_backend"])==(
        decision["selected_chunk"],decision["selected_recompute"],
        decision["selected_optimizer_backend"],decision["selected_attention_backend"])
    assert config["max_job_seconds"]==7200
    # Preserve the prior Stage16 artifact-gap audit as history; it is not the
    # profile evidence used by the current normal-training matrix.
    assert audit["profile"]["watcher"]["state"]=="complete"
    assert audit["profile"]["run_status"]["state"]=="complete"
    assert audit["artifact_recovery"]["state"]=="partial_after_runtime_loss"
    assert "approval ledger" in " ".join(audit["artifact_recovery"]["not_recovered"])


def test_t4_emulated_normal_profile_decision_is_validated_and_pinned():
    repo=Path(__file__).resolve().parents[3]
    root=repo/"experiments/qwen"
    profile=json.loads((root/"results/normal_t4_emulated_r6/profile_results.json").read_text(encoding="utf-8"))
    decision=json.loads((root/"configs/optimization_decision.t4-emulated.json").read_text(encoding="utf-8"))
    config=json.loads((root/"configs/f3.optimized.t4-emulated.json").read_text(encoding="utf-8"))
    from src.profiling import validate_profile_decision
    assert profile["status"]=="complete_with_failures"
    assert validate_profile_decision(profile,decision)==decision
    assert (config["chunk"],config["recompute"],config["optimizer_backend"],config["attention_backend"])==(
        decision["selected_chunk"],decision["selected_recompute"],
        decision["selected_optimizer_backend"],decision["selected_attention_backend"])
    assert config["steps"]==100
    assert profile["provenance"]["git_commit"]==decision["reviewed_commit"]
    assert sum(1 for row in profile["variants"] if row.get("oom"))>0
