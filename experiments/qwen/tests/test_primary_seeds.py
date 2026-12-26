"""Offline tests of the supplemental Notebook 06 branch. No device or model required."""
import copy
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from src import approval_budget as budget, run
from src.data import digest, read_json, write_json
from tools import primary_seeds as primary

ROOT = primary.Q.parents[1]
sys.path.insert(0, str(ROOT / "notebooks"))
R15 = primary.Q / "results/normal_t4_emulated_r15"
CFG = read_json(primary.Q / "configs/f3.optimized.t4-r15.json")
COMMIT = "c" * 40
KEY = "b" * 12


def cell(name):
    book = read_json(ROOT / "notebooks/06_normal_development.ipynb")
    return "".join(next(c["source"] for c in book["cells"] if c["id"] == name))


def previous_for(seed):
    plan = primary.locked_plan()
    full = seed == 102
    prev = seed - 1
    sha = plan["trained_reference_commit"] if full else COMMIT
    report = {"scope": primary.NORMAL_REPORT if full else primary.PRIMARY_REPORT,
              "seed": prev, "commit": sha, "base_sha": plan["base_sha256"], "config_sha": digest(CFG),
              "code_tree_sha": "e"*64, "archive_sha256": "a"*64, "budget_audit_sha256": "f"*64,
              "archived_ledger_sha256": "1"*64, "notebook_audit_sha256": "d"*64, "arms": []}
    if not full:
        report.update(primary_plan_sha256=primary.PLAN_SHA, shared_method_sha256=primary.METHOD_SHA)
    for arm in budget.NORMAL_F3_ARMS if full else ("swpl_corr",):
        end = {"cpu_state_restore": "passed", "base_sha": plan["base_sha256"],
               "status": "complete", "step": 100}
        check = {"terminal_copy_verified": True, "seed": prev, "arm": arm, "commit": sha,
                 "config_sha": digest(CFG), "code_tree_sha": report["code_tree_sha"],
                 "last_backed_up_step": 100, "copies": [end]}
        report["arms"].append({"arm": arm, "updates": 100, "checkpoint_report": check,
                               "handoff_sha256": "7"*64})
    return report


@pytest.mark.parametrize("seed", (102, 103))
def test_previous_external_copy_is_mandatory_and_sequential(seed):
    prior = previous_for(seed)
    assert primary.check_prior_report(prior, seed, COMMIT, CFG) == digest(prior)
    for key in ("commit", "scope", "base_sha", "archive_sha256", "notebook_audit_sha256"):
        with pytest.raises(ValueError):
            primary.check_prior_report({**prior, key: ""}, seed, COMMIT, CFG)
    with pytest.raises(ValueError):
        primary.check_prior_report({**prior, "arms": prior["arms"][:-1]}, seed, COMMIT, CFG)
    with pytest.raises(ValueError):
        primary.check_prior_report(previous_for(205 - seed), seed, COMMIT, CFG)
    for key, value in [("step", 99), ("status", "running"), ("cpu_state_restore", "failed")]:
        failed = copy.deepcopy(prior)
        failed["arms"][0]["checkpoint_report"]["copies"][0][key] = value
        with pytest.raises(ValueError):
            primary.check_prior_report(failed, seed, COMMIT, CFG)


def test_primary_profile_requires_fresh_code_and_reviewed_hardware():
    plan = primary.check_settings(CFG)
    assert plan["new_training_seeds"] == list(budget.PRIMARY_SEEDS)
    assert (plan["gpu_training_per_seed"]["total_seconds"], plan["gpu_training_per_seed"]["commands_seconds"]) == budget.PRIMARY_TRAIN_LIMITS
    for key, value in (("dtype", "float32"), ("recompute", False), ("max_job_seconds", 7200),
                       ("optimizer_backend", "fused"), ("attention_backend", "eager"), ("steps", 50)):
        with pytest.raises(ValueError):
            primary.check_settings({**CFG, key: value})
    with pytest.raises(ValueError, match="fresh F1"):
        primary.check_profile(R15, "wrong approval", CFG)


def test_notebook_never_enables_supplemental_work_by_default(tmp_path):
    source = cell("normalf3_03")
    ns = dict(TAG="qwen3_4b_bf16_emulated", RUNTIME={"gpu": "Tesla T4"}, RUNS=tmp_path,
              Q=primary.Q, hashlib=hashlib, ALLOW_EMULATED_BF16=True)
    exec(source, ns)
    assert not any(ns[k] for k in ("RUN_PROFILE", "RUN_NORMAL_TRAINING", "RUN_PRIMARY_TRAINING"))
    assert ns["GPU_APPROVAL"]["approved"] is False
    with pytest.raises(RuntimeError, match="approval"):
        ns["require_stage_approval"]()
    source = source.replace("STAGE='profile'", "STAGE='primary'", 1)
    with pytest.raises(ValueError, match="102 or 103"):
        exec(source, ns)
    source = source.replace("SEED=101", "SEED=102", 1)
    exec(source, ns)
    assert ns["OPTIMIZED_CONFIG"] == primary.CONFIG
    assert ns["PROFILE_RESULT"] == primary.PROFILE / "profile_results.json"
    assert ns["GPU_APPROVAL"]["total_seconds"] == 16200
    assert ns["GPU_APPROVAL"]["job_budget_seconds"] == 9900
    with pytest.raises(ValueError, match="emulation"):
        exec(source, {**ns, "TAG": "qwen3_4b_bf16", "RUNTIME": {"gpu": "NVIDIA L4"}})


def command(seed, out, runs):
    run_dir = out / "train" / f"swpl_corr_{seed}"
    return ["python", "-m", "src.checkpoint_watch", "--run-dir", str(run_dir), "--deadline-seconds",
            "9900.0", "--milestone-root", str(runs.parent / "milestones" / KEY), "--", "python", "-m",
            "src.run", "train", "--device", "cuda", "--arm", "swpl_corr", "--seed", str(seed), "--out",
            str(run_dir), "--approval-job", budget.normal_training_job("swpl_corr", seed, True),
            "--approval-scope-kind", budget.PRIMARY_TRAIN_SCOPES[seed], "--approved-total-runtime-seconds",
            "16200", "--approved-command-budget-seconds", "9900", "--execute"]


def test_profile_notebook_preserves_the_ledger_audit_before_acceptance(tmp_path):
    import textwrap

    source = cell("normalf3_05")
    start = source.index("    profile_budget=audit_approval_budget")
    end = source.index("    print(json.dumps(report", start)
    code = textwrap.dedent(source[start:end])
    profile = read_json(R15 / "budget_audit.json")
    def execute(folder, record):
        exec(code, dict(primary=primary, ledger=tmp_path / "ledger", profile_dir=folder,
                        read_json=read_json, write_json=write_json,
                        GPU_APPROVAL=dict(reference="fixture", total_seconds=14400, job_budget_seconds=6300),
                        audit_approval_budget=lambda *a, **kw: record))
    execute(tmp_path, profile)
    with pytest.raises(RuntimeError, match="Preserve previous"):
        execute(tmp_path, profile)
    bad = {**profile, "work_budget_exceeded": True}
    with pytest.raises(RuntimeError, match="over-budget"):
        execute(tmp_path / "failed", bad)
    assert read_json(tmp_path / "failed/budget_audit.json") == bad
    assert read_json(tmp_path / "budget_audit.json") == profile


def test_primary_notebook_launch_is_bound_to_one_preview(tmp_path):
    runs = tmp_path / "runs"
    out = runs / "new"
    cmd = command(102, out, runs)
    for flag, value in (("--arm", "lora"), ("--seed", "103"), ("--approval-scope-kind", "normal_f3_seed_t4_102"),
                        ("--deadline-seconds", "9901"), ("--milestone-root", "wrong"), ("--out", "elsewhere")):
        other = cmd.copy()
        other[other.index(flag)+1] = value
        with pytest.raises(ValueError):
            primary.validate_command(other, 102, KEY, out, runs)
    seen = []
    def fake_run(args, **kwargs):
        seen.append(args)
        return SimpleNamespace(returncode=0)
    ns = dict(STAGE="primary", RUN_PRIMARY_TRAINING=True, generated=[cmd], primary=primary, digest=digest,
              SEED=102, TRAIN_KEY=KEY, OUT=out, RUNS=runs, Q=primary.Q,
              require_verified_snapshot=lambda: True, require_stage_approval=lambda: (1,2,3),
              assert_clean_checkout=lambda: COMMIT, subprocess=SimpleNamespace(run=fake_run),
              REVIEWED_PRIMARY_SHA=digest([cmd]))
    source = cell("primary_execute")
    for change in ({"STAGE":"train"}, {"REVIEWED_PRIMARY_SHA":""}, {"generated":[cmd,cmd]}):
        with pytest.raises(RuntimeError):
            exec(source, {**ns, **change})
    assert not seen
    exec(source, ns)
    assert seen == [cmd]
    out.mkdir(parents=True)
    with pytest.raises(RuntimeError, match="Preserve previous"):
        exec(source, ns)
    assert len(seen) == 1


@pytest.mark.parametrize("seed", (102, 103))
def test_independent_notebook_restore_binds_terminal_job_and_handoff(tmp_path, monkeypatch, seed):
    from _qwen_handoff import require_normal_training_budget
    out = tmp_path / f"seed_{seed}_{KEY}"
    folder = out / "train" / f"swpl_corr_{seed}"
    folder.mkdir(parents=True)
    record = dict(approval_job=budget.normal_training_job("swpl_corr", seed, True), command="train",
                  status="complete", run_path=str(folder.resolve()), actual_seconds=8700,
                  reserved_seconds=9900, charged_seconds=9900)
    report = dict(scope_kind=budget.PRIMARY_TRAIN_SCOPES[seed], job_count=1, jobs=[record],
                  failed_jobs=[], remaining_command_seconds=0, charged_seconds=9900,
                  scope_started_unix_seconds=100, work_deadline_unix_seconds=15400,
                  shutdown_reserve_seconds=900, command_budget_exceeded=False,
                  work_budget_exceeded=False, total_scope_exceeded=False)
    with pytest.raises(ValueError):
        require_normal_training_budget(report, out, seed, ("swpl_corr",), t4=True)
    with pytest.raises(ValueError):
        primary.check_completed_budget({**report, "work_budget_exceeded": True}, seed, out.name)
    with pytest.raises(ValueError):
        primary.check_completed_budget({**report, "jobs": [record, record]}, seed, out.name)
    restored = dict(arm="swpl_corr", seed=seed, configured_steps=100, step=100, run_dir=str(folder.resolve()),
                    status="complete", path=str(folder / "training_state.pt.100"), timestamp=2,
                    sha256="e"*64, metrics_offset=12, metrics_sha256="a"*64, inference_artifact_sha256="f"*64,
                    uncheckpointed_log_bytes=0, base_sha=primary.locked_plan()["base_sha256"],
                    fallback_generation=False)
    write_json(folder / "run.json", {"git_commit": COMMIT})
    write_json(folder / "status.json", {"state": "complete"})
    write_json(folder / "checkpoint_audit.json", {"state": "passed", "result": restored})
    watcher = {"schema": 1, "state": "passed", "command_exit_code": 0, "final_audit": restored}
    write_json(folder / "checkpoint_watch.json", watcher)
    ns = dict(STAGE="primary", RUN_PRIMARY_TRAINING=True, ledger="fixture.json", SEED=seed, COMMIT=COMMIT,
              TRAIN_KEY=KEY, primary=primary, OUT=out, RUNS=tmp_path, DATA=tmp_path, json=json,
              PREVIOUS_REPORT_SHA=digest(previous_for(seed)), read_json=read_json, TAG="qwen3_4b_bf16_emulated",
              GPU_APPROVAL=dict(reference="fixture", total_seconds=16200, job_budget_seconds=9900),
              audit_approval_budget=lambda *a, **kw: report)
    source = cell("primary_restore")
    monkeypatch.setattr(run, "audit_training_checkpoint", lambda p: {**restored, "step": 99})
    with pytest.raises(ValueError):
        exec(source, ns)
    assert not (out / "notebook_shutdown_audit.json").exists()
    monkeypatch.setattr(run, "audit_training_checkpoint", lambda p: restored)
    write_json(folder / "checkpoint_watch.json", {**watcher, "command_exit_code": 1})
    with pytest.raises(ValueError):
        exec(source, ns)
    write_json(folder / "checkpoint_watch.json", watcher)
    exec(source, ns)
    receipt = read_json(out / "notebook_shutdown_audit.json")
    assert receipt == ns["shutdown_audit"] and receipt["audits"] == [restored]
    with pytest.raises(RuntimeError, match="independent supplemental"):
        exec(cell("primary_export"), {**ns, "shutdown_audit": None})
    packed = []
    def fake_pack(path, data, dest, tag):
        packed.append((path, tag))
        return {"archive":"bundle", "manifest":"manifest"}
    import _qwen_handoff as handoff
    monkeypatch.setattr(handoff, "pack_handoff", fake_pack)
    monkeypatch.setattr(handoff, "verify_handoff", lambda *args: {"verified":True})
    exec(cell("primary_export"), ns)
    assert packed == [(folder, f"normal_qwen3_4b_bf16_emulated_s{seed}_swpl_corr_{KEY}")]


def synthetic_scores(seed, training, cfg, *, mixed=False):
    from tools import compare_dev_scoring as scores

    plan = primary.locked_plan()
    source = read_json(R15 / "local_panel_plan.json") if seed == 101 else plan
    result = []
    for arm in ("frozen", *budget.PRIMARY_EVAL_ARMS):
        if arm == "frozen" and seed != 101:
            continue
        rows = [{"id": k, "task": k.split(":")[0], "draw": d,
                 "success": bool(mixed and arm == "swpl_corr" and d == seed-101 and j % 3 == 0)}
                for j,k in enumerate(source["ordered_ids"]) for d in range(plan["draws_per_example"][arm])]
        result.append({"arm": arm, "seed": seed, "commit": training["commit"], "config_sha": digest(cfg),
                       "code_tree_sha": training["code_tree_sha"], "base_sha": plan["base_sha256"],
                       "evaluation_base_sha": plan["base_sha256"], "dev_sha256": plan["dev_sha256"],
                       "dtype": plan["dtype"], "max_new_tokens": plan["max_new_tokens"],
                       "panel_sha256": digest(source), "request_count": len(rows), "log_sha256": "c"*64,
                       "controller_sha": None if arm == "frozen" else training["arms"][0]["controller_sha256"],
                       "scores": {r: rows for r in scores.RULES}})
    return result


def synthetic_groups(*, changed_chunk=False, mixed=False):
    groups = []
    previous = None
    for seed in (101, 102, 103):
        report = previous_for(seed+1)
        cfg = {**CFG, "chunk": 65536} if seed > 101 and changed_chunk else CFG
        report["config_sha"] = digest(cfg)
        arm = report["arms"][0]
        arm["checkpoint_report"]["config_sha"] = digest(cfg)
        arm["controller_sha256"] = str(seed-100)*64
        if previous:
            report["prior_report_sha256"] = digest(previous)
        groups.append((seed, synthetic_scores(seed, report, cfg, mixed=mixed), report, cfg))
        previous = report
    return groups


def test_zero_variance_is_reported_without_infinite_json_or_false_equivalence(monkeypatch):
    from tools import compare_dev_scoring as scores, report_primary as analysis
    monkeypatch.setattr(scores, "REPEATS", 100)
    result = analysis.analyze(synthetic_groups())
    assert result["reference_requests_reused"] == 160 and result["additional_requests"] == 288
    same, = result["by_identical_configuration"]
    assert same["seeds"] == [101,102,103]
    for h, row in same["contrasts"].items():
        assert row["status"] == "UNCERTAIN"
        strict = row["rules"]["protocol"]
        assert strict["confidence"] == (.95 if h == "H-F1" else .975)
        assert strict["ci"] is None and strict["seed_effect_sample_sd"] == 0
        assert strict["combined_variance_components"]["degrees_freedom"] is None
        assert "Equivalence" in strict["interval_warning"]
    json.dumps(result, allow_nan=False)


def test_supplemental_effects_keep_chunk_variants_separate_and_count_every_draw(monkeypatch):
    from tools import compare_dev_scoring as scores, report_primary as analysis
    monkeypatch.setattr(scores, "REPEATS", 100)
    result = analysis.analyze(synthetic_groups(changed_chunk=True, mixed=True))
    combined, = result["by_identical_configuration"]
    assert combined["seeds"] == [102, 103]
    for s in ("101", "102", "103"):
        observed = result["observations"][s]["arms"]
        assert observed["swpl_corr"]["source_requests"] == (128 if s == "101" else 64)
        assert observed["swpl_corr"]["requests"] == 64
        assert result["per_seed"][s]["H-F2"]["rules"]["protocol"]["effect"] == 6/64
        task = observed["swpl_corr"]["rules"]["protocol"]["tasks"]["arc"]
        assert task["correct"] == task["examples_with_mixed_scores"] == 3
        assert task["mean_within_input_sample_variance"] == pytest.approx(3/32)
    json.dumps(result, allow_nan=False)


def test_supplemental_draw_limits_require_the_complete_matched_design(monkeypatch):
    from tools import compare_dev_scoring as scores, report_primary as analysis, fixed_draws
    monkeypatch.setattr(scores, "REPEATS", 100)
    for mixed in (True, False):
        source = analysis.analyze(synthetic_groups(mixed=mixed))
        result = fixed_draws.supplemental(source)
        assert result["rng"]["distinct_states"] == result["rng"]["distinct_low_32"] == 384
        assert result["arms"]["frozen"]["requests"] == 16
        assert result["arms"]["swpl_corr_mean_eval"]["requests"] == 48
        assert result["arms"]["swpl_corr"]["requests"] == 192
        for val in result["differences"].values():
            lo, hi = val["interval"]
            assert lo <= val["effect"] <= hi and lo < hi
        source["observations"]["103"]["arms"]["swpl_corr"]["requests"] -= 1
        with pytest.raises(ValueError, match="counts"):
            fixed_draws.supplemental(source)
    with pytest.raises(ValueError, match="all three"):
        fixed_draws.supplemental(analysis.analyze(synthetic_groups(changed_chunk=True)))


def test_supplemental_analysis_rejects_mixed_originals_releases_or_seeds():
    from tools import report_primary as analysis
    groups = synthetic_groups()
    with pytest.raises(ValueError, match="reordered"):
        analysis.analyze(groups[1:])
    with pytest.raises(ValueError, match="reordered"):
        analysis.analyze(groups[:1] * 2)
    for key in ("commit", "panel_sha256", "config_sha", "controller_sha", "base_sha", "code_tree_sha"):
        altered = copy.deepcopy(groups)
        altered[1][1][0][key] = "0"*64
        with pytest.raises(ValueError, match="unmatched"):
            analysis.analyze(altered)
    groups[0][1][0]["scores"]["protocol"][0]["id"] = "arc:validation:other"
    with pytest.raises(ValueError, match="wrong full source"):
        analysis.analyze(groups)
