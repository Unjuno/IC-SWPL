import sys

from src import preflight


def test_cuda_preflight_checks_only_the_colab_overlay(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(preflight.subprocess, "run", lambda *args, **kwargs: calls.append((args, kwargs)))

    preflight.check_package_environment("cuda", tmp_path)

    assert calls == [(
        (["bash", str(tmp_path / "setup_env.sh"), "check", "cuda"],),
        {"cwd": tmp_path, "check": True},
    )]


def test_non_colab_preflight_keeps_isolated_venv_pip_check(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(preflight.subprocess, "run", lambda *args, **kwargs: calls.append((args, kwargs)))

    preflight.check_package_environment("local-cuda", tmp_path)

    assert calls == [(([sys.executable, "-m", "pip", "check"],), {"check": True})]
