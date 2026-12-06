import sys
from contextlib import nullcontext

from src import preflight


class FakeTensor:
    T = None

    def __matmul__(self, other):
        return self


class FakeCuda:
    def get_device_properties(self, index):
        return type("Properties", (), {"major": 12, "minor": 0})()

    def get_arch_list(self):
        return ["sm_75", "sm_120"]

    def device(self, index):
        return nullcontext()

    def synchronize(self, index):
        return None


class FakeTorch:
    cuda = FakeCuda()

    def tensor(self, value, device):
        return FakeTensor()

    def equal(self, left, right):
        return True


def test_cuda_probe_requires_native_device_arch_and_runs_smoke():
    arch, arch_list = preflight.cuda_compatibility_probe(FakeTorch())
    assert arch == "sm_120"
    assert arch_list == ["sm_120", "sm_75"]


def test_cuda_probe_fails_closed_without_native_device_arch():
    torch = FakeTorch()
    torch.cuda.get_arch_list = lambda: ["sm_75", "sm_89"]
    try:
        preflight.cuda_compatibility_probe(torch)
    except SystemExit as exc:
        assert "lacks native sm_120" in str(exc)
    else:
        raise AssertionError("unsupported GPU architecture must stop preflight")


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
