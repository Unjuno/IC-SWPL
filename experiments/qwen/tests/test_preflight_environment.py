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


def test_cuda_probe_reports_native_device_arch_without_running_kernel():
    torch = FakeTorch()
    torch.cuda.smoke_calls = 0
    arch, arch_list, smoke = preflight.cuda_compatibility_probe(torch)
    assert arch == "sm_120"
    assert arch_list == ["sm_120", "sm_75"]
    assert smoke == "not_run"
    assert torch.cuda.smoke_calls == 0


def test_cuda_probe_runs_kernel_only_when_explicitly_requested():
    torch = FakeTorch()
    torch.cuda.smoke_calls = 0
    original_tensor = torch.tensor

    def tensor(value, device):
        torch.cuda.smoke_calls += 1
        return original_tensor(value, device)

    torch.tensor = tensor
    arch, arch_list, smoke = preflight.cuda_compatibility_probe(torch, run_kernel_smoke=True)
    assert arch == "sm_120"
    assert arch_list == ["sm_120", "sm_75"]
    assert smoke == "pass"
    assert torch.cuda.smoke_calls == 2


def test_cuda_probe_allows_compatible_same_major_cubin_but_requires_smoke():
    torch = FakeTorch()
    torch.cuda.get_device_properties = lambda index: type("Properties", (), {"major": 8, "minor": 9})()
    torch.cuda.get_arch_list = lambda: ["sm_75", "sm_86", "sm_90"]
    arch, arch_list, smoke = preflight.cuda_compatibility_probe(torch)
    assert arch == "sm_89"
    assert arch_list == ["sm_75", "sm_86", "sm_90"]
    assert smoke == "compatible_cubin_smoke_required"
    arch, arch_list, smoke = preflight.cuda_compatibility_probe(torch, run_kernel_smoke=True)
    assert smoke == "pass_compatible_cubin"


def test_cuda_probe_fails_closed_without_compatible_architecture():
    torch = FakeTorch()
    torch.cuda.get_arch_list = lambda: ["sm_75", "sm_120"]
    try:
        preflight.cuda_compatibility_probe(torch)
    except SystemExit as exc:
        assert "neither native sm_89 nor a binary-compatible" in str(exc)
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
