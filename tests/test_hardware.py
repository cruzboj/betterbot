import subprocess
from types import SimpleNamespace

from src.tools import hardware
from src.tools.hardware import SystemSpecs, check_system


def fake_nvidia_smi(monkeypatch, output=None):
    def run(command, **_settings):
        if output is None:
            raise FileNotFoundError(command[0])
        return subprocess.CompletedProcess(command, 0, stdout=output)
    monkeypatch.setattr(hardware.subprocess, "run", run)


def test_the_first_gpu_is_read(monkeypatch):
    fake_nvidia_smi(monkeypatch, "NVIDIA RTX A, 8192\nNVIDIA RTX B, 4096\n")
    specs = check_system()
    assert (specs.gpu, specs.gpu_memory_gib, specs.device) == ("NVIDIA RTX A", 8.0, "GPU")


def test_no_gpu_means_cpu_and_no_error(monkeypatch):
    for output in (None, "", "No devices were found\n"):
        fake_nvidia_smi(monkeypatch, output)
        specs = check_system()
        assert specs.gpu is None and specs.device == "CPU" and specs.ram_gib > 0


def test_warns_only_when_torch_cannot_use_the_gpu():
    assert SystemSpecs("cpu", 8, 16, "gpu", 8, "2.14.1", None).warning
    assert not SystemSpecs("cpu", 8, 16, "gpu", 8, "2.14.1", "13.0").warning
    assert not SystemSpecs("cpu", 8, 16, torch_version="2.14.1").warning
    assert not SystemSpecs("cpu", 8, 16, "gpu", 8).warning


def test_torch_build_is_read_without_importing_torch(monkeypatch, tmp_path):
    monkeypatch.setattr(hardware, "find_spec", lambda name: SimpleNamespace(origin=str(tmp_path / "__init__.py")))
    version_file = tmp_path / "version.py"
    version_file.write_text("__version__ = '2.14.1+cpu'\ncuda: Optional[str] = None\nhip: Optional[str] = None\n")
    assert hardware._torch_build() == ("2.14.1+cpu", None)
    version_file.write_text("__version__ = '2.14.1+cu130'\ncuda: Optional[str] = '13.0'\n")
    assert hardware._torch_build() == ("2.14.1+cu130", "13.0")
    monkeypatch.setattr(hardware, "find_spec", lambda name: None)
    assert hardware._torch_build() == (None, None)
