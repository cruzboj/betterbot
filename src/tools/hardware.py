"""What this PC has for running a model. Does not import torch, so it is fast and uses no GPU memory."""
import platform
import re
import subprocess
from dataclasses import dataclass
from importlib.util import find_spec
from pathlib import Path

import psutil


@dataclass(frozen=True)
class SystemSpecs:
    cpu: str
    cpu_cores: int
    ram_gib: float
    gpu: str | None = None              # None = no NVIDIA GPU
    gpu_memory_gib: float = 0.0
    torch_version: str | None = None    # None = PyTorch is not installed
    torch_cuda: str | None = None       # the CUDA version PyTorch was built for; None = CPU-only

    @property
    def device(self):
        return "GPU" if self.gpu else "CPU"

    @property
    def warning(self):
        """Why the GPU can't be used yet although the PC has one ("" = nothing wrong found)."""
        if self.gpu and self.torch_version and not self.torch_cuda:
            return "This PC has a GPU, but the installed PyTorch is the CPU-only version."
        return ""


def check_system():
    """The SystemSpecs of this PC. A missing GPU is a normal answer, not an error."""
    gpu, gpu_memory_gib = _nvidia_gpu()
    torch_version, torch_cuda = _torch_build()
    return SystemSpecs(cpu=platform.processor() or platform.machine(), cpu_cores=psutil.cpu_count() or 1,
                       ram_gib=psutil.virtual_memory().total / 2**30, gpu=gpu, gpu_memory_gib=gpu_memory_gib,
                       torch_version=torch_version, torch_cuda=torch_cuda)


def _nvidia_gpu():
    """(name, memory in GiB) of the first NVIDIA GPU, or (None, 0.0)."""
    command = ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"]
    try:
        output = subprocess.run(command, capture_output=True, text=True, timeout=10, check=True,
                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).stdout
        name, memory_mib = output.strip().splitlines()[0].rsplit(",", 1)
        return name.strip(), float(memory_mib) / 1024
    except (OSError, subprocess.SubprocessError, IndexError, ValueError):
        return None, 0.0


def _torch_build():
    """(version, CUDA version) of the installed PyTorch, read from its version file because importing it is slow.
    The package's own metadata is not enough: it can leave out that a build is CPU-only."""
    package = find_spec("torch")
    if package is None or not package.origin:
        return None, None
    text = (Path(package.origin).parent / "version.py").read_text(encoding="utf-8")
    return _assigned_text(text, "__version__"), _assigned_text(text, "cuda")


def _assigned_text(text, name):
    """The string a line like  name: Optional[str] = 'value'  assigns, or None."""
    found = re.search(rf"^{name}\b[^=\n]*=\s*['\"]([^'\"]+)['\"]", text, re.MULTILINE)
    return found.group(1) if found else None
