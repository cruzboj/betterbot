"""Settings of the desktop app: which Hugging Face models it lists and how their memory need is estimated."""
import os
import sys
from pathlib import Path


def _app_folder():
    """The project folder. For the exe: the project it is in (e.g. in dist/), or its own folder if it was moved out."""
    if not getattr(sys, "frozen", False):
        return Path(__file__).resolve().parents[1]
    exe_folder = Path(sys.executable).resolve().parent
    for folder in (exe_folder, *exe_folder.parents):
        if (folder / "pyproject.toml").exists() and (folder / "config" / "app_config.py").exists():
            return folder
    return exe_folder


# where downloaded models are kept (git ignores it); set BETTERBOT_MODELS to use another folder
MODELS_DIR = Path(os.environ.get("BETTERBOT_MODELS") or _app_folder() / "hf_cache")

MODELS_TO_SEARCH = 500          # the most downloaded text-generation models that are looked at
MIN_PARAMETERS = 100_000_000    # smaller ones are mostly test models

# memory need = parameters * bytes per parameter + OVERHEAD_GIB (the text being read and the framework itself)
FULL_BYTES = 2.0                # bfloat16 weights
FOUR_BIT_BYTES = 0.7            # 4-bit weights, with some layers kept in 16 bits (Qwen2.5-7B: ~5.5 GB); GPU only
OVERHEAD_GIB = 1.0

# how much of the PC's memory a model may use; the rest is for the system, the window and other programs
GPU_MEMORY_SHARE = 0.9
RAM_SHARE = 0.6

MAX_TEXT_FILE_BYTES = 2_000_000     # the largest text file that can be dropped into the chat
