"""Text-generation models on Hugging Face, and which of them fit in a given amount of memory."""
import re
from dataclasses import dataclass

# already compressed or converted copies: they need other libraries than the ones load_model uses
OTHER_FORMATS = {"gguf", "gptq", "awq", "mlx", "onnx", "openvino", "exl2", "bitsandbytes", "compressed-tensors",
                 "4-bit", "8-bit", "2-bit", "3-bit", "5-bit", "6-bit", "fp8"}


@dataclass(frozen=True)
class HubModel:
    name: str
    parameters: int
    downloads: int
    download_gb: float = 0.0


@dataclass(frozen=True)
class CompatibleModel:
    name: str
    parameters: int
    downloads: int
    precision: str          # "16-bit" or "4-bit"
    memory_gib: float       # estimated
    download_gb: float = 0.0


def fetch_models(limit, min_parameters=0):
    """The most downloaded models that load_model could open without an account or running the author's own code."""
    from huggingface_hub import HfApi

    found = HfApi(token=False).list_models(pipeline_tag="text-generation", filter=["transformers", "safetensors"],
                                           gated=False, sort="downloads", limit=limit,
                                           expand=["safetensors", "downloads", "tags"])
    models = []
    for info in found:
        tags = {tag.lower() for tag in info.tags or []}
        if info.safetensors is None or "custom_code" in tags or tags & OTHER_FORMATS:
            continue
        if info.safetensors.total >= min_parameters:
            models.append(HubModel(info.id, info.safetensors.total, info.downloads or 0,
                                   _download_gb(info.safetensors.parameters)))
    return models


def _download_gb(parameters_by_type):
    """Size of the weights from {"BF16": parameters, "F32": parameters, ...}: the number in a type's name is its bits."""
    bits = {kind: int("".join(re.findall(r"\d+", kind.split("_")[0])[-1:]) or 8) for kind in parameters_by_type}
    return sum(count * bits[kind] / 8 for kind, count in parameters_by_type.items()) / 1e9


def compatible_models(models, memory_gib, bytes_per_parameter, overhead_gib):
    """The models that fit in memory_gib, in the given order.
    bytes_per_parameter: {precision: bytes}, best precision first; each model gets the first one that fits."""
    fitting = []
    for model in models:
        for precision, size in bytes_per_parameter.items():
            needed = model.parameters * size / 2**30 + overhead_gib
            if needed <= memory_gib:
                fitting.append(CompatibleModel(model.name, model.parameters, model.downloads, precision, needed,
                                               model.download_gb))
                break
    return fitting
