from types import SimpleNamespace

import huggingface_hub

from src.tools.model_catalog import HubModel, compatible_models, fetch_models

GIB = 2**30


def test_best_precision_that_fits_is_chosen_and_too_big_is_left_out():
    models = [HubModel("small", 2 * GIB, 3), HubModel("medium", 7 * GIB, 2), HubModel("large", 70 * GIB, 1)]
    found = compatible_models(models, memory_gib=8, bytes_per_parameter={"16-bit": 2, "4-bit": 0.5}, overhead_gib=1)
    assert [(m.name, m.precision, m.memory_gib) for m in found] == [("small", "16-bit", 5), ("medium", "4-bit", 4.5)]


def test_fetch_skips_models_load_model_cannot_open(monkeypatch):
    def info(name, tags=(), total=GIB):
        size = SimpleNamespace(total=total, parameters={"BF16": total - 10, "F32": 10}) if total else None
        return SimpleNamespace(id=name, tags=list(tags), safetensors=size, downloads=5)

    listed = [info("good"), info("compressed", ["AWQ"]), info("own-code", ["custom_code"]), info("tiny", total=10),
              info("unknown-size", total=None)]
    monkeypatch.setattr(huggingface_hub.HfApi, "list_models", lambda self, **settings: listed)
    assert fetch_models(limit=5, min_parameters=100) == [HubModel("good", GIB, 5, (2 * GIB + 20) / 1e9)]
