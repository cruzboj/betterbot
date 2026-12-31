from types import SimpleNamespace

import numpy as np
import torch

from src.tools.qwen_vectors import expression_vectors


class FakeTokenizer:
    """One token per character."""
    def __call__(self, text, return_offsets_mapping, return_tensors):
        n = len(text)
        return {"input_ids": torch.arange(n)[None], "offset_mapping": torch.tensor([[i, i + 1] for i in range(n)])[None]}


class FakeModel:
    device = "cpu"

    def __call__(self, input_ids, output_hidden_states):
        n = input_ids.shape[1]
        # layer L, token t, both hidden values = 10 * L + t
        states = [(10 * layer + torch.arange(n, dtype=torch.float))[None, :, None].repeat(1, 1, 2) for layer in range(3)]
        return SimpleNamespace(hidden_states=states)


def test_mean_and_last_token_vectors_per_layer():
    v = expression_vectors("abcdef", [(1, 4), (5, 6)], FakeModel(), FakeTokenizer(), layers=[0, 2])
    assert v.shape == (2, 2, 2, 2)
    assert v[0, 0, 0, 0] == 2 and v[0, 1, 0, 0] == 3          # tokens 1-3: mean 2, last 3
    assert v[0, 0, 1, 0] == 22 and v[1, 1, 1, 1] == 25        # layer 2 adds 20


def test_an_expression_without_tokens_gets_zeros():
    v = expression_vectors("abc", [(5, 6)], FakeModel(), FakeTokenizer(), layers=[1])
    assert not np.any(v)
