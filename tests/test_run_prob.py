"""text_probs: its settings on a tiny random model, and (with a GPU) the real model against the saved reference tables."""
import numpy as np
import pandas as pd
import pytest
import torch

from src import run_prob

TEXT = "The old dog walked to the river. A small bird watched the water, and the dog slept near the tree."


@pytest.fixture(scope="module")
def tiny():
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM

    nouns = "dog river bird water tree house stone horse road child garden window letter table winter morning"
    raw = Tokenizer(models.BPE())
    raw.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    raw.decoder = decoders.ByteLevel()
    raw.train_from_iterator([TEXT, " " + nouns] * 20,
                            trainers.BpeTrainer(vocab_size=600, special_tokens=["<end>"], show_progress=False))
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=raw, eos_token="<end>")
    torch.manual_seed(0)
    config = Qwen2Config(vocab_size=len(tokenizer), hidden_size=32, intermediate_size=64, num_hidden_layers=1,
                         num_attention_heads=2, num_key_value_heads=2)
    return Qwen2ForCausalLM(config).eval(), tokenizer


def measure(tiny, monkeypatch, **settings):
    monkeypatch.setattr(run_prob, "TOP_N", 100)
    monkeypatch.setattr(run_prob._word_stats, "__defaults__",
                        tuple(100 if value == 300 else value for value in run_prob._word_stats.__defaults__))
    return run_prob.text_probs(*tiny, TEXT, **settings)


def test_one_row_per_token_and_only_the_first_has_no_values(tiny, monkeypatch):
    tokens, _words = measure(tiny, monkeypatch, whole_words=False)
    assert "".join(tokens["token"]) == TEXT
    assert tokens["surprisal"].isna().tolist() == [True] + [False] * (len(tokens) - 1)


def test_guesses_per_word_limits_the_candidates(tiny, monkeypatch):
    for guesses in (3, 5):
        _tokens, words = measure(tiny, monkeypatch, guesses_per_word=guesses, whole_words=False)
        assert words["candidates"].str.split().str.len().max() == guesses


def test_whole_words_drops_guesses_that_are_not_complete_words(tiny, monkeypatch):
    monkeypatch.setattr(run_prob, "_completes_word", lambda model, boundary, ids, t, candidates: [False] * len(candidates))
    assert len(measure(tiny, monkeypatch, whole_words=True)[1]) == 0
    assert len(measure(tiny, monkeypatch, whole_words=False)[1]) > 0


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_properties(0).total_memory < 7.5 * 2**30,
                    reason="needs a GPU with 8 GB for the 7B model")
def test_the_real_model_gives_the_saved_reference_tables():
    """New texts can only be compared with the references if they are read the same way (references: lca_core, archived)."""
    from config.paths import PROB_RUN_TOKENS_DIR, PROB_RUN_WORDS_DIR, REAL_TEXTS_DIR
    from config.qwen_config import GUESSES_PER_WORD, LOAD_IN_4BIT, MODEL_NAME, WHOLE_WORD_GUESSES
    from src.load_model import load_model

    name = "factual_wiki_copper"
    tokenizer, model = load_model(MODEL_NAME, load_in_4bit=LOAD_IN_4BIT)
    tokens, words = run_prob.text_probs(model, tokenizer, (REAL_TEXTS_DIR / f"{name}.txt").read_text(encoding="utf-8"),
                                        guesses_per_word=GUESSES_PER_WORD, whole_words=WHOLE_WORD_GUESSES)
    saved_tokens = pd.read_csv(PROB_RUN_TOKENS_DIR / f"{name}.csv")
    saved_words = pd.read_csv(PROB_RUN_WORDS_DIR / f"{name}.csv")
    assert len(tokens) == len(saved_tokens)
    assert words["word"].tolist() == saved_words["word"].tolist()
    assert (words["lca_height"].to_numpy() == saved_words["lca_height"].to_numpy()).mean() > 0.95
    assert np.nanmedian(np.abs(tokens["surprisal"].astype(float) - saved_tokens["surprisal"])) < 0.05
