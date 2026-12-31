import os

import pandas as pd

from src.tools import signals


def _fake_measuring(monkeypatch):
    """Replace the slow parts (embeddings, guess signals) with fakes that count how often they run."""
    runs = []

    def fake_add_guess_signals(word_table, tokenizer, embeddings):
        runs.append(len(word_table))
        return word_table.assign(glove_top3=word_table["prob"] * 2)

    monkeypatch.setattr(signals, "load_token_embeddings", lambda model_name: ("tokenizer", "embeddings"))
    monkeypatch.setattr(signals, "add_guess_signals", fake_add_guess_signals)
    return runs


def _write_text(folder, name):
    (folder / "words").mkdir(exist_ok=True)
    (folder / "tokens").mkdir(exist_ok=True)
    pd.DataFrame({"word": ["None", "cat"], "prob": [0.5, 0.25]}).to_csv(folder / "words" / f"{name}.csv", index=False)
    pd.DataFrame({"token": ["a"], "surprisal": [1.0]}).to_csv(folder / "tokens" / f"{name}.csv", index=False)


def test_load_tables_measures_a_text_once_then_reads_the_saved_table(tmp_path, monkeypatch):
    runs = _fake_measuring(monkeypatch)
    _write_text(tmp_path, "factual_a")

    first, _tokens = signals.load_tables(["factual_a"], "model", tmp_path / "words", tmp_path / "tokens")
    second, _tokens = signals.load_tables(["factual_a"], "model", tmp_path / "words", tmp_path / "tokens")

    assert runs == [2]                                                   # measured only the first time
    assert list(second["factual_a"]["glove_top3"]) == [1.0, 0.5]
    assert list(second["factual_a"]["word"]) == ["None", "cat"]          # "None" stays a word, not missing
    assert sorted(p.name for p in (tmp_path / "words").glob("*.csv")) == ["factual_a.csv"]   # not a new text


def test_load_tables_measures_again_when_the_text_was_read_again(tmp_path, monkeypatch):
    runs = _fake_measuring(monkeypatch)
    _write_text(tmp_path, "factual_a")
    signals.load_tables(["factual_a"], "model", tmp_path / "words", tmp_path / "tokens")

    words_file = tmp_path / "words" / "factual_a.csv"
    later = os.path.getmtime(words_file) + 10
    os.utime(words_file, (later, later))                                 # the model read the text again
    signals.load_tables(["factual_a"], "model", tmp_path / "words", tmp_path / "tokens")

    assert runs == [2, 2]


def test_signal_groups_hold_every_signal_once():
    from src.tools.signals import SIGNALS, signal_groups
    assert sorted(sum(signal_groups().values(), [])) == sorted(signal.key for signal in SIGNALS)
