import numpy as np
import pandas as pd

from src.tools.vector import (fit_scale, kinds_of, lag1_autocorrelation, prepared_values, raw_vector, raw_vectors,
                              read_tables, scaled, summary_vectors, text_names, verb_share, verb_shares)


def test_prepared_values_drop_missing_flip_and_log():
    assert np.allclose(prepared_values([np.nan, 0.25, 1.0], "max_prob"), [0.75, 0.0])      # 1 - x
    assert np.allclose(prepared_values([0.5, 0.9], "fisher_rao"), [-0.5, -0.9])            # -x
    assert np.allclose(prepared_values([0.0, np.e - 1], "surprisal"), [0.0, 1.0])          # log(1 + x)
    assert np.allclose(prepared_values([-3.0, -8.0], "self_certainty"), [-3.0, -8.0])      # unchanged


def test_prepared_values_can_skip_flip_and_log():
    assert np.allclose(prepared_values([0.25], "max_prob", flip=False), [0.25])
    assert np.allclose(prepared_values([np.e - 1], "surprisal", log=False), [np.e - 1])


def test_raw_vector_logs_each_token_before_the_mean():
    table = pd.DataFrame({"surprisal": [0.0, np.e ** 2 - 1]})
    vector = raw_vector(table, metrics=["surprisal"])
    assert np.isclose(vector["surprisal"], 1.0)                       # mean(0, 2), not log(1 + mean)


def test_raw_vectors_has_one_row_per_text():
    tables = {"a": pd.DataFrame({"entropy": [0.0, 0.0]}), "b": pd.DataFrame({"entropy": [np.e - 1, np.nan]})}
    raw = raw_vectors(tables, metrics=["entropy"])
    assert list(raw.index) == ["a", "b"]
    assert np.allclose(raw["entropy"], [0.0, 1.0])


def test_scaled_puts_the_reference_median_at_0_and_the_quartile_spread_at_1():
    raw = pd.DataFrame({"m": [1.0, 2.0, 3.0, 4.0, 5.0]}, index=list("abcde"))
    scale = fit_scale(raw)
    assert scale.loc["median", "m"] == 3.0 and scale.loc["spread", "m"] == 2.0
    assert np.allclose(scaled(raw, scale)["m"], [-1.0, -0.5, 0.0, 0.5, 1.0])


def test_scaled_new_text_uses_the_reference_scale():
    scale = fit_scale(pd.DataFrame({"m": [1.0, 2.0, 3.0, 4.0, 5.0]}))
    new = pd.DataFrame({"m": [9.0]}, index=["new"])
    assert scaled(new, scale).loc["new", "m"] == 3.0                  # (9 - 3) / 2


def test_text_names_kinds_and_read_tables(tmp_path):
    for name in ["factual_x", "creative_y", "lorem"]:
        pd.DataFrame({"surprisal": [1.0]}).to_csv(tmp_path / f"{name}.csv", index=False)
    names = text_names(tmp_path, excluded={"lorem"})
    assert names == ["creative_y", "factual_x"]
    assert kinds_of(names) == ["creative", "factual"]
    assert list(read_tables(tmp_path, names)) == names


def test_lag1_autocorrelation_sees_runs_and_zigzags():
    assert lag1_autocorrelation([1, 1, 1, 9, 9, 9]) > 0.5          # high values come in a run
    assert np.isclose(lag1_autocorrelation([1, 9, 1, 9, 1, 9]), -1)  # every high value is alone
    assert lag1_autocorrelation([3, 3, 3, 3]) == 0.0                # never changes
    assert lag1_autocorrelation([1, 2]) == 0.0                      # too few values


def test_summary_vectors_have_a_column_per_metric_and_summary():
    tables = {"a": pd.DataFrame({"entropy": [0.0, np.e - 1, 0.0, np.e - 1]})}
    vectors = summary_vectors(tables, metrics=["entropy"])
    assert list(vectors.columns) == ["entropy mean", "entropy lag1"]
    assert np.isclose(vectors.loc["a", "entropy mean"], 0.5)        # logged values 0, 1, 0, 1
    assert np.isclose(vectors.loc["a", "entropy lag1"], -1)


def test_verb_share_is_the_share_of_measured_words_that_are_verbs():
    table = pd.DataFrame({"pos": ["n", "v", "n", "v", "v"]})
    assert verb_share(table) == 0.6
    shares = verb_shares({"a": table, "b": pd.DataFrame({"pos": ["n", "n"]})})
    assert shares.to_dict() == {"a": 0.6, "b": 0.0}
