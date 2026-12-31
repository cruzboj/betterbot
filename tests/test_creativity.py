import numpy as np
import pytest

from src.tools.creativity import creativity_ratio, kind_separation, spread_pick, text_score


def test_ratio_is_0_on_the_factual_medoid_1_on_the_creative_and_half_between():
    assert creativity_ratio(0., 5.) == 0 and creativity_ratio(5., 0.) == 1 and creativity_ratio(2., 2.) == 0.5
    assert creativity_ratio(1., 3.) == pytest.approx(0.25)


def test_kind_separation_is_the_medoid_gap_over_the_usual_distance_to_ones_own_medoid():
    places = np.array([0., 1., 2., 10., 11., 12.])                 # medoids at 1 and 11, gap 10
    table = np.abs(places[:, None] - places[None, :])
    kinds = ["factual"] * 3 + ["creative"] * 3
    medoids = {"factual": 1, "creative": 4}
    assert kind_separation(table, kinds, medoids) == pytest.approx(10.)    # every other text is 1 from its medoid


def test_text_score_is_the_ratio_from_a_row_of_distances_to_the_references():
    row = np.array([9., 1., 9., 9., 3., 9.])                     # 1 from the factual medoid, 3 from the creative
    assert text_score(row, {"factual": 1, "creative": 4}) == pytest.approx(0.25)


def test_spread_pick_takes_texts_evenly_over_the_score_range_lowest_and_highest_included():
    values = [0.9, 0.1, 0.5, 0.3, 0.7]
    assert spread_pick(values, 3) == [1, 2, 0]                     # positions of 0.1, 0.5 and 0.9


def test_write_blind_ranking_hides_the_names_and_never_overwrites_a_filled_ranking(tmp_path):
    import pandas as pd
    from src.tools.creativity import write_blind_ranking
    sources = []
    for name in ["factual_a", "creative_b", "factual_c"]:
        (tmp_path / f"{name}.txt").write_text(f"text of {name}", encoding="utf-8")
        sources.append({"text": name, "path": tmp_path / f"{name}.txt", "ratio": 0.5})
    folder, key = tmp_path / "blind", tmp_path / "key.csv"
    write_blind_ranking(sources, folder, key)
    assert sorted(p.name for p in folder.glob("text_*.txt")) == ["text_01.txt", "text_02.txt", "text_03.txt"]
    written = {(folder / f"{r['blind name']}.txt").read_text(encoding="utf-8"): r["text"]
               for _i, r in pd.read_csv(key).iterrows()}
    assert written == {f"text of {n}": n for n in ["factual_a", "creative_b", "factual_c"]}
    (folder / "your_ranking.csv").write_text("filled in", encoding="utf-8")
    write_blind_ranking(sources, folder, key)
    assert (folder / "your_ranking.csv").read_text(encoding="utf-8") == "filled in"


def test_score_100_puts_the_flip_at_50_and_the_farthest_human_text_at_0_or_100_on_one_scale():
    from src.tools.creativity import score_100
    human = [0.46, 0.49, 0.50, 0.52]                       # farthest from 0.5: 0.46, 0.04 away
    assert score_100(human, human) == pytest.approx([0., 37.5, 50., 75.])
    # linear: the same change in ratio is the same number of points on both sides of 50
    assert score_100([0.48, 0.49, 0.51, 0.52], human) == pytest.approx([25., 37.5, 62.5, 75.])
    assert score_100([0.40], human) == pytest.approx([-75.])  # beyond the human texts: not clipped


def test_surprisal_score_puts_the_middle_creative_text_at_50_and_ignores_texts_known_by_heart():
    from src.tools.creativity import surprisal_score
    creative = [0.1, 0.9, 1.0, 1.4]                        # 0.1 is known by heart: middle 1.0, farthest 1.4
    assert surprisal_score(creative, creative, known_by_heart=0.6) == pytest.approx([-62.5, 37.5, 50., 100.])
    assert surprisal_score([0.6], creative, known_by_heart=0.6) == pytest.approx([0.])     # a text outside the scale
