# Meeting of 2026-12-07: where each figure and table comes from in the code

Everything here is made by one notebook: `notebooks/qwen7b/07_factual_or_creative.ipynb`, top to bottom.
The earlier notebooks 07-13 and the week notebook (with the checks not presented) are kept in
`archive/before_trim_2026-12-06/`.

## The steps every figure is built on

| step | what happens | code |
|---|---|---|
| 1. Qwen reads a text | one row per measured noun/verb (its top guesses and their probabilities) and one per token | `src/run_prob.py` `text_probs` (saved tables: `LCAMeter.run`, now `archive/lca_core.py`) |
| 2. Signals | guess-meaning columns (GloVe, LCA, embeddings) added to each word table | `src/tools/signals.py` `load_tables` |
| 3. Curves | one signal's values over a text, in reading order | `src/tools/signals.py` `curves_of` |
| 4. DTW distances | each text's curve against each human text's curve, saved once | `src/tools/dtw.py` `saved_dtw_table` (notebook: setup cell) |
| 5. Pair of signals | the two tables, each divided by its typical distance (median distance between two texts), added | `src/tools/pairs.py` `typical_distance`, `pair_table` |
| 6. Medoids | the centre text of each kind (smallest total distance to its own kind) | `src/tools/medoid.py` `kind_medoids` |
| 7. Label | the kind of the nearer medoid; leave-one-out = medoids found without the text | `src/tools/medoid.py` `medoid_leave_one_out`, `medoid_labels` (fresh texts) |
| 8. Creativity score | ratio d_factual / (d_factual + d_creative), then 0-100 with 50 = where the label flips | `src/tools/creativity.py` `creativity_ratio`, `text_score`, `score_100` |

Settings (model, guesses per word, DTW window 10%, the top 3 pairs `TOP_PAIRS`) are in `config/qwen_config.py`.

## The figures (notebook section → drawing function)

| figure | notebook section | drawn by |
|---|---|---|
| `1_top_10_pairs.png` | 1. Every pair of signals | `src/tools/figures.py` `plot_summary` |
| `2_most_mislabelled_texts.png` | 2. Which texts the good pairs get wrong | `src/tools/figures.py` `plot_mislabelled` |
| `3_top1/2/3_classifier.png` | 3. The top 3 classifiers | `src/tools/classifier.py` `plot_medoid_distances` (per text: `text_result`) |
| `4_score_human_texts_top1/2/3.png` | 4. The 0-100 score, first cell | `src/tools/creativity_figures.py` `plot_human_scores` |
| `4_ratio_human_texts_not_stretched.png` | 4. The 0-100 score, first cell (end): the raw ratio before the stretch, the 3 classifiers on one scale | `src/tools/creativity_figures.py` `plot_human_ratios` |
| `5_score_hallucinated_top1/2/3.png` | 4. The 0-100 score, second cell (dot = original, arrow = hallucinated version) | `src/tools/creativity_figures.py` `plot_hallucinated_scores` |
| `6_score_hallucinated_texts_top1/2/3.png` | 4. The 0-100 score, third cell (originals on top, hallucinated versions below, each panel as in slide 4) | `src/tools/creativity_figures.py` `plot_human_scores` |

## The tables (`data/summary_results/week_2026-12-05/`)

| table | what is in it | notebook section |
|---|---|---|
| `all_pairs.csv` | all 1,128 pairs: right by leave-one-out (all, factual, creative), fresh right, the wrong texts | 1 |
| `top_10_pairs.csv` | the first 10 rows of `all_pairs.csv` | 1 |
| `mislabelled.csv` | each text: how many of the pairs with at least 50/60 got it wrong | 2 |
| `top3_classifiers_per_text.csv` | each classifier × each text: distances to both medoids, label, right or not, which medoids were used | 3 |
| `top3_medoids.csv` | each classifier: its signals, factual and creative medoid, typical distances, right / fresh right | 3 |
| `scores.csv` | one row per text (human, fresh originals, hallucinated versions): the 0-100 score and the ratio of each of the top 3 classifiers, side by side (`score top1`..`top3`, `ratio top1`..`top3`) | 4 |

The saved classifiers (`data/summary_results/classifier/top1-3.json`) are written in section 3; section 5 labels a
new text with all three.

## Tests

Each tool has its tests in `tests/`. Run them all with `python -m pytest tests`.

## Folders

- `extra/`: figures not presented (2D/3D text maps, curveball), from the archived notebooks.
