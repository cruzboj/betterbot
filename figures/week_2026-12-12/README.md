# Week of 2026-12-12

Trials for the 2026-12-07 meeting tasks. Scripts that made every table are in `scripts/` (run with the repo root as
the first argument and an output folder as the second).

## Harry Potter: 5 excerpts per book (kept for later)

- **What:** 5 excerpts of about 700 words from each book, starting 10%, 30%, 50%, 70% and 90% of the way through
  (`note_books/LCA-Yoav/extract_hp.py --parts`). Each was cleaned (`src/tools/text_cleaning.py`), read by the model,
  and scored by the 3 saved classifiers.
- **Where:** texts in `data/text_inputs/hp_parts/` (raw) and `hp_parts/clean/`; model results in
  `data/prob_results/run_hp_parts/`. All of these are git-ignored: the text is copyrighted, and the token tables
  contain it.
- **Tables:** `tables/hp_parts_scores.csv` (one row per excerpt: score and label per classifier),
  `tables/hp_parts_per_book.csv` (lowest-highest score, creative labels out of 5, last week's reference score).
- **Figure:** `hp_parts_scores.png`.
- **Result:** within one book the score swings by 25-55 points depending on the page; 28, 27 and 25 of 35 excerpts
  are labelled creative by classifiers 1, 2 and 3. The 50% excerpts are word for word the current references; their
  scores still shifted after cleaning (cleaning plus model noise).

## Cleaning trial (10 texts)

- `tables/cleaning_moved.csv`: how far each cleaned text's curve moved, in units of a typical difference between two
  texts. An unchanged text (the spider) still moved 0.03-0.18: the model run is not exactly repeatable.
- `tables/number_vs_vector.csv`: single numbers vs vectors on the 10 texts (too few to judge).

## Vectors

- `tables/vector_trial.csv`: 5 ways to join a pair's two signals, top 10 pairs.
- `tables/vector_all_pairs.csv`: sum, sqrt, max and a learned line on all 1,128 pairs.
- `tables/vectors_alone.csv`, `tables/vectors_paired.csv`: per-word vector curves (5 guess probabilities; GloVe
  distance from the real word to each of the 5 guesses) on the 60 references and 16 fresh texts.
