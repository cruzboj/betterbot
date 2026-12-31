# Working rules for agents in this repo

## Where files go
Follow `.claude/skills/betterbot-project-structure/SKILL.md` when creating, moving or renaming files.

## Tools are modular
- All code lives in `src/`: reusable functions in `src/tools/`. Anything that runs an experiment is a notebook under
  `notebooks/` (e.g. `notebooks/qwen7b/08_novelty_expressions.ipynb`). No loose scripts elsewhere
  (`figures/` holds outputs only). Code that is no longer part of the current direction of work is deleted; its saved
  figures and tables may stay as results. (The older `note_books/` and `archive/` folders predate this rule.)
- Notebooks only run tools and show results.
- Every tool stands on its own: it does not import another tool or `config/`.
  It takes everything it needs as arguments (tables, arrays, paths, settings) and returns plain results.
- Tools are not built on top of each other. A notebook combines them: it reads the settings from `config/`,
  calls one tool, passes the result to the next.
- Every tool has its own tests in `tests/`.

## How to use the tools (recipes)
Each step below is one tool call; the notebook passes the result on. Settings come from `config/qwen_config.py`
(`MODEL_NAME`, `LOAD_IN_4BIT`, `GUESSES_PER_WORD`, `WHOLE_WORD_GUESSES`, `DTW_WINDOW_SHARE`, `TOP_PAIRS`) and paths from
`config/paths.py`. Working example: `notebooks/qwen7b/07_factual_or_creative.ipynb` (section 3 builds and saves the top 3 classifiers, section 5 classifies one new text).

Words: a **word table** has one row per measured noun/verb of a text, a **token table** one row per token.
A **signal** is one column of those tables (`src.tools.signals.SIGNALS`, looked up with `signal_by_key(key)`).
A **curve** is one signal's values over a text in reading order. A **distance table** holds DTW distances
between curves (rows = texts, columns = reference texts).

### 1. Read a new text (GPU): its word and token tables
1. Put the text in `NEW_TEXTS_DIR / "<name>.txt"`.
2. `tokenizer, model = src.load_model.load_model(MODEL_NAME, load_in_4bit=LOAD_IN_4BIT)`
3. `meter = src.lca_core.LCAMeter(model=model, tokenizer=tokenizer)`
4. `words = meter.run(text, k=GUESSES_PER_WORD, complete_words=WHOLE_WORD_GUESSES)` → the word table;
   `meter.last_tokens` → the token table. Save them as `NEW_WORDS_DIR / "<name>.csv"` and `NEW_TOKENS_DIR / "<name>.csv"`.
   Read every text with these same settings, or its curves can't be compared with the references.

### 2. Measurements: the curves of a text
1. `word_tables, token_tables = signals.load_tables(names, MODEL_NAME, words_dir, tokens_dir)`:
   reads the CSVs and adds the guess-meaning columns (GloVe, LCA, embedding distances) to each word table.
   The result is saved in `words_dir/data_embeddings/` and read from there next time (under a second instead of
   minutes); delete that folder after changing how the guess signals are computed.
2. `curves = signals.curves_of(signals.signal_by_key(key), names, word_tables, token_tables)`: one curve per
   name (a word signal reads the word table, a token signal the token table).
3. Text names and kinds: `signals.dataset_names()` (the 60 human references), `signals.kinds_of(names)`.

### 3. Classify a new text with the saved classifier (no references needed)
1. `classifier = classifier.load_classifier(path)` for each path in `CLASSIFIER_PATHS` (top 1-3, one per pair of `TOP_PAIRS`)
2. Build `{key: curve}` for each key in `classifier["signals"]` (step 2).
3. `result = classifier.classify(classifier, curves)` → `{"to factual medoid", "to creative medoid", "label"}`.
4. Creativity score: `ratio = creativity.creativity_ratio(result["to factual medoid"], result["to creative medoid"])`
   (0.5 = where the label flips), then on 0-100: `creativity.score_100([ratio], classifier["human ratios"])[0]`
   (50 = the flip, the human text farthest from it at 0 or 100, one straight scale).

### 4. DTW distance tables (one signal)
- `dtw.dtw_to_references(curves, reference_curves, DTW_WINDOW_SHARE)`: computes the table.
- `dtw.saved_dtw_table(path, curves, names, reference_curves, reference_names, window_share=DTW_WINDOW_SHARE)`:
  reads `path` if it exists, otherwise computes and saves it. Leave out `reference_curves, reference_names` to compare
  the texts with each other (references vs references): `saved_dtw_table(path, curves, names, window_share=...)`.
  A saved table is not recomputed when the curves change: delete the file to rebuild it.
- `dtw.window_radius(reference_curves, DTW_WINDOW_SHARE)`: the DTW window in points.

### 5. Pair results (two signals together)
1. A distance table per signal (step 4), references vs references.
2. `typical = pairs.typical_distance(table)` for each signal (the median distance between two different texts).
3. `pair = pairs.pair_table(table_a, table_b, typical_a, typical_b)`: both in units of their typical distance, added.
   For new texts use their tables vs the references, divided by the **references'** typical distances.
4. Labels:
   - `medoid.kind_medoids(pair, kinds)` → `{"factual": row, "creative": row}`, the centre text of each kind;
   - `medoid.medoid_leave_one_out(pair, kinds)` → each reference text's label, found without it;
   - `medoid.medoid_labels(new_vs_references, pair, kinds)` → the new texts' labels.
5. Per-text result row: `classifier.text_result(name, kind, row, medoids)`.
6. Creativity score of a row of the pair table: `creativity.text_score(row, medoids)`.
- Both signals in one DTW instead of added tables: `pairs.percentile_range(curves)` per signal, then
  `pairs.two_signal_curve(word_table, column_a, column_b, range_a, range_b)` per text (archived example: `archive/before_trim_2026-12-06/13_honest_checks.ipynb`, section 4).

### 6. Build and save a classifier (notebook 07, section 3)
Pair tables (step 5) → `kind_medoids` → a dict `{"signals", "typical", "radius" (window_radius per signal),
"medoids" (names), "medoid curves" {kind: {signal: curve}}, "human ratios"}` →
`classifier.save_classifier(classifier, path)`, once per pair of `TOP_PAIRS` into `CLASSIFIER_PATHS`.

### 7. Pictures
- Map of the texts: `cluster.text_map(pair, dimensions=2 or 3)` → coordinates, `cluster.map_fit(pair, coordinates)`,
  then `classifier.plot_classifier_map(...)` or `plot_classifier_map_3d(...)`.
- Score figures: `creativity_figures.plot_human_scores(scores)`, `plot_hallucinated_scores(by_name, versions)`.
- Unsupervised grouping (no labels): `labels, centres, table = cluster.cluster(curves)` (k-medoids, k = 2), then `cluster.score(names, kinds, labels)`.

### Not modular yet
`signals.py`, `cluster.py`, `generate.py`, `dataframe_format.py`, `classify.py`, `evolving.py` and `figures.py` import
`config` or other tools, so they still break the rule above. Don't copy that pattern into new tools.
