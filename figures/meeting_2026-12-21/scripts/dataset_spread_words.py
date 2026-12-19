"""Same as dataset_spread.py, for the best word signals (needs the LCA meter run of the 110 stories)."""
import sys, pickle
from pathlib import Path
import numpy as np, pandas as pd
repo = Path(sys.argv[1]); out = Path(sys.argv[2]); sys.path.insert(0, str(repo))
from src.tools import signals, dtw, medoid, creativity
from config.qwen_config import DTW_WINDOW_SHARE, MODEL_NAME
from config.paths import PROB_RUN_WORDS_DIR, PROB_RUN_TOKENS_DIR
run = repo / "data/prob_results/run_dataset_lca"
refs = signals.dataset_names(); kinds = signals.kinds_of(refs)
ds_names = sorted(p.stem for p in (run / "words").glob("*.csv"))
ref_words, ref_tokens = signals.load_tables(refs, MODEL_NAME, PROB_RUN_WORDS_DIR, PROB_RUN_TOKENS_DIR)
ds_words, ds_tokens = signals.load_tables(ds_names, MODEL_NAME, run / "words", run / "tokens")
results = {}
for key in ["surprisal_per_word", "emb_top1", "glove_top1", "glove_likely_top3_10pct", "glove_likely_top3_20pct", "renyi_per_word", "lca_likely_top3_5pct"]:
    s = signals.signal_by_key(key)
    ref_table = pd.read_csv(repo / f"data/summary_results/dtw/references/{key}.csv", index_col=0).loc[refs, refs].to_numpy()
    med = medoid.kind_medoids(ref_table, kinds)
    table = dtw.dtw_to_references(signals.curves_of(s, ds_names, ds_words, ds_tokens),
                                  signals.curves_of(s, refs, ref_words, ref_tokens), DTW_WINDOW_SHARE)
    results[key] = dict(medoids={k: refs[v] for k, v in med.items()}, table=table,
                        ref_ratios=[creativity.text_score(r, med) for r in ref_table],
                        ds_ratios=[creativity.text_score(r, med) for r in table])
    results[key]["ds_scores"] = creativity.score_100(results[key]["ds_ratios"], results[key]["ref_ratios"])
    results[key]["ref_scores"] = creativity.score_100(results[key]["ref_ratios"], results[key]["ref_ratios"])
    print(key, "done", flush=True)
pickle.dump(dict(refs=refs, kinds=list(kinds), ds_names=ds_names, results=results), open(out, "wb"))
