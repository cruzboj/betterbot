"""Scratch check: does the single-signal factual/creative medoid score spread the 110 writers' passages apart?
Per token signal: DTW of each passage vs the 58 references, medoids from the saved references table,
ratio d_f/(d_f+d_c) -> 0-100 (score_100 on the references' leave-in ratios)."""
import sys, glob, pickle
from pathlib import Path
import numpy as np, pandas as pd
repo = Path(sys.argv[1]); out = Path(sys.argv[2])
sys.path.insert(0, str(repo))
from src.tools import signals, dtw, medoid, creativity
from config.qwen_config import DTW_WINDOW_SHARE

refs = signals.dataset_names(); kinds = signals.kinds_of(refs)
ref_tok = {n: pd.read_csv(repo / f"data/prob_results/run/tokens/{n}.csv") for n in refs}
ds_files = sorted(glob.glob(str(repo / "data/prob_results/run_dataset/tokens/*.csv")))
ds_names = [Path(f).stem for f in ds_files]
ds_tok = {Path(f).stem: pd.read_csv(f) for f in ds_files}

results = {}
for s in [s for s in signals.SIGNALS if s.time_axis == "token"]:
    ref_table = pd.read_csv(repo / f"data/summary_results/dtw/references/{s.key}.csv", index_col=0).loc[refs, refs].to_numpy()
    med = medoid.kind_medoids(ref_table, kinds)
    ref_curves = [signals.curve(ref_tok[n], s.column) for n in refs]
    ds_curves = [signals.curve(ds_tok[n], s.column) for n in ds_names]
    table = dtw.dtw_to_references(ds_curves, ref_curves, DTW_WINDOW_SHARE)
    ref_ratios = [creativity.text_score(row, med) for row in ref_table]
    ds_ratios = [creativity.text_score(row, med) for row in table]
    results[s.key] = dict(medoids={k: refs[v] for k, v in med.items()}, table=table, ref_ratios=ref_ratios,
                          ds_ratios=ds_ratios, ds_scores=creativity.score_100(ds_ratios, ref_ratios),
                          ref_scores=creativity.score_100(ref_ratios, ref_ratios))
    print(s.key, "done", flush=True)
pickle.dump(dict(refs=refs, kinds=list(kinds), ds_names=ds_names, results=results), open(out, "wb"))
