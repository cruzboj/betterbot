"""GPU: Qwen's vectors for every expression of the 100 main-study stories (the dataset's own expression list).
Saves one .npz per story: vectors (expressions, 2, layers, hidden), expression, start. Resumable.
argv: repo, output folder"""
import sys, time
from pathlib import Path
import numpy as np, pandas as pd
repo = Path(sys.argv[1]); sys.path.insert(0, str(repo))
from src.load_model import load_model
from src.tools.qwen_vectors import expression_vectors
from config.qwen_config import MODEL_NAME, LOAD_IN_4BIT
LAYERS = [7, 14, 21, 28]
out = Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
passages = pd.read_csv(repo / "data/data_set/main_study/passages_main.csv").set_index("gen_passage_id").passage
ex = pd.read_csv(repo / "data/data_set/main_study/expr_data_main.csv")
tokenizer, model = load_model(MODEL_NAME, load_in_4bit=LOAD_IN_4BIT)
model.eval()
for k, (name, text) in enumerate(passages.items()):
    path = out / f"{name}.npz"
    if path.exists():
        continue
    t0 = time.time()
    exprs = [x for x in ex[ex.gen_passage_id == name].expression]
    starts = [text.find(x) for x in exprs]
    keep = [i for i, s in enumerate(starts) if s >= 0]
    exprs = [exprs[i] for i in keep]; starts = [starts[i] for i in keep]
    v = expression_vectors(text, [(s, s + len(x)) for s, x in zip(starts, exprs)], model, tokenizer, LAYERS)
    np.savez_compressed(path, vectors=v, expression=np.array(exprs, dtype=object), start=np.array(starts), layers=np.array(LAYERS))
    print(f"{k + 1}/{len(passages)} {name}: {len(exprs)} expressions, {time.time() - t0:.1f}s", flush=True)
print("done", flush=True)
