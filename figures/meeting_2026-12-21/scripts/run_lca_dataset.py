"""LCAMeter on the 110 writers' passages, same settings as the references (notebook 01). Resumable."""
import sys, time
from pathlib import Path
import pandas as pd
repo = Path(sys.argv[1]); sys.path.insert(0, str(repo))
from config.qwen_config import MODEL_NAME, LOAD_IN_4BIT, GUESSES_PER_WORD, WHOLE_WORD_GUESSES
from src.load_model import load_model
from lca_core import LCAMeter
out = repo / "data/prob_results/run_dataset_lca"; (out / "words").mkdir(parents=True, exist_ok=True); (out / "tokens").mkdir(exist_ok=True)
passages = pd.concat([pd.read_csv(repo / "data/data_set/main_study/passages_main.csv"),
                      pd.read_csv(repo / "data/data_set/frontier_study/passages_frontier.csv")])
tokenizer, model = load_model(MODEL_NAME, load_in_4bit=LOAD_IN_4BIT)
meter = LCAMeter(model=model, tokenizer=tokenizer)
for name, text in zip(passages.gen_passage_id, passages.passage):
    wp, tp = out / "words" / f"{name}.csv", out / "tokens" / f"{name}.csv"
    if wp.exists() and tp.exists():
        continue
    started = time.time()
    words = meter.run(text, k=GUESSES_PER_WORD, complete_words=WHOLE_WORD_GUESSES)
    words.to_csv(wp, index=False); meter.last_tokens.to_csv(tp, index=False)
    print(f"{name:16s} {len(words):4d} words {len(meter.last_tokens):5d} tokens {time.time() - started:5.0f} s", flush=True)
print("done")
