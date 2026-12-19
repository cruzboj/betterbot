import sys, time
from pathlib import Path
import pandas as pd, torch
repo = Path(sys.argv[1]); sys.path.insert(0, str(repo))
from config.qwen_config import MODEL_NAME, LOAD_IN_4BIT, GUESSES_PER_WORD, WHOLE_WORD_GUESSES
from src.load_model import load_model
from lca_core import LCAMeter
t = time.time()
tokenizer, model = load_model(MODEL_NAME, load_in_4bit=LOAD_IN_4BIT)
print(f"model loaded {time.time()-t:.0f}s, GPU {torch.cuda.memory_allocated()/2**30:.2f} GiB", flush=True)
t = time.time(); meter = LCAMeter(model=model, tokenizer=tokenizer); print(f"meter (vocab tables) {time.time()-t:.0f}s", flush=True)
text = pd.read_csv(repo / "data/data_set/main_study/passages_main.csv").passage.iloc[0]
short = text[:600]
t = time.time(); meter.run(short, tokens_only=True); print(f"tokens only, 600 chars: {time.time()-t:.1f}s", flush=True)
t = time.time(); w = meter.run(short, k=GUESSES_PER_WORD, complete_words=WHOLE_WORD_GUESSES)
print(f"full run, 600 chars: {time.time()-t:.1f}s, {len(w)} words, peak GPU {torch.cuda.max_memory_allocated()/2**30:.2f} GiB", flush=True)
t = time.time(); w = meter.run(text, k=GUESSES_PER_WORD, complete_words=WHOLE_WORD_GUESSES)
print(f"full run, whole passage ({len(text)} chars): {time.time()-t:.1f}s, {len(w)} words", flush=True)
