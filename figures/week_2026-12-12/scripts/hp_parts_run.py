"""Clean the 35 Harry Potter excerpts and have the model read them into data/prob_results/run_hp_parts/."""
import os, sys, time, warnings
from pathlib import Path
os.environ.setdefault("HF_HUB_OFFLINE", "1"); warnings.filterwarnings("ignore")
REPO = Path(sys.argv[1]); sys.path[:0] = [str(REPO)]; os.chdir(REPO)
from config.paths import PROB_RESULTS_DIR, TEXT_INPUTS_DIR
from config.qwen_config import GUESSES_PER_WORD, LOAD_IN_4BIT, MODEL_NAME, WHOLE_WORD_GUESSES
from src.tools.text_cleaning import clean_text

RAW_DIR = TEXT_INPUTS_DIR / "hp_parts"; CLEAN_DIR = RAW_DIR / "clean"
WORDS_DIR = PROB_RESULTS_DIR / "run_hp_parts" / "words"; TOKENS_DIR = PROB_RESULTS_DIR / "run_hp_parts" / "tokens"
for d in (CLEAN_DIR, WORDS_DIR, TOKENS_DIR): d.mkdir(parents=True, exist_ok=True)
names = sorted(p.stem for p in RAW_DIR.glob("creative_hp*_p*.txt"))
for name in names:
    (CLEAN_DIR / f"{name}.txt").write_text(clean_text((RAW_DIR / f"{name}.txt").read_text(encoding="utf-8")), encoding="utf-8")
print(len(names), "excerpts cleaned", flush=True)

from lca_core import LCAMeter
from src.load_model import load_model
tokenizer, model = load_model(MODEL_NAME, load_in_4bit=LOAD_IN_4BIT)
meter = LCAMeter(model=model, tokenizer=tokenizer)
for name in names:
    if (WORDS_DIR / f"{name}.csv").exists() and (TOKENS_DIR / f"{name}.csv").exists(): continue
    started = time.time()
    words = meter.run((CLEAN_DIR / f"{name}.txt").read_text(encoding="utf-8"), k=GUESSES_PER_WORD, complete_words=WHOLE_WORD_GUESSES)
    words.to_csv(WORDS_DIR / f"{name}.csv", index=False); meter.last_tokens.to_csv(TOKENS_DIR / f"{name}.csv", index=False)
    print(f"{name:24s} {len(words):4d} words {time.time() - started:5.0f} s", flush=True)
print("done", flush=True)
