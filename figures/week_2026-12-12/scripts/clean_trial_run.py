"""Clean 10 texts and have the model re-read them into data/prob_results/run_clean_trial/ (old results untouched)."""
import os, sys, time, warnings
from pathlib import Path
os.environ.setdefault("HF_HUB_OFFLINE", "1"); warnings.filterwarnings("ignore")
REPO = Path(sys.argv[1]); sys.path[:0] = [str(REPO)]; os.chdir(REPO)
from config.paths import PROB_RESULTS_DIR, REAL_TEXTS_DIR, TEXT_INPUTS_DIR
from config.qwen_config import GUESSES_PER_WORD, LOAD_IN_4BIT, MODEL_NAME, WHOLE_WORD_GUESSES
from src.tools.text_cleaning import clean_text

TEXTS = ["factual_gut_fabre_spider", "factual_brit1911_coal", "factual_wiki_antibiotic", "factual_wiki_volcano",
         "factual_gov_nasa_sun", "creative_poem_raven", "creative_poem_whitman", "creative_jokes_2",
         "creative_gut_alice", "creative_gut_sherlock"]
CLEAN_DIR = TEXT_INPUTS_DIR / "clean_trial"
WORDS_DIR = PROB_RESULTS_DIR / "run_clean_trial" / "words"; TOKENS_DIR = PROB_RESULTS_DIR / "run_clean_trial" / "tokens"
for d in (CLEAN_DIR, WORDS_DIR, TOKENS_DIR): d.mkdir(parents=True, exist_ok=True)
for name in TEXTS:
    (CLEAN_DIR / f"{name}.txt").write_text(clean_text((REAL_TEXTS_DIR / f"{name}.txt").read_text(encoding="utf-8")), encoding="utf-8")
print("cleaned texts written", flush=True)
if "--clean-only" in sys.argv: sys.exit()

from src.load_model import load_model
from src.run_prob import text_probs
tokenizer, model = load_model(MODEL_NAME, load_in_4bit=LOAD_IN_4BIT)
for name in TEXTS:
    if (WORDS_DIR / f"{name}.csv").exists() and (TOKENS_DIR / f"{name}.csv").exists(): continue
    started = time.time()
    tokens, words = text_probs(model, tokenizer, (CLEAN_DIR / f"{name}.txt").read_text(encoding="utf-8"),
                               guesses_per_word=GUESSES_PER_WORD, whole_words=WHOLE_WORD_GUESSES)
    words.to_csv(WORDS_DIR / f"{name}.csv", index=False); tokens.to_csv(TOKENS_DIR / f"{name}.csv", index=False)
    print(f"{name:30s} {len(words):4d} words {len(tokens):5d} tokens {time.time() - started:5.0f} s", flush=True)
print("done")
