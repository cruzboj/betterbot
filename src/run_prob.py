"""Per-token and per-word values of a text under Qwen (the two tables lca_core makes): the tokens table has the
model's uncertainty at every token, the words table the LCA of the model's guesses at every content word.

Run it (all texts in data/text_inputs/real/ -> data/prob_results/run_prob/tokens/ and .../words/):
    python -m src.run_prob        (from the repo root)

Or call it (e.g. in a notebook, with a model you already loaded):
    from src.run_prob import text_probs
    tokens_df, words_df = text_probs(model, tokenizer, "Some text here.")
"""
import config.const  # noqa: F401  (puts the repo root on sys.path)
import bisect
import math
import re
import time
import pandas as pd
import torch

from config.paths import PROB_RUN2_DIR, PROB_RUN_DIR, REAL_TEXTS_DIR ,REAL2_TEXTS_DIR
from src.tools.wordnet import STOP, candidate_lemma, content_words, lca, name_of
from src.load_model import load_model #for main , run as a script

#test1
# TEXTS_DIR = REAL_TEXTS_DIR      # which texts to run (folders: config/paths.py)
# OUT_DIR = PROB_RUN_DIR          # where their tokens/ and words/ CSVs go

#test2
TEXTS_DIR = REAL2_TEXTS_DIR     # which texts to run (folders: config/paths.py)
OUT_DIR = PROB_RUN2_DIR         # where their tokens/ and words/ CSVs go


VOCAB_SLICE = 16384   # vocabulary rows turned into float32 at once (the whole output layer in float32 is ~2 GB)
TOKEN_STAT_COLUMNS = ["surprisal", "max_prob", "entropy", "self_certainty", "renyi", "fisher_rao"]  # = lca_core
WORD_START_MARKERS = ("Ġ", "▁")   # how tokens mark a leading space: Ġ (GPT-2 / Qwen), ▁ (SentencePiece)
NEWLINE_MARKER = "Ċ"              # GPT-2 / Qwen-style newline token
K = 5                 # candidates per word for the LCA
TOP_N = 300           # how far down the model's ranked guesses to look for those candidates
MAX_SENSES = 2        # WordNet senses per candidate when climbing the is-a tree

_vocab_tables_cache = {}   # id(tokenizer) -> (vocab_word, boundary): built once per tokenizer, not once per text


def _vocab_tables(model, tokenizer):
    """Two lookups over the whole vocabulary (same as LCAMeter._build_vocab_tables):
    vocab_word: token id -> lowercase word, for tokens that start a new alphabetic word that is not a stop word
                (only these can be candidates);
    boundary:   True for tokens that END the current word when they come next (new word, punctuation, newline,
                end of text)."""
    key = id(tokenizer)
    if key in _vocab_tables_cache:
        return _vocab_tables_cache[key]

    vocab_size = model.get_output_embeddings().weight.shape[0]
    vocab_word = {}
    boundary = torch.zeros(vocab_size, dtype=torch.bool)
    all_ids = list(range(len(tokenizer)))
    for token_id, piece in enumerate(tokenizer.convert_ids_to_tokens(all_ids)):
        if not isinstance(piece, str):
            continue
        text = tokenizer.convert_tokens_to_string([piece])
        first_char = piece[:1]
        starts_new_word = first_char in WORD_START_MARKERS
        is_newline = first_char == NEWLINE_MARKER
        starts_with_punctuation = text != "" and not text[0].isalnum()
        boundary[token_id] = starts_new_word or is_newline or starts_with_punctuation

        word = text.strip()
        if starts_new_word and word.isalpha() and word.lower() not in STOP:
            vocab_word[token_id] = word.lower()

    if tokenizer.eos_token_id is not None:
        boundary[tokenizer.eos_token_id] = True
    _vocab_tables_cache[key] = (vocab_word, boundary.to(model.device))
    return _vocab_tables_cache[key]


def _completes_word(model, boundary, ids, t, candidate_ids, ctx=128):
    """For each candidate token at token position t: is it a whole word? (= after it, P(next token ends the
    word) >= 0.5). Same as LCAMeter._completes_word. One small extra model run per measured word."""
    context = ids[max(0, t - ctx):t]                  # up to ctx tokens of text before position t
    with torch.no_grad():
        batch = torch.tensor([context + [c] for c in candidate_ids], device=model.device)
        output = model(batch, logits_to_keep=1)       # only the last position's scores
        next_token_probs = torch.softmax(output.logits[:, -1].float(), dim=-1)
        prob_word_ends = next_token_probs[:, boundary].sum(dim=-1)
    return (prob_word_ends >= 0.5).tolist()


def _split_sentences(text):
    """
    The char position where each sentence of `text` starts (sentence ends found by check_special_symbols).
    
    """
    words = list(re.finditer(r"\S+", text))           # every word with its position in the text
    starts = [0]
    for i in range(len(words) - 1):
        if _check_special_symbols(words[i].group(), words[i + 1].group()):
            starts.append(words[i + 1].start())        # the next sentence starts at the next word
    return starts


def _float32_log_probs(model, hidden):
    """
    *why -> float32: the output layer is huge, and bfloat16 rounding makes the probabilities of the top few tokens very coarse,
    so we do the output layer in float32 and then convert back to bfloat16 for the rest of the model.
    
    log P(next token) for each row of `hidden`, with the output layer (hidden state -> score per vocabulary
    token) done in float32 like lca_core: in bfloat16 the scores are rounded coarsely.
    """
    output_layer = model.get_output_embeddings()
    hidden = hidden.float()
    slices = []
    for first in range(0, output_layer.weight.shape[0], VOCAB_SLICE):
        weight = output_layer.weight[first:first + VOCAB_SLICE].float()
        scores = hidden @ weight.T
        if output_layer.bias is not None:
            scores = scores + output_layer.bias[first:first + VOCAB_SLICE].float()
        slices.append(scores)
        del weight
    return torch.log_softmax(torch.cat(slices, dim=-1), dim=-1)


def text_probs(model, tokenizer, text, use_adj=False):
    """Two DataFrames, (tokens, words), like lca_core's meter.last_tokens and meter.run():

    tokens: one row per token of `text`: token_idx, sentence, token, char_start, char_end, the uncertainty
            values of _token_stats (TOKEN_STAT_COLUMNS, same formulas as lca_core) and top_token (the model's
            #1 guess). Token 0 has no values (nothing before it to predict from).
    words:  one row per content word (nouns + verbs, + adjectives if use_adj): word_idx, sentence, char, word,
            pos, lca_height, lca, candidates, cand_mass, candidate_probs, actual_word_prob and the
            TOKEN_STAT_COLUMNS. All of these are taken at the word's FIRST token, the moment the model guesses
            which word comes next (as in lca_core): actual_word_prob is P(first token), not of the whole word.

    The text goes through the model one sentence at a time (split_sentences). The model keeps what it read so
    far (its key/value cache), so every token still sees the whole text before it, as in one pass over the
    text; only the probability tables, the big part, are made one sentence at a time."""
    # 1. text -> token ids (+ where each token sits in the text), for the whole text at once
    encoding = tokenizer(text, return_offsets_mapping=True, add_special_tokens=False)
    ids = encoding["input_ids"]
    offsets = encoding["offset_mapping"]

    # 2. sentences: the first token of each = the first token that ends after the sentence's char start
    #    (a token like " The" includes the space before the word, so it starts 1 char before the word does)
    sentence_first_token = []
    for char_start in _split_sentences(text):
        t = 0
        while t < len(ids) and offsets[t][1] <= char_start:
            t += 1
        if t < len(ids) and (not sentence_first_token or t > sentence_first_token[-1]):
            sentence_first_token.append(t)
    sentence_first_token.append(len(ids))              # end of the last sentence

    # 2b. content words: the token each one starts at (same rules as lca_core's run)
    vocab_word, boundary = _vocab_tables(model, tokenizer)
    token_ends = [token_end for _start, token_end in offsets]
    words_at_token = {}       # token index -> [(word_idx, char_start, word, pos)]
    for word_idx, (char_start, word, pos) in enumerate(content_words(text, use_adj)):
        t = bisect.bisect_right(token_ends, char_start)   # the first token that ends after the word starts
        if t >= len(ids) or t == 0:
            continue                                      # no context yet
        if text[offsets[t][0]:char_start].strip():
            continue                                      # word doesn't start at a token boundary (e.g. "(dog")
        words_at_token.setdefault(t, []).append((word_idx, char_start, word, pos))

    token_table = []
    words_table = []
    cache = None              # the model's memory of every token read so far
    last_hidden = None        # hidden state of the last token read so far: it predicts the next sentence's 1st token
    for s in range(len(sentence_first_token) - 1):
        first, end = sentence_first_token[s], sentence_first_token[s + 1]    # this sentence's tokens: [first, end)

        # 3. the model reads this sentence (on top of everything before it, through the cache)
        with torch.no_grad():
            sentence_ids = torch.tensor([ids[first:end]], device=model.device)
            output = model.base_model(sentence_ids, past_key_values=cache, use_cache=True)
            cache = output.past_key_values
            hidden = output.last_hidden_state[0]                             # one row per token of this sentence

            # the guess for token t is made at the token before it: for the sentence's first token that is the
            # last token of the previous sentence (none for token 0 of the text)
            if last_hidden is None:
                predictors = hidden[:-1]                                     # guesses for tokens first+1 .. end-1
                scored_first = first + 1
            else:
                predictors = torch.cat([last_hidden, hidden[:-1]])           # guesses for tokens first .. end-1
                scored_first = first
            last_hidden = hidden[-1:]
            log_probs = _float32_log_probs(model, predictors)                 # one row per scored token

            # 4. lca_core's uncertainty values for every scored token of this sentence at once
            true_ids = torch.tensor(ids[scored_first:end], device=log_probs.device)
            stats = _token_stats(log_probs, true_ids)
            top_ids = log_probs.argmax(dim=-1)                               # the model's #1 guess per token

            # move to plain python lists once (faster than .item() per value)
            for name in stats:
                stats[name] = stats[name].tolist()
            top_ids = top_ids.tolist()

        # 5. one row per token of this sentence
        for t in range(first, end):
            row = {"token_idx": t, "sentence": s, "token": tokenizer.decode([ids[t]]),
                   "char_start": offsets[t][0], "char_end": offsets[t][1]}
            if t >= scored_first:
                k = t - scored_first                                         # row of token t in stats
                for name in TOKEN_STAT_COLUMNS:
                    row[name] = stats[name][k]
                row["top_token"] = tokenizer.decode([top_ids[k]])
            token_table.append(row)

        # 6. one row per content word of this sentence (candidates + LCA at the word's first token)
        for t in range(scored_first, end):
            for word_idx, char_start, word, pos in words_at_token.get(t, []):
                k = t - scored_first
                lca_columns = _word_stats(model, ids, t, log_probs[k], pos, vocab_word, boundary)
                if lca_columns is None:
                    continue                                                 # fewer than 2 candidates
                row = {"word_idx": word_idx, "sentence": s, "char": char_start, "word": word, "pos": pos}
                row.update(lca_columns)
                row["actual_word_prob"] = math.exp(-stats["surprisal"][k])   # P(the word's first token)
                for name in TOKEN_STAT_COLUMNS:
                    row[name] = stats[name][k]
                words_table.append(row)

        del sentence_ids, output, hidden, predictors, log_probs, true_ids
        torch.cuda.empty_cache()

    del cache, last_hidden
    torch.cuda.empty_cache()
    return pd.DataFrame(token_table) , pd.DataFrame(words_table)

def _token_stats(log_probs, true_ids):
    """LM-Polygraph's token-level uncertainty values for a block of positions (higher = more uncertain).
    log_probs: (positions, vocabulary) log-probabilities of the next token; true_ids: the real next tokens.
    Formulas follow lm_polygraph 0.7.0 (estimators/ and stat_calculators/entropy.py):
      surprisal      = -log p(real token)                      MaximumTokenProbability
      entropy        = -sum_v p_v log p_v                       TokenEntropy (EntropyCalculator)
      self_certainty = mean_v(log p_v) + log V                  per-token term of SelfCertainty (sign as the estimator)
      renyi          = Renyi divergence to uniform, alpha=0.5, T=2   per-token term of RenyiNeg
      fisher_rao     = Fisher-Rao distance to uniform, T=2      per-token term of FisherRao
    """
    vocab_size = log_probs.shape[-1]
    log_vocab = torch.log(torch.tensor(float(vocab_size), device=log_probs.device))
    probs = log_probs.exp()
    rows = torch.arange(len(true_ids), device=log_probs.device)
    stats = {}
    stats["surprisal"] = -log_probs[rows, true_ids]
    stats["max_prob"] = probs.max(dim=-1).values
    stats["entropy"] = -(probs * log_probs).sum(dim=-1)
    stats["self_certainty"] = log_probs.mean(dim=-1) + log_vocab
    temperature, alpha = 2.0, 0.5
    q = torch.softmax(log_probs / temperature, dim=-1)       # flattened distribution used by RenyiNeg / FisherRao
    stats["renyi"] = (torch.log((q ** alpha).sum(dim=-1)) - (alpha - 1) * log_vocab) / (alpha - 1)
    overlap_with_uniform = q.sqrt().sum(dim=-1) * torch.sqrt(1 / torch.tensor(float(vocab_size)))
    stats["fisher_rao"] = 2 / torch.pi * torch.arccos(overlap_with_uniform.clamp(max=1.0))
    
    return stats

def _word_stats(model, ids, t, log_probs_row, pos, vocab_word, boundary, k=K, top_n=TOP_N, max_senses=MAX_SENSES):
    """The LCA columns of the words table for the content word that starts at token t (same as
    LCAMeter._candidates + the LCA part of LCAMeter.run), or None if fewer than 2 candidates are left.

    log_probs_row: the model's log-probabilities for token t (its guess for what comes at t).
    Candidates: walk down the model's top_n guesses, keep whole words with `pos` as their main part of speech,
    merge guesses with the same lemma ('word' + 'words'), stop at k lemmas. Then the LCA of the candidates."""
    top_p, top_i = log_probs_row.exp().topk(top_n)

    # 1. up to 3k different lemmas of the right part of speech (extra, in case the whole-word check drops some)
    pool = []                # (token id, lemma, probability)
    lemmas_seen = set()
    for prob, token_id in zip(top_p.tolist(), top_i.tolist()):
        word = vocab_word.get(token_id)
        if word is None:
            continue
        lemma = candidate_lemma(word, pos)
        if not lemma:
            continue
        pool.append((token_id, lemma, prob))
        lemmas_seen.add(lemma)
        if len(lemmas_seen) >= 3 * k:
            break

    # 2. keep only guesses that are whole words (not the first piece of a longer word)
    if pool:
        is_whole_word = _completes_word(model, boundary, ids, t, [token_id for token_id, _lemma, _prob in pool])
        pool = [candidate for candidate, keep in zip(pool, is_whole_word) if keep]

    # 3. the first k lemmas, each with its summed probability
    cands = {}
    for _token_id, lemma, prob in pool:
        if lemma in cands:
            cands[lemma] += prob
        elif len(cands) < k:
            cands[lemma] = prob
    if len(cands) < 2:
        return None

    # 4. the LCA of the candidates in WordNet
    height, ancestor = lca(list(cands), pos, max_senses)
    return {"lca_height": height, "lca": name_of(ancestor),
            "candidates": " ".join(cands), "cand_mass": sum(cands.values()),
            "candidate_probs": " ".join(f"{p:.6g}" for p in cands.values())}

# words that end with "." but never end a sentence (titles and short forms), lowercase, without the "."
ABBREVIATIONS = {"mr", "mrs", "ms", "dr", "prof", "rev", "st", "jr", "sr", "mt", "gen", "col", "capt", "lt", "sgt",
                 "vs", "fig", "no", "c", "ca", "approx"}


def _check_special_symbols(target_symbols: str, next_word: str = "") -> bool:
    """Does the word `target_symbols` end a sentence? (`next_word` is the word after it.)"""
    cleaned_word = target_symbols.rstrip('"\')]}')
    if not cleaned_word:
        return False

    last_symbol = cleaned_word[-1]
    if last_symbol in ("!", "?"):
        return True

    if last_symbol == ".":
        stem = cleaned_word[:-1]
        if stem.lower() in ABBREVIATIONS:                       # "Mr." / "Dr." / "c." never end a sentence
            return False
        if re.fullmatch(r"(?:[A-Za-z]\.){2,}", cleaned_word):   # "U.S." / "e.g."
            return False
        if len(stem) <= 2 and stem.isalpha() and stem[0].isupper():
            if next_word and next_word[0].isupper():            # an initial: "J. Smith"
                return False
        return True

    return False

# for running this file directly (all texts in TEXTS_DIR -> one CSV each in OUT_DIR):
if __name__ == "__main__":          # only when run with: python -m src.run_prob
    TOKENS_OUT = OUT_DIR / "tokens"                      # tokens/<text>.csv : one row per token
    WORDS_OUT = OUT_DIR / "words"                        # words/<text>.csv  : one row per content word
    PROGRESS_PATH = OUT_DIR / "progress_texts_done.csv"  # one row per finished text: size + seconds
    TOKENS_OUT.mkdir(parents=True, exist_ok=True)
    WORDS_OUT.mkdir(parents=True, exist_ok=True)
    
    if PROGRESS_PATH.exists():
        progress_rows = pd.read_csv(PROGRESS_PATH).to_dict("records")
    else:
        progress_rows = []

    tokenizer, model = load_model()
    model.eval()

    for text_path in sorted(TEXTS_DIR.glob("*.txt")):
        name = text_path.stem
        tokens_path = TOKENS_OUT / f"{name}.csv"
        words_path = WORDS_OUT / f"{name}.csv"
        if tokens_path.exists() and words_path.exists():
            print(f"{name:45s} already done, skipped", flush=True)
            continue

        started = time.time()
        tokens_df, words_df = text_probs(model, tokenizer, text_path.read_text(encoding="utf-8"))
        tokens_df.to_csv(tokens_path, index=False)
        words_df.to_csv(words_path, index=False)
        seconds = round(time.time() - started)

        progress_rows = [row for row in progress_rows if row["text"] != name]   # replace an old row of this text
        progress_rows.append({"text": name, "n_words": len(words_df), "n_tokens": len(tokens_df),
                              "seconds": seconds})
        pd.DataFrame(progress_rows).to_csv(PROGRESS_PATH, index=False)          # saved after every text
        print(f"{name:45s} {len(tokens_df):5d} tokens  {len(words_df):4d} words  {seconds:4d} s", flush=True)

    print("results ->", OUT_DIR)
