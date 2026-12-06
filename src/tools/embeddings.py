"""Word vectors: BERT sentence vectors, the model's own token embeddings, and GloVe word vectors.
The embedding and GloVe parts measure how far apart words are in meaning (moved here from lca_core)."""
import json
from functools import lru_cache

import numpy as np
import torch


def cached_file(repo, file_name):
    """Path of a Hugging Face file: the copy already in the local cache if there is one (no contact with the Hub,
    so it also works offline), otherwise downloaded once into the cache."""
    import huggingface_hub
    from huggingface_hub.errors import LocalEntryNotFoundError

    try:
        return huggingface_hub.hf_hub_download(repo, file_name, local_files_only=True)
    except LocalEntryNotFoundError:
        return huggingface_hub.hf_hub_download(repo, file_name)


def get_bert_vec(text, bert_tokenizer, bert_model):
    inputs = bert_tokenizer(
        text, return_tensors="pt", truncation=True, max_length=512
    ).to(bert_model.device)

    with torch.no_grad():
        outputs = bert_model(**inputs)
        hidden_states = outputs.last_hidden_state  # (1, num_tokens, 768)

        if hidden_states.shape[1] > 2:
            vec = hidden_states[0, 1:-1, :].mean(dim=0)
        else:
            vec = hidden_states[0].mean(dim=0)

    return vec

# ---- distances between word vectors ----

def _unit_rows(matrix):
    """Scale every row of `matrix` to length 1 (rows of length 0 stay 0)."""
    lengths = matrix.norm(dim=1, keepdim=True)
    return matrix / lengths.clamp(min=1e-12)


def cosine_distance(a, b):
    """1 - cosine similarity of two vectors: 0 = same direction, 1 = unrelated (90 degrees), 2 = opposite."""
    similarity = torch.nn.functional.cosine_similarity(a, b, dim=0)
    return 1 - similarity.item()


def _pairwise_spread(vectors):
    """(mean, max) cosine distance over every pair of vectors (each pair counted once)."""
    distances = []
    for i in range(len(vectors)):
        for j in range(i + 1, len(vectors)):
            distances.append(cosine_distance(vectors[i], vectors[j]))
    return float(np.mean(distances)), float(np.max(distances))


# ---- the model's own token embeddings (e.g. Qwen's) ----

_EMBEDDING_KEYS = ("wte.weight", "embed_in.weight", "embed_tokens.weight")  # gpt2 / pythia / qwen


@lru_cache(maxsize=4)
def load_token_embeddings(model_name, center=True):
    """(tokenizer, E): the model's input word embeddings, read straight from the cached weights file
    (no full model load, works offline). Rows are unit length; with center=True the mean vector is
    removed first, because LLM embeddings all lean in one shared direction, which makes every pair
    look similar."""
    from huggingface_hub.utils import EntryNotFoundError
    from safetensors import safe_open
    from transformers import AutoTokenizer

    try:
        # large models (e.g. Qwen2.5-7B) split the weights over several files; the index says which file
        # holds which tensor, so only the one with the embedding table is opened
        index_path = cached_file(model_name, "model.safetensors.index.json")
        with open(index_path, encoding="utf-8") as f:
            file_of_tensor = json.load(f)["weight_map"]
        shard = None
        for tensor_name, file_name in file_of_tensor.items():
            if tensor_name.endswith(_EMBEDDING_KEYS):
                shard = file_name
                break
        path = cached_file(model_name, shard)
    except (EntryNotFoundError, FileNotFoundError, OSError):
        path = cached_file(model_name, "model.safetensors")   # small models: one weights file, no index
    with safe_open(path, "pt") as weights:
        embedding_key = None
        for key in weights.keys():
            if key.endswith(_EMBEDDING_KEYS):
                embedding_key = key
                break
        E = weights.get_tensor(embedding_key).float()  # one row per token id
    if center:
        mean_vector = E.mean(dim=0)
        E = E - mean_vector
    E = _unit_rows(E)
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
    except OSError:
        tokenizer = AutoTokenizer.from_pretrained(model_name)
    return tokenizer, E


def word_vector(word, tok, E):
    """Unit vector of ' word' (average of its token vectors if it splits into pieces)."""
    token_ids = tok.encode(" " + word, add_special_tokens=False)
    average = E[token_ids].mean(dim=0)
    return average / average.norm().clamp(min=1e-12)


def embedding_distance(a, b, tok, E):
    """Cosine distance between two words in the model's embeddings."""
    return cosine_distance(word_vector(a, tok, E), word_vector(b, tok, E))


def embedding_spread(words, tok, E):
    """(mean, max) cosine distance over all pairs of `words`: how far apart a set of guesses is in meaning."""
    vectors = []
    for w in words:
        vectors.append(word_vector(w, tok, E))
    return _pairwise_spread(vectors)


# ---- GloVe word vectors ----

GLOVE_REPO = "sentence-transformers/average_word_embeddings_glove.6B.300d"


@lru_cache(maxsize=1)
def load_glove():
    """(index, E): GloVe 6B 300-d word vectors (400k lowercase words, trained on Wikipedia + news).
    index maps word -> row of E; rows are unit length. First call downloads ~485 MB into the HF cache."""
    from safetensors import safe_open

    vocab_path = cached_file(GLOVE_REPO, "0_WordEmbeddings/whitespacetokenizer_config.json")
    with open(vocab_path, encoding="utf-8") as f:
        vocab = json.load(f)["vocab"]       # sorted from most to least common word
    weights_path = cached_file(GLOVE_REPO, "0_WordEmbeddings/model.safetensors")
    with safe_open(weights_path, "pt") as weights:
        E = weights.get_tensor("emb_layer.weight").float()
    E = _unit_rows(E)

    index = {}
    for row, word in enumerate(vocab):
        index[word] = row
    return index, E


def _glove_rows(words):
    """GloVe row numbers of the words GloVe knows (lower-cased), in order."""
    index, _E = load_glove()
    rows = []
    for w in words:
        if w.lower() in index:
            rows.append(index[w.lower()])
    return rows


def glove_distance(a, b):
    """Cosine distance between two words in GloVe (None if a word is missing)."""
    _index, E = load_glove()
    rows = _glove_rows([a, b])
    if len(rows) < 2:
        return None
    return cosine_distance(E[rows[0]], E[rows[1]])


def glove_spread(words):
    """(mean, max) GloVe cosine distance over all pairs of `words`; words GloVe doesn't know are skipped.
    (nan, nan) if fewer than 2 words are known."""
    _index, E = load_glove()
    rows = _glove_rows(words)
    if len(rows) < 2:
        return float("nan"), float("nan")
    vectors = []
    for row in rows:
        vectors.append(E[row])
    return _pairwise_spread(vectors)
