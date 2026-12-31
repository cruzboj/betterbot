"""Qwen's own picture of each expression: one forward pass over the whole text, and for every expression the hidden
state (the model's internal vector) at chosen layers. Two readings per expression:
    mean   the vectors of the expression's tokens, averaged (what the expression is about)
    last   the vector at its last token (the model has read the whole expression, with the text before it)
The model is only read, never changed.
"""
import numpy as np
import torch


def expression_vectors(text, spans, model, tokenizer, layers):
    """spans: [(start, end)] in characters. Returns an array (expressions, 2 readings [mean, last], layers, hidden),
    float16. An expression with no token of its own gets zeros."""
    encoded = tokenizer(text, return_offsets_mapping=True, return_tensors="pt")
    offsets = encoded.pop("offset_mapping")[0].numpy()
    with torch.no_grad():
        out = model(**{k: v.to(model.device) for k, v in encoded.items()}, output_hidden_states=True)
    states = torch.stack([out.hidden_states[layer][0] for layer in layers], dim=1).float().cpu().numpy()  # tokens, layers, hidden
    vectors = np.zeros((len(spans), 2, len(layers), states.shape[-1]), dtype=np.float16)
    for i, (s, e) in enumerate(spans):
        tokens = np.flatnonzero((offsets[:, 1] > s) & (offsets[:, 0] < e))
        if len(tokens):
            vectors[i, 0] = states[tokens].mean(axis=0)
            vectors[i, 1] = states[tokens[-1]]
    return vectors
