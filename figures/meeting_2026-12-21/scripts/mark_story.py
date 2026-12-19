"""Let the detector mark a story on its own, then show the writers' marks next to it (HTML).
Detector: every measured noun/verb gets the GloVe distance between Qwen's top guess and the real word, as a
percentile inside its story; the story is cut at punctuation (like the paper); a piece is flagged when its highest
word is in the story's top FLAG share. Writers: rated novel by half or more (red underline), by fewer (dotted),
or highlighted freely (green underline).
argv: repo, output html, story names..."""
import sys, re, html
from pathlib import Path
import numpy as np, pandas as pd
repo = Path(sys.argv[1]); sys.path.insert(0, str(repo))
from src.tools import signals
from config.qwen_config import MODEL_NAME
FLAG = 0.10
run = repo / "data/prob_results/run_dataset_lca"
passages = pd.concat([pd.read_csv(repo / "data/data_set/main_study/passages_main.csv"),
                      pd.read_csv(repo / "data/data_set/frontier_study/passages_frontier.csv")]).set_index("gen_passage_id").passage
r = pd.concat([pd.read_csv(repo / "data/data_set/main_study/ratings_main.csv"), pd.read_csv(repo / "data/data_set/frontier_study/ratings_frontier.csv")])
e = r.groupby(["gen_passage_id", "expression"]).agg(votes=("novel", "sum"), raters=("annotator_id", "nunique")).reset_index()
e["share"] = e.votes / e.raters
h = pd.concat([pd.read_csv(repo / "data/data_set/main_study/highlights_main.csv"), pd.read_csv(repo / "data/data_set/frontier_study/highlights_frontier.csv")])
names = sys.argv[3:]
tables, _ = signals.load_tables(names, MODEL_NAME, run / "words", run / "tokens")
page = ["<html><meta charset='utf-8'><body style='font-family:Georgia;max-width:900px;margin:auto;line-height:1.7'>",
        "<p><span style='background:#ffe27a'>yellow</span> = flagged by the detector (on its own) &nbsp; "
        "<u style='text-decoration-color:red;text-decoration-thickness:2px'>red</u> = half the writers or more said novel &nbsp; "
        "<u style='text-decoration-style:dotted'>dotted</u> = fewer than half &nbsp; "
        "<u style='text-decoration-color:green;text-decoration-thickness:2px'>green</u> = a writer highlighted it freely. "
        "Small grey text after a flag: the word, then what Qwen expected.</p>"]
for name in names:
    text = passages[name].replace("\r\n", "\n")
    t = tables[name].reset_index(drop=True)
    pct = pd.to_numeric(t["glove_top1"], errors="coerce").rank(pct=True).to_numpy()
    chars = t["char"].to_numpy()
    pieces = [(m.start(), m.end()) for m in re.finditer(r"[^.,;:!?\u2014\"\u201c\u201d()\n]+", text) if m.group().strip()]
    best = []
    for s, en in pieces:
        inside = np.flatnonzero((chars >= s) & (chars < en) & np.isfinite(pct))
        best.append(inside[np.argmax(pct[inside])] if len(inside) else -1)
    values = np.array([pct[i] if i >= 0 else np.nan for i in best])
    cut = np.nanquantile(values, 1 - FLAG)
    marks = np.zeros((len(text), 4), bool)        # flagged, writers >= half, writers some, highlighted
    notes = {}
    for (s, en), i, v in zip(pieces, best, values):
        if v >= cut:
            marks[s:en, 0] = True
            notes[en] = f"{t.word[i]} / {str(t.candidates[i]).split()[0]}"
    for expression, share in e[e.gen_passage_id == name][["expression", "share"]].itertuples(index=False):
        s = text.find(expression)
        if s >= 0 and share > 0:
            marks[s:s + len(expression), 1 if share >= 0.5 else 2] = True
    for expression in h[h.gen_passage_id == name].novel_expr.astype(str):
        s = text.find(expression)
        if s >= 0:
            marks[s:s + len(expression), 3] = True
    flagged = [(s, en) for (s, en), v in zip(pieces, values) if v >= cut]
    hit = sum(marks[s:en, 1:].any() for s, en in flagged)
    page.append(f"<h3>{name}</h3><p style='color:#555'>{len(flagged)} pieces flagged of {len(pieces)}; "
                f"{hit} touch something the writers marked novel (any writer or highlight).</p><p>")
    out, i = [], 0
    while i < len(text):
        j = i
        while j < len(text) and (marks[j] == marks[i]).all() and j not in notes:
            j += 1
        j = max(j, i + 1)
        style = []
        if marks[i, 0]: style.append("background:#ffe27a")
        if marks[i, 1]: style.append("text-decoration:underline red 2px")
        elif marks[i, 3]: style.append("text-decoration:underline green 2px")
        elif marks[i, 2]: style.append("text-decoration:underline dotted")
        chunk = html.escape(text[i:j]).replace("\n", "<br>")
        out.append(f"<span style='{';'.join(style)}'>{chunk}</span>" if style else chunk)
        if j in notes:
            out.append(f"<sub style='color:#888'>[{html.escape(notes[j])}]</sub>")
        i = j
    page.append("".join(out) + "</p>")
    print(name, f"{len(flagged)}/{len(pieces)} flagged, {hit} touch a writer's mark")
Path(sys.argv[2]).write_text("".join(page) + "</body></html>", encoding="utf-8")
