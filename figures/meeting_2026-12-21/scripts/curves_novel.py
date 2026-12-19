"""Raw per-token curves of a few stories with the writers' expressions marked, and a per-story spike check.
argv: repo, tokens dir (relative to repo), column, figure path, stats csv path"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
repo, tokens_dir, column, fig_path, stats_path = Path(sys.argv[1]), sys.argv[2], sys.argv[3], Path(sys.argv[4]), Path(sys.argv[5])
passages = pd.concat([pd.read_csv(repo / "data/data_set/main_study/passages_main.csv"),
                      pd.read_csv(repo / "data/data_set/frontier_study/passages_frontier.csv")]).set_index("gen_passage_id").passage
r = pd.concat([pd.read_csv(repo / "data/data_set/main_study/ratings_main.csv"), pd.read_csv(repo / "data/data_set/frontier_study/ratings_frontier.csv")])
e = r.groupby(["gen_passage_id", "expression"]).agg(votes=("novel", "sum"), raters=("annotator_id", "nunique")).reset_index()
e["share"] = e.votes / e.raters


def token_text(name, tokens):
    """The passage text the token offsets belong to (one passage was read with Windows line endings)."""
    text = passages[name]
    crlf = text.replace("\r\n", "\n").replace("\n", "\r\n")
    for candidate in (text, crlf):
        if sum(candidate[a:b] == t for a, b, t in zip(tokens.char_start, tokens.char_end, tokens.token)) > 0.95 * len(tokens):
            return candidate
    raise ValueError(f"{name}: token offsets match neither text")


def expression_tokens(name, tokens):
    """[(expression, share of novel votes, token row numbers)] for every rated expression of the passage."""
    text = token_text(name, tokens)
    found = []
    for expression, share in e[e.gen_passage_id == name][["expression", "share"]].itertuples(index=False):
        start = text.find(expression)
        if start < 0:
            start = text.find(expression.replace("\n", "\r\n"))
        end = start + len(expression)
        rows = np.flatnonzero((tokens.char_end > start) & (tokens.char_start < end))
        found.append((expression, share, rows))
    return found


# --- the spike check: within each story, do novel expressions reach higher peaks than the story's other rated expressions?
rows_out = []
for name in passages.index:
    path = repo / tokens_dir / f"{name}.csv"
    if not path.exists():
        continue
    tokens = pd.read_csv(path, keep_default_na=False)
    values = pd.to_numeric(tokens[column], errors="coerce").to_numpy(dtype=float)
    for expression, share, rows in expression_tokens(name, tokens):
        rows_out.append({"passage": name, "expression": expression, "novel share": share,
                         "peak": np.nanmax(values[rows]), "tokens": len(rows)})
stats = pd.DataFrame(rows_out)
stats.to_csv(stats_path, index=False)
wins, ties, pairs, stories_up = 0, 0, 0, []
for name, group in stats.groupby("passage"):
    novel = group[group["novel share"] >= 0.5].peak.to_numpy(); plain = group[group["novel share"] == 0].peak.to_numpy()
    if len(novel) == 0 or len(plain) == 0:
        continue
    for n in novel:
        wins += (n > plain).sum(); ties += (n == plain).sum(); pairs += len(plain)
    stories_up.append(np.mean([(n > plain).mean() for n in novel]))
print(f"{column}: novel expressions (half the raters or more) vs the same story's expressions nobody marked")
print(f"  peak higher in {(wins + ties / 2) / pairs:.0%} of {pairs} pairs (50% = no relation), {len(stories_up)} stories")
print(f"  stories where novel ones peak higher than most plain ones: {np.sum(np.array(stories_up) > .5)}/{len(stories_up)}")
# longer expressions have more tokens, so a higher peak by chance: same check with expressions of similar length only
wins = pairs = 0
for name, group in stats.groupby("passage"):
    novel = group[group["novel share"] >= 0.5]; plain = group[group["novel share"] == 0]
    for _, n in novel.iterrows():
        similar = plain[(plain.tokens - n.tokens).abs() <= 2].peak.to_numpy()
        wins += (n.peak > similar).sum() + (n.peak == similar).sum() / 2; pairs += len(similar)
print(f"  same, only expressions within 2 tokens in length: {wins / pairs:.0%} of {pairs} pairs")

# --- the figure: one panel per story, raw curve, rated expressions shaded by their novel share
stories = sys.argv[6].split(",")
fig, axes = plt.subplots(len(stories), 1, figsize=(14, 2.6 * len(stories)), sharey=True)
for ax, name in zip(axes, stories):
    tokens = pd.read_csv(repo / tokens_dir / f"{name}.csv", keep_default_na=False)
    values = pd.to_numeric(tokens[column], errors="coerce").to_numpy(dtype=float)
    for expression, share, rows in expression_tokens(name, tokens):
        if share > 0:
            ax.axvspan(rows[0] - .5, rows[-1] + .5, color="tab:orange", alpha=0.15 + 0.6 * share, lw=0)
    ax.plot(values, color="black", lw=0.7)
    novel_share = e[e.gen_passage_id == name].share.mean()
    ax.set_title(f"{name}: writers marked {novel_share:.0%} of its expressions novel", loc="left", fontsize=10)
    ax.set_xlim(0, len(values)); ax.set_ylabel(column)
axes[-1].set_xlabel("token")
fig.suptitle(f"{column} over each story; orange = expressions the writers marked novel (darker = more of them)", fontsize=11)
fig.tight_layout(); fig.savefig(fig_path, dpi=130)
