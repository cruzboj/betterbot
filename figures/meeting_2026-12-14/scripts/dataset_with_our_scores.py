"""The writers' dataset with our scores as extra columns, in one Excel file to sort and filter live. Needs openpyxl.
Run from the repo root: python figures/meeting_2026-12-14/scripts/dataset_with_our_scores.py
The averages are Excel formulas: open the file in Excel and save it once, so that previews show them too."""
import sys
from pathlib import Path

sys.path.insert(0, ".")
import numpy as np
import pandas as pd
from openpyxl import Workbook
from openpyxl.formatting.rule import DataBarRule
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

from config.paths import PROB_RUN_DATASET_TOKENS_DIR, SCORE_TABLES_DIR, WITH_EXPRS_DIR

THEIRS, OURS = "1F4E79", "C55A11"
AUTHORS = {"human": "New Yorker", "olmo1": "OLMo", "olmo2": "OLMo", "claude": "Claude", "gpt5": "GPT-5"}

ratings = pd.read_csv(WITH_EXPRS_DIR / "prehlt_and_hlt_w_exprs.csv")
ratings["creative"] = (ratings["novel"] == 1) & (ratings["meaningful"] != 0) & (ratings["pragmatic"] != 0)
key = ["gen_passage_id", "expression"]
lines = ratings.groupby(key).agg(
    author=("gen_source", "first"), writers=("novel", "size"), creative=("creative", "sum"), new=("novel", "sum"),
    sense=("meaningful", lambda values: values.sum(min_count=1)), fits=("pragmatic", lambda values: values.sum(min_count=1)),
    perplexity=("ppl", "first")).reset_index()


def line_surprisal(story, group):
    """The average surprisal of the tokens of each expression of one story, read inside the story."""
    tokens = pd.read_csv(PROB_RUN_DATASET_TOKENS_DIR / f"{story}.csv", keep_default_na=False)
    surprisal = pd.to_numeric(tokens["surprisal"], errors="coerce").fillna(0).to_numpy()
    edges = np.cumsum([0] + [len(token) for token in tokens["token"].astype(str)])
    text = "".join(tokens["token"].astype(str))
    values = []
    for expression in group["expression"]:
        start = text.find(expression)
        inside = (edges[1:] > start) & (edges[:-1] < start + len(expression))
        values.append(surprisal[inside].mean() if start >= 0 else np.nan)
    return pd.Series(values, index=group.index)


lines["surprise"] = pd.concat([line_surprisal(story, group) for story, group in lines.groupby("gen_passage_id")])
lines["surprise"] = (100 * lines["surprise"].rank(pct=True)).round()
# their measure of surprise: how rare the phrase is in the training texts of OLMo, read on its own (perplexity, n-grams)
lines["their surprise"] = (100 * lines["perplexity"].rank(pct=True)).round()
lines["author"] = lines["author"].map(AUTHORS)
lines["expression"] = lines["expression"].str.split().str.join(" ")
lines = lines.sort_values(["creative", "new", "writers"], ascending=False)

stories = pd.read_csv(SCORE_TABLES_DIR / "vector_scores.csv").query("group == 'dataset'").set_index("text")
stories["quality"] = ratings.groupby("gen_passage_id")["WQRM_score"].first()
stories["writers"] = ratings.groupby("gen_passage_id")["creative"].mean()
stories["author"] = stories["source"].map(AUTHORS)
stories["their surprise"] = lines.groupby("gen_passage_id")["their surprise"].mean()
stories["their group"] = pd.qcut(stories["their surprise"], 4, labels=False) + 1
stories["group"] = pd.qcut(stories["surprisal score"], 4, labels=False) + 1
stories = stories.sort_values("writers", ascending=False)

book = Workbook()


def sheet(title, columns, rows, ours_from):
    """One sheet: a band that says whose columns these are, the headers, the rows. columns: (header, width, number format)."""
    page = book.create_sheet(title)
    page.append(["THE WRITERS' DATASET"] + [None] * (ours_from - 2) + ["OURS"])
    page.append([header for header, _, _ in columns])
    for row in rows:
        page.append([None if isinstance(value, float) and np.isnan(value) else value for value in row])
    for number, (_, width, form) in enumerate(columns, start=1):
        letter = get_column_letter(number)
        page.column_dimensions[letter].width = width
        for cell in page[letter]:
            cell.font = Font(name="Arial", size=11)
            cell.number_format = form
        for cell in page[letter][:2]:
            cell.font = Font(name="Arial", size=11, bold=True, color="FFFFFF")
            cell.fill = PatternFill("solid", fgColor=OURS if number >= ours_from else THEIRS)
            cell.alignment = Alignment(wrap_text=True, vertical="center")
    page["A1"].alignment = Alignment(wrap_text=False)
    page.row_dimensions[2].height = 48
    page.freeze_panes = "A3"
    page.auto_filter.ref = f"A2:{get_column_letter(len(columns))}{page.max_row}"
    return page


def bars(page, letter, color, highest):
    page.conditional_formatting.add(f"{letter}3:{letter}{page.max_row}", DataBarRule("num", 0, "num", highest, color=color))


expressions = sheet("Expressions", [
    ("Story", 14, "@"), ("Author", 12, "@"), ("Expression", 62, "@"), ("Writers who judged it", 11, "0"), ("Said NEW", 8, "0"),
    ("Said MAKES SENSE", 9, "0"), ("Said FITS", 8, "0"), ("Said CREATIVE (all three)", 12, "0"), ("Their perplexity (raw)", 13, "#,##0"),
    ("THEIR surprise, 0-100 (how rare the phrase is)", 22, "0"), ("OUR surprise, 0-100 (how unexpected in the story)", 22, "0")],
    lines[["gen_passage_id", "author", "expression", "writers", "new", "sense", "fits", "creative", "perplexity", "their surprise",
           "surprise"]].itertuples(index=False), 11)
bars(expressions, "J", "9DC3E6", 100)
bars(expressions, "K", "F4B183", 100)

last = len(lines) + 2
share = "=SUMIFS(Expressions!$H$3:$H${0},Expressions!$A$3:$A${0},A{1})/SUMIFS(Expressions!$D$3:$D${0},Expressions!$A$3:$A${0},A{1})"
theirs = "=AVERAGEIFS(Expressions!$J$3:$J${0},Expressions!$A$3:$A${0},A{1})"
rows = [[text, story["author"], share.format(last, row), theirs.format(last, row), story["their group"],
         story["creativity"], story["surprisal score"], story["group"]]
        for row, (text, story) in enumerate(stories.rename(columns={"score": "creativity"}).iterrows(), start=3)]
story_page = sheet("Stories", [
    ("Story", 18, "@"), ("Author", 14, "@"), ("Writers: creative", 16, "0.0%"), ("THEIR surprise (average of the phrases)", 20, "0"),
    ("Group by THEIR surprise (4 = highest)", 18, "0"), ("OUR creativity score (50 = creative)", 18, "0"), ("OUR surprisal score", 20, "0"),
    ("Group by OUR surprisal (4 = highest)", 18, "0")], rows, 6)
bars(story_page, "C", "A9D18E", 0.25)
bars(story_page, "D", "9DC3E6", 100)
bars(story_page, "G", "F4B183", 100)

# the summary: do the writers mark more as creative where each measure is high?
end = len(stories) + 2
summary = book.create_sheet("Summary")
by_phrase = ("=SUMIFS(Expressions!$H$3:$H${0},Expressions!${1}$3:${1}${0},\">{2}\",Expressions!${1}$3:${1}${0},\"<={3}\")"
             "/SUMIFS(Expressions!$D$3:$D${0},Expressions!${1}$3:${1}${0},\">{2}\",Expressions!${1}$3:${1}${0},\"<={3}\")")
by_story = "=AVERAGEIFS(Stories!$C$3:$C${0},Stories!${1}$3:${1}${0},{2})"
by_author = "=AVERAGEIFS(Stories!${1}$3:${1}${0},Stories!$B$3:$B${0},\"{2}\")"
QUARTERS = ["Lowest quarter", "Second", "Third", "Highest quarter"]
tables = [
    ("1. PHRASE BY PHRASE: how much did the writers mark as creative?", ["Phrases sorted by", "THEIR surprise", "OUR surprise"], "0.0%",
     [[name] + [by_phrase.format(last, column, 25 * number, 25 * number + 25) for column in "JK"] for number, name in enumerate(QUARTERS)]),
    ("2. WHOLE STORIES: how much did the writers mark as creative?", ["Stories sorted by", "THEIR surprise", "OUR surprisal"], "0.0%",
     [[name] + [by_story.format(end, column, number + 1) for column in "EH"] for number, name in enumerate(QUARTERS)]),
    ("3. BY AUTHOR: the average story", ["Author", "THEIR surprise", "OUR surprisal", "Writers: creative"], "0",
     [[name] + [by_author.format(end, column, name) for column in "DGC"] for name in ["New Yorker", "OLMo", "Claude", "GPT-5"]])]
row = 1
for title, headers, form, values in tables:
    summary.cell(row, 1, title).font = Font(name="Arial", size=13, bold=True)
    for number, header in enumerate(headers, start=1):
        cell = summary.cell(row + 1, number, header)
        cell.font = Font(name="Arial", size=12, bold=True, color="FFFFFF")
        cell.fill = PatternFill("solid", fgColor=OURS if header.startswith("OUR") else THEIRS)
    for line in values:
        for number, value in enumerate(line, start=1):
            cell = summary.cell(summary.max_row + (number == 1), number, value)
            cell.font = Font(name="Arial", size=12)
            cell.number_format = "0.0%" if number == 4 else form
    if form == "0.0%":
        summary.conditional_formatting.add(f"B{row + 2}:B{row + 5}", DataBarRule("num", 0, "num", 0.12, color="9DC3E6"))
        summary.conditional_formatting.add(f"C{row + 2}:C{row + 5}", DataBarRule("num", 0, "num", 0.12, color="F4B183"))
    row += 8
for number, width in zip("ABCD", [26, 26, 26, 22]):
    summary.column_dimensions[number].width = width
for number, note in enumerate([
        "THEIR surprise: the perplexity column of the dataset. How rare the phrase is in the texts OLMo was trained on, without the story around it.",
        "OUR surprise: how unexpected the words are to Qwen when it reads the story up to that point.",
        "0-100 is the phrase's place among all the phrases: 100 = the most surprising. OUR surprisal score is for the whole story (50 = the middle creative text).",
        "Creative = the writer said new, and not that it makes no sense or doesn't fit. Empty MAKES SENSE / FITS: the writers were not asked.",
        "Dataset: Death of the Novel(ty), arXiv 2509.22641."], start=row):
    summary.cell(number, 1, note).font = Font(name="Arial", size=10, italic=True)

book.remove(book["Sheet"])
book.move_sheet("Summary", -2)
book.save(Path(__file__).parents[1] / "dataset_with_our_scores.xlsx")
print(len(lines), "expressions,", lines["surprise"].isna().sum(), "not found in the story;", len(stories), "stories")
