# Meeting of 2026-12-14: the two scores, and how they compare with the old one

The graphs are numbered in the order to present them. The 7 texts the model seems to know by heart are left out of
graphs 1-4, except on the left side of graphs 1 and 2, which use the same 60 reference texts as the last meeting.

## Who made what

| Yoav (this folder) | Daniel (present first, or credit) |
|---|---|
| the 0-100 creativity score, old (curves + DTW) and new | the text vectors (211 numbers) and the classifier that the new score is built on (notebook 06) |
| the surprisal score and the two-step use of both scores | the 60 new texts and their model results |
| the comparisons: old against new, and our scores against the writers | adding the writers' dataset to the project |

## What to show

| # | graph | say |
|---|---|---|
| 1 | `1_old_vs_new_right_labels.png` | "Last week's score compared a text with two typical texts. Now the same 0-100 scale sits on Daniel's classifier. On 56 texts neither score had seen, the new one gets all 56 right; last week's get 37, 47 and 45." |
| 2 | `2_old_vs_new_every_text.png` | "On the left, the texts from last week: the old scores already separate the two kinds quite well. On the right, new texts: the old scores mix them more, top 1 the most, and the new score keeps them apart." |
| 3 | `3_what_the_new_score_leans_on.png` | "Most of this comes from common words: alone they do as well. So this score tells us the writing style, not how original a text is. That is why we need a second score." |
| 4 | `4_two_scores_map.png` | "The second score is surprisal: how unexpected the words are to Qwen. Left to right: factual or story. Bottom to top: expected or unusual wording." |
| 5 | `5_what_the_writers_did.png` | "To check if a score says something about creativity we need people. In this dataset professional writers read 110 stories and judged their expressions. An expression is creative if it is new, makes sense and fits the story. So every story gets a number: how much of it the writers marked creative." |
| 6 | `6_more_unusual_more_creative.png` | "We sorted the 110 stories by our score into four equal groups. The more unusual the wording, the more the writers marked as creative: from 2.6% up to 6.8%. With the creativity score it stays flat, as we expected: it tells stories from facts, and these are all stories." |
| 7 | `7_where_it_fails_gpt5.png` | "It is not enough alone. GPT-5 has the most unusual wording, and the writers marked it the least. Unusual is not the same as creative: next we need a measure of whether the writing makes sense and fits." |

### Showing the writers' part live

Open `dataset_with_our_scores.xlsx`: blue = from the dataset, orange = ours. The dataset has three kinds of data: the stories, what the
writers said, and its own surprise measure (perplexity).

| | THEIR surprise | OUR surprise |
|---|---|---|
| what it measures | how rare the phrase is in the texts OLMo was trained on | how unexpected the words are to Qwen |
| reads the story around it | no, only the phrase | yes, everything up to that point |

1. Sheet **Summary**, table 1. "Phrase by phrase both rise with the writers, and theirs does it better: 1.3% to 8.3%, ours 1.9% to 6.1%."
2. Table 2. "For whole stories theirs stops working (3.5, 5.7, 4.6, 4.4%) and ours rises (2.6, 3.5, 5.2, 6.8%)."
3. Sheet **Expressions**, Author filtered to Claude, GPT-5 and OLMo. "a call against the conventions of verticality": theirs 47, ours 94.
   "His days were measured out in the minutiae of survival": theirs 76, ours 20. Both were marked creative.
4. Table 3. "Both give GPT-5 the highest surprise, and the writers marked it the least. Neither measure is enough alone."

Both differences hold when the stories are resampled. Over the same phrases, ours still follows the writers for whole stories (0.33 against
0.01 for theirs; 0 = no match, 1 = the same order). Part of their advantage on phrases may be length: longer phrases are rarer and are
marked creative more often. The paper says the same about its own measure: it goes with creativity but can't be relied on alone.

`model_and_writers.html` and graphs 5-7 are for questions.

### The writers' part in one breath

"Writers told us how creative each story is. Our surprisal score never saw their answers, and it still tends to be higher for the
stories they found more creative. It goes wrong on GPT-5: unusual wording that the writers did not find creative."

## Old against new

The old top 1, 2 and 3 are the three classifiers of the last meeting, unchanged. Each adds two signals:

| | signal 1 | signal 2 |
|---|---|---|
| top 1 | LCA height, likely guesses (5%), at most 3 | GloVe distance, likely guesses (20%), at most 3 |
| top 2 | GloVe distance, top 3 guesses | max probability per token |
| top 3 | GloVe distance, top 5 guesses | GloVe distance, likely guesses (10%), at most 3 |

Right labels:

| | new | old top 1 | old top 2 | old top 3 |
|---|---|---|---|---|
| **60 reference texts** (as in the last meeting) | **59** | 53 | 52 | 51 |
| **16 fresh texts** (as in the last meeting) | **16** | 12 | 16 | 14 |
| **56 new texts** | **56** | 37 | 47 | 45 |
| of them 30 factual | **30** | 24 | 27 | 24 |
| of them 26 creative | **26** | 13 | 20 | 21 |

- The per-text tables and graph 3 have 55 reference texts, not 60: *The Life of the Spider* and the second jokes text were
  taken out of the references after the last meeting, and *Alice*, *Hamlet* and *The Raven* are known by heart. On those 55 the old
  counts are 50, 50 and 49. Every text's own score is the same as last week.
- The new texts are the fair test. The old pairs of signals were chosen by their results on the reference texts.
- The 4 new poems left out were right with the new score. With them it is 60 of 60 against 38, 47 and 45.

## Questions to expect

- **"Why use Qwen if common words are enough?"** For story or factual, the words are nearly enough. Qwen's 13 numbers alone
  also work (53 of 56). For agreeing with the writers it is the surprisal score that works, and it comes only from Qwen.
- **"Only 6.8%?"** The writers are strict: they marked about 4.5% of all expressions. What matters is that the top group gets
  more than twice as much as the bottom one.
- **"Isn't it only because human stories are in the top groups?"** Partly: 21 of the 28 top stories are human. But among the 50 human
  stories alone it rises too: 3.1%, 6.5%, 7.1%, 7.3% (`tables/writers_by_score_group.csv`). Among the OLMo stories alone the rise is
  small (3.0% to 4.4%) and not certain.
- **"How strong is the match?"** Take two stories: surprisal picks the one the writers preferred 66% of the time, and one writer agrees
  with the others 64% of the time (guessing = 50%). Too close to say surprisal is better
  (`extra/which_story_did_the_writers_prefer.png`).
- **"Did the old score also meet the writers' dataset?"** Not yet: it needs the model's word guesses for those 110 stories,
  a longer GPU run.
- **"Is GPT-5 really a pattern?"** It has only 5 stories: a warning sign, not a proof.
- **"How do you know a text is known by heart?"** Creative texts with very low average surprisal. It is a rule of thumb.

## Files

- `two_score_map.html`: graph 4 with the title of each text on hover. `scores_presentation.html`: the same story as a web
  page, in another order (it opens with the writers).
- `tables/old_vs_new_per_text.csv`: every text with the new score and the three old ones; `old_vs_new_summary.csv`: the counts.
- `tables/what_the_score_leans_on.csv` (graph 3), `writers_by_score_group.csv` (graph 6), `writers_by_author.csv` (graph 7).
- `extra/`: two harder graphs on the writers, for questions: which of two stories (`tables/agreement_with_writers.csv`) and how each
  story's place changes (`tables/our_scores_vs_writers.csv`).
- Graphs 1-4: `note_books/07_creativity_score.ipynb` (sections 4, 5 and 6). It reads the old scores of the new texts, made by
  `scripts/old_scores_new_texts.py`. `scripts/old_vs_new.py` makes the same graphs 1-3 and the two `old_vs_new` tables.
- Graphs 5-7: `scripts/writers.py`. Excel file: `scripts/dataset_with_our_scores.py`.
- The notebook was trimmed on 2026-12-14. The side checks (hallucinations, fairy tales, story by story, the `extra/` graphs) are in its
  longer version in git, commit 7c1842d.
