# Prep for the meeting of 2026-12-21 (Monday 11:30)

From the meeting of 2026-12-14 (transcript: `ZoomSummaries/פגישה14_12_2026_whisper.txt`, made with Whisper from the recording).
Nothing below is built yet: this is what to do, what is ready, and what to decide before starting.

## The 7 tasks

| # | task | asked by |
|---|---|---|
| 1 | Drop the verb/noun/stop-word vector classifier (notebook 06): it measures style, not novelty | Eran, Avivit |
| 2 | No averages, no one number per text: keep each signal's whole curve | Eran, Avivit |
| 3 | Score each signal alone 0-100 from DTW to the factual and creative medoids (50 = equally far) | Eran |
| 4 | Do it for several signals, combine their verdicts by majority / agreement, never one joint distance | Eran, Avivit |
| 5 | Human novelty count per expression from the writers' dataset | Eran, Avivit |
| 6 | Turn our score into the same scale, measure the agreement with the writers. Novelty only | Eran |
| 7 | Close look at 1-2 texts: the real curves, where the method works and where it fails | Eran, Avivit |

Not now: LLM-as-judge (Eran: "maybe later"), the sensicality/pragmatic ratings (hallucination side, later).

## What is already there

**Task 3 is mostly built.** `src/tools/creativity.py`: `creativity_ratio(d_factual, d_creative)` = d_f / (d_f + d_c), and
`score_100` stretches it to 0-100 with 50 = the flip. The ratio is **always between 0 and 1**, so Eran's worry from
the meeting (a distance near 0 blows the ratio up) does not happen with this form: no cap is needed.
What changes: the score so far was on a *pair* of signals added (`pairs.pair_table`). Now it is one signal per score:
`kind_medoids(table, kinds)` on that signal's own table, then `text_score(row, medoids)`.

**DTW tables per single signal are saved** (`data/summary_results/dtw/`): `references/` (references vs references),
`run2/` (Daniel's 60 new texts vs references), `fresh/`, all 48 signals each. So tasks 3-4 on our own texts need no GPU.

**Single-signal accuracy is known** (`data/summary_results/medoid/tables/checks_candidates.csv`, leave-one-out on the
60 references, fresh = 16 texts): surprisal per word 50/60 (fresh 14), embedding top 1 50 (10), Fisher-Rao per token
50 (10), GloVe likely top 3 10% 48 (12), GloVe top 1 48 (10), Rényi per word 47 (12). These are the signals to start with.
The table was made with the spider and jokes_2 still in (now excluded in `config/qwen_config.py`), so recount on 58.

## The writers' dataset (task 5): checked

- 110 passages, 2,783 rated expressions, every expression found word for word in its passage.
- **Raters per expression: 3** in the main study (100 passages), **4** in the frontier study (10 passages, Claude and
  GPT-5). Yoav's "4" came from a frontier passage (11660_claude). So the sum runs 0-3 or 0-4: use
  **votes / raters** (0-1), as Avivit asked (same number of raters, or a share).
- Very skewed: 2,316 expressions (83%) got 0 novel votes, 362 one, 88 two, 17 three. Only 105 have at least half
  the raters saying novel. A straight "predict 0-4" will mostly be predicting 0: measure agreement by rank
  (Spearman) and by "does the score pick the more-novel one" (AUC), not by exact hits.
- Per passage (mean share of novel votes): median 5.6%, max 35.8% (13191_human). Human 9.8%, OLMo 5.7/4.9%,
  Claude 4.3%, GPT-5 4.1%. Lowest: 15031_human, 15031_olmo1, 16316_olmo1, 15377_human (0%).
- "a space that existed between intentions" (discussed in the meeting) is **not** one of the rated expressions:
  Eran said so too.

## What is missing

1. **Word tables for the 110 passages.** `data/prob_results/run_dataset/` has token tables only. So only the 6
   per-token signals (surprisal, max prob, entropy, self-certainty, Rényi, Fisher-Rao) can be scored on the dataset
   now. The best single signals (surprisal per word, embedding/GloVe) need `LCAMeter.run` on the 110 passages (GPU,
   same settings as the references). Time not measured: the token-only run took 69 s.
2. **DTW of the 110 passages vs the references**, per signal (`dtw.saved_dtw_table`), new folder under
   `data/summary_results/dtw/`.
3. **Expression to token position.** Token tables have `char_start/char_end`. They match the passage text in
   107/110 passages. 18137_human was read with Windows line endings: use the passage with `\n` replaced by `\r\n`
   for it. 3388_human/3388_olmo2: 6 tokens each split a Greek letter in two, harmless.

## Decide before starting (with Daniel, or ask Eran/Avivit)

1. **Per passage or per expression?** The medoid score gives one number per *whole text*; the writers rate
   *expressions*. Option A: score each passage, compare with its share of novel votes (110 points). Option B: score
   the curve around each expression (e.g. a window of tokens) against the medoids. Eran's words fit A ("how far from
   factual, how far from creative, give it your rating, compare with theirs"); B is closer to what was rated.
2. **Will the factual/creative medoids spread fiction apart at all?** All 110 passages are fiction. Last week the
   vector score called 103/110 creative and agreed with the writers at only 0.06; the old DTW score was never run on
   the dataset. Eran assumes factual = not novel, creative = novel; inside fiction this may give everything ~100.
   Worth checking first on the 6 token signals before the GPU run.
3. **Surprisal average vs Eran's "no averages".** Our only result that follows the writers so far is the
   *average* surprisal (Spearman 0.39). The new score must use whole curves, so expect to compare against that.
4. **How to put 0-100 on 0-4:** a straight line (score / 25) or match the writers' distribution. With 83% zeros, a
   rank comparison avoids the choice.

## First check (2026-12-18): does the single-signal score spread the 110 stories? (decision 2)

Scratch script, nothing saved in the repo. For each of the 6 token signals: DTW of each passage's whole curve vs the
58 references (window 10%), medoids from the saved references table, ratio d_f / (d_f + d_c), 0-100 with `score_100`.
Writers = each passage's mean share of novel votes over its expressions.

| signal | refs right (leave-in) | passages > 50 | passage scores min / median / max | vs writers (Spearman) | length removed |
|---|---|---|---|---|---|
| surprisal | 40/58 | 4/110 | 47 / 49 / 50 | 0.04 | 0.09 |
| max prob | 41/58 | 73/110 | 49 / 50 / 52 | **0.34** (p < 0.001) | 0.31 |
| entropy | 42/58 | 18/110 | 43 / 48 / 52 | 0.23 (p 0.02) | 0.23 |
| self-certainty | 45/58 | 79/110 | 46 / 51 / 54 | 0.14 | 0.16 |
| Rényi | 41/58 | 75/110 | 45 / 51 / 55 | 0.23 (p 0.01) | 0.23 |
| Fisher-Rao | 48/58 | 20/110 | 43 / 48 / 52 | 0.19 (p 0.05) | 0.20 |

- **It does not spread them.** Every passage lands within 7 points of 50: the stories sit about equally far from the
  factual and the creative medoid (a text far from both lands near 0.5). The majority of 6 signals calls only
  27/110 of these stories creative. As a factual/creative label it fails on this dataset.
- **The order still carries something.** Within that narrow band, max prob ranks the stories with the writers at
  0.34, entropy and Rényi at 0.23; the number of signals (0-6) saying "creative" at 0.28 (p 0.003). Weaker than
  average surprisal last week (0.39), and averaged surprisal is exactly what was dropped.
- **Length is a confound to watch:** the passages are about half as long as the references (487 vs 900 tokens), and
  longer passages got slightly fewer novel votes (-0.17). Taking length out barely changes the numbers above.
- **A flaw in `score_100` here:** the "human text farthest from 50" is always a medoid itself (its distance to
  itself is 0, so its ratio is exactly 0 or 1). So the stretch does nothing and the score is just ratio × 100. Same
  in notebook 07 if it passes the references' own ratios; use leave-one-out ratios for the reach.
- So for the meeting: the factual/creative medoids are the wrong reference points for stories. Options to raise:
  medoids of high-novelty vs low-novelty stories (from the writers' votes, with leave-one-out), or per-expression
  windows (decision 1).

## Decisions taken (Yoav, 2026-12-18)

1. **Whole text.** Our method scores the whole curve of a text; the writers' votes are gathered per text (mean
   share of novel votes over the text's expressions) and compared with that.
2. **All 110 stories count as creative.** Each signal's ratio is stretched over the stories to 50 (least) - 100
   (most), then both our score and the writers' share are put on 0-4 by rank (5 equal groups of 22).
3. **Averages:** gathering the writers' votes per text is averaging the *answer*, not our signal, so it is fine.
   Eran's "no averages" is about our curves. Average surprisal (0.39 last week) stays only as a baseline to beat.
4. 0-100 to 0-4: as in 2.

## Result (2026-12-18, 6 token signals, scratch only)

| signal | Spearman with writers | same 0-4 group | within 1 group |
|---|---|---|---|
| max prob | **0.34** | 26% | 64% |
| entropy | 0.23 | **29%** | **65%** |
| Rényi | 0.23 | 25% | 62% |
| self-certainty | 0.14 | 26% | 62% |
| Fisher-Rao | 0.19 | 21% | 57% |
| surprisal | 0.04 | 24% | 50% |
| vote of the 6 (median group) | 0.20 | 25% | 60% |
| chance (writers' groups shuffled) | 0 | 20% (95%: up to 26%) | 52% (95%: up to 59%) |

- Entropy and max prob beat chance, but only just: the exact 0-4 group is right about 1 time in 4 (chance 1 in 5);
  within one group about 2 in 3.
- The vote of the 6 is no better than the best single signal: the weak signals (surprisal, Fisher-Rao) pull it down.
- None beats the average-surprisal baseline (0.39).
- The writers' groups are narrow: group 0 = 0-2% of expressions marked novel, group 4 = 11.5-36%.
- Per-story table (both scores, both 0-4 groups): `tables/dataset_scores_0_4.csv`. Next: the same with the word
  signals (GPU run), which classified our texts best.

## The curves themselves (2026-12-18, token signals, scratch scripts)

`01_curves_surprisal.png`, `02_curves_entropy.png`, `03_curves_max_prob.png`: the raw curve of 2 stories the writers found most
novel (13191_human 36%, 11549_human 32%) and 2 they found least (15031_human and its OLMo twin, 0%); orange = the
expressions marked novel, darker = more raters.

- **Starts surprised, then settles: yes.** In 98/110 stories the first 50 tokens have more surprising tokens
  (surprisal >= 5) than the rest: 26% against 17%. The reader (Qwen) has no context yet at the start.
- **Spikes at novel expressions: yes, but weak.** Within each story, a novel expression (half the raters or more)
  reaches a higher surprisal peak than an expression nobody marked in 62% of pairs (50% = no relation); 60% when
  both have about the same length. In 40/55 stories. Entropy 61% (57% same length); max prob 53% (50%), but for max
  prob the surprise is a dip, not a peak, so that check points the wrong way.
- **By eye the curves do not tell the stories apart:** 15031_human (0% novel) has as many spikes as 13191_human (36%).
  Most spikes are not at marked expressions, and many marked expressions have no spike.
- **Counting spikes per story** (share of tokens with surprisal >= 10) follows the writers at 0.35, about as well as
  the best medoid signal (max prob 0.34), with no reference texts at all.

## Word signals (2026-12-18, after the LCA meter read the 110 stories)

The LCA meter read all 110 stories with the references' settings (Qwen 7B 4-bit, 5 guesses, whole words), about 2 min
a story: `data/prob_results/run_dataset_lca/words` and `tokens`. Figures `04_word_curves_surprisal_per_word.png`,
`05_word_curves_emb_top1.png`, `06_word_curves_glove_top1.png` (same 4 stories, one point per measured noun/verb).

**Spikes at novel expressions (within each story, expressions with the same number of measured words):**

| signal | novel expression peaks higher | stories mostly higher |
|---|---|---|
| GloVe, likely top 3 (10%) | **67%** of 328 pairs | 28/43 |
| embedding top 1 | **66%** | 31/43 |
| GloVe top 1 | **66%** | 26/43 |
| surprisal per word | 60% | 25/43 |
| LCA height, likely top 3 (5%) | 48% (none) | 16/43 |
| Fisher-Rao per word | 37% (lower at novel words) | 14/43 |

The meaning signals (how far the model's guesses are from the word written) mark novel expressions better than
surprisal does: 2 times in 3 against 60%. LCA height does not see them at all.

**The whole-text score (decisions 1-2: medoids, 50-100, then 0-4):**

| signal | stories called creative | Spearman with writers | same 0-4 group | within 1 group |
|---|---|---|---|---|
| Rényi per word | 55/110 | **0.30** | 26% | 61% |
| GloVe, likely top 3 (10%) | **110/110** | 0.25 | **36%** | 60% |
| LCA height, likely top 3 (5%) | 108/110 | 0.18 | 24% | 58% |
| surprisal per word | 75/110 | 0.12 | 19% | 51% |
| GloVe, likely top 3 (20%) | 110/110 | 0.09 | 23% | 55% |
| GloVe top 1 | 110/110 | -0.12 | 17% | 47% |
| embedding top 1 | 110/110 | **-0.27** | 13% | 46% |
| vote of the 6 | 110/110 | 0.12 | 26% | 60% |
| chance | | 0 | 20% (95%: 26%) | 52% (95%: 59%) |

- **The meaning signals do call every story creative**, unlike the token signals: so on these signals the
  factual/creative axis holds for fiction.
- **But the whole-curve distance does not rank the stories:** the same signals that peak at novel expressions give
  ~0 or even negative rank against the writers as a whole-text score. Only GloVe likely top 3 (10%) is clearly above
  chance on the 0-4 groups (36% exact).
- **Counting spikes per story does not rank them either** (share of measured words above the references' top 10%):
  surprisal 0.30, embedding 0.11, GloVe ~0 or negative.
- **What it means:** novelty shows up where it happens (a local peak at the expression), and it is diluted when the
  whole curve is compared with a medoid. A text-level score that keeps the curve but looks at its peaks (e.g. the
  height of the peaks at the story's expressions, or DTW on windows) is the next thing to try. Raise with Eran: it
  agrees with his "creativity jumps only now and then".
- Per-story table: `tables/dataset_scores_0_4_words.csv`.

## Joint spikes, length-free (2026-12-18)

The question: does a word where two signals spike together mark novelty, and can that score a whole story
without dividing by its length?

**How it works**
- A spike is a word in its own story's top 10% for a signal, so each story is measured against itself.
- **Confident surprise**: a surprisal spike where entropy is below the story's median. The model was sure, and
  the writer still went somewhere else.
- **Surprise + meaning**: a surprisal spike that is also a GloVe or embedding distance spike.
- **Story score**: the share of a story's surprisal spikes that are joint spikes. This is a share of spikes, not
  of words.
- **Excess surprise p90**: the story's 90th percentile of surprisal minus entropy. Entropy is the surprisal the
  model expected, so this is how much more surprising the real word was.

**How it was compared with the writers**
- Our score goes on 50-100 (min-max over the 110 stories).
- The writers' 0-4 goes on 50-100 as 50 / 62.5 / 75 / 87.5 / 100.
- "Gap" is the mean absolute difference in points. Chance is the gap after shuffling the stories.

**Per word: joint spikes do land on novel words more often**

| spike | in novel expressions (353 words) | in unmarked ones (6390) | lift |
|---|---|---|---|
| surprisal alone | 14.4% | 10.3% | 1.4x |
| confident surprise | 7.1% | 4.5% | 1.6x |
| surprise + GloVe likely top3 10% | 3.1% | 1.4% | 2.3x |
| surprise + GloVe top1 | 4.5% | 3.0% | 1.5x |
| surprise + emb top1 | 3.4% | 2.5% | 1.4x |

**Per story: still no ranking**

| score | Spearman | gap | chance gap (5%) | Spearman with length |
|---|---|---|---|---|
| confident surprise | 0.07 | 16.8 | 17.1 (15.7) | 0.14 |
| excess surprise p90 | 0.20 | 15.9 | 17.5 (16.1) | -0.11 |
| surprise + glove_top1 | 0.02 | 17.6 | 17.6 (16.1) | -0.39 |
| surprise + emb_top1 | -0.11 | 18.7 | 17.6 (16.1) | -0.18 |
| surprise + glove_likely_top3_10pct | 0.03 | 18.5 | 18.5 (16.9) | -0.10 |
| old medoid max_prob_per_token | **0.34** | **14.9** | 18.8 (17.0) | -0.38 |
| old medoid entropy_per_token | 0.23 | 15.8 | 17.8 (16.3) | -0.20 |
| old medoid renyi_per_token | 0.23 | 15.7 | 18.1 (16.5) | -0.34 |

**What it means**
- The two-signal spike is a better word-level marker than surprisal alone (2.3x against 1.4x).
- It doesn't turn into a story score: the share of joint spikes is near chance.
- The old max_prob medoid score is still the only one clearly better than chance on the 50-100 gap. But it also
  follows length (-0.38); with length removed it was 0.31.
- Joint spikes are rare (about 3% of novel words), so a story's share rests on a handful of words.

Per-story table: `tables/dataset_joint_spikes.csv`.

## Finding the novel expressions automatically (2026-12-18)

**Setup**
- Each measured word gets its percentile inside its own story, per signal.
- An expression's value for a signal is its highest word.
- Novel means at least half the raters said novel: 102 of the 2,719 expressions that have a measured word (3.8%).
- Code: `src/note_books/Qwen7B/08_novelty_expressions.ipynb`, section 2. Every expression and its values: `tables/novel_expressions_found.csv`.

**Results**

AUC 0.5 is chance. "Avg precision" is chance at 0.038. "Top-2" is the share of novel expressions among each story's two highest-scoring expressions.

| detector | AUC | AUC at equal length | avg precision | top-2 per story novel |
|---|---|---|---|---|
| length only (measured words) | 0.60 | - | 0.057 | 8.2% |
| glove_top1 | **0.66** | **0.63** | 0.063 | 7.7% |
| emb_top1 | 0.62 | 0.59 | 0.050 | 3.2% |
| glove_likely_top3_10pct | 0.62 | 0.60 | 0.058 | 7.3% |
| surprisal_per_word | 0.61 | 0.58 | 0.058 | 6.8% |
| entropy / max_prob | 0.57 / 0.55 | | | |
| renyi, fisher_rao, LCA | 0.46-0.54 | | | |
| surprisal & glove_top1 (both high) | 0.65 | | 0.069 | 5.5% |
| surprisal high & entropy low ("confident surprise") | 0.43 | | 0.034 | 5.0% |
| logistic regression, all signals + length, tested on unseen stories | 0.66 | 0.64 | 0.060 | 7.7% |

**What it means**
- The best signal is GloVe distance between Qwen's top guess and the real word. With length held equal it reaches
  AUC 0.63, the same as all signals together (the regression adds nothing).
- Precision is low: the top-2 picks per story are novel about 8% of the time, against 3.8% by chance.
- Confident surprise points the wrong way (0.43). Novel words come where the model is *unsure* (high entropy),
  not where it was sure of something else.
- Length alone gets 0.60: longer expressions have more chances to be called novel.
- The examples look sensible:
  - In 13191_human the top pick "lacquered by a butter brush" was marked novel by 2 of 3 raters.
  - In 11660_claude every top pick has no votes, and the stock simile "bills lay scattered like autumn leaves"
    got 1 of 4.
- The writers themselves are a weak target: only 105 expressions reach half the votes, and 3 raters is a coarse vote.

## Where novelty detection stands, and options (2026-12-19)

**What we know**
- Our best: GloVe distance of the top guess, AUC 0.66 (0.63 at equal length). Combining all signals adds nothing.
- The dataset ships its own measures per expression (`expr_data_*.csv`). On the same 2,719 expressions:
  - infini-gram n-gram rarity: best AUC 0.61
  - perplexity: 0.59
  - DCLM counts: 0.58
  - creativity index: 0.50
  So we already beat the paper's own measures.
- **Human ceiling.** Predict one rater's "novel" from the other raters' votes: AUC **0.64**. Our GloVe signal predicts
  that same rater at 0.61, so we are close to how well the writers agree with each other.
  - Best F1, "any rater said novel" (458 of 2,719): 0.33, against 0.29 for random.
  - Best F1, half the raters (102): 0.12, against 0.07 for random.
- **The rated set is pre-filtered.** The paper only gave raters expressions that already had a rare n-gram
  (NovelPct ≥ 15%, about half of all expressions). Rarity, and so surprisal, was used to choose them, which hides
  part of our signal. The free highlights (241, in 87 passages) also cover expressions that were not pre-selected.
- **The paper's best detector is an LLM judge.** Few-shot GPT-5 reached novelty F1 about 41, against 9.6 random.
  This is span matching on highlights, not comparable to our F1. Fine-tuned 8B models (Qwen3-8B, Llama-3.1-8B,
  OLMo2-7B) did about as well as GPT-5.
- **Related work.**
  - Surprisal and metaphor novelty only correlate moderately (arXiv 2601.02015, 16 LMs). That study scores the word
    with the whole sentence as context (cloze), not left context only.
  - Metaphor detectors (MelBERT) use two cues:
    - MIP: the word's meaning in context against its basic meaning.
    - SPV: the word's fit with the words around it.

**Options**
1. **Fix the target first** (no GPU).
   - Evaluate against "as good as another rater", and use any-vote plus highlights as the positive set.
   - Report results as a share of the human ceiling.
   - Look at what the 102 novel expressions have in common (metaphor, odd combination, unusual detail) and at what
     our misses have in common.
2. **Cloze surprisal** (GPU, about one run of the 110 stories).
   - Surprisal of each word given the left and right context: the sentence with the word masked, using Qwen with
     a fill-in prompt.
   - Novel combinations ("lacquered by a butter brush") may only look odd once the whole phrase is known.
3. **MIP / SPV from Qwen's hidden states** (GPU, new tool; lca_core untouched).
   - MIP: the word's contextual vector against the same word read alone.
   - SPV: the word against its sentence.
   - The closest thing to "meaning moved", which is what GloVe already hints at.
4. **LLM judge** (the supervisors said later).
   - Qwen-7B few-shot on each expression, or ranking our top candidates.
   - The paper suggests this is where the ceiling is, but it is no longer "our signals".

## Novelty model: learns the writers' 0-3 per expression (2026-12-19)

**Data and split**
- Main study only: 100 stories, all 5,349 of the dataset's expressions.
- Labels: a rated expression keeps its votes. An unrated one gets the number of writers who highlighted it, which is
  how the paper counts them. Votes: 4,723 / 497 / 110 / 19 for 0 / 1 / 2 / 3.
- Split by story pair (a human story and its model continuation): 35 pairs to learn, 15 pairs locked away
  (`tables/test_pairs.csv`, 30 stories, 1,617 expressions).

**Code**: everything runs from `src/note_books/Qwen7B/08_novelty_expressions.ipynb` (LCA run, signal detectors, learner
comparison, vectors, model, the two AUC graphs). The scripts that made the whole-story scores, joint spikes, raw
curves, marked stories and expression medoids were dropped (not the current direction); their saved figures and
tables stay here as results.

**Tools** (each with its own tests, 17 passing; `novelty_data.py` and `novelty_figures.py` hold what the notebook reuses)
- `src/tools/expressions.py`:
  - `split_expressions`: cuts at punctuation and gives 92% of the dataset's own pieces word for word.
  - `votes_of_pieces`
  - `votes_format`: writes `{expression: [1,1,0]}`.
- `src/tools/qwen_vectors.py`: `expression_vectors`, Qwen's hidden state per expression (the mean over its tokens
  or its last token) at chosen layers. One read of the text, and the model is not changed.
- `src/tools/novelty_scorer.py`: `NoveltyScorer`, an sklearn estimator.
  - `fit(X, votes)` treats each writer as a yes/no (each expression becomes two weighted rows) and fits a logistic
    regression.
  - `predict_score` gives 0-3 continuous; `predict` gives 0-3 votes with the training spread.
  - Qwen's vector is shrunk by PCA; our signals are scaled and added as they are.
- Vectors for the 100 stories: `data/prob_results/run_dataset_vectors/` (255 MB, about 2 s a story, not for git).

**Choosing the setting** (5-fold CV on the 70 training stories): `tables/novelty_model_cv.csv`, `novelty_model_cv_tune.csv`.

| features | AUC any vote | AUC 2+ | Spearman | kappa |
|---|---|---|---|---|
| our signals only | 0.665 | 0.734 | 0.19 | 0.11 |
| Qwen mean vector, layer 14 | 0.738 | 0.822 | 0.27 | 0.23 |
| **Qwen mean vector, layer 14 + our signals (PCA 32)** | **0.760** | **0.843** | **0.29** | **0.26** |
| the same, layer 28 (last) | 0.709 | 0.796 | 0.24 | 0.18 |

- The middle layers (14, 21) beat the first and last ones.
- The mean over the expression's tokens beats its last token.
- Our signals add about +0.02 AUC on top of Qwen's vector.
- PCA from 32 to 128 and C from 0.01 to 1 change little.

**Test** (30 locked stories, run once): `tables/novelty_model_test.csv`; votes format `tables/novelty_model_test_votes.json`.

| measure | model | reference |
|---|---|---|
| AUC, any writer said novel | **0.767** | 0.5 chance |
| AUC, 2+ writers | 0.783 | |
| one writer's yes/no, rated expressions | **0.72** | the other two writers: **0.67** |
| exact 0-3 | 84% | always 0: 89% |
| kappa (0-3) | 0.26 | 0 |
| per story (mean votes vs mean score, 30 stories) | Spearman 0.22 | |

Confusion (rows = writers 0-3, columns = predicted 0-3):

|  | 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| **0** | 1343 | 77 | 14 | 0 |
| **1** | 113 | 17 | 11 | 2 |
| **2** | 20 | 11 | 3 | 0 |
| **3** | 3 | 2 | 0 | 1 |

**What it means**
- The test matches the CV (0.767 against 0.760), so the model was not tuned to the test.
- It ranks expressions better than one writer agrees with the other two.
- Its top picks are figurative language. Some the writers liked: "like a kitten yawning" (3/3), "like a thread
  unraveling from an ancient tapestry" (2/3). Others are stock phrases they rejected: "swift as a whip" (0),
  "a testament to the eternal cycle of life and death" (0).
- So it has learned "figurative" well, but not yet "fresh versus worn".
- Exact 0-3 stays below "always 0", because high votes are rare. Ranking (AUC) is its strength.
- Per story it is still weak (0.22 on 30 stories).

## Task 7: texts to look at

- Most novel by the writers: 13191_human (35.8%), 11549_human (32%). Least: 15031_human and its OLMo twin 15031_olmo1 (0%).
- One AI pair from the meeting: 11660_claude (frontier, 4 raters).
- Eran's expectation to check on the curves: a dull text is predictable with rare jumps between sentences; a
  metaphor-heavy text surprises all the time. Avivit: show the real curves, nothing smoothed.

## Split (proposal)

| Yoav | Daniel |
|---|---|
| tasks 5-6 (dataset, novelty count, comparison) and the GPU word run | tasks 3-4 (single-signal scores, majority vote) on the 58 + 60 texts |
| task 7 curves for the dataset texts | task 7 curves for one of our own texts |

## Graphs for the meeting, and two checks (2026-12-20)

Notebook `src/note_books/Qwen7B/08_novelty_expressions.ipynb`, section 6 (redraws from the saved CSVs only).
- `07_auc_one_measure.png`, `08_auc_model_inputs.png`: both now use the same target, novel = at least one writer said novel.
  On that target our GloVe signal and the paper's perplexity tie at 0.60 (n-gram rarity 0.57, creativity index 0.54).
  Our lead (0.66 against 0.61) holds only for "half the writers or more". Both targets: `tables/auc_one_measure.csv`.
- `09_auc_explained.png`: how the 0.77 is counted on the 30 locked stories: 183 novel x 1,434 ordinary = 262,422 pairs,
  the novel one scored higher in 201,358 (76.7%); the same number as the area under the ROC curve.
- `10_pca_size.png`: keeping more of Qwen's vector makes the model worse (CV on the training stories only): 32 directions
  0.758-0.760, 128 0.752, 512 0.707, the whole vector 0.678-0.693. With 3,700 expressions the extra directions let the
  model fit noise in the training stories. 32 stays. `tables/novelty_model_cv_pca.csv`.
