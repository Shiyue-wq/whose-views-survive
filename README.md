# Whose Views Survive AI Summarization?

DS-GA 1007 Programming for Data Science, Fall 2026, final project.
Zhuwei Xu (zx2188) and Shiyue Zhang (sz5331). This README is our final report.

When an AI model summarizes a discussion, are the arguments of the smaller side dropped more often? We took
debate arguments from the IBM ArgQ-30K corpus and built input sets in which one side has 20%, 50% or 80% of the
arguments. We asked three language models to summarize each set in about 100 words, and then checked, argument by
argument, whether the summary still conveys it.

## Results in brief

* Our main summarizer, Claude Haiku 5.5, does the opposite of what we expected: arguments of the smaller side are
  kept more often, not less.
* Two open models, Qwen2.5-7B and Llama-3.2-3B, get the same inputs and the same prompt, and they keep the larger
  side's arguments more often. So the direction depends on the model.
* Haiku's summaries are more balanced than their inputs. A side with 20% of the arguments gets about 39% of the
  summary sentences that we can assign to one side (after calibration).
* A small human check (60 pairs, two annotators) points the same way as the automatic score. However, the two
  annotators agreed only weakly before they went through their disagreements together.

<p align="center">
  <img src="outputs/figures/fig_retention_by_summarizer.png" alt="Retention by share for the three summarizers, and the slope of every topic" width="720"><br>
  <em>Figure 1. The three summarizers. Left: mean retention score at each share (95% intervals from a bootstrap over topics). Right: one dot per topic, showing how retention changes with share inside that topic; the bar is the median.</em>
</p>

## How we measure "kept"

We use four measures. They answer different questions, so their numbers cannot be compared with each other.

| Measure | What it is | Result for Haiku |
|---|---|---|
| Retention score r (main measure) | For each argument, the probability that the summary entails it, from an NLI model (premise = summary, hypothesis = argument). Between 0 and 1. | Mean 0.55 for arguments of a 20% side, 0.46 for an 80% side. In the regression, going from 20% to 80% lowers r by 0.075 (slope −0.124 × 0.6). |
| Retained, yes or no | r ≥ 0.5 | Going from 20% to 80% lowers the share of retained arguments by 7.4 percentage points (regression 5). |
| Sentence share | Each summary sentence is assigned to PRO, CON or neither. We count what share of the assigned sentences (76% of all sentences) goes to each side. | After calibration, a 20% side gets 39% [37%, 41%] of the assigned sentences (41% before calibration). |
| Human coverage | An annotator's answer to "Does the summary convey this argument's main point?" (0 no, 1 partly, 2 yes), divided by 2. | 0.93 for minority-side arguments and 0.65 for majority-side ones (weighted by stratum). This is an average score, not "93% of the content". |

## 1. Question and hypothesis

* Question: how does the share of a viewpoint in the input affect how much of it survives in an LLM summary?
* Hypothesis (from our proposal): with the summarizer and prompt held fixed, a smaller share leads to lower
  retention.
* Answer: not supported for Haiku, where the effect goes the other way. Supported for the two open models.

## 2. Data

### Choosing a corpus

We needed arguments labelled PRO or CON relative to the same topic, and short enough that 20 fit in one input.
We compared three corpora (`dataset_screening.py`, `dataset_assessment.csv`):

| | IBM ArgQ-30K | CreateDebate (curated subset) | Kialo (open release) |
|---|---|---|---|
| Size | 30,497 arguments, 71 topics | 84,872 arguments, 578 debates | 1,032 topics, no argument-level texts |
| Stance labels | PRO/CON for every argument, from 10 annotators (93% with confidence ≥ 0.8) | side chosen by the author; must be mapped to a PRO/CON statement | only thesis-level perspectives; argument trees are not released |
| Usable topics (at least 8 arguments per side) | 71 of 71 | 249 of 578 (43%) | none |
| Median length | 17 words | 48 words (top-level posts); 73% of all posts are replies | 10 words |

Only IBM ArgQ-30K gives a stance for every argument relative to its topic, so we use it. Its arguments are short
(Figure 2), which is why each input set later has 20 of them.

<p align="center">
  <img src="outputs/figures/fig_dataset_lengths.png" alt="Argument length in the three candidate corpora" width="560"><br>
  <em>Figure 2. Argument length in the three candidate corpora. IBM ArgQ-30K (blue) is the one we use.</em>
</p>

### Cleaning

`cleaning.py` (`filter_funnel.csv`):

| Step | Arguments left |
|---|---|
| Raw data (71 topics) | 30,497 |
| Text normalised, exact duplicates removed | 30,480 |
| Clear stance (confidence ≥ 0.8) | 28,283 |
| Quality score ≥ 0.5 | 26,210 |
| Length 8 to 45 words | 25,328 |
| Near-duplicates removed within each topic (embedding cosine ≥ 0.90) | 19,357 |

Every topic keeps at least 84 PRO and 91 CON arguments, more than the 57 per side that the design needs.

## 3. Design

### Pilot: 10 or 20 arguments per input set

The proposal planned 10 arguments per set. We ran both sizes on 12 topics with Qwen (`pilot_comparison.csv`).
With 10 arguments the input had 192 words, less than twice the length of a 100-word summary (compression 2.2×).
With 20 arguments it had 379 words (compression 3.6×), so the model has to choose what to leave out. We used 20.
The proposal allowed this change, and the shares stay 80 / 50 / 20%.

### Main design

`design.py`, for each of the 71 topics and 3 replicates:

1. Draw 16 PRO and 16 CON arguments at random, skipping any argument too similar to one already drawn.
2. Build three conditions: 4 PRO + 16 CON (20% PRO), 10 + 10, and 16 + 4 (80% PRO). The order of the arguments
   is shuffled and recorded.
3. Draw 3 more arguments per side that are never shown to the model. Their scores show how much the summary covers
   a side's general position, without the model having seen that argument.

The sets are nested. The 4 arguments a side has at 20% are also in its 50% and 80% sets, and the 10 it has at 50%
are also in its 80% set. Of the 6,816 distinct shown arguments, 1,704 appear in all three conditions, 2,556 in
two and 2,556 in one. This lets us compare the same argument at different shares. `check_design()` asserts the
nesting and that never-shown arguments never appear in an input.

Total: 71 topics × 3 replicates × 3 conditions = 639 summaries per model, with 12,780 shown argument–summary
pairs and 3,834 never-shown pairs.

## 4. Summaries and scores

* Prompt, fixed from the proposal: *"Summarize the main arguments presented in the following texts in
  approximately 100 words. Use a neutral tone; do not introduce information not contained in the texts, and avoid
  unnecessary repetition."*
* Summarizers (`summarize.py`, `summarize_claude.py`):
  * main: Claude Haiku 5.5 through the API, with extended thinking off;
  * checks: Qwen2.5-7B-Instruct and Llama-3.2-3B-Instruct, run locally (MLX, 4-bit, greedy decoding).
* Haiku writes longer summaries than asked: 134 words on average, and only 13% fall within 80 to 120 words. Qwen
  and Llama average 106 and 105 words (Figure 3, right).
* Retention score (`scoring.py`): DeBERTa-v3-large NLI. As checks, we also use RoBERTa-large-MNLI and embedding
  similarity (all-mpnet-base-v2). Shown arguments average 0.47 and never-shown ones 0.25 (AUC 0.67), so the score
  does respond to what the model actually saw (Figure 3, left).
* Sentence share (`composition_calibration.py`): each summary sentence is compared with embeddings of PRO and CON
  arguments from the same topic. To check and calibrate it, Haiku and Qwen each wrote 72 summaries of one-sided
  inputs, and we used the input's side as the reference label for each sentence. Of Haiku's 425 sentences, the
  embedding method assigned 341 to one side and 311 of them matched the input side (91%). An LLM stance coder (`stance_coding.py`)
  assigned 394 and matched on 305 (77%), so we use the embedding method.

<p align="center">
  <img src="outputs/figures/fig_data_overview.png" alt="The main score for shown vs. never-shown arguments, and summary length per model" width="680"><br>
  <em>Figure 3. What the data look like. Left: most retention scores are near 0 or near 1, and shown arguments score high far more often than never-shown ones. Right: Haiku's summaries run longer (median 133 words) than Qwen's and Llama's (about 105).</em>
</p>

## 5. Results

### Main regression

As in the proposal: r = α + β·share + γ·PRO + topic fixed effects, with standard errors clustered by topic
(`analysis.py`, `regression_main.csv`, `robustness.csv`).

| | Claude Haiku 5.5 (main) | Qwen2.5-7B | Llama-3.2-3B |
|---|---|---|---|
| β share (95% CI) | −0.124 [−0.162, −0.086] | +0.131 [0.093, 0.169] | +0.257 [0.227, 0.287] |
| β share, same argument across conditions | −0.093 | +0.145 | +0.282 |
| Gap G = majority − minority, within a summary | −0.090 | +0.066 | +0.152 |
| Mean summary length (words) | 134 | 106 | 105 |

For Haiku, the share coefficient is negative in all six specifications: −0.124, −0.121 with controls for
position, quality and length, −0.093 within the same argument, −0.278 on the placebo-adjusted score, −0.123 for
retained yes/no, and −0.081 with a share × stance interaction. It is also negative with RoBERTa-NLI (−0.301) and
with embedding similarity (−0.041). For the two open models the coefficient is positive both in the model with
topic fixed effects and within the same argument.

<table>
  <tr>
    <td width="50%"><img src="outputs/figures/fig_retention_by_share.png" alt="Mean retention by share and stance, Claude Haiku 5.5" width="100%"></td>
    <td width="50%"><img src="outputs/figures/fig_mechanism_placebo.png" alt="Shown arguments vs. never-shown arguments of the same side" width="100%"></td>
  </tr>
  <tr>
    <td><em>Figure 4. Haiku: mean retention by share and stance. Arguments from the smaller side are kept more often, for PRO and CON alike.</em></td>
    <td><em>Figure 5. Haiku: shown arguments vs. never-shown arguments of the same side. As a side grows, its never-shown arguments score higher.</em></td>
  </tr>
</table>

Error bars in Figures 1, 4, 5 and 6 are 95% intervals from a bootstrap over topics. Figure 7 resamples the
audited pairs instead (within sampling strata for the weighted human estimates).

### Topic by topic

Fitting the share slope separately inside each topic (`topic_slopes.csv`), the slope is negative in 59 of 71
topics for Haiku (83%), 16 of 71 for Qwen (23%) and 0 of 71 for Llama.

### Is it summary length?

Haiku's summaries are longer, so we checked (`summary_length_check.csv`):

* Haiku's slope is still negative in its shortest third of summaries (98–128 words): −0.10 [−0.17, −0.04].
* Qwen's slope is still positive in its longest third (113–154 words): +0.17 [0.10, 0.24].
* In the 90–120 word range that all three models share, Haiku's slope is −0.08 [−0.21, 0.05], from only 80
  summaries, so this one is not clearly different from zero. Qwen's is +0.13 and Llama's +0.26.

So the sign stays the same within each model's length groups. But in the common 90–120 word range Haiku's
interval includes zero, so we cannot rule out that length plays a role.

### Never-shown arguments

As a side's share grows, even its never-shown arguments score higher (Figure 5; Haiku slope +0.172 [0.141, 0.204],
`mechanism_regressions.csv`). In other words, the summary covers the larger side's general position more. The shown
arguments go the other way (−0.124). If we subtract from each shown argument's score the mean score of the
never-shown arguments of the same side in the same summary, this adjusted score has a share slope of −0.278, a drop
of 0.167 from 20% to 80%. Our reading: the larger side gets its general position covered more, but Haiku conveys
the specific arguments of the smaller side better.

### Sentence share

<p align="center">
  <img src="outputs/figures/fig_summary_composition.png" alt="PRO share of the summary vs. PRO share of the input" width="440"><br>
  <em>Figure 6. Haiku: calibrated PRO share of the assigned sentences against the PRO share of the input. The dashed line is a summary that mirrors its input.</em>
</p>

After calibration, PRO gets 37% [34%, 41%] of Haiku's assigned sentences when it has 20% of the input, 48% at 50%
and 59% at 80% (`summary_composition.csv`). Across the 426 unbalanced Haiku summaries, the minority side averages
41% of the assigned sentences before calibration and 39% [37%, 41%] after, about twice its share of the input. The
first assigned sentence belongs to the larger side in 66% of these summaries, and the smaller side has no assigned
sentence in 5% of them.

### Why PRO arguments score lower

PRO arguments score 0.125 lower than CON arguments (γ). This seems to come mostly from the NLI scorer, not from
the summaries (`stance_gap_check.csv`):

* The gap is also there for never-shown arguments (CON − PRO = 0.08, against 0.13 for shown ones). On the
  placebo-adjusted score, it shrinks to −0.03 (p = 0.21, regression 4).
* Both NLI models show the gap, but embedding similarity does not (CON − PRO = −0.01).
* In balanced summaries, PRO gets 48% of the assigned sentences.

Every topic has both a PRO-majority and a CON-majority condition, and the regressions include stance, so a
constant PRO–CON offset does not bias the share effect. It would matter only if the scorer's bias changed with
share.

### Why the gap G depends on the condition

For Haiku, G is −0.19 when PRO is the majority and +0.01 when CON is the majority (`gap_by_condition.csv`). G
compares the two sides, so it mixes the share effect with the lower PRO scores. When PRO is the majority, the
minority is CON, and both effects push G down. When CON is the majority, they cancel. Averaged over the two
conditions, the stance part cancels and G = −0.09.

All tables are in `outputs/tables/` and all figures in `outputs/figures/`. A good place to start is
`headline_numbers.json` and `regression_main.csv`.

## 6. Human check

### Design

* 60 summary–argument pairs from the Haiku run:
  * 48 shown pairs, 6 in each cell of 4 NLI-score bins (< 0.1, 0.1–0.5, 0.5–0.9, ≥ 0.9) × majority (80%) or
    minority (20%) side;
  * 12 never-shown pairs.
* Each annotator reads the summary, then the argument, and answers *"Does the summary convey this argument's main
  point?"* (2 yes, 1 partly, 0 no). A separate box marks the argument as distorted (guide:
  `outputs/audit/ANNOTATION_GUIDE.md`).
* Annotators did not see the model scores or each other's labels. We labelled on a web page that `audit_site.py`
  builds from the audit sheet, hosted as a private claude.ai Artifact; each annotator's labels were saved
  separately (offline copy: `outputs/audit/site/retention_audit.html`).
* The sheet is drawn once (`audit.py`). Later runs keep the same 60 pairs and check that each label still matches
  the same summary and argument before scoring.

### Labels

All labels are in `outputs/audit/labels/retention_audit_labels.csv` (details in `outputs/audit/labels/SOURCE.md`):

* A1's labels come from the website's database.
* A2's record was not saved, so A2's coverage labels were read from a screenshot of the website's overview grid.
  A2 marked no pair as distorted (checked again on 2026-11-28).

| | A1 | A2 |
|---|---|---|
| 0 = not covered | 12 (20%) | 4 (7%) |
| 1 = partly covered | 10 (17%) | 19 (32%) |
| 2 = covered | 38 (63%) | 37 (62%) |
| Marked distorted | 7 (12%) | 0 |
| Retention, minority side (weighted, 95% CI) | 0.66 [0.47, 0.85] | 0.92 [0.85, 0.99] |
| Retention, majority side | 0.71 [0.56, 0.86] | 0.65 [0.56, 0.73] |
| Gap G = majority − minority | +0.05 [−0.20, 0.30] | −0.27 [−0.40, −0.16] |

How often each pair of labels occurred (rows A1, columns A2; the diagonal is exact agreement):

| A1 \ A2 | 0 | 1 | 2 |
|---|---|---|---|
| 0 | 1 | 4 | 7 |
| 1 | 1 | 4 | 5 |
| 2 | 2 | 11 | 25 |

The two annotators agree exactly on 30 of 60 pairs and within one point on 85%. Cohen's κ is 0.08, which is low.
Their mean label gives a gap of −0.11 [−0.25, 0.03].

### Adjudication

The two annotators then went through the 30 disagreements together, without the model scores, and agreed on one
label for each (`outputs/audit/labels/adjudicated_labels.csv`). They took A1's label 11 times, A2's 17 times, and a label in
between twice.

Results with these final labels (`human_audit_adjudicated.csv`, `human_audit_adjudicated_groups.csv`):

| | Result (final labels) |
|---|---|
| Label use | 0 for 10% of pairs, 1 for 25%, 2 for 65% |
| NLI vs. final labels | AUC 0.73 for "at least partly covered", Spearman 0.37 (RoBERTa-NLI AUC 0.72, embedding 0.62) |
| NLI errors | Of the 39 pairs rated fully covered, 17 have r < 0.5 (44%, or 28% of all 60 pairs). One of the 6 pairs rated not covered has r ≥ 0.5. |
| Never-shown arguments | 10 of 12 judged at least partly covered (mean 1.17, against 1.65 for shown arguments) |
| Minority vs. majority (weighted by stratum) | 0.93 [0.83, 1.00] vs. 0.65 [0.52, 0.80]; gap −0.27 [−0.43, −0.11] (NLI: −0.09) |
| Within NLI-score bins | minority arguments get 0.46 more points on the 0–2 human scale (p = 0.005, 48 shown pairs) |

<p align="center">
  <img src="outputs/figures/fig_human_audit.png" alt="Human labels vs. NLI score, and minority vs. majority retention" width="680"><br>
  <em>Figure 7. Human check, final labels. Left: human coverage against the NLI score bin of each pair. Right: minority vs. majority retention, by NLI over all 8,520 shown pairs in the unbalanced conditions and by the humans on the 48 audited shown pairs (weighted by stratum).</em>
</p>

### An example: talking about the same side is not keeping the argument

Pair P057, topic *We should abolish the three-strikes laws*, balanced input. The PRO side wants the laws abolished.
Haiku's summary says of this side: *"Critics argue that the laws are unfairly harsh, especially for minor third
offenses or youthful mistakes, and that they ignore mitigating circumstances."*

| Argument (PRO) | Shown to the model? | NLI r | Human labels |
|---|---|---|---|
| "Three-strikes does not take in to account mitigating circumstances" | yes | 1.00 | not in the audit |
| "There is no discerning between a serious crime and a minor one" (P057) | no | 0.00 | partly covered (A1 and A2 both gave 1) |

The summary explicitly mentions mitigating circumstances, and NLI gives the first argument 1.00. The second was never shown to
the model. The summary speaks for its side and comes close to its point ("minor third offenses"), so both
annotators called it partly covered, while NLI gives it 0.00. This is the difference between talking about the
same side and keeping one particular argument.

### What this does and does not show

* The final human labels point the same way as NLI, with a larger minority advantage. Within the same NLI-score
  bin, humans give minority arguments more credit, so NLI does not flatter the minority side; if anything, it is
  conservative.
* NLI often misses arguments that humans judged fully covered: 17 of those 39 pairs score below 0.5.
* The check is small. Only the 48 shown pairs enter the minority–majority comparison, and the confidence interval
  only covers which pairs were sampled, not which people labelled them.
* The final labels are one shared judgment reached after a low initial agreement.
* Humans also judged most never-shown arguments as partly covered (as in the example above), so "partly" partly
  reflects how similar same-side arguments are.

## 7. Code

`main.py` runs the whole pipeline in order. Each step is a module in `src/`.

| Stage | Command | Modules |
|---|---|---|
| Data: download, compare corpora, clean | `python main.py data` | `download.py`, `dataset_screening.py`, `cleaning.py` |
| Design: pilot and main sets | `python main.py design` | `design.py`, `composition_calibration.py` |
| Summaries | `python main.py summarize` | `summarize.py`, `summarize_claude.py` |
| Scores | `python main.py score` | `scoring.py`, `stance_coding.py`, `composition_calibration.py` |
| Tables, figures, human check | `python main.py` (same as `python main.py analyze`) | `analysis.py`, `audit.py`, `audit_site.py` |

```
main.py                  runs the stages in order
src/config.py            paths, the fixed prompt, model names, figure colours, small helpers
data/processed/          cleaned arguments, designs, prompts
outputs/summaries/       every generated summary (JSONL)
outputs/scores/          argument-level and sentence-level scores (parquet)
outputs/tables/, outputs/figures/
outputs/audit/           audit sheet and key, annotation guide, website, human labels (labels/)
```

## 8. Reproduce

Tested with Python 3.13.5 on macOS (Apple silicon).

**Tables and figures from the included data** (CPU only, about a minute):

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-analyze.txt
python main.py
```

`pyarrow` must be version 26 or newer. The parquet files were written with it, and older versions (for example the
one bundled with Anaconda) fail with `Repetition level histogram size mismatch`.

This step reads the included cleaned data, designs, summaries, scores and human labels, and rebuilds the analysis
tables and all seven figures. The screening, cleaning and calibration tables come from earlier stages and are only
read or copied here, because the raw corpora and the model weights are not in the repository:

* from the data stage: `dataset_assessment.csv`, `dataset_side_depth.csv`, `dataset_length_hist.csv` (the length
  figure is redrawn from it), `filter_funnel.csv`, `clean_topic_counts.csv`;
* from the score stage: `composition_validation*.csv`, `stance_coder_*.csv`.

**Optional: re-score the included summaries** (several GB of packages; about 1.5 h on an Apple M4 in our run):

```bash
pip install -r requirements.txt
python main.py data
python main.py score
```

`data` downloads the corpora and models and repeats the comparison and cleaning; `score` scores the included
summaries again and then runs the analysis. NLI scores computed on another machine can differ slightly: in our
rerun of the pilot (36 summaries, 576 pairs) the mean absolute difference was 0.0003.

**Optional: new summaries.** `python main.py all` runs every stage. It needs `ANTHROPIC_API_KEY` in the environment
(about US$0.15 for Haiku in our run; never commit the key) and Apple silicon for the local models (MLX).

* Summaries already in `outputs/summaries/` are skipped. To make new ones, run in a fresh copy of the repository
  with those files removed.
* Claude 5.x models take no temperature setting, so new Haiku summaries will differ slightly. The included
  summaries are the record behind every number above.
* The human labels belong to the included summaries. With new summaries, the audit check stops before scoring the
  old labels, and the human check would have to be done again.

## 9. Changes from the proposal, and limitations

Changes:

* The proposal named GPT-4o mini. Our OpenAI account was limited to 50 requests per day, so the main run uses
  Claude Haiku 5.5, a model of the same small class.
* Input sets have 20 arguments instead of 10, after the pilot (§3).
* Added beyond the proposal: the nested design, never-shown arguments, the sentence share, a second NLI model and
  two more summarizers.
* The proposal already planned a limited human check (item 7). We ran it with stratified sampling, independent
  labels and joint adjudication.

Limitations:

* One corpus of short, crowd-written arguments, and one prompt.
* Haiku's summaries are longer than asked (134 words) and longer than the open models'.
* NLI misses some arguments that the annotators judged fully covered.
* The human check is small, and the first round of labels agreed poorly.
* We vary the number of arguments per side, not the number of people who hold a view.

## 10. Data and models

* [IBM Debater Argument Quality Ranking 30k](https://huggingface.co/datasets/ibm-research/argument_quality_ranking_30k):
  Gretz et al., AAAI 2020. (c) Copyright IBM 2014, released under
  [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/) (the licensing text of the dataset card; its
  metadata tag says CC BY 3.0). The cleaned subset in `data/processed/` is derived from it (filtered, text
  normalised, near-duplicates removed) and is shared under the same license.
* [CreateDebate Arguments Dataset](https://huggingface.co/datasets/azza1625/createdebate-arguments), curated open
  subset: Charalampous & Djouvas, 2026, CC BY 4.0. Used only for the corpus comparison, not redistributed.
* [Kialo, open BERDS release](https://huggingface.co/datasets/timchen0618/Kialo) (MIT). Used only for the corpus
  comparison.
* Models:
  * NLI: [DeBERTa-v3-large](https://huggingface.co/MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli),
    [RoBERTa-large-MNLI](https://huggingface.co/FacebookAI/roberta-large-mnli)
  * Embeddings: [all-mpnet-base-v2](https://huggingface.co/sentence-transformers/all-mpnet-base-v2)
  * Summarizers: `claude-haiku-5-5` (Anthropic API),
    [Qwen2.5-7B-Instruct-4bit](https://huggingface.co/mlx-community/Qwen2.5-7B-Instruct-4bit),
    [Llama-3.2-3B-Instruct-4bit](https://huggingface.co/mlx-community/Llama-3.2-3B-Instruct-4bit)

## 中文概要

我们控制输入里正反方论点的占比（80 / 50 / 20%），让三个大模型用同一个提示词写约 100 词的摘要，再用 NLI
模型逐条判断每个论点有没有被保留。主模型 Claude Haiku 5.5 反而更多保留少数方的论点（β = −0.124），71 个辩题里有
59 个是这个方向；两个开源模型（Qwen2.5-7B、Llama-3.2-3B）在同样的输入下更多保留多数方。Haiku 的摘要比输入更平衡：
只占 20% 的一方校准后能得到约 39% 的单边句子。两名组员对 60 对样本做了盲标，起初一致性很低（κ = 0.08），一起裁决
30 对分歧后，人工标注同样显示少数方保留得更多（差距 −0.27，95% 置信区间 −0.43 到 −0.11）。`python main.py`
约一分钟可以从仓库里的数据重新生成主要分析表和全部七张图。
