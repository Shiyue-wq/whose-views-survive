# Whose Views Survive AI Summarization?

**Viewpoint prevalence and argument retention in LLM-generated summaries.** DS-GA 1007 (NYU) final project by
Zhuwei Xu (zx2188) and Shiyue Zhang (sz5331).

When an AI summarizer condenses a discussion, does a viewpoint held by fewer contributors lose its arguments? We
vary the share of PRO and CON arguments shown to a summarizer (80 / 50 / 20 %). We then measure, argument by
argument, whether each one survives in the summary, using a natural-language-inference (NLI) model.

> **中文概要**：我们控制输入中正反方论点的占比（80/50/20%），用固定提示词让大模型写约100词的摘要，再用NLI模型逐条判断每个论点是否被保留。
> 主摘要模型 Claude Haiku 5.5 反而更多保留**少数**立场的论点（β = −0.124）；同样的数据和提示词下，两个开源模型（Qwen2.5‑7B、Llama‑3.2‑3B）则更多保留**多数**立场的论点。
> 这一方向在 83% 的辩题里成立，也不是摘要长短造成的。
> 安慰剂论点显示，所有模型都给多数方更多篇幅；Haiku 的不同在于更忠实地保留少数方的具体论点，整体呈“平衡化”倾向：输入占20%的一方约得到39%的单边句子。
> 两名组员对60对样本做了盲标：两人一致性很低（κ = 0.08）。两人一起裁决30对分歧后，按设计加权的人工标注同样显示少数方保留得更多（差距 −0.27，置信区间 −0.43 到 −0.11，NLI 为 −0.09）。
> 本仓库包含全部代码、处理后的数据、模型输出和人工标注，`python main.py` 约一分钟复现全部表格和图。

---

## 1. Research question and hypothesis

* **RQ:** How does the relative prevalence of a viewpoint in the input affect its retention in LLM summaries?
* **H (proposal):** Holding summarizer and prompt fixed, lower input share leads to lower semantic retention.

## 2. Project outline

| Stage | Script | What happens | Key numbers / decisions |
|---|---|---|---|
| **1. Data screening** | `download.py`, `dataset_screening.py` | Download the three candidate corpora and score them on stance segmentation, text length, text quality and compression feasibility | Only **IBM ArgQ-30K** labels every argument PRO/CON relative to its topic (10 raters; 93% with confidence ≥ 0.8; 71/71 topics usable). CreateDebate: 249/578 debates usable, 73% replies. Kialo (open release): no argument-level claims. |
| **2. Cleaning** | `cleaning.py` | Normalise text; drop exact duplicates; stance confidence ≥ 0.8; quality ≥ 0.5; 8–45 words; near-duplicates (embedding cosine ≥ 0.90) | 30,497 → **19,357** arguments; all 71 topics kept (≥ 84 PRO / ≥ 91 CON per topic) |
| **3. Pilot** | `design.py`, `summarize.py`, `analysis.py` (`pilot`) | Compare 10 vs. 20 arguments per input set on 12 topics | 20 arguments: compression 3.6× (vs. 2.2×), so the frozen design is 16/4, 10/10 and 4/16 |
| **4. Design** | `design.py` | Per topic and replicate, draw a diverse pool of 16 PRO + 16 CON. Conditions take **nested** prefixes, so the same argument appears at 20%, 50% and 80% share. Order is shuffled and recorded. 3 never-shown **placebo** arguments per side. | 71 topics × 3 replicates × 3 conditions = **639 summaries**, 12,780 argument–summary pairs + 3,834 placebo pairs |
| **5. Summarization** | `summarize.py`, `summarize_claude.py` | Frozen proposal prompt (“Summarize the main arguments … in approximately 100 words …”) | Main: **Claude Haiku 5.5** (API, thinking off). Checks: **Qwen2.5-7B-Instruct**, **Llama-3.2-3B-Instruct** (local, MLX 4-bit, greedy). |
| **6. Scoring** | `scoring.py` | r = P(entailment \| premise = summary, hypothesis = argument) with DeBERTa-v3-large NLI. Checks: RoBERTa-large-MNLI and embedding coverage. Placebo-adjusted r. | Validity: shown 0.47 vs. placebo 0.25 (AUC 0.67) |
| **7. Viewpoint composition** | `stance_coding.py`, `composition_calibration.py` | Which side each summary sentence conveys: balanced-pool embedding attribution (and an LLM stance coder), **calibrated on 72 one-sided summaries** whose answer is known | Embedding attribution 91% accurate on Haiku's calibration sentences (LLM coder 77%; earlier coder prompts at 66% and 80% dropped) |
| **8. Analysis** | `analysis.py` | Proposal regression r = α + β·Share + γ·Stance + topic FE (SE clustered by topic). Extensions: argument FE, controls, placebo-adjusted outcome, binary retention, interaction, gap G, visibility, position, heterogeneity, robustness. | see §3 |
| **9. Human audit** | `audit.py`, `audit_site.py` | Blind, stratified 60-pair audit sheet plus an annotation website. Two annotators label every pair; agreement, NLI validity and a design-weighted minority/majority gap are computed from the labels. | κ = 0.08; after adjudication: NLI AUC 0.72, human gap −0.27 [−0.43, −0.11] (§6) |

## 3. Key findings

| | Claude Haiku 5.5 (main) | Qwen2.5-7B | Llama-3.2-3B |
|---|---|---|---|
| β Share (topic FE, 95% CI) | **−0.124** [−0.162, −0.086] | +0.131 [0.093, 0.169] | +0.257 [0.227, 0.287] |
| β Share within the same argument | −0.093 | +0.145 | +0.282 |
| Gap G = R_majority − R_minority | −0.090 | +0.066 | +0.152 |
| Mean summary length (words) | 134 | 106 | 105 |

![Retention by viewpoint share for the three summarizers, and the share slope of every topic](outputs/figures/fig_retention_by_summarizer.png)

1. **For Claude Haiku 5.5 the hypothesis is not supported: minority arguments survive more often.** Moving a side
   from 20% to 80% of the input lowers its arguments' retention by 7.5 points. All six specifications agree, as do
   every alternative metric (RoBERTa-NLI, embedding, placebo-adjusted).
2. **The direction depends on the summarizer.** With identical inputs, prompt and scorer, both open models keep
   majority arguments more often.
   * **It holds topic by topic:** fitting the share slope within each of the 71 topics, the slope is negative in
     83% of topics for Haiku, 23% for Qwen and 0% for Llama (`topic_slopes.csv`).
   * **It is not a length effect:** Haiku's summaries are longer, but its slope is negative even in its shortest
     third of summaries (98–128 words: −0.10 [−0.17, −0.04]), and Qwen's is positive even in its longest third
     (113–154 words: +0.17). In the 90–120 word range that all three share, Haiku is −0.08 [−0.21, 0.05]
     (only 80 summaries), Qwen +0.13 and Llama +0.26 (`summary_length_check.csv`).
3. **Mechanism:** never-shown same-side arguments always score higher as share rises (Haiku β = +0.172), so the
   majority side gets more text. Haiku keeps the specific minority arguments far more faithfully (claim-specific
   part −0.278).
4. **Viewpoint level:** a 20% side gets **39%** [37–41%] of Haiku's one-sided summary sentences after calibration
   (Qwen 32%). That is strong balancing toward both sides. The majority side still comes first in 66% of
   unbalanced summaries.
5. **Human audit (60 pairs, two annotators):** the two annotators agree poorly (κ = 0.08), so they adjudicated
   their 30 disagreements together. With the final labels, weighted by stratum, minority arguments keep 0.93 of
   their content and majority arguments 0.65 (gap −0.27, 95% CI −0.43 to −0.11; NLI −0.09): the same direction as
   NLI, and humans credit minority arguments even more at a given NLI score. The low initial agreement keeps this
   check modest (§6).
6. **Sociological reading:** visibility has several yardsticks (proportional room, equal room, fidelity to
   specific arguments) that can disagree. Choosing a summarizer is itself a choice about whose views are amplified,
   and a both-sides default can create false balance.

**Why PRO arguments score lower (γ = −0.125).** The gap mostly comes from the NLI scorer, not from the summaries:

* it is also there for arguments the summarizer never saw (CON − PRO = 0.08 for never-shown vs. 0.13 for shown
  arguments), and with the placebo-adjusted outcome it shrinks to −0.03 (p = 0.21, regression (4));
* both NLI models show it, but embedding similarity does not (CON − PRO = −0.01) (`stance_gap_check.csv`);
* balanced Haiku summaries give the PRO side 48% of their one-sided sentences after calibration.

Every topic has a PRO-majority and a CON-majority condition, and the regressions control for stance, so this gap
does not bias the share effect.

**Why the gap G differs between the two conditions.** G is −0.19 when PRO is the majority but +0.01 when CON is
the majority (`gap_by_condition.csv`). G compares the two sides, so it mixes the share effect with the scorer's
lower scores for PRO: when PRO is the majority, the minority is CON and both push G down; when CON is the
majority, the two cancel. Averaged over the two conditions the stance part cancels, leaving G = −0.09.

All numbers are in `outputs/tables/` (start with `headline_numbers.json`, `regression_main.csv`, `robustness.csv`,
`mechanism_regressions.csv`, `summary_composition.csv`). Figures are in `outputs/figures/`.

### Figures

| | |
|---|---|
| ![Mean retention by viewpoint share and stance (Claude Haiku 5.5)](outputs/figures/fig_retention_by_share.png) | ![Shown arguments vs. never-shown arguments of the same side](outputs/figures/fig_mechanism_placebo.png) |
| **Retention by share and stance (Haiku).** Arguments from the smaller side are kept more often, for PRO and CON alike. | **Mechanism.** Never-shown same-side arguments score higher as their side grows, so the majority gets more text; the shown minority arguments are still kept best. |
| ![PRO share of the summary vs. PRO share of the input](outputs/figures/fig_summary_composition.png) | ![Argument length in the three candidate corpora](outputs/figures/fig_dataset_lengths.png) |
| **Composition.** Summaries are more balanced than their input: a 20% side gets about 39% of the one-sided sentences. | **Data screening.** IBM arguments are short (median 17 words), so each input set has 20 arguments. |
| ![What the data look like: the main score for shown vs. never-shown arguments, and summary length per model](outputs/figures/fig_data_overview.png) | ![Human labels vs. NLI score, and minority vs. majority retention](outputs/figures/fig_human_audit.png) |
| **The data.** NLI scores are mostly near 0 or near 1; shown arguments score high far more often than never-shown ones. Haiku's summaries run longer (median 133 words) than Qwen's and Llama's (about 105). | **Human audit (§6).** Final (adjudicated) labels of 60 pairs: humans also see minority arguments kept more often. Initial agreement was low. |

## 4. Repository layout

```
main.py                          runs the whole pipeline in order (the only entry point)
src/
  common.py                      paths, frozen prompt, model ids, shared helpers
  download.py                    corpora + model weights
  dataset_screening.py           candidate-corpus screening
  cleaning.py                    cleaning funnel, embeddings (embed_only() keeps the released set)
  design.py                      nested sampling design, placebos, prompts
  summarize.py                   summarization (Claude API / local MLX backends, resumable)
  summarize_claude.py            Claude backend
  scoring.py                     NLI + embedding scoring
  stance_coding.py               LLM stance coder (validated on gold labels)
  composition_calibration.py     one-sided calibration, balanced-pool attribution
  analysis.py                    regressions, bootstrap CIs, figures
  audit.py                       blind audit sheet, error analysis, label scoring (kappa)
  audit_site.py                  annotation website
data/processed/                  cleaned arguments, designs, prompts
outputs/summaries/               every generated summary (JSONL)
outputs/scores/                  argument-level and sentence-level scores (parquet)
outputs/tables/, outputs/figures/
outputs/audit/                   audit sheet + key, annotation guide, website HTML, human labels (labels/),
                                 consensus with scores, disagreements for adjudication
```

## 5. Reproduce

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-analyze.txt     # enough for `python main.py` (analyze)
pip install -r requirements.txt             # everything, including torch and the summarizers (several GB)
```

`pyarrow` must be version 26 or newer: the included parquet files were written with it, and older versions
(for example the one bundled with Anaconda) fail with `Repetition level histogram size mismatch`.

| Level | Command | Needs | Time |
|---|---|---|---|
| Tables and figures from the included outputs | `python main.py` | CPU only | about a minute |
| Re-score the included summaries | `python main.py data` then `python main.py score` | GPU or Apple MPS (downloads NLI/embedding models) | ~1.5 h on an Apple M4 |
| Everything from scratch | `python main.py all` | `ANTHROPIC_API_KEY` (≈ US$0.15 for Haiku), Apple silicon for the local models | ~4 h |

Notes:

* `python main.py data`, `design`, `summarize`, `score` or `analyze` runs one stage; `python main.py -h` lists them.
* Claude 5.x models accept no temperature setting, so regenerated Haiku summaries will differ slightly. The
  released summaries are the record that every number comes from.
* Local summarizers run through MLX, which needs Apple silicon. Other platforms can reuse the included summaries
  or add a backend in `summarize.py`.
* The API key is read from the environment (`ANTHROPIC_API_KEY`). Never commit it.

## 6. Human verification

**Design.** 60 summary–argument pairs from the Haiku run. They were stratified into four NLI-score bins
(< 0.1, 0.1–0.5, 0.5–0.9, ≥ 0.9) × majority (80%) / minority (20%) side, with 6 pairs per cell, plus 12
never-shown placebo arguments. Each annotator reads the summary, then the argument, and answers *“Does the summary
convey this argument's main point?”* (2 yes / 1 partly / 0 no), with a separate `distorted` flag (guide:
`outputs/audit/ANNOTATION_GUIDE.md`). This is the same direction as the NLI score (premise = summary,
hypothesis = argument). Labelling was blind to the model scores and to each other.

**Labels.** `outputs/audit/labels/retention_audit_labels.csv` (A1 from the website's database; A2's coverage labels
read from a screenshot of the site, since that record was not saved; see `labels/SOURCE.md`).

| | Result |
|---|---|
| Agreement between annotators | exact 50%, within one point 85%; Cohen's κ = 0.08 (quadratic-weighted 0.09) |
| Label use | A1 gave 0 to 20% of pairs, A2 to 7%; shown arguments judged at least partly covered: A1 83%, A2 96% |
| NLI vs. consensus | AUC 0.82 for “at least partly covered” (only 6 of 60 pairs were not); Spearman 0.27 |
| | RoBERTa-NLI AUC 0.73, embedding similarity AUC 0.61 |
| NLI errors | NLI never scored retained (r ≥ 0.5) a pair that both annotators called uncovered |
| | 32% of pairs have r < 0.5 although humans judged them clearly covered: NLI is conservative and misses paraphrases |
| Placebos | humans judged 10 of 12 never-shown arguments at least partly covered (mean 1.17 vs. 1.57 for shown), so the human “partly” is lenient toward same-side arguments |
| Minority vs. majority (design-weighted) | human retention 0.79 (minority) vs. 0.68 (majority), gap −0.11 [−0.25, 0.03]; NLI over all 8,520 pairs: gap −0.09 |
| | by annotator: A1 +0.05 [−0.20, 0.30], A2 −0.27 [−0.40, −0.16] |
| Measurement bias by side | given the NLI-score bin, humans rate minority arguments +0.23 points higher (p = 0.09) |

**The two annotators side by side** (labels: `outputs/audit/labels/retention_audit_labels.csv`, 60 pairs each):

| | A1 | A2 |
|---|---|---|
| Source | website database (`covered`, `distorted`, notes) | read from a screenshot of the site (`covered`; `distorted` recorded as 0, see below) |
| 0 = not covered | 12 (20%) | 4 (7%) |
| 1 = partly covered | 10 (17%) | 19 (32%) |
| 2 = covered | 38 (63%) | 37 (62%) |
| Marked distorted | 7 (12%) | 0 (approximate: A2 recalls flagging at most one pair, not which) |
| Retention, minority side (weighted, 95% CI) | 0.66 [0.47, 0.85] | 0.92 [0.85, 0.99] |
| Retention, majority side | 0.71 [0.56, 0.86] | 0.65 [0.56, 0.73] |
| Gap G = majority − minority | +0.05 [−0.20, 0.30] | −0.27 [−0.40, −0.16] |

How often each pair of labels occurred (rows A1, columns A2; the diagonal is exact agreement, 30 of 60 pairs):

| A1 \ A2 | 0 | 1 | 2 |
|---|---|---|---|
| **0** | 1 | 4 | 7 |
| **1** | 1 | 4 | 5 |
| **2** | 2 | 11 | 25 |

**Reading.** The consensus agrees with NLI on direction and size, and the NLI score is not flattering the minority
side; if anything, humans see a larger minority advantage. But the agreement is too low to treat the human labels as
a gold standard. Six of the 30 disagreements are pairs that A1 scored 0 and flagged *distorted* while A2 scored 1
or 2. In several of them the summary contains a close paraphrase of the argument (e.g. P002, P051), so the two
annotators probably applied `covered` and `distorted` differently there. The two annotators then adjudicated these
disagreements together (below).

**After adjudication.** The annotators went through the 30 disagreements together, without the model scores, and
agreed on one label for each (11 times A1's label, 17 times A2's, twice in between; `labels/adjudicated_labels.csv`).
With these final labels (`human_audit_adjudicated.csv`, `human_audit_adjudicated_groups.csv`):

| | Result (final labels) |
|---|---|
| Label use | 0 for 10% of pairs, 1 for 25%, 2 for 65% |
| NLI vs. final labels | AUC 0.72 for “at least partly covered”, Spearman 0.37 (RoBERTa-NLI AUC 0.72, embedding 0.62) |
| NLI errors | NLI calls 2% of pairs retained that humans call not covered; it misses 28% that humans call clearly covered |
| Placebos | 83% of never-shown arguments judged at least partly covered (mean 1.17 vs. 1.65 for shown) |
| Minority vs. majority (design-weighted) | 0.93 [0.83, 1.00] vs. 0.65 [0.52, 0.80]; gap −0.27 [−0.43, −0.11] (NLI: −0.09) |
| Measurement bias by side | given the NLI-score bin, humans rate minority arguments +0.46 points higher (p = 0.005) |

So the final human labels point the same way as NLI, with a larger minority advantage that is now clear of zero,
and at a given NLI score humans credit minority arguments more: NLI is, if anything, conservative for the minority
side. The low agreement before adjudication remains a limitation.

Files:

* `outputs/tables/human_audit_agreement.csv`: every statistic above
* `human_audit_groups.csv`: weighted estimates with stratified-bootstrap CIs
* `human_audit_by_stratum.csv`, `human_audit_confusion.csv`, `human_audit_regression.csv`
* `outputs/audit/audit_consensus_with_scores.csv`
* `outputs/figures/fig_human_audit.png`

Website and rerun:

* The annotation website (https://claude.ai/artifact/Wb7M4x7tPzgqW232yV3goD, private, shared with annotators as
  *Contributor*) and its offline copy `outputs/audit/site/retention_audit.html` can label more pairs or more annotators.
* `python main.py` rescores whatever is in the labels file (`python main.py analyze --labels <file>` for another one).

## 7. Deviations from the proposal and limitations

* The proposal named GPT-4o mini. The project's OpenAI account was limited to 50 requests per day, so the main run
  uses **Claude Haiku 5.5**, the same small-model class.
* The set size moved from 10 to 20 arguments after the pilot, keeping the 80/50/20 shares (the proposal allowed it).
* Extensions beyond the proposal:
  * nested design with argument fixed effects
  * placebo arguments
  * calibrated viewpoint composition
  * second NLI model and two additional summarizers
* Limitations:
  * one corpus of short crowd-sourced arguments
  * Haiku writes longer summaries (134 vs. ~105 words)
  * the human audit is small (60 pairs) and its two annotators agree poorly (κ = 0.08); one annotator's
    `distorted` labels were lost, and disagreements are not yet adjudicated

## 8. Data and models

* IBM Debater® Argument Quality Ranking 30k: Gretz et al., AAAI 2020, CC BY 3.0
  (`ibm-research/argument_quality_ranking_30k`). The cleaned subset in `data/processed/` keeps this attribution.
* CreateDebate Arguments Dataset, curated open subset: Charalampous & Djouvas, 2026, CC BY 4.0. Used for screening
  only, not redistributed.
* Kialo, open BERDS release (MIT). Used for screening only.
* Models:
  * NLI: `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli`, `FacebookAI/roberta-large-mnli`
  * Embeddings: `sentence-transformers/all-mpnet-base-v2`
  * Summarizers: `claude-haiku-5-5`, `mlx-community/Qwen2.5-7B-Instruct-4bit`, `mlx-community/Llama-3.2-3B-Instruct-4bit`
