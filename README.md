# Whose Views Survive AI Summarization?

**Viewpoint prevalence and argument retention in LLM-generated summaries.** DS-GA 1007 (NYU) final project by
Zhuwei Xu and Shiyue Zhang.

When an AI summarizer condenses a discussion, does a viewpoint held by fewer contributors lose its arguments? We
vary the share of PRO and CON arguments shown to a summarizer (80 / 50 / 20 %). We then measure, argument by
argument, whether each one survives in the summary, using a natural-language-inference (NLI) model.

> **中文概要**：我们控制输入中正反方论点的占比（80/50/20%），用固定提示词让大模型写约100词的摘要，再用NLI模型逐条判断每个论点是否被保留。
> 主摘要模型 Claude Haiku 5.5 反而更多保留**少数**立场的论点（β = −0.124）；同样的数据和提示词下，两个开源模型（Qwen2.5‑7B、Llama‑3.2‑3B）则更多保留**多数**立场的论点。
> 安慰剂论点显示，所有模型都给多数方更多篇幅；Haiku 的不同在于更忠实地保留少数方的具体论点，整体呈“平衡化”倾向：输入占20%的一方约得到39%的单边句子。
> 本仓库包含全部代码、处理后的数据和模型输出，`bash reproduce.sh analyze` 可在几分钟内复现全部表格和图。

---

## 1. Research question and hypothesis

* **RQ:** How does the relative prevalence of a viewpoint in the input affect its retention in LLM summaries?
* **H (proposal):** Holding summarizer and prompt fixed, lower input share leads to lower semantic retention.

## 2. Project outline

| Stage | Script | What happens | Key numbers / decisions |
|---|---|---|---|
| **1. Data screening** | `01_download.py`, `02_dataset_assessment.py` | Download the three candidate corpora and score them on stance segmentation, text length, text quality and compression feasibility | Only **IBM ArgQ-30K** labels every argument PRO/CON relative to its topic (10 raters; 93% with confidence ≥ 0.8; 71/71 topics usable). CreateDebate: 249/578 debates usable, 73% replies. Kialo (open release): no argument-level claims. |
| **2. Cleaning** | `03_clean_filter.py` | Normalise text; drop exact duplicates; stance confidence ≥ 0.8; quality ≥ 0.5; 8–45 words; near-duplicates (embedding cosine ≥ 0.90) | 30,497 → **19,357** arguments; all 71 topics kept (≥ 84 PRO / ≥ 91 CON per topic) |
| **3. Pilot** | `04_build_experiment.py`, `05_summarize.py`, `07_analysis.py --pilot` | Compare 10 vs. 20 arguments per input set on 12 topics | 20 arguments: compression 3.6× (vs. 2.2×), so the frozen design is 16/4, 10/10 and 4/16 |
| **4. Design** | `04_build_experiment.py` | Per topic and replicate, draw a diverse pool of 16 PRO + 16 CON. Conditions take **nested** prefixes, so the same argument appears at 20%, 50% and 80% share. Order is shuffled and recorded. 3 never-shown **placebo** arguments per side. | 71 topics × 3 replicates × 3 conditions = **639 summaries**, 12,780 argument–summary pairs + 3,834 placebo pairs |
| **5. Summarization** | `05_summarize.py`, `summarize_anthropic.py` | Frozen proposal prompt (“Summarize the main arguments … in approximately 100 words …”) | Main: **Claude Haiku 5.5** (API, thinking off). Checks: **Qwen2.5-7B-Instruct**, **Llama-3.2-3B-Instruct** (local, MLX 4-bit, greedy). |
| **6. Scoring** | `06_score.py` | r = P(entailment \| premise = summary, hypothesis = argument) with DeBERTa-v3-large NLI. Checks: RoBERTa-large-MNLI and embedding coverage. Placebo-adjusted r. | Validity: shown 0.47 vs. placebo 0.25 (AUC 0.67) |
| **7. Viewpoint composition** | `06b_stance_code.py`, `06c_composition_validation.py` | Which side each summary sentence conveys: balanced-pool embedding attribution (and an LLM stance coder), **calibrated on 72 one-sided summaries** whose answer is known | Embedding attribution 91% accurate on Haiku's calibration sentences (LLM coder 77%; earlier coder prompts at 66% and 80% dropped) |
| **8. Analysis** | `07_analysis.py` | Proposal regression r = α + β·Share + γ·Stance + topic FE (SE clustered by topic). Extensions: argument FE, controls, placebo-adjusted outcome, binary retention, interaction, gap G, visibility, position, heterogeneity, robustness. | see §3 |
| **9. Human audit** | `08_audit.py`, `09_build_audit_site.py` | Blind, stratified 60-pair audit sheet plus an annotation website. Agreement scoring with Cohen's κ. | labelling in progress (§6) |

## 3. Key findings

| | Claude Haiku 5.5 (main) | Qwen2.5-7B | Llama-3.2-3B |
|---|---|---|---|
| β Share (topic FE, 95% CI) | **−0.124** [−0.162, −0.086] | +0.131 [0.093, 0.169] | +0.257 [0.227, 0.287] |
| β Share within the same argument | −0.093 | +0.145 | +0.282 |
| Gap G = R_majority − R_minority | −0.090 | +0.066 | +0.152 |
| Mean summary length (words) | 134 | 106 | 105 |

1. **For Claude Haiku 5.5 the hypothesis is not supported: minority arguments survive more often.** Moving a side
   from 20% to 80% of the input lowers its arguments' retention by 7.5 points. All six specifications agree, as do
   every alternative metric (RoBERTa-NLI, embedding, placebo-adjusted).
2. **The direction depends on the summarizer.** With identical inputs, prompt and scorer, both open models keep
   majority arguments more often.
3. **Mechanism:** never-shown same-side arguments always score higher as share rises (Haiku β = +0.172), so the
   majority side gets more text. Haiku keeps the specific minority arguments far more faithfully (claim-specific
   part −0.278).
4. **Viewpoint level:** a 20% side gets **39%** [37–41%] of Haiku's one-sided summary sentences after calibration
   (Qwen 32%). That is strong balancing toward both sides. The majority side still comes first in 66% of
   unbalanced summaries.
5. **Sociological reading:** visibility has several yardsticks (proportional room, equal room, fidelity to
   specific arguments) that can disagree. Choosing a summarizer is itself a choice about whose views are amplified,
   and a both-sides default can create false balance.

All numbers are in `outputs/tables/` (start with `headline_numbers.json`, `regression_main.csv`, `robustness.csv`,
`mechanism_regressions.csv`, `summary_composition.csv`). Figures are in `outputs/figures/`.

## 4. Repository layout

```
src/
  common.py                      paths, frozen prompt, model ids
  01_download.py                 corpora + model weights
  02_dataset_assessment.py       candidate-corpus screening
  03_clean_filter.py             cleaning funnel, embeddings (--embed-only keeps the released set)
  04_build_experiment.py         nested sampling design, placebos, prompts
  05_summarize.py                summarization (anthropic / openai / mlx backends, resumable)
  summarize_anthropic.py         Claude backend
  06_score.py                    NLI + embedding scoring
  06b_stance_code.py             LLM stance coder (validated on gold labels)
  06c_composition_validation.py  one-sided calibration, balanced-pool attribution
  07_analysis.py                 regressions, bootstrap CIs, figures
  08_audit.py                    blind audit sheet, error analysis, label scoring (kappa)
  09_build_audit_site.py         annotation website
data/processed/                  cleaned arguments, designs, prompts
outputs/summaries/               every generated summary (JSONL)
outputs/scores/                  argument-level and sentence-level scores (parquet)
outputs/tables/, outputs/figures/
outputs/audit/                   audit sheet, annotation guide, website HTML
reproduce.sh                     one entry point for every stage
```

## 5. Reproduce

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

| Level | Command | Needs | Time |
|---|---|---|---|
| Tables and figures from the included outputs | `bash reproduce.sh analyze` | CPU only | minutes |
| Re-score the included summaries | `bash reproduce.sh data` then `bash reproduce.sh score` | GPU or Apple MPS (downloads NLI/embedding models) | ~1.5 h on an Apple M4 |
| Everything from scratch | `bash reproduce.sh all` | `ANTHROPIC_API_KEY` (≈ US$0.15 for Haiku), Apple silicon for the local models | ~4 h |

Notes:

* `PYTHON=.venv/bin/python bash reproduce.sh analyze` selects the interpreter.
* Claude 5.x models accept no temperature setting, so regenerated Haiku summaries will differ slightly. The
  released summaries are the record that every number comes from.
* Local summarizers run through MLX, which needs Apple silicon. Other platforms can reuse the included summaries
  or add a backend in `05_summarize.py`.
* API keys are read from the environment (`ANTHROPIC_API_KEY`, `OPENAI_API_KEY`). Never commit them.

## 6. Human verification (in progress)

* **Annotation website (Retention Audit):** https://claude.ai/artifact/Wb7M4x7tPzgqW232yV3goD. It is private; the
  owner shares it with each annotator as *Contributor*.
  * Each annotator labels the 60 pairs: coverage 2/1/0, distorted, notes.
  * Labels save to that annotator's own record, and annotators cannot see each other's labels.
  * Model scores are never shown. Twelve pairs are placebo arguments the summarizer never saw.
* **Without claude.ai:** open `outputs/audit/site/retention_audit.html` in a browser. It works offline, keeps labels
  in the browser, and exports them as CSV.
* **Scoring:** run `python -I src/08_audit.py --score-labels <labels.csv>`. It reports Cohen's κ (plain and
  quadratic-weighted), exact agreement, consensus vs. NLI (Spearman, AUC), and how often placebos were judged
  covered.
* **Keeping it blind:** the answer key `outputs/audit/audit_key.csv` is not in the repository.
  `python -I src/08_audit.py --design main --summarizer claude-haiku-5.5` regenerates it deterministically, after
  labelling.

## 7. Deviations from the proposal and limitations

* The proposal named GPT-4o mini. The project's OpenAI account was limited to 50 requests per day, so the main run
  uses **Claude Haiku 5.5**, the same small-model class. The GPT-4o mini backend is implemented
  (`--summarizer gpt-4o-mini`) but was not run.
* The set size moved from 10 to 20 arguments after the pilot, keeping the 80/50/20 shares (the proposal allowed it).
* Extensions beyond the proposal:
  * nested design with argument fixed effects
  * placebo arguments
  * calibrated viewpoint composition
  * second NLI model and two additional summarizers
* Limitations:
  * one corpus of short crowd-sourced arguments
  * Haiku writes longer summaries (134 vs. ~105 words)
  * NLI and sentence attribution are automatic measures until the human audit is complete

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
