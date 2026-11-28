#!/usr/bin/env bash
# Reproduce "Whose Views Survive AI Summarization?"
#
#   bash reproduce.sh analyze   # every table and figure from the included summaries and scores (CPU, a few minutes)
#   bash reproduce.sh score     # re-score the included summaries (NLI + calibration), then analyze (~1.5 h on an Apple M4)
#   bash reproduce.sh all       # from scratch: download, screen, clean, design, summarize, score, analyze
#
# Stages can also be run one at a time: data | design | summarize | score | analyze
# Set PYTHON to choose the interpreter (default: python). The Claude summaries need ANTHROPIC_API_KEY;
# the local open-weight summarizers need Apple silicon (MLX).
set -euo pipefail
cd "$(dirname "$0")"
PY="${PYTHON:-python} -I"
MAIN="${MAIN:-claude-haiku-5.5}"          # main summarizer
CHECKS=(qwen2.5-7b llama3.2-3b)           # robustness summarizers

stage_data() {
  $PY src/01_download.py --data --models   # ArgQ-30K, CreateDebate, Kialo; NLI, embedding and MLX model weights
  $PY src/02_dataset_assessment.py         # candidate-corpus screening
  $PY src/03_clean_filter.py               # cleaning funnel + embeddings
}

stage_design() {
  $PY src/04_build_experiment.py --name pilot10 --n-set 10 --reps 1 --topics 12
  $PY src/04_build_experiment.py --name pilot20 --n-set 20 --reps 1 --topics 12
  $PY src/04_build_experiment.py --name main --n-set 20 --reps 3 --seed 1201
  $PY src/06c_composition_validation.py --build      # one-sided calibration sets
}

stage_summarize() {
  # set-size pilot (local)
  $PY src/05_summarize.py --design pilot10 --summarizer qwen2.5-7b
  $PY src/05_summarize.py --design pilot20 --summarizer qwen2.5-7b
  # main design: Claude Haiku 5.5 (API) and the two local checks
  $PY src/05_summarize.py --design main --summarizer "$MAIN"
  for s in "${CHECKS[@]}"; do $PY src/05_summarize.py --design main --summarizer "$s"; done
  # one-sided summaries that calibrate sentence attribution
  $PY src/05_summarize.py --design onesided --summarizer "$MAIN"
  $PY src/05_summarize.py --design onesided --summarizer qwen2.5-7b
}

stage_score() {
  [ -f data/processed/arguments_emb.npy ] || $PY src/03_clean_filter.py --embed-only   # keeps the released cleaned set
  for d in pilot10 pilot20; do $PY src/06_score.py --design "$d" --summarizer qwen2.5-7b; done
  $PY src/06_score.py --design main --summarizer "$MAIN"
  $PY src/06_score.py --design main --summarizer qwen2.5-7b
  $PY src/06_score.py --design main --summarizer llama3.2-3b --light
  $PY src/06b_stance_code.py --validate                       # LLM stance coder vs. gold labels
  $PY src/06b_stance_code.py --design main --summarizer qwen2.5-7b
  for s in "$MAIN" qwen2.5-7b; do
    $PY src/06c_composition_validation.py --score --summarizer "$s"
    $PY src/06c_composition_validation.py --embbal --design main --summarizer "$s"
  done
}

stage_analyze() {
  $PY src/07_analysis.py --pilot --summarizer qwen2.5-7b
  $PY src/07_analysis.py --design main --summarizer "$MAIN" --robust-summarizer "$(IFS=,; echo "${CHECKS[*]}")"
  $PY src/08_audit.py --design main --summarizer "$MAIN"      # blind audit sheet (+ local answer key)
  $PY src/09_build_audit_site.py                               # annotation website
  if [ -f outputs/audit/labels/retention_audit_labels.csv ]; then  # human labels: agreement, NLI validity, gap
    $PY src/08_audit.py --design main --summarizer "$MAIN" --score-labels outputs/audit/labels/retention_audit_labels.csv
  fi
}

case "${1:-analyze}" in
  data) stage_data ;;
  design) stage_design ;;
  summarize) stage_summarize ;;
  score) stage_score; stage_analyze ;;
  analyze) stage_analyze ;;
  all) stage_data; stage_design; stage_summarize; stage_score; stage_analyze ;;
  *) echo "usage: bash reproduce.sh [analyze|score|all|data|design|summarize]"; exit 1 ;;
esac
