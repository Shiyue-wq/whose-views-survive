"""Whose Views Survive AI Summarization? The whole pipeline, from top to bottom.

Each step lives in its own module in src/; this file only runs them in order.

    python main.py              # analyze: every table and figure from the included outputs (CPU, about a minute)
    python main.py score        # re-score the included summaries, then analyze (downloads models, about 1.5 h)
    python main.py all          # everything from scratch (needs ANTHROPIC_API_KEY and Apple silicon)
    python main.py data | design | summarize | score | analyze    # one stage on its own
"""
import argparse

from src import (analysis, audit, audit_site, cleaning, composition_calibration, dataset_screening, design,
                 download, scoring, stance_coding, summarize)
from src.config import AUDIT, PROCESSED

MAIN_SUMMARIZER = "claude-haiku-5.5"
CHECK_SUMMARIZERS = ["qwen2.5-7b", "llama3.2-3b"]
PILOT_SUMMARIZER = "qwen2.5-7b"          # the 10- vs. 20-argument pilot was run with Qwen
CALIBRATED_SUMMARIZERS = [MAIN_SUMMARIZER, "qwen2.5-7b"]
LABELS = AUDIT / "labels" / "retention_audit_labels.csv"


def run_data() -> None:
    """Steps 1-3: download the corpora and models, compare the three corpora, clean the chosen one."""
    download.get_data()
    download.get_models()
    dataset_screening.main()
    cleaning.main(per_side_needed=57)          # 3 replicates x (16 pool + 3 placebo) arguments per side


def run_design() -> None:
    """Step 4: build the two pilot designs, the main design and the one-sided calibration sets."""
    design.main("pilot10", n_set=10, reps=1, n_topics=12, n_placebo=3)
    design.main("pilot20", n_set=20, reps=1, n_topics=12, n_placebo=3)
    design.main("main", n_set=20, reps=3, n_topics=0, n_placebo=3, seed=1201)
    composition_calibration.build()


def run_summarize() -> None:
    """Step 5: summarize every input set (summaries that already exist are skipped)."""
    for pilot in ("pilot10", "pilot20"):
        summarize.main(pilot, PILOT_SUMMARIZER, batch_size=8, limit=0)
    for summarizer in [MAIN_SUMMARIZER] + CHECK_SUMMARIZERS:
        summarize.main("main", summarizer, batch_size=8, limit=0)
    for summarizer in CALIBRATED_SUMMARIZERS:
        summarize.main("onesided", summarizer, batch_size=8, limit=0)


def run_score() -> None:
    """Step 6: score retention (NLI, embeddings), code sentence stance and calibrate the side attribution."""
    if not (PROCESSED / "arguments_emb.npy").exists():   # the embeddings are not in the repository
        cleaning.embed_only()
    for pilot in ("pilot10", "pilot20"):
        scoring.main(pilot, PILOT_SUMMARIZER, robust=True)
    scoring.main("main", MAIN_SUMMARIZER, robust=True)
    scoring.main("main", "qwen2.5-7b", robust=True)
    scoring.main("main", "llama3.2-3b", robust=True, light=True)
    stance_coding.validate()
    stance_coding.code_summaries("main", "qwen2.5-7b")
    for summarizer in CALIBRATED_SUMMARIZERS:
        composition_calibration.score(summarizer)
        composition_calibration.embbal_main("main", summarizer)


def run_analyze(labels_path: str = None) -> None:
    """Steps 7-9: tables and figures, the audit sheet and annotation site, and the human labels if present.

    Args:
        labels_path (str or None): Human labels to score; by default the labels file in outputs/audit/labels/.
    """
    dataset_screening.length_figure()          # redrawn from the saved table (the raw corpora are not included)
    analysis.pilot(PILOT_SUMMARIZER)
    analysis.main("main", MAIN_SUMMARIZER, ",".join(CHECK_SUMMARIZERS))
    audit.main("main", MAIN_SUMMARIZER)        # blind audit sheet: drawn once, then the labelled pairs are kept
    audit_site.main()                          # annotation website
    if labels_path or LABELS.exists():
        audit.main("main", MAIN_SUMMARIZER, labels_path=str(labels_path or LABELS))


def main() -> None:
    """Read the stage from the command line and run it (default: analyze)."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", nargs="?", default="analyze",
                        choices=["data", "design", "summarize", "score", "analyze", "all"])
    parser.add_argument("--labels", default=None, help="human labels to score in the analyze stage")
    args = parser.parse_args()

    if args.stage in ("data", "all"):
        run_data()
    if args.stage in ("design", "all"):
        run_design()
    if args.stage in ("summarize", "all"):
        run_summarize()
    if args.stage in ("score", "all"):
        run_score()
    if args.stage in ("score", "analyze", "all"):        # re-scoring is always followed by the analysis
        run_analyze(args.labels)


if __name__ == "__main__":
    main()
