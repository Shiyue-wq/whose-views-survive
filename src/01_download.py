"""Step 1 - download the three candidate corpora and the models.

Usage:
    python -I src/01_download.py --data      # corpora -> data/raw/<corpus>/
    python -I src/01_download.py --models    # NLI / embedding / local LLM weights -> HF cache

Each corpus goes into its own folder; downloaded files are treated as data only
(parquet / csv / jsonl read with pandas, no dataset loading scripts are executed).
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import EMBEDDER, NLI_PRIMARY, NLI_ROBUST, RAW, SUMMARIZERS  # noqa: E402

CORPORA = {
    # IBM Debater - Argument Quality Ranking 30k (Gretz et al., AAAI 2020)
    "argq30k": ("ibm-research/argument_quality_ranking_30k", ["README.md", "train.csv", "dev.csv", "test.csv"]),
    # CreateDebate Arguments Dataset, curated open subset (Charalampous & Djouvas, 2026)
    "createdebate": ("azza1625/createdebate-arguments", ["README.md", "data/train-00000-of-00001.parquet"]),
    # Kialo, the openly released version (BERDS benchmark: thesis-level perspectives only)
    "kialo": ("timchen0618/Kialo", ["README.md", "kialo.dev.jsonl", "kialo.test.jsonl"]),
}


def get_data():
    from huggingface_hub import hf_hub_download

    for name, (repo, files) in CORPORA.items():
        d = RAW / name
        d.mkdir(parents=True, exist_ok=True)
        for f in files:
            print("->", hf_hub_download(repo, f, repo_type="dataset", local_dir=str(d)))


def get_models(include_llm: bool = True):
    from huggingface_hub import snapshot_download

    pats = ["*.json", "*.safetensors", "*.txt", "*.model", "tokenizer*", "*.py", "spm*", "vocab*", "merges*"]
    repos = [NLI_PRIMARY, NLI_ROBUST, EMBEDDER]
    if include_llm:
        repos += [v["model"] for v in SUMMARIZERS.values() if v["backend"] == "mlx"]
    for r in repos:
        print("downloading", r, flush=True)
        snapshot_download(r, allow_patterns=pats, ignore_patterns=["*.bin", "*onnx*", "*openvino*", "*.h5", "*.msgpack"])
        print("   done", r, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", action="store_true")
    ap.add_argument("--models", action="store_true")
    ap.add_argument("--no-llm", action="store_true", help="skip local LLM weights (e.g. when using GPT-4o mini)")
    a = ap.parse_args()
    if not (a.data or a.models):
        a.data = a.models = True
    if a.data:
        get_data()
    if a.models:
        get_models(include_llm=not a.no_llm)
