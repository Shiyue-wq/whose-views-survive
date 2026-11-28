"""Step 1: download the data and the models.

get_data()    downloads the three candidate debate corpora into data/raw/<corpus>/.
get_models()  downloads the scoring models (NLI and embedding), and optionally the two
              local summarizers, into the Hugging Face cache.

Downloaded files are only read as data (csv / parquet / jsonl); no code from them is run.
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


def get_data() -> None:
    """Download the three candidate corpora listed in CORPORA from the Hugging Face Hub.

    Input:  none (which corpora and files to download is set in CORPORA).
    Output: None. Each corpus is saved in its own folder, data/raw/<corpus name>/.
    """
    from huggingface_hub import hf_hub_download

    for name, (repo, files) in CORPORA.items():
        corpus_dir = RAW / name
        corpus_dir.mkdir(parents=True, exist_ok=True)
        for filename in files:
            try:
                path = hf_hub_download(repo, filename, repo_type="dataset", local_dir=str(corpus_dir))
            except Exception as error:
                raise RuntimeError(f"Could not download {filename} from {repo}. "
                                   "Check the internet connection and run this step again.") from error
            print("->", path)


def get_models(include_llm: bool = True) -> None:
    """Download the models that score the summaries, and optionally the local summarizers.

    Input:  include_llm (bool): if True (the default), also download the Qwen and Llama summarizers.
    Output: None. Only config, tokenizer and weight files are downloaded, into the Hugging Face cache.
    """
    from huggingface_hub import snapshot_download

    file_patterns = ["*.json", "*.safetensors", "*.txt", "*.model", "tokenizer*", "*.py", "spm*", "vocab*", "merges*"]
    model_repos = [NLI_PRIMARY, NLI_ROBUST, EMBEDDER]
    if include_llm:
        model_repos += [config["model"] for config in SUMMARIZERS.values() if config["backend"] == "mlx"]
    for repo in model_repos:
        print("downloading", repo, flush=True)
        try:
            snapshot_download(repo, allow_patterns=file_patterns,
                              ignore_patterns=["*.bin", "*onnx*", "*openvino*", "*.h5", "*.msgpack"])
        except Exception as error:
            raise RuntimeError(f"Could not download the model {repo}. "
                               "Check the internet connection and run this step again.") from error
        print("   done", repo, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", action="store_true")
    parser.add_argument("--models", action="store_true")
    parser.add_argument("--no-llm", action="store_true", help="skip local LLM weights (e.g. when using GPT-4o mini)")
    args = parser.parse_args()
    if not (args.data or args.models):
        args.data = args.models = True
    if args.data:
        get_data()
    if args.models:
        get_models(include_llm=not args.no_llm)
