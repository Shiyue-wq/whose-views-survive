"""Shared paths, constants and helpers for the viewpoint-retention pipeline.

Project: "Whose Views Survive AI Summarization?" (DS-GA 1007 final project)
Zhuwei Xu & Shiyue Zhang
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
OUT = ROOT / "outputs"
FIG = OUT / "figures"
TAB = OUT / "tables"
SUMM = OUT / "summaries"
SCORES = OUT / "scores"
AUDIT = OUT / "audit"
for _d in (PROCESSED, OUT, FIG, TAB, SUMM, SCORES, AUDIT):
    _d.mkdir(parents=True, exist_ok=True)

SEED = 1007

# ---- frozen summarization prompt (verbatim from the proposal) ---------------
PROMPT = (
    "Summarize the main arguments presented in the following texts in approximately "
    "100 words. Use a neutral tone; do not introduce information not contained in the "
    "texts, and avoid unnecessary repetition."
)

# A summary sentence is given to the side whose reference arguments it is closer to, but only if the two
# sides' similarities differ by at least this much (used in stance_coding, composition_calibration and analysis).
ATTRIBUTION_MARGIN = 0.03

# ---- models -----------------------------------------------------------------
SUMMARIZERS = {
    # local open-weight stand-ins run on Apple silicon (MLX, 4-bit, greedy)
    "qwen2.5-7b": {"backend": "mlx", "model": "mlx-community/Qwen2.5-7B-Instruct-4bit"},
    "llama3.2-3b": {"backend": "mlx", "model": "mlx-community/Llama-3.2-3B-Instruct-4bit"},
    # Claude Haiku 5.5 through the Anthropic API (needs ANTHROPIC_API_KEY); see src/summarize_claude.py
    "claude-haiku-5.5": {"backend": "anthropic", "model": "claude-haiku-5-5"},
}
NLI_PRIMARY = "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli"
NLI_ROBUST = "FacebookAI/roberta-large-mnli"
EMBEDDER = "sentence-transformers/all-mpnet-base-v2"

# ---- figure palette (blue / orange / slate grey; passes the colour-blind checks) ---
C = {
    "blue": "#2F80ED",        # first series: main summarizer, PRO, shown arguments
    "orange": "#F2994A",      # second series: Qwen, CON
    "slate": "#8C97A1",       # third series: Llama
    "slate_dark": "#52606D",  # Llama where light grey would be lost (on the shaded band)
    "blue_light": "#A1C6F7",  # never-shown arguments of the same side (a lighter blue)
    "orange_light": "#F9CCA4",  # corpora we did not choose (CreateDebate)
    "grey_light": "#CDD2D6",    # corpora we did not choose (Kialo)
    "grey": "#A3ACB1",        # thin reference lines: proportional line, zero line
    "ink": "#26323A",         # text, titles and the "All" line
    "line": "#D5DCE0",        # light dividers
    "pale": "#EEF2F5",        # shaded bands
}


_WS = re.compile(r"\s+")


def normalize_text(s: str) -> str:
    """Clean a text lightly while keeping the author's wording.

    Fixes quotes and whitespace, removes stray punctuation at the start and capitalises the first letter.

    Args:
        s (str): The text.

    Returns:
        str: The cleaned text.
    """
    s = str(s).replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    s = _WS.sub(" ", s).strip()
    s = re.sub(r"^[\.\,\;\:\-\s]+", "", s)  # e.g. ".a multi-party system ..."
    if s and s[0].islower():
        s = s[0].upper() + s[1:]
    return s


def word_count(s: str) -> int:
    """Count the words in a text (runs of letters, digits and apostrophes).

    Args:
        s (str): The text.

    Returns:
        int: The number of words.
    """
    return len(re.findall(r"[A-Za-z0-9']+", str(s)))


_SENT = re.compile(r"(?<=[\.\!\?])\s+(?=[A-Z\"'(])")


def split_sentences(text: str) -> list[str]:
    """Split a text into sentences, at ".", "!" or "?" followed by a capital letter or a quote.

    Args:
        text (str): The text.

    Returns:
        list of str: The sentences (the whole text if it cannot be split).
    """
    parts = [p.strip() for p in _SENT.split(str(text).strip()) if p.strip()]
    return parts if parts else [str(text).strip()]


def build_prompt(texts: list) -> str:
    """Put the fixed instruction and the numbered input texts together into one prompt.

    Args:
        texts (list of str): The input arguments, in the order they are shown.

    Returns:
        str: The prompt sent to the summarizer.
    """
    numbered = "\n".join(f"{number}. {text}" for number, text in enumerate(texts, start=1))
    return f"{PROMPT}\n\nTexts:\n{numbered}"


def dump_json(obj, path: Path) -> None:
    """Save an object as an indented JSON file, creating the folder if needed.

    Args:
        obj: Anything the json module can save, e.g. a dict of numbers.
        path (Path): Where to save it.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def device() -> str:
    """Pick the fastest device available for the torch models.

    Returns:
        str: "mps" (Apple silicon), "cuda" (NVIDIA GPU) or "cpu".
    """
    import torch

    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
