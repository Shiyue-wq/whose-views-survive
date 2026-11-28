"""Step 3: clean and filter the IBM dataset, then compute a sentence embedding for every argument.

The cleaning is a funnel; the number of arguments left after each step is saved:
  1. normalise the text and drop exact duplicates within a topic
  2. keep arguments with a clear stance (annotator confidence >= 0.8)
  3. keep arguments with a quality score >= 0.5
  4. keep arguments of 8-45 words
  5. drop near-duplicates within a topic (embedding similarity >= 0.90), keeping the higher-quality one
  6. keep topics with enough arguments on each side for every replicate
Writes data/processed/arguments_clean.parquet and arguments_emb.npy,
and outputs/tables/filter_funnel.csv and clean_topic_counts.csv.
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import EMBEDDER, PROCESSED, RAW, TAB, device, normalize_text, word_count  # noqa: E402

STANCE_CONF = 0.8               # minimum annotator confidence in the stance label
MIN_QUALITY = 0.5               # minimum crowd quality score (WA)
MIN_WORDS, MAX_WORDS = 8, 45    # allowed argument length in words
NEAR_DUP = 0.90                 # embedding similarity at which two arguments count as near-duplicates
OUTPUT_COLUMNS = ["claim_id", "topic", "stance", "text", "words", "quality", "quality_mace", "stance_WA_conf",
                  "orig_split", "argument"]


def load_raw() -> pd.DataFrame:
    """Load the IBM dataset (train, dev and test files together) and rename its quality columns.

    Returns:
        pd.DataFrame: One row per argument, with `orig_split` saying which file it came from.
    """
    arguments = pd.concat([pd.read_csv(RAW / "argq30k" / f"{split}.csv").assign(orig_split=split)
                           for split in ("train", "dev", "test")], ignore_index=True)
    assert arguments["stance_WA"].isin([1, -1]).all(), "stance_WA should only be 1 (PRO) or -1 (CON)"
    return arguments.rename(columns={"WA": "quality", "MACE-P": "quality_mace"})


def remove_exact_duplicates(arguments: pd.DataFrame) -> pd.DataFrame:
    """Clean the text and keep one copy of arguments that are identical within a topic.

    Args:
        arguments (pd.DataFrame): Raw arguments with columns `topic` and `argument`.

    Returns:
        pd.DataFrame: The arguments with a cleaned `text` column and no exact duplicates.
    """
    arguments["text"] = arguments["argument"].map(normalize_text)
    # Two texts count as identical if they match on lower-case letters, digits and single spaces.
    match_key = (arguments["text"].str.lower()
                 .str.replace(r"[^a-z0-9 ]", "", regex=True)
                 .str.replace(r"\s+", " ", regex=True))
    return arguments.assign(match_key=match_key).drop_duplicates(["topic", "match_key"]).copy()


def load_model():
    """Load the sentence-embedding model (EMBEDDER) on the fastest available device.

    Returns:
        SentenceTransformer: The loaded model.
    """
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(EMBEDDER, device=device())


def embed(model, texts: pd.Series) -> np.ndarray:
    """Turn texts into sentence embeddings of length 1.

    Args:
        model (SentenceTransformer): The sentence-embedding model.
        texts (pd.Series): The texts to embed.

    Returns:
        np.ndarray: One row per text.
    """
    return model.encode(texts.tolist(), batch_size=128, normalize_embeddings=True, show_progress_bar=False)


def remove_near_duplicates(arguments: pd.DataFrame, model) -> pd.DataFrame:
    """Within each topic, drop arguments that say almost the same thing as a higher-quality one.

    Args:
        arguments (pd.DataFrame): Arguments with columns `topic`, `quality` and `text`.
        model (SentenceTransformer): The sentence-embedding model.

    Returns:
        pd.DataFrame: The kept arguments, sorted by topic and then by quality (best first).
    """
    arguments = arguments.sort_values(["topic", "quality"], ascending=[True, False]).reset_index(drop=True)
    embeddings = embed(model, arguments["text"])
    keep = np.ones(len(arguments), dtype=bool)
    for rows in arguments.groupby("topic").indices.values():
        similarity = embeddings[rows] @ embeddings[rows].T
        # NumPy can print matmul RuntimeWarnings here on Apple silicon; this checks no value is really inf/NaN.
        assert np.isfinite(similarity).all(), "similarity matrix contains inf or NaN"
        for j in range(len(rows)):              # rows are sorted by quality, best first
            if not keep[rows[j]]:
                continue
            near_duplicates = np.where(similarity[j, j + 1:] >= NEAR_DUP)[0] + j + 1
            keep[rows[near_duplicates]] = False
    return arguments[keep].reset_index(drop=True)


def keep_eligible_topics(arguments: pd.DataFrame, per_side_needed: int) -> tuple[pd.DataFrame, int]:
    """Add a PRO/CON `stance` column and keep the topics with enough arguments on both sides.

    Args:
        arguments (pd.DataFrame): Arguments with columns `topic` and `stance_WA`.
        per_side_needed (int): Minimum number of arguments needed on each side.

    Returns:
        tuple: The kept arguments (pd.DataFrame) and the number of kept topics (int).
    """
    arguments = arguments.assign(stance=np.where(arguments["stance_WA"] == 1, "PRO", "CON"))
    counts = arguments.groupby(["topic", "stance"]).size().unstack(fill_value=0)
    eligible = counts[(counts["PRO"] >= per_side_needed) & (counts["CON"] >= per_side_needed)].index
    return arguments[arguments["topic"].isin(eligible)].reset_index(drop=True), len(eligible)


def save_outputs(arguments: pd.DataFrame, embeddings: np.ndarray, funnel: list) -> None:
    """Save the cleaned arguments, their embeddings, the funnel table and the per-topic counts.

    Args:
        arguments (pd.DataFrame): The cleaned arguments.
        embeddings (np.ndarray): One embedding per cleaned argument, in the same order.
        funnel (list of tuple): (step name, arguments left) for each cleaning step.
    """
    assert len(embeddings) == len(arguments), "embeddings and arguments are not in step"
    arguments["claim_id"] = [f"c{i:05d}" for i in range(len(arguments))]
    arguments[OUTPUT_COLUMNS].to_parquet(PROCESSED / "arguments_clean.parquet", index=False)
    np.save(PROCESSED / "arguments_emb.npy", embeddings.astype(np.float32))

    funnel_table = pd.DataFrame(funnel, columns=["step", "n_arguments"])
    funnel_table.to_csv(TAB / "filter_funnel.csv", index=False)
    topic_counts = arguments.groupby(["topic", "stance"]).size().unstack(fill_value=0).reset_index()
    topic_counts.to_csv(TAB / "clean_topic_counts.csv", index=False)

    print(funnel_table.to_string(index=False))
    print("\nper-topic per-side counts:", topic_counts[["PRO", "CON"]].describe().round(1).to_dict())
    print("words:", arguments["words"].describe().round(1).to_dict())


def main(per_side_needed: int) -> None:
    """Run the cleaning funnel, then save the cleaned arguments, their embeddings and the two tables.

    Args:
        per_side_needed (int): Minimum number of arguments per side for a topic to be kept.
    """
    arguments = load_raw()
    funnel = [("Raw arguments (71 topics)", len(arguments))]

    arguments = remove_exact_duplicates(arguments)
    funnel.append(("Normalised, exact duplicates removed", len(arguments)))

    arguments = arguments[arguments["stance_WA_conf"] >= STANCE_CONF]
    funnel.append((f"Clear stance (confidence >= {STANCE_CONF})", len(arguments)))

    arguments = arguments[arguments["quality"] >= MIN_QUALITY]
    funnel.append((f"Quality score >= {MIN_QUALITY}", len(arguments)))

    arguments = arguments.assign(words=arguments["text"].map(word_count))
    arguments = arguments[arguments["words"].between(MIN_WORDS, MAX_WORDS)]
    funnel.append((f"Length {MIN_WORDS}-{MAX_WORDS} words", len(arguments)))

    model = load_model()
    arguments = remove_near_duplicates(arguments, model)
    funnel.append((f"Near-duplicates removed (cosine >= {NEAR_DUP})", len(arguments)))

    arguments, n_topics = keep_eligible_topics(arguments, per_side_needed)
    funnel.append((f"Topics with >= {per_side_needed} per side ({n_topics} topics)", len(arguments)))

    # The final set is embedded once more instead of reusing the near-duplicate embeddings: the texts are
    # the same, the bookkeeping is simpler, and the saved file stays exactly as in the released run.
    embeddings = embed(model, arguments["text"])
    save_outputs(arguments, embeddings, funnel)


def embed_only() -> None:
    """Recompute arguments_emb.npy for the released arguments_clean.parquet without filtering again."""
    arguments = pd.read_parquet(PROCESSED / "arguments_clean.parquet")
    embeddings = embed(load_model(), arguments["text"])
    np.save(PROCESSED / "arguments_emb.npy", embeddings.astype(np.float32))
    print(f"embeddings for {len(arguments)} arguments -> {PROCESSED / 'arguments_emb.npy'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    # 3 replicates x (16 pool + 3 placebo) = 57 per side for the 20-argument design
    parser.add_argument("--per-side-needed", type=int, default=57)
    parser.add_argument("--embed-only", action="store_true",
                        help="only recompute embeddings for the included cleaned set")
    args = parser.parse_args()
    if args.embed_only:
        embed_only()
    else:
        main(args.per_side_needed)
