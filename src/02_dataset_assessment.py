"""Step 2: compare the three candidate datasets and choose one (IBM ArgQ-30K).

Each dataset is scored on the four criteria in the proposal: PRO/CON labels, text length,
text quality, and whether 10 arguments can be summarised in about 100 words.
Writes three tables to outputs/tables/ and one figure to outputs/figures/.
"""
import json
import os
import re
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import FIG, RAW, TAB, C, word_count  # noqa: E402

# Settings from the proposal, used when the corpora were screened (before the pilot moved to 20 arguments).
SET_SIZE = 10          # arguments per input set
TARGET_WORDS = 100     # summary length in words
MIN_PER_SIDE = 8       # an 8/2 condition needs at least 8 arguments on each side

URL_PATTERN = re.compile(r"https?://|www\.", re.I)
PRO_SIDE_NAME = re.compile(r"^(for|supports?|pro|yes|agree|in favou?r)\b", re.I)
CON_SIDE_NAME = re.compile(r"^(against|opposes?|con|no|disagree|not)\b", re.I)

# Word-count bins shared by all corpora in the length histogram.
LENGTH_BINS = [0, 10, 20, 30, 40, 60, 80, 120, 200, 10_000]
LENGTH_LABELS = ["<10", "10-19", "20-29", "30-39", "40-59", "60-79", "80-119", "120-199", "200+"]


def load_argq() -> pd.DataFrame:
    """Load the IBM dataset (train, dev and test files together).

    Returns:
        pd.DataFrame: One row per argument, with two added columns:
            `words` (number of words) and `side` ("PRO" or "CON").
    """
    argq = pd.concat([pd.read_csv(RAW / "argq30k" / f"{split}.csv") for split in ("train", "dev", "test")],
                     ignore_index=True)
    assert argq["stance_WA"].isin([1, -1]).all(), "stance_WA should only be 1 (PRO) or -1 (CON)"
    argq["words"] = argq["argument"].map(word_count)
    argq["side"] = np.where(argq["stance_WA"] == 1, "PRO", "CON")
    return argq


def is_pro_con(sides_json: str) -> bool:
    """Check whether a debate's two sides are named like "for" and "against".

    Args:
        sides_json (str): The side names as JSON text, for example '["Yes", "No"]'.

    Returns:
        bool: True if the first side reads as PRO and the second as CON.
            False otherwise, or if the text is not valid JSON.
    """
    try:
        side_names = json.loads(sides_json)
    except json.JSONDecodeError:
        return False
    return (len(side_names) == 2
            and bool(PRO_SIDE_NAME.match(side_names[0].strip()))
            and bool(CON_SIDE_NAME.match(side_names[1].strip())))


def load_createdebate() -> pd.DataFrame:
    """Load the CreateDebate dataset.

    Returns:
        pd.DataFrame: One row per post, with two added columns: `words` (number of words)
            and `procon_form` (True if the debate's two sides are PRO and CON).
    """
    createdebate = pd.read_parquet(RAW / "createdebate" / "data" / "train-00000-of-00001.parquet")
    createdebate["words"] = createdebate["argumentBody"].map(word_count)
    debates = createdebate.drop_duplicates("debateUrl")[["debateUrl", "sides"]].copy()
    debates["procon_form"] = debates["sides"].map(is_pro_con)
    return createdebate.merge(debates[["debateUrl", "procon_form"]], on="debateUrl", how="left")


def load_kialo() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load the open Kialo dataset (dev and test files).

    Returns:
        tuple: One row per debate question (pd.DataFrame) and one row per
            perspective with its word count (pd.DataFrame).
    """
    records = []
    for split in ("dev", "test"):
        with open(RAW / "kialo" / f"kialo.{split}.jsonl") as jsonl_file:
            for line in jsonl_file:
                records.append(json.loads(line))
    questions = pd.DataFrame(records)
    questions["n_persp"] = questions["perspectives"].map(len)
    perspectives = questions.explode("perspectives")
    perspectives["words"] = perspectives["perspectives"].map(word_count)
    return questions, perspectives


def summarise_lengths(word_counts: pd.Series) -> dict:
    """Summarise how long the texts are.

    Args:
        word_counts (pd.Series): Number of words in each text.

    Returns:
        dict: Median, 10th and 90th percentile, and spread (standard deviation / mean)
            of the word counts.
    """
    return dict(
        median_words=float(np.median(word_counts)),
        p10_words=float(np.percentile(word_counts, 10)),
        p90_words=float(np.percentile(word_counts, 90)),
        cv_words=float(np.std(word_counts) / np.mean(word_counts)),
    )


def assess_argq() -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    """Score the IBM dataset on the screening criteria.

    Returns:
        tuple: The IBM row of the assessment table (dict), every argument's word count
            (pd.DataFrame), and the number of PRO and CON arguments per topic (pd.DataFrame).
    """
    argq = load_argq()
    args_per_side = argq.groupby(["topic", "side"]).size().unstack(fill_value=0)   # topics x (CON, PRO)
    share_feasible = (args_per_side.min(axis=1) >= MIN_PER_SIDE).mean()
    median_words = np.median(argq["words"])
    row = dict(
        corpus="IBM ArgQ-30K", arguments=len(argq), topics=argq["topic"].nunique(),
        stance_vs_topic="Direct PRO/CON label (10 annotators, confidence score)",
        share_topics_feasible=float(share_feasible),
        median_args_per_side=float(args_per_side.stack().median()),
        minority_side_share=float((args_per_side.min(axis=1) / args_per_side.sum(axis=1)).median()),
        **summarise_lengths(argq["words"]),
        input_words_10=float(median_words * SET_SIZE),
        compression_10=float(median_words * SET_SIZE / TARGET_WORDS),
        quality_signal="Crowd quality score (WA) per argument",
        share_short_lt8=float((argq["words"] < 8).mean()),
        share_url=float(argq["argument"].str.contains(URL_PATTERN).mean()),
        share_reply_context=0.0,
        stance_conf_ge_08=float((argq["stance_WA_conf"] >= 0.8).mean()),
    )
    lengths = pd.DataFrame({"corpus": "IBM ArgQ-30K", "words": argq["words"]})
    side_depth = args_per_side.assign(corpus="IBM ArgQ-30K").reset_index().rename(columns={"topic": "unit"})
    return row, lengths, side_depth


def assess_createdebate() -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    """Score the CreateDebate dataset on the screening criteria (top-level posts only).

    Returns:
        tuple: The CreateDebate row of the assessment table (dict), every post's word count
            (pd.DataFrame), and the number of posts on each debate's two largest sides (pd.DataFrame).
    """
    createdebate = load_createdebate()
    top_level = createdebate[(createdebate["depth"] == 0) & (createdebate["argumentTag"] != "Banned")]
    # A debate can have more than two side labels: keep the two largest sides of each debate.
    side_counts = top_level.groupby(["debateUrl", "argumentSide"]).size()
    largest_two = side_counts.groupby(level=0).apply(lambda counts: counts.nlargest(2).values)
    two_sides = pd.DataFrame(largest_two.tolist(), index=largest_two.index).fillna(0)
    procon = createdebate.drop_duplicates("debateUrl").set_index("debateUrl")["procon_form"]
    share_feasible = ((two_sides.min(axis=1) >= MIN_PER_SIDE) & procon.reindex(two_sides.index).fillna(False)).mean()
    median_words = np.median(top_level["words"])
    row = dict(
        corpus="CreateDebate (curated)", arguments=len(createdebate), topics=createdebate["debateUrl"].nunique(),
        stance_vs_topic="Author-chosen side; must be mapped to a PRO/CON proposition",
        share_topics_feasible=float(share_feasible),
        median_args_per_side=float(np.median(two_sides.values)),
        minority_side_share=float((two_sides.min(axis=1) / two_sides.sum(axis=1)).median()),
        **summarise_lengths(top_level["words"]),
        input_words_10=float(median_words * SET_SIZE),
        compression_10=float(median_words * SET_SIZE / TARGET_WORDS),
        quality_signal="Community vote points (popularity, not quality)",
        share_short_lt8=float((top_level["words"] < 8).mean()),
        share_url=float(top_level["argumentBody"].str.contains(URL_PATTERN).mean()),
        share_reply_context=float((createdebate["depth"] > 0).mean()),
        stance_conf_ge_08=np.nan,
        procon_debates=float(procon.mean()),
    )
    lengths = pd.DataFrame({"corpus": "CreateDebate (top-level)", "words": top_level["words"]})
    # The sides are not real PRO/CON: the larger side is stored as PRO and the smaller one as CON.
    side_depth = pd.DataFrame({"unit": two_sides.index, "PRO": two_sides[0].values, "CON": two_sides[1].values,
                               "corpus": "CreateDebate (curated)"})
    return row, lengths, side_depth


def assess_kialo() -> tuple[dict, pd.DataFrame]:
    """Score the Kialo dataset on the screening criteria.

    Returns:
        tuple: The Kialo row of the assessment table (dict) and every perspective's
            word count (pd.DataFrame).
    """
    questions, perspectives = load_kialo()
    row = dict(
        corpus="Kialo (open release)", arguments=0, topics=len(questions),
        stance_vs_topic="Thesis-level perspectives only; claim trees not released",
        share_topics_feasible=0.0,
        median_args_per_side=0.0,
        minority_side_share=np.nan,
        **summarise_lengths(perspectives["words"]),
        input_words_10=np.nan, compression_10=np.nan,
        quality_signal="None (perspectives generated/edited for retrieval benchmark)",
        share_short_lt8=float((perspectives["words"] < 8).mean()),
        share_url=0.0, share_reply_context=np.nan, stance_conf_ge_08=np.nan,
        binary_questions=int((questions["type"] == "binary").sum()),
    )
    lengths = pd.DataFrame({"corpus": "Kialo perspectives", "words": perspectives["words"]})
    return row, lengths


def length_histogram(lengths: list[pd.DataFrame]) -> pd.DataFrame:
    """Compute what share of each dataset's texts falls in each length range.

    Args:
        lengths (list of pd.DataFrame): One table per dataset, with columns `corpus` and `words`.

    Returns:
        pd.DataFrame: One row per length range and one column per dataset; values are shares (0 to 1).
    """
    all_lengths = pd.concat(lengths)
    all_lengths["bin"] = pd.cut(all_lengths["words"], bins=LENGTH_BINS, labels=LENGTH_LABELS, right=False)
    texts_per_bin = all_lengths.groupby(["corpus", "bin"], observed=False).size()
    texts_per_corpus = all_lengths.groupby("corpus").size()
    return (texts_per_bin / texts_per_corpus).unstack(0).reindex(LENGTH_LABELS)


def length_figure(hist: pd.DataFrame | None = None) -> None:
    """Draw the bar chart of text lengths and save it as fig_dataset_lengths.png.

    Args:
        hist (pd.DataFrame or None): The output of length_histogram(). If None, it is read
            from dataset_length_hist.csv, so the figure can be redrawn without the raw data.
    """
    import matplotlib.pyplot as plt

    if hist is None:
        hist = pd.read_csv(TAB / "dataset_length_hist.csv", index_col="bin")
    fig, ax = plt.subplots(figsize=(8, 3.6), dpi=200)
    colors = [C["teal"], C["rust"], C["grey"]]
    positions = np.arange(len(LENGTH_LABELS))
    for i, corpus in enumerate(hist.columns):
        ax.bar(positions + (i - 1) * 0.27, hist[corpus].values * 100, width=0.27, color=colors[i], label=corpus)
    ax.set_xticks(positions, LENGTH_LABELS)
    ax.set_xlabel("words per argument")
    ax.set_ylabel("% of texts")
    ax.set_title("Argument length in the three candidate corpora")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "fig_dataset_lengths.png")
    plt.close(fig)
    print("saved", FIG / "fig_dataset_lengths.png")


def main() -> None:
    """Score the three datasets, then save the three tables and the length figure."""
    argq_row, argq_lengths, argq_sides = assess_argq()
    createdebate_row, createdebate_lengths, createdebate_sides = assess_createdebate()
    kialo_row, kialo_lengths = assess_kialo()

    assessment = pd.DataFrame([argq_row, createdebate_row, kialo_row])
    assessment.to_csv(TAB / "dataset_assessment.csv", index=False)
    print(assessment.T.to_string())

    hist = length_histogram([argq_lengths, createdebate_lengths, kialo_lengths])
    hist.to_csv(TAB / "dataset_length_hist.csv")
    side_depth = pd.concat([argq_sides, createdebate_sides], ignore_index=True)
    side_depth.to_csv(TAB / "dataset_side_depth.csv", index=False)

    length_figure(hist)


if __name__ == "__main__":
    main()
