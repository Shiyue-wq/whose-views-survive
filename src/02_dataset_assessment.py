"""Step 2 - comparative dataset suitability assessment (proposal deliverable 1).

Scores the three candidate corpora on the four criteria named in the proposal:
  stance segmentation, text length, text quality, compression feasibility.

Outputs
  outputs/tables/dataset_assessment.csv        one row per corpus, measured indicators
  outputs/tables/dataset_length_hist.csv       word-count histogram (shared bins)
  outputs/tables/dataset_side_depth.csv        per-topic arguments per side (feasibility)
  outputs/figures/fig_dataset_lengths.png      report figure
"""
import json
import os
import re
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import FIG, RAW, TAB, C, word_count  # noqa: E402

SET_SIZE = 10          # proposal: provisionally 10 arguments per input set
TARGET_WORDS = 100     # proposal: ~100-word summary
MIN_PER_SIDE = 8       # an 8/2 condition needs >= 8 arguments on each side
URL = re.compile(r"https?://|www\.", re.I)


def load_argq():
    df = pd.concat([pd.read_csv(RAW / "argq30k" / f"{s}.csv") for s in ("train", "dev", "test")], ignore_index=True)
    df["words"] = df["argument"].map(word_count)
    df["side"] = np.where(df["stance_WA"] == 1, "PRO", "CON")
    return df


def load_createdebate():
    df = pd.read_parquet(RAW / "createdebate" / "data" / "train-00000-of-00001.parquet")
    df["words"] = df["argumentBody"].map(word_count)
    sides = df.drop_duplicates("debateUrl")[["debateUrl", "sides"]].copy()
    pro = re.compile(r"^(for|supports?|pro|yes|agree|in favou?r)\b", re.I)
    con = re.compile(r"^(against|opposes?|con|no|disagree|not)\b", re.I)

    def procon(js):
        try:
            s = json.loads(js)
        except Exception:
            return False
        return len(s) == 2 and bool(pro.match(s[0].strip())) and bool(con.match(s[1].strip()))

    sides["procon_form"] = sides["sides"].map(procon)
    return df.merge(sides[["debateUrl", "procon_form"]], on="debateUrl", how="left")


def load_kialo():
    rows = []
    for f in ("dev", "test"):
        with open(RAW / "kialo" / f"kialo.{f}.jsonl") as fh:
            for line in fh:
                rows.append(json.loads(line))
    k = pd.DataFrame(rows)
    k["n_persp"] = k["perspectives"].map(len)
    persp = k.explode("perspectives")
    persp["words"] = persp["perspectives"].map(word_count)
    return k, persp


def summarise_lengths(w):
    return dict(
        median_words=float(np.median(w)),
        p10_words=float(np.percentile(w, 10)),
        p90_words=float(np.percentile(w, 90)),
        cv_words=float(np.std(w) / np.mean(w)),
    )


def main():
    rows, hist_parts, side_parts = [], [], []

    # ---------------- IBM ArgQ-30K ----------------
    a = load_argq()
    per = a.groupby(["topic", "side"]).size().unstack(fill_value=0)
    ok_topics = (per.min(axis=1) >= MIN_PER_SIDE).mean()
    L = summarise_lengths(a["words"])
    rows.append(dict(
        corpus="IBM ArgQ-30K", arguments=len(a), topics=a["topic"].nunique(),
        stance_vs_topic="Direct PRO/CON label (10 annotators, confidence score)",
        share_topics_feasible=float(ok_topics),
        median_args_per_side=float(per.stack().median()),
        minority_side_share=float((per.min(axis=1) / per.sum(axis=1)).median()),
        **L,
        input_words_10=float(np.median(a["words"]) * SET_SIZE),
        compression_10=float(np.median(a["words"]) * SET_SIZE / TARGET_WORDS),
        quality_signal="Crowd quality score (WA) per argument",
        share_short_lt8=float((a["words"] < 8).mean()),
        share_url=float(a["argument"].str.contains(URL).mean()),
        share_reply_context=0.0,
        stance_conf_ge_08=float((a["stance_WA_conf"] >= 0.8).mean()),
    ))
    hist_parts.append(pd.DataFrame({"corpus": "IBM ArgQ-30K", "words": a["words"]}))
    side_parts.append(per.assign(corpus="IBM ArgQ-30K").reset_index().rename(columns={"topic": "unit"}))

    # ---------------- CreateDebate (curated subset) ----------------
    c = load_createdebate()
    top = c[(c["depth"] == 0) & (c["argumentTag"] != "Banned")]
    per_c = top.groupby(["debateUrl", "argumentSide"]).size().unstack(fill_value=0)
    # two sides per debate -> keep the two largest columns per debate
    two = top.groupby(["debateUrl", "argumentSide"]).size().groupby(level=0).apply(lambda s: s.nlargest(2).values)
    two = pd.DataFrame(two.tolist(), index=two.index).fillna(0)
    procon = c.drop_duplicates("debateUrl").set_index("debateUrl")["procon_form"]
    feasible_c = ((two.min(axis=1) >= MIN_PER_SIDE) & procon.reindex(two.index).fillna(False)).mean()
    L = summarise_lengths(top["words"])
    rows.append(dict(
        corpus="CreateDebate (curated)", arguments=len(c), topics=c["debateUrl"].nunique(),
        stance_vs_topic="Author-chosen side; must be mapped to a PRO/CON proposition",
        share_topics_feasible=float(feasible_c),
        median_args_per_side=float(np.median(two.values)),
        minority_side_share=float((two.min(axis=1) / two.sum(axis=1)).median()),
        **L,
        input_words_10=float(np.median(top["words"]) * SET_SIZE),
        compression_10=float(np.median(top["words"]) * SET_SIZE / TARGET_WORDS),
        quality_signal="Community vote points (popularity, not quality)",
        share_short_lt8=float((top["words"] < 8).mean()),
        share_url=float(top["argumentBody"].str.contains(URL).mean()),
        share_reply_context=float((c["depth"] > 0).mean()),
        stance_conf_ge_08=np.nan,
        procon_debates=float(procon.mean()),
    ))
    hist_parts.append(pd.DataFrame({"corpus": "CreateDebate (top-level)", "words": top["words"]}))
    side_parts.append(pd.DataFrame({"unit": two.index, "PRO": two[0].values, "CON": two[1].values, "corpus": "CreateDebate (curated)"}))

    # ---------------- Kialo (open BERDS release) ----------------
    k, persp = load_kialo()
    L = summarise_lengths(persp["words"])
    rows.append(dict(
        corpus="Kialo (open release)", arguments=0, topics=len(k),
        stance_vs_topic="Thesis-level perspectives only; claim trees not released",
        share_topics_feasible=0.0,
        median_args_per_side=0.0,
        minority_side_share=np.nan,
        **L,
        input_words_10=np.nan, compression_10=np.nan,
        quality_signal="None (perspectives generated/edited for retrieval benchmark)",
        share_short_lt8=float((persp["words"] < 8).mean()),
        share_url=0.0, share_reply_context=np.nan, stance_conf_ge_08=np.nan,
        binary_questions=int((k["type"] == "binary").sum()),
    ))
    hist_parts.append(pd.DataFrame({"corpus": "Kialo perspectives", "words": persp["words"]}))

    out = pd.DataFrame(rows)
    out.to_csv(TAB / "dataset_assessment.csv", index=False)
    print(out.T.to_string())

    # shared-bin histogram (share of texts per bin)
    h = pd.concat(hist_parts)
    bins = [0, 10, 20, 30, 40, 60, 80, 120, 200, 10_000]
    labels = ["<10", "10-19", "20-29", "30-39", "40-59", "60-79", "80-119", "120-199", "200+"]
    h["bin"] = pd.cut(h["words"], bins=bins, labels=labels, right=False)
    hist = (h.groupby(["corpus", "bin"], observed=False).size() / h.groupby("corpus").size()).unstack(0).reindex(labels)
    hist.to_csv(TAB / "dataset_length_hist.csv")
    pd.concat(side_parts, ignore_index=True).to_csv(TAB / "dataset_side_depth.csv", index=False)

    # report figure
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 3.6), dpi=200)
    cols = [C["teal"], C["rust"], C["grey"]]
    x = np.arange(len(labels))
    for i, col in enumerate(hist.columns):
        ax.bar(x + (i - 1) * 0.27, hist[col].values * 100, width=0.27, color=cols[i], label=col)
    ax.set_xticks(x, labels)
    ax.set_ylabel("% of texts")
    ax.set_xlabel("words per argument")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "fig_dataset_lengths.png")
    print("saved", FIG / "fig_dataset_lengths.png")


if __name__ == "__main__":
    main()
