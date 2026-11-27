"""Step 3 - clean and filter the selected corpus (IBM ArgQ-30K) (deliverable 2).

Filtering funnel (each step is logged):
  0 raw arguments
  1 text normalisation + exact-duplicate removal within topic
  2 clear stance: stance_WA_conf >= 0.8
  3 meaningful argument: WA quality >= 0.5
  4 length band: 8-45 words
  5 near-duplicate removal within topic (sentence-embedding cosine >= 0.90, keep higher quality)
  6 topic eligibility: enough arguments per side for all replicates

Outputs
  data/processed/arguments_clean.parquet   (+ embeddings in arguments_emb.npy)
  outputs/tables/filter_funnel.csv
  outputs/tables/clean_topic_counts.csv
"""
import argparse
import os
import re
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import EMBEDDER, PROCESSED, RAW, TAB, device, normalize_text, word_count  # noqa: E402

STANCE_CONF = 0.8
MIN_QUALITY = 0.5
MIN_WORDS, MAX_WORDS = 8, 45
NEAR_DUP = 0.90


def main(per_side_needed: int):
    df = pd.concat([pd.read_csv(RAW / "argq30k" / f"{s}.csv").assign(orig_split=s) for s in ("train", "dev", "test")],
                   ignore_index=True)
    df = df.rename(columns={"WA": "quality", "MACE-P": "quality_mace"})
    funnel = [("Raw arguments (71 topics)", len(df))]

    df["text"] = df["argument"].map(normalize_text)
    df["key"] = df["text"].str.lower().str.replace(r"[^a-z0-9 ]", "", regex=True).str.replace(r"\s+", " ", regex=True)
    df = df.drop_duplicates(["topic", "key"]).copy()
    funnel.append(("Normalised, exact duplicates removed", len(df)))

    df = df[df["stance_WA_conf"] >= STANCE_CONF]
    funnel.append((f"Clear stance (confidence >= {STANCE_CONF})", len(df)))

    df = df[df["quality"] >= MIN_QUALITY]
    funnel.append((f"Quality score >= {MIN_QUALITY}", len(df)))

    df["words"] = df["text"].map(word_count)
    df = df[(df["words"] >= MIN_WORDS) & (df["words"] <= MAX_WORDS)].copy()
    funnel.append((f"Length {MIN_WORDS}-{MAX_WORDS} words", len(df)))

    # near-duplicates (paraphrases) within topic
    from sentence_transformers import SentenceTransformer

    emb_model = SentenceTransformer(EMBEDDER, device=device())
    df = df.sort_values(["topic", "quality"], ascending=[True, False]).reset_index(drop=True)
    emb = emb_model.encode(df["text"].tolist(), batch_size=128, normalize_embeddings=True, show_progress_bar=False)
    keep = np.ones(len(df), dtype=bool)
    for _, idx in df.groupby("topic").indices.items():
        E = emb[idx]
        S = E @ E.T
        for j in range(len(idx)):            # rows are sorted by quality (desc) within topic
            if not keep[idx[j]]:
                continue
            dup = np.where(S[j, j + 1:] >= NEAR_DUP)[0] + j + 1
            keep[idx[dup]] = False
    df, emb = df[keep].reset_index(drop=True), emb[keep]
    funnel.append((f"Near-duplicates removed (cosine >= {NEAR_DUP})", len(df)))

    df["stance"] = np.where(df["stance_WA"] == 1, "PRO", "CON")
    counts = df.groupby(["topic", "stance"]).size().unstack(fill_value=0)
    ok = counts[(counts["PRO"] >= per_side_needed) & (counts["CON"] >= per_side_needed)].index
    df = df[df["topic"].isin(ok)].reset_index(drop=True)
    emb = emb[df.index.values] if len(emb) == len(df) else None
    funnel.append((f"Topics with >= {per_side_needed} per side ({len(ok)} topics)", len(df)))

    # recompute embeddings aligned with final rows (cheap) to avoid index bookkeeping errors
    emb = emb_model.encode(df["text"].tolist(), batch_size=128, normalize_embeddings=True, show_progress_bar=False)

    df["claim_id"] = [f"c{i:05d}" for i in range(len(df))]
    cols = ["claim_id", "topic", "stance", "text", "words", "quality", "quality_mace", "stance_WA_conf", "orig_split", "argument"]
    df[cols].to_parquet(PROCESSED / "arguments_clean.parquet", index=False)
    np.save(PROCESSED / "arguments_emb.npy", emb.astype(np.float32))

    f = pd.DataFrame(funnel, columns=["step", "n_arguments"])
    f.to_csv(TAB / "filter_funnel.csv", index=False)
    tc = df.groupby(["topic", "stance"]).size().unstack(fill_value=0).reset_index()
    tc.to_csv(TAB / "clean_topic_counts.csv", index=False)
    print(f.to_string(index=False))
    print("\nper-topic per-side counts:", tc[["PRO", "CON"]].describe().round(1).to_dict())
    print("words:", df["words"].describe().round(1).to_dict())


def embed_only():
    """Recreate arguments_emb.npy for the INCLUDED arguments_clean.parquet without re-filtering, so the cleaned
    set (and every design built on it) stays exactly as released."""
    from sentence_transformers import SentenceTransformer

    df = pd.read_parquet(PROCESSED / "arguments_clean.parquet")
    model = SentenceTransformer(EMBEDDER, device=device())
    emb = model.encode(df["text"].tolist(), batch_size=128, normalize_embeddings=True, show_progress_bar=False)
    np.save(PROCESSED / "arguments_emb.npy", emb.astype(np.float32))
    print(f"embeddings for {len(df)} arguments -> {PROCESSED / 'arguments_emb.npy'}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    # 3 replicates x (16 pool + 3 placebo) = 57 per side for the N=20 design
    ap.add_argument("--per-side-needed", type=int, default=57)
    ap.add_argument("--embed-only", action="store_true", help="only recompute embeddings for the included cleaned set")
    a = ap.parse_args()
    embed_only() if a.embed_only else main(a.per_side_needed)
