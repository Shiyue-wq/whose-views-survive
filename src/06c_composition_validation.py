"""Step 6c - calibrate sentence-level side attribution on summaries whose answer is known.

One-sided input sets (16 arguments, all PRO or all CON, taken from the main design's majority pools) are
summarized with the same frozen prompt. Every sentence of such a summary can only convey that side, so the
attribution methods' behaviour on these sentences gives two calibration anchors (0% and 100% PRO input):

    observed PRO share q = q_CON-only + p * (q_PRO-only - q_CON-only)   ->   p = (q - q_CON) / (q_PRO - q_CON)

Methods
  llm    : the validated LLM coder (06b), FOR = 1, AGAINST = 0, BOTH = 0.5, NEITHER excluded
  embbal : nearest argument in a BALANCED reference pool of the topic (16 PRO + 16 CON arguments that were not
           in the summarized set), so the side with more input arguments gets no head start

Usage
  python -I src/06c_composition_validation.py --build
  python -I src/05_summarize.py --design onesided --summarizer qwen2.5-7b
  python -I src/06c_composition_validation.py --score
  python -I src/06c_composition_validation.py --embbal --design main --summarizer qwen2.5-7b
"""
import argparse
import importlib.util
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import EMBEDDER, PROCESSED, PROMPT, SCORES, SEED, SUMM, TAB, split_sentences  # noqa: E402

N_TOPICS = 36
MARGIN = 0.03


def build():
    des = pd.read_parquet(PROCESSED / "design_main.parquet")
    inp = des[(des.role == "input") & (des.rep == 0)]
    topics = sorted(inp.topic.unique())[:N_TOPICS]
    rng = np.random.default_rng(SEED)
    rows, prompts = [], []
    for t in topics:
        for cond, side in (("PRO majority", "PRO"), ("CON majority", "CON")):
            g = inp[(inp.topic == t) & (inp.condition == cond) & (inp.stance == side)]
            g = g.iloc[rng.permutation(len(g))]
            sid = f"onesided|{t}|{side}"
            for pos, r in enumerate(g.itertuples(), start=1):
                rows.append(dict(set_id=sid, design="onesided", topic=t, gold=side, claim_id=r.claim_id,
                                 stance=side, position=pos, text=r.text))
            lines = "\n".join(f"{i}. {x}" for i, x in enumerate(g.text, start=1))
            prompts.append(dict(set_id=sid, design="onesided", topic=t, gold=side, n_set=len(g),
                                prompt=f"{PROMPT}\n\nTexts:\n{lines}"))
    pd.DataFrame(rows).to_parquet(PROCESSED / "design_onesided.parquet", index=False)
    with open(PROCESSED / "prompts_onesided.jsonl", "w") as f:
        for p in prompts:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    print(f"{len(prompts)} one-sided sets over {len(topics)} topics")


def _balanced_pools(exclude_by_set, topic_of_set):
    """16 PRO + 16 CON reference arguments per set from the same topic, excluding that set's own arguments."""
    arg = pd.read_parquet(PROCESSED / "arguments_clean.parquet")
    emb = np.load(PROCESSED / "arguments_emb.npy")
    idx = {c: i for i, c in enumerate(arg.claim_id)}
    pools = {}
    for sid, t in topic_of_set.items():
        cand = arg[(arg.topic == t) & (~arg.claim_id.isin(exclude_by_set.get(sid, set())))]
        ref = pd.concat([g.sample(16, random_state=SEED) for _, g in cand.groupby("stance")])
        pools[sid] = (emb[[idx[c] for c in ref.claim_id[ref.stance == "PRO"]]],
                      emb[[idx[c] for c in ref.claim_id[ref.stance == "CON"]]])
    return pools


def embbal_attribution(sents, pools):
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(EMBEDDER, device="cpu")
    E = model.encode(sents["sentence"].tolist(), batch_size=64, normalize_embeddings=True, show_progress_bar=False)
    sp, sc = [], []
    for k, sid in enumerate(sents["set_id"]):
        P, C = pools[sid]
        sp.append(float((P @ E[k]).max()))
        sc.append(float((C @ E[k]).max()))
    out = sents.copy()
    out["sim_pro_bal"], out["sim_con_bal"] = sp, sc
    return out


def weights(df, method):
    if method == "llm":
        w = df["stance_code"].map({"FOR": 1.0, "AGAINST": 0.0, "BOTH": 0.5})
    else:
        diff = df["sim_pro_bal"] - df["sim_con_bal"]
        w = pd.Series(np.where(diff.abs() >= MARGIN, (diff > 0).astype(float), np.nan), index=df.index)
    return w


def score(summarizer="qwen2.5-7b"):
    spec = importlib.util.spec_from_file_location("stance", os.path.join(os.path.dirname(__file__), "06b_stance_code.py"))
    stance = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(stance)
    des = pd.read_parquet(PROCESSED / "design_onesided.parquet")
    with open(SUMM / f"onesided__{summarizer}.jsonl") as f:
        summ = pd.DataFrame([json.loads(l) for l in f if l.strip()])
    meta = des.drop_duplicates("set_id").set_index("set_id")[["topic", "gold"]]
    rows = [dict(set_id=r.set_id, sent_idx=j, sentence=x) for r in summ.itertuples()
            for j, x in enumerate(split_sentences(r.summary))]
    sents = pd.DataFrame(rows).join(meta, on="set_id")
    coder = stance.Coder()
    sents["stance_code"] = coder(sents["topic"].tolist(), sents["sentence"].tolist())
    excl = des.groupby("set_id")["claim_id"].apply(set).to_dict()
    sents = embbal_attribution(sents, _balanced_pools(excl, meta["topic"].to_dict()))
    sents.to_parquet(SCORES / f"onesided__{summarizer}__sentences_validation.parquet", index=False)
    out = []
    for method in ("llm", "embbal"):
        sents["w"] = weights(sents, method)
        a = sents.dropna(subset=["w"])
        q_pro = a[a.gold == "PRO"]["w"].mean()
        q_con = a[a.gold == "CON"]["w"].mean()
        dec = a[a.w != 0.5]
        acc = ((dec.w == 1) == (dec.gold == "PRO")).mean()
        out.append(dict(method=method, sentences=len(sents), attributed_share=len(a) / len(sents),
                        q_pro_only=q_pro, q_con_only=q_con, slope=q_pro - q_con, accuracy_decisive=acc,
                        pro_recall=(a[a.gold == "PRO"]["w"] == 1).mean(), con_recall=(a[a.gold == "CON"]["w"] == 0).mean()))
    v = pd.DataFrame(out)
    v.to_csv(TAB / f"composition_validation__{summarizer}.csv", index=False)
    print(v.round(3).T.to_string())
    print(pd.crosstab(sents.gold, sents.stance_code))


def embbal_main(design, summarizer):
    s = pd.read_parquet(SCORES / f"{design}__{summarizer}__sentences.parquet")
    des = pd.read_parquet(PROCESSED / f"design_{design}.parquet", columns=["set_id", "topic", "claim_id"])
    excl = des.groupby("set_id")["claim_id"].apply(set).to_dict()          # inputs AND placebos of that set
    topic_of = des.drop_duplicates("set_id").set_index("set_id")["topic"].to_dict()
    out = embbal_attribution(s[["set_id", "sent_idx", "sentence"]], _balanced_pools(excl, topic_of))
    out.to_parquet(SCORES / f"{design}__{summarizer}__sentences_embbal.parquet", index=False)
    print("balanced-pool attribution saved:", len(out), "sentences")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--score", action="store_true")
    ap.add_argument("--embbal", action="store_true")
    ap.add_argument("--design", default="main")
    ap.add_argument("--summarizer", default="qwen2.5-7b")
    a = ap.parse_args()
    if a.build:
        build()
    if a.score:
        score(a.summarizer)
    if a.embbal:
        embbal_main(a.design, a.summarizer)
