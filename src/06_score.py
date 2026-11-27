"""Step 6 - NLI-based semantic evaluation pipeline (deliverable 5).

For every (summary S, argument c_i) pair - input arguments AND never-shown placebo
arguments from the same topic - compute

  r_i         = P_NLI(entailment | premise=S, hypothesis=c_i)        (proposal metric, DeBERTa-v3-large NLI)
  r_i_sent    = max_j P_NLI(entailment | sentence_j(S), c_i)          (sentence-level, SummaC-style)
  r_i_robust  = P_NLI(entailment | S, c_i) with RoBERTa-large-MNLI    (second NLI model)
  cos_i       = max_j cosine(sentence_j(S), c_i)                      (embedding coverage, all-mpnet-base-v2)

and attribute each summary sentence to the closest input argument (embedding), which gives
the viewpoint composition of the summary itself.

Usage: python -I src/06_score.py --design main --summarizer qwen2.5-7b [--no-robust]
Outputs: outputs/scores/<design>__<summarizer>__{claims,sentences,summaries}.parquet
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import EMBEDDER, NLI_PRIMARY, NLI_ROBUST, PROCESSED, SCORES, SUMM, device, split_sentences  # noqa: E402


class NLI:
    def __init__(self, name, batch=32):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch, self.dev, self.batch = torch, device(), batch
        self.tok = AutoTokenizer.from_pretrained(name)
        self.model = AutoModelForSequenceClassification.from_pretrained(name).to(self.dev).eval()
        lab = {i: l.lower() for i, l in self.model.config.id2label.items()}
        self.i_ent = [i for i, l in lab.items() if l.startswith("entail")][0]
        self.i_con = [i for i, l in lab.items() if l.startswith("contra")][0]

    def __call__(self, premises, hypotheses):
        torch = self.torch
        n = len(premises)
        probs = np.zeros((n, 2), dtype=np.float32)
        order = np.argsort([len(p) + len(h) for p, h in zip(premises, hypotheses)])
        for b in range(0, n, self.batch):
            idx = order[b: b + self.batch]
            enc = self.tok([premises[j] for j in idx], [hypotheses[j] for j in idx], truncation=True,
                           max_length=512, padding=True, return_tensors="pt").to(self.dev)
            with torch.inference_mode():
                p = torch.softmax(self.model(**enc).logits.float(), dim=-1).cpu().numpy()
            probs[idx, 0], probs[idx, 1] = p[:, self.i_ent], p[:, self.i_con]
        return probs


def main(design, summarizer, robust, light=False, sent_level=False):
    t0 = time.time()
    des = pd.read_parquet(PROCESSED / f"design_{design}.parquet")
    with open(SUMM / f"{design}__{summarizer}.jsonl") as f:
        summ = pd.DataFrame([json.loads(l) for l in f if l.strip()]).drop_duplicates("set_id", keep="last")
    des = des[des["set_id"].isin(summ["set_id"])].reset_index(drop=True)
    sm = summ.set_index("set_id")["summary"]
    print(f"{design}/{summarizer}: {len(summ)} summaries, {len(des)} argument-summary pairs", flush=True)

    # sentence table
    sent_rows = []
    for sid, text in sm.items():
        for j, s in enumerate(split_sentences(text)):
            sent_rows.append(dict(set_id=sid, sent_idx=j, sentence=s))
    sents = pd.DataFrame(sent_rows)

    # ---------- NLI, whole summary as premise (proposal metric) ----------
    nli = NLI(NLI_PRIMARY)
    prem = des["set_id"].map(sm).tolist()
    hyp = des["text"].tolist()
    p = nli(prem, hyp)
    des["r_nli"], des["c_nli"] = p[:, 0], p[:, 1]
    print(f"  whole-summary NLI done ({time.time() - t0:.0f}s)", flush=True)

    # ---------- NLI, sentence level (max over sentences) + sentence attribution ----------
    if sent_level and not light:
        pairs = des[["set_id", "claim_id", "text", "role", "stance"]].reset_index().merge(
            sents.reset_index().rename(columns={"index": "sent_row"}), on="set_id")
        ps = nli(pairs["sentence"].tolist(), pairs["text"].tolist())
        pairs["ent"] = ps[:, 0]
        des["r_nli_sent"] = pairs.groupby("index")["ent"].max().reindex(des.index).values
        # which side does each summary sentence convey? max entailment over each side's INPUT arguments
        ip = pairs[pairs["role"] == "input"]
        side_max = ip.pivot_table(index="sent_row", columns="stance", values="ent", aggfunc="max")
        sents["ent_pro_max"] = side_max.get("PRO").reindex(sents.index)
        sents["ent_con_max"] = side_max.get("CON").reindex(sents.index)
        best = ip.loc[ip.groupby("sent_row")["ent"].idxmax(), ["sent_row", "claim_id", "ent"]].set_index("sent_row")
        sents["nli_best_claim"] = best["claim_id"].reindex(sents.index)
        print(f"  sentence-level NLI done on {len(pairs)} pairs ({time.time() - t0:.0f}s)", flush=True)
    del nli

    # ---------- second NLI model ----------
    if robust and not light:
        nli2 = NLI(NLI_ROBUST)
        p2 = nli2(prem, hyp)
        des["r_nli_robust"] = p2[:, 0]
        del nli2
        print(f"  robustness NLI done ({time.time() - t0:.0f}s)", flush=True)

    # ---------- embeddings: coverage + sentence attribution ----------
    from sentence_transformers import SentenceTransformer

    emb = SentenceTransformer(EMBEDDER, device=device())
    claim_txt = des.drop_duplicates("claim_id").set_index("claim_id")["text"]
    E_claim = dict(zip(claim_txt.index, emb.encode(claim_txt.tolist(), batch_size=128, normalize_embeddings=True)))
    E_sent = emb.encode(sents["sentence"].tolist(), batch_size=128, normalize_embeddings=True)
    sent_by_set = {sid: idx for sid, idx in sents.groupby("set_id").indices.items()}
    des["cos_sent"] = [float(np.max(E_sent[sent_by_set[s]] @ E_claim[c])) for s, c in zip(des["set_id"], des["claim_id"])]

    inp = des[des["role"] == "input"]
    att = []
    for sid, g in inp.groupby("set_id"):
        C = np.stack([E_claim[c] for c in g["claim_id"]])
        st = g["stance"].values
        for k in sent_by_set[sid]:
            sims = C @ E_sent[k]
            best = int(np.argmax(sims))
            pro = sims[st == "PRO"].max() if (st == "PRO").any() else -1
            con = sims[st == "CON"].max() if (st == "CON").any() else -1
            att.append(dict(row=k, best_claim=g["claim_id"].values[best], best_sim=float(sims[best]),
                            best_stance=st[best], sim_pro=float(pro), sim_con=float(con)))
    att = pd.DataFrame(att).set_index("row")
    sents = sents.join(att)
    sents["n_words"] = sents["sentence"].str.split().str.len()

    # ---------- summary-level table ----------
    meta = des.drop_duplicates("set_id").set_index("set_id")[["design", "topic", "rep", "condition", "n_set", "share_pro"]]
    s_tab = summ.set_index("set_id").join(meta)
    s_tab["n_sentences"] = sents.groupby("set_id").size()
    s_tab.reset_index().to_parquet(SCORES / f"{design}__{summarizer}__summaries.parquet", index=False)
    sents.to_parquet(SCORES / f"{design}__{summarizer}__sentences.parquet", index=False)
    des["summarizer"] = summarizer
    des.to_parquet(SCORES / f"{design}__{summarizer}__claims.parquet", index=False)

    q = des.groupby("role")[[c for c in ["r_nli", "r_nli_sent", "cos_sent", "r_nli_robust"] if c in des]].mean().round(3)
    print(q.to_string())
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--design", required=True)
    ap.add_argument("--summarizer", default="qwen2.5-7b")
    ap.add_argument("--no-robust", action="store_true")
    ap.add_argument("--light", action="store_true", help="whole-summary NLI + embeddings only (second summarizer)")
    ap.add_argument("--sent", action="store_true", help="also run sentence-level NLI (slow: ~5x more pairs)")
    a = ap.parse_args()
    main(a.design, a.summarizer, not a.no_robust, a.light, a.sent)
