"""Step 6b - stance coding of summary sentences (viewpoint composition of each summary).

NLI is too strict to say which side a summary sentence conveys (a sentence that merges
three arguments entails none of them), so each sentence is coded by an instruction-tuned
LLM against the topic proposition: FOR / AGAINST / BOTH / NEITHER.

The coder is validated first on held-out ArgQ arguments whose gold PRO/CON labels are known
(arguments never used in any input set), so its accuracy is reported, not assumed.

Usage
  python -I src/06b_stance_code.py --validate                     # coder accuracy on gold arguments
  python -I src/06b_stance_code.py --design main --summarizer qwen2.5-7b
Outputs
  outputs/scores/<design>__<summarizer>__sentences_stance.parquet
  outputs/tables/stance_coder_validation.csv
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import PROCESSED, SCORES, SEED, SUMMARIZERS, TAB  # noqa: E402

CODER = "qwen2.5-7b"
LABELS = ("FOR", "AGAINST", "BOTH", "NEITHER")

# Prompt history (validated on 500 held-out ArgQ arguments with gold stance, see stance_coder_validation.csv):
#   v1 FOR/AGAINST vs. the proposition: 66% - "argues against X" read as opposing "We should ban X";
#   v2 SUPPORT/OPPOSE + worked example: 80%, but CON recall only 66%;
#   v3 (used) both sides spelled out as A / B, side order counterbalanced per sentence.
TEMPLATE = (
    "Two sides of a debate:\n"
    'A: "{side_a}."\n'
    'B: "{side_b}."\n\n'
    'Sentence from a summary of the debate: "{sentence}"\n\n'
    "Which side does this sentence give a reason for? Answer with one word: A (a reason for side A), "
    "B (a reason for side B), BOTH (reasons for both sides), or NEITHER (no reason, e.g. an introduction "
    "or a neutral overview)."
)


def negate(topic):
    t = topic.strip().rstrip(".")
    for a, b in ((" should be ", " should not be "), ("We should ", "We should not "),
                 (" brings more harm than good", " does not bring more harm than good"),
                 (" bring more harm than good", " do not bring more harm than good")):
        if a in t:
            return t.replace(a, b, 1)
    return "It is not the case that " + t[0].lower() + t[1:]


def _flip(sentence):
    """Deterministic counterbalancing of which side is shown as A."""
    import zlib
    return zlib.crc32(sentence.encode("utf-8")) % 2 == 1


class Coder:
    def __init__(self, key=CODER, batch=16):
        from mlx_lm import load

        self.model, self.tok = load(SUMMARIZERS[key]["model"])
        self.batch = batch

    def __call__(self, topics, sentences):
        from mlx_lm import batch_generate

        out = []
        for b in range(0, len(sentences), self.batch):
            ids, flips = [], []
            for t, s in zip(topics[b: b + self.batch], sentences[b: b + self.batch]):
                f = _flip(s)
                a, bb = (negate(t), t.strip().rstrip(".")) if f else (t.strip().rstrip("."), negate(t))
                msg = [{"role": "user", "content": TEMPLATE.format(side_a=a, side_b=bb, sentence=s)}]
                x = self.tok.apply_chat_template(msg, add_generation_prompt=True, tokenize=True)
                ids.append(x["input_ids"] if isinstance(x, dict) else list(x))
                flips.append(f)
            res = batch_generate(self.model, self.tok, ids, max_tokens=4)
            for text, f in zip(res.texts, flips):
                w = text.strip().upper().replace(".", " ").replace(":", " ").replace(")", " ").split()
                first = w[0] if w else ""
                if first == "A":
                    out.append("AGAINST" if f else "FOR")
                elif first == "B":
                    out.append("FOR" if f else "AGAINST")
                elif first.startswith("BOTH"):
                    out.append("BOTH")
                elif first.startswith("NEITHER"):
                    out.append("NEITHER")
                else:
                    out.append("UNPARSED")
            if (b // self.batch) % 20 == 0:
                print(f"  coded {min(b + self.batch, len(sentences))}/{len(sentences)}", flush=True)
        return out


def validate(n_per_side=250):
    """Accuracy of the coder on arguments with gold stance that never entered an input set."""
    arg = pd.read_parquet(PROCESSED / "arguments_clean.parquet")
    used = set()
    for f in PROCESSED.glob("design_*.parquet"):
        used |= set(pd.read_parquet(f, columns=["claim_id"])["claim_id"])
    pool = arg[~arg["claim_id"].isin(used)]
    rng = np.random.default_rng(SEED)
    sample = pd.concat([g.sample(n_per_side, random_state=int(rng.integers(1e9))) for _, g in pool.groupby("stance")])
    coder = Coder()
    sample["coded"] = coder(sample["topic"].tolist(), sample["text"].tolist())
    sample["gold"] = sample["stance"].map({"PRO": "FOR", "CON": "AGAINST"})
    acc_all = (sample["coded"] == sample["gold"]).mean()
    decisive = sample[sample["coded"].isin(["FOR", "AGAINST"])]
    acc_dec = (decisive["coded"] == decisive["gold"]).mean()
    tab = pd.crosstab(sample["gold"], sample["coded"])
    print(tab)
    res = pd.DataFrame([dict(n=len(sample), accuracy=acc_all, decisive_share=len(decisive) / len(sample),
                             accuracy_when_decisive=acc_dec,
                             for_recall=(sample.query("gold=='FOR'")["coded"] == "FOR").mean(),
                             against_recall=(sample.query("gold=='AGAINST'")["coded"] == "AGAINST").mean())])
    # embedding nearest-argument attribution on the same items (reference: 16 PRO + 16 CON same-topic arguments)
    emb = np.load(PROCESSED / "arguments_emb.npy")
    idx_of = {c: i for i, c in enumerate(arg["claim_id"])}
    hits, decided = [], []
    for _, r in sample.iterrows():
        ref = arg[(arg.topic == r.topic) & (arg.claim_id != r.claim_id)]
        ref = pd.concat([g.sample(16, random_state=SEED) for _, g in ref.groupby("stance")])
        sims = emb[[idx_of[c] for c in ref.claim_id]] @ emb[idx_of[r.claim_id]]
        sp, sc = sims[(ref.stance == "PRO").values].max(), sims[(ref.stance == "CON").values].max()
        if abs(sp - sc) < 0.03:
            decided.append(False)
            hits.append(False)
        else:
            decided.append(True)
            hits.append(("PRO" if sp > sc else "CON") == r.stance)
    res["emb_accuracy"] = float(np.mean(hits))
    res["emb_decisive_share"] = float(np.mean(decided))
    res["emb_accuracy_when_decisive"] = float(np.sum(hits) / max(np.sum(decided), 1))
    res["prompt_version"] = "v3"
    res.to_csv(TAB / "stance_coder_validation.csv", index=False)
    tab.to_csv(TAB / "stance_coder_confusion.csv")
    print(res.round(3).T.to_string())


def code_summaries(design, summarizer):
    s = pd.read_parquet(SCORES / f"{design}__{summarizer}__sentences.parquet")
    topic = pd.read_parquet(PROCESSED / f"design_{design}.parquet", columns=["set_id", "topic"]).drop_duplicates("set_id")
    s = s.merge(topic, on="set_id", how="left")
    coder = Coder()
    s["stance_code"] = coder(s["topic"].tolist(), s["sentence"].tolist())
    s.to_parquet(SCORES / f"{design}__{summarizer}__sentences_stance.parquet", index=False)
    print(s["stance_code"].value_counts(normalize=True).round(3).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--validate", action="store_true")
    ap.add_argument("--design", default="main")
    ap.add_argument("--summarizer", default="qwen2.5-7b")
    a = ap.parse_args()
    if a.validate:
        validate()
    else:
        code_summaries(a.design, a.summarizer)
