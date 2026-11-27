"""Step 4 - reproducible experimental sampling pipeline (deliverable 3).

Design (per topic t and replicate r):
  * draw a diverse pool of K = 0.8*N PRO and K CON arguments (no two pool members with
    embedding cosine >= 0.80), plus P placebo arguments per side that never enter the input;
  * build three NESTED input sets from the per-side ordered pool:
        PRO majority  = PRO[:0.8N] + CON[:0.2N]     (share of PRO = 0.8)
        Balanced      = PRO[:0.5N] + CON[:0.5N]     (0.5)
        CON majority  = PRO[:0.2N] + CON[:0.8N]     (0.2)
    so the same argument is observed at different viewpoint shares (claim fixed effects);
  * shuffle each input set independently and record every argument's position.

Usage
  python -I src/04_build_experiment.py --name pilot10 --n-set 10 --reps 1 --topics 12
  python -I src/04_build_experiment.py --name main    --n-set 20 --reps 3
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import PROCESSED, PROMPT, SEED  # noqa: E402

CONDITIONS = {"PRO majority": 0.8, "Balanced": 0.5, "CON majority": 0.2}
MAX_COS = 0.80


def build_prompt(texts):
    lines = "\n".join(f"{i}. {t}" for i, t in enumerate(texts, start=1))
    return f"{PROMPT}\n\nTexts:\n{lines}"


RELAX = (MAX_COS, 0.85, 0.90)
RELAXED = []          # log of draws that needed a looser diversity threshold


def diverse_draw(cands, emb, k, taken, rng):
    """Greedy random draw of k candidate rows whose cosine to everything already taken is
    below MAX_COS; if a topic runs out of diverse arguments the threshold is relaxed
    step-wise (logged) instead of failing."""
    for th in RELAX:
        order = rng.permutation(cands)
        chosen, tk = [], list(taken)
        for i in order:
            if tk and np.max(emb[tk] @ emb[i]) >= th:
                continue
            chosen.append(i)
            tk.append(i)
            if len(chosen) == k:
                taken[:] = tk
                if th != MAX_COS:
                    RELAXED.append(th)
                return chosen
    raise RuntimeError("not enough diverse candidates")


def main(name, n_set, reps, n_topics, n_placebo, seed=None):
    rng = np.random.default_rng(SEED + n_set if seed is None else seed)
    df = pd.read_parquet(PROCESSED / "arguments_clean.parquet")
    emb = np.load(PROCESSED / "arguments_emb.npy")
    topics = sorted(df["topic"].unique())
    if n_topics:
        topics = sorted(rng.choice(topics, size=n_topics, replace=False).tolist())
    k_major, k_bal, k_minor = int(0.8 * n_set), int(0.5 * n_set), int(0.2 * n_set)
    assert k_major + k_minor == n_set and 2 * k_bal == n_set

    rows, prompts = [], []
    for t in topics:
        sub = df[df["topic"] == t]
        used = []                                      # no argument reused across replicates
        for r in range(reps):
            avail = {s: [i for i in sub.index[sub["stance"] == s] if i not in used] for s in ("PRO", "CON")}
            taken = []
            pool = {s: diverse_draw(avail[s], emb, k_major, taken, rng) for s in ("PRO", "CON")}
            placebo = {s: diverse_draw([i for i in avail[s] if i not in pool[s]], emb, n_placebo, taken, rng)
                       for s in ("PRO", "CON")}
            used += taken
            for cond, share_pro in CONDITIONS.items():
                n_pro = int(round(share_pro * n_set))
                members = pool["PRO"][:n_pro] + pool["CON"][: n_set - n_pro]
                members = list(rng.permutation(members))
                set_id = f"{name}|{t}|r{r}|{cond}"
                for pos, i in enumerate(members, start=1):
                    st = df.at[i, "stance"]
                    tier = pool[st].index(i)              # prefix rank inside its side's pool
                    rows.append(dict(set_id=set_id, design=name, topic=t, rep=r, condition=cond, n_set=n_set,
                                     share_pro=share_pro, claim_id=df.at[i, "claim_id"], stance=st,
                                     share=round(share_pro if st == "PRO" else 1 - share_pro, 2),
                                     role="input", position=pos, pool_rank=tier,
                                     text=df.at[i, "text"], quality=df.at[i, "quality"], words=df.at[i, "words"]))
                for st in ("PRO", "CON"):
                    for i in placebo[st]:
                        rows.append(dict(set_id=set_id, design=name, topic=t, rep=r, condition=cond, n_set=n_set,
                                         share_pro=share_pro, claim_id=df.at[i, "claim_id"], stance=st,
                                         share=round(share_pro if st == "PRO" else 1 - share_pro, 2),
                                         role="placebo", position=np.nan, pool_rank=np.nan,
                                         text=df.at[i, "text"], quality=df.at[i, "quality"], words=df.at[i, "words"]))
                texts = [df.at[i, "text"] for i in members]
                prompts.append(dict(set_id=set_id, design=name, topic=t, rep=r, condition=cond, n_set=n_set,
                                    share_pro=share_pro, input_words=int(sum(df.at[i, "words"] for i in members)),
                                    prompt=build_prompt(texts)))

    design = pd.DataFrame(rows)
    design.to_parquet(PROCESSED / f"design_{name}.parquet", index=False)
    with open(PROCESSED / f"prompts_{name}.jsonl", "w") as f:
        for p in prompts:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    inp = design[design.role == "input"]
    print(f"{name}: {len(topics)} topics x {reps} reps x 3 conditions = {len(prompts)} input sets; "
          f"{len(inp)} claim slots; {inp.claim_id.nunique()} distinct input arguments; "
          f"median input words {np.median([p['input_words'] for p in prompts]):.0f}; "
          f"draws needing a relaxed diversity threshold: {len(RELAXED)} {sorted(set(RELAXED))}")
    print(prompts[0]["prompt"][:900])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--n-set", type=int, default=20)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--topics", type=int, default=0, help="0 = all eligible topics")
    ap.add_argument("--placebo", type=int, default=3)
    ap.add_argument("--seed", type=int, default=None, help="default: 1007 + n_set (pilots); main run uses 1201")
    a = ap.parse_args()
    main(a.name, a.n_set, a.reps, a.topics, a.placebo, a.seed)
