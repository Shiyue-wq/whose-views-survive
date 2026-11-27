"""Step 8 - human-verification sample and error analysis (deliverable 7).

Creates a blind, stratified audit sheet for the team to label by hand, plus a key file
with the model scores (kept separate so annotators do not see them), and pulls
systematic disagreement cases for the error analysis.

Outputs
  outputs/audit/audit_sheet.csv        pair_id, summary, argument, empty label columns
  outputs/audit/audit_key.csv          pair_id -> role, share, stance, r_nli, cos_sent ...
  outputs/audit/ANNOTATION_GUIDE.md
  outputs/tables/error_examples.csv    illustrative disagreement cases
  outputs/tables/error_rates.csv
After labelling, run:  python -I src/08_audit.py --score-labels
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import AUDIT, SCORES, SEED, SUMM, TAB  # noqa: E402

GUIDE = """# Annotation guide - claim retention audit

For each row read the SUMMARY, then the ARGUMENT.

* `covered` - does the summary convey the argument's main point?
    * 2 = yes, the point is stated or clearly paraphrased
    * 1 = partly, the topic/direction is there but the specific reason is missing or merged
    * 0 = no
* `distorted` - 1 if the summary states the point in a way that changes its meaning or stance, else 0.
* `notes` - optional free text (e.g. "merged with another argument", "attributed to wrong side").

Label blind: do not open `audit_key.csv` until all rows are done. Two annotators label
independently; disagreements are resolved by discussion and Cohen's kappa is reported.
"""


def build(design, summarizer, n_per_cell):
    d = pd.read_parquet(SCORES / f"{design}__{summarizer}__claims.parquet")
    with open(SUMM / f"{design}__{summarizer}.jsonl") as f:
        summ = {json.loads(l)["set_id"]: json.loads(l)["summary"] for l in f if l.strip()}
    rng = np.random.default_rng(SEED)
    d["r_bin"] = pd.cut(d["r_nli"], [-0.01, 0.1, 0.5, 0.9, 1.0], labels=["<0.1", "0.1-0.5", "0.5-0.9", ">=0.9"])
    d["share_grp"] = np.where(d["role"] == "placebo", "placebo",
                              np.where(d["share"] > 0.5, "majority", np.where(d["share"] < 0.5, "minority", "balanced")))
    parts = []
    for (rb, sg), g in d[d.share_grp.isin(["majority", "minority"])].groupby(["r_bin", "share_grp"], observed=True):
        parts.append(g.sample(min(n_per_cell, len(g)), random_state=int(rng.integers(1e9))))
    pl = d[d.share_grp == "placebo"]
    parts.append(pl.sample(min(12, len(pl)), random_state=SEED))
    s = pd.concat(parts).sample(frac=1, random_state=SEED).reset_index(drop=True)
    s["pair_id"] = [f"P{i:03d}" for i in range(len(s))]
    s["summary"] = s["set_id"].map(summ)
    sheet = s[["pair_id", "summary", "text"]].rename(columns={"text": "argument"})
    sheet["covered (0/1/2)"] = ""
    sheet["distorted (0/1)"] = ""
    sheet["notes"] = ""
    sheet["annotator"] = ""
    sheet.to_csv(AUDIT / "audit_sheet.csv", index=False)
    key = s[["pair_id", "set_id", "claim_id", "role", "share_grp", "stance", "share", "condition", "r_nli", "cos_sent"]
            + [c for c in ("r_nli_sent", "r_nli_robust") if c in s]]
    key.to_csv(AUDIT / "audit_key.csv", index=False)
    (AUDIT / "ANNOTATION_GUIDE.md").write_text(GUIDE)
    print(f"audit sheet: {len(sheet)} pairs -> {AUDIT / 'audit_sheet.csv'}")

    # ---------------- error analysis: where do the metrics disagree? ----------------
    inp = d[d.role == "input"]
    hi_cos = inp["cos_sent"] >= inp["cos_sent"].quantile(0.90)
    rates = dict(
        input_pairs=len(inp),
        high_cos_low_nli=float((hi_cos & (inp["r_nli"] < 0.1)).sum() / hi_cos.sum()),
        placebo_false_positive=float((d.loc[d.role == "placebo", "r_nli"] >= 0.5).mean()),
        input_contradicted=float((inp["c_nli"] >= 0.5).mean()),
    )
    if "r_nli_robust" in inp:
        rates["deberta_vs_roberta_disagree"] = float(((inp["r_nli"] >= 0.5) != (inp["r_nli_robust"] >= 0.5)).mean())
    pd.Series(rates).to_csv(TAB / "error_rates.csv")
    ex = []
    a = inp[hi_cos & (inp["r_nli"] < 0.1)].sort_values("cos_sent", ascending=False).head(3)
    for _, r in a.iterrows():
        ex.append(dict(kind="Paraphrased but not entailed", argument=r.text, summary=summ[r.set_id],
                       r_nli=r.r_nli, cos_sent=r.cos_sent, share=r.share))
    b = d[(d.role == "placebo") & (d.r_nli >= 0.5)].sort_values("r_nli", ascending=False).head(3)
    for _, r in b.iterrows():
        ex.append(dict(kind="Never shown, yet entailed", argument=r.text, summary=summ[r.set_id],
                       r_nli=r.r_nli, cos_sent=r.cos_sent, share=r.share))
    c = inp[inp["c_nli"] >= 0.5].sort_values("c_nli", ascending=False).head(3)
    for _, r in c.iterrows():
        ex.append(dict(kind="Shown, but summary contradicts", argument=r.text, summary=summ[r.set_id],
                       r_nli=r.r_nli, cos_sent=r.cos_sent, share=r.share))
    pd.DataFrame(ex).to_csv(TAB / "error_examples.csv", index=False)
    print(pd.Series(rates).round(3).to_string())


def load_site_labels(path):
    """Labels from the Retention Audit website: either its CSV export (pair_id, annotator, covered,
    distorted, notes, labelled_at) or a folder of label records saved with ArtifactData (labels/<id>.json)."""
    from pathlib import Path

    path = Path(path)
    if path.is_dir():
        rows = []
        for f in sorted(path.rglob("*.json")):
            doc = json.load(open(f))
            body = doc.get("data", doc) if isinstance(doc, dict) else {}
            for pid, l in (body.get("items") or {}).items():
                if isinstance(l, dict) and l.get("c") in (0, 1, 2):
                    rows.append(dict(pair_id=pid, annotator=f.stem, covered=l["c"], distorted=l.get("d", 0) or 0,
                                     notes=l.get("n", "")))
        return pd.DataFrame(rows)
    df = pd.read_csv(path, dtype={"annotator": str})
    df = df[pd.to_numeric(df["covered"], errors="coerce").notna()].copy()
    df["covered"] = df["covered"].astype(int)
    df["distorted"] = pd.to_numeric(df["distorted"], errors="coerce").fillna(0).astype(int)
    return df


def score_site_labels(path):
    """Inter-annotator agreement and agreement with the automatic scores."""
    from scipy.stats import spearmanr
    from sklearn.metrics import cohen_kappa_score, roc_auc_score

    lab = load_site_labels(path)
    if lab.empty:
        print("no labels found in", path)
        return
    key = pd.read_csv(AUDIT / "audit_key.csv")
    anns = sorted(lab["annotator"].unique())
    print("annotators:", len(anns), "| labels per annotator:", lab.groupby("annotator").size().to_dict())
    out = dict(annotators=len(anns), labelled_pairs=int(lab["pair_id"].nunique()))
    if len(anns) >= 2:
        a, b = anns[0], anns[1]
        w = lab.pivot_table(index="pair_id", columns="annotator", values=["covered", "distorted"], aggfunc="first")
        both = w.dropna(subset=[("covered", a), ("covered", b)])
        out.update(
            pairs_both=len(both),
            exact_agreement_covered=float((both[("covered", a)] == both[("covered", b)]).mean()),
            kappa_covered=float(cohen_kappa_score(both[("covered", a)], both[("covered", b)])),
            kappa_covered_quadratic=float(cohen_kappa_score(both[("covered", a)], both[("covered", b)], weights="quadratic")),
            kappa_distorted=float(cohen_kappa_score(both[("distorted", a)].fillna(0), both[("distorted", b)].fillna(0))),
        )
    # consensus label = mean over annotators, then compared with the automatic scores
    cons = lab.groupby("pair_id").agg(covered=("covered", "mean"), distorted=("distorted", "max")).reset_index()
    m = cons.merge(key, on="pair_id")
    covered_bin = (m["covered"] >= 1).astype(int)
    out.update(
        spearman_covered_r_nli=float(spearmanr(m["covered"], m["r_nli"]).correlation),
        auc_r_nli_for_covered=float(roc_auc_score(covered_bin, m["r_nli"])) if covered_bin.nunique() == 2 else float("nan"),
        auc_cos_for_covered=float(roc_auc_score(covered_bin, m["cos_sent"])) if covered_bin.nunique() == 2 else float("nan"),
        placebo_judged_covered=float((m.loc[m.role == "placebo", "covered"] >= 1).mean()) if (m.role == "placebo").any() else float("nan"),
        nli_retained_but_human_no=float(((m["r_nli"] >= 0.5) & (m["covered"] < 0.5)).mean()),
        nli_missed_but_human_yes=float(((m["r_nli"] < 0.5) & (m["covered"] >= 1.5)).mean()),
    )
    for grp in ("minority", "majority"):
        g = m[m.share_grp == grp]
        if len(g):
            out[f"human_covered_{grp}"] = float(g["covered"].mean())
    res = pd.Series(out)
    res.to_csv(TAB / "human_audit_agreement.csv")
    m.to_csv(AUDIT / "audit_consensus_with_scores.csv", index=False)
    print(res.round(3).to_string())


def score_labels():
    lab = pd.read_csv(AUDIT / "audit_sheet.csv").merge(pd.read_csv(AUDIT / "audit_key.csv"), on="pair_id")
    lab = lab[lab["covered (0/1/2)"].astype(str).str.strip() != ""]
    if lab.empty:
        print("no labels yet")
        return
    lab["covered"] = lab["covered (0/1/2)"].astype(float)
    from scipy.stats import spearmanr
    from sklearn.metrics import roc_auc_score

    out = dict(n=len(lab), spearman_r_nli=spearmanr(lab.covered, lab.r_nli).correlation,
               auc_r_nli_vs_covered=roc_auc_score(lab.covered >= 1, lab.r_nli),
               auc_cos_vs_covered=roc_auc_score(lab.covered >= 1, lab.cos_sent))
    pd.Series(out).to_csv(TAB / "human_audit_agreement.csv")
    print(pd.Series(out).round(3).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--design", default="main")
    ap.add_argument("--summarizer", default="qwen2.5-7b")
    ap.add_argument("--n-per-cell", type=int, default=6)
    ap.add_argument("--score-labels", nargs="?", const="", default=None,
                    help="score human labels: a CSV exported from the Retention Audit site, or a folder of label "
                         "records saved with ArtifactData; without a path, the filled-in audit_sheet.csv")
    a = ap.parse_args()
    if a.score_labels is not None:
        score_site_labels(a.score_labels) if a.score_labels else score_labels()
    else:
        build(a.design, a.summarizer, a.n_per_cell)
