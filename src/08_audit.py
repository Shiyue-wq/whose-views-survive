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
After labelling, run:  python -I src/08_audit.py --design main --summarizer claude-haiku-5.5 --score-labels
  outputs/tables/human_audit_agreement.csv   kappa, NLI validity (Spearman, AUC), placebo check, gap
  outputs/tables/human_audit_groups.csv      design-weighted human vs. NLI retention, minority vs. majority
  outputs/tables/human_audit_by_stratum.csv, human_audit_confusion.csv, human_audit_regression.csv
  outputs/audit/audit_consensus_with_scores.csv, disagreements_for_adjudication.csv
  outputs/figures/fig_human_audit.png
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import AUDIT, FIG, SCORES, SEED, SUMM, TAB, C  # noqa: E402

LABELS = AUDIT / "labels" / "retention_audit_labels.csv"   # both annotators' labels, once labelling is done
R_BINS = [-0.01, 0.1, 0.5, 0.9, 1.0]
R_BIN_LABELS = ["<0.1", "0.1-0.5", "0.5-0.9", ">=0.9"]


def _strata(d):
    """Audit strata: NLI-score bin x majority / minority / balanced, with never-shown arguments as 'placebo'."""
    d = d.copy()
    d["r_bin"] = pd.cut(d["r_nli"], R_BINS, labels=R_BIN_LABELS)
    d["share_grp"] = np.where(d["role"] == "placebo", "placebo",
                              np.where(d["share"] > 0.5, "majority", np.where(d["share"] < 0.5, "minority", "balanced")))
    return d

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
    d = _strata(d)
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
    df["distorted"] = pd.to_numeric(df["distorted"], errors="coerce")   # missing stays missing
    return df


def _design_means(s, pop, val):
    """Design-based mean of `val` per share group. The audit drew the same number of pairs from every stratum
    (NLI-score bin x majority/minority), so each audited pair is weighted by its stratum's population size."""
    N = pop.groupby(["share_grp", "r_bin"], observed=True).size()
    cell = s.groupby(["share_grp", "r_bin"], observed=True)[val].mean()
    out = {}
    for g in ("majority", "minority"):
        w, c = N.loc[g], cell.loc[g]
        idx = w.index.intersection(c.index)
        out[g] = float((c[idx] * w[idx]).sum() / w[idx].sum())
    out["gap"] = out["majority"] - out["minority"]
    return out


def _stratified_boot(s, pop, val, reps=2000):
    rng = np.random.default_rng(SEED)
    groups = [g for _, g in s.groupby(["share_grp", "r_bin"], observed=True)]
    draws = []
    for _ in range(reps):
        b = pd.concat([g.iloc[rng.integers(0, len(g), len(g))] for g in groups])
        draws.append(_design_means(b, pop, val))
    return pd.DataFrame(draws).quantile([0.025, 0.975])


def score_site_labels(path, design="main", summarizer="claude-haiku-5.5"):
    """Inter-annotator agreement, validity of the automatic scores against the human labels, and a
    design-weighted human estimate of minority vs. majority retention."""
    import statsmodels.formula.api as smf
    from scipy.stats import spearmanr
    from sklearn.metrics import cohen_kappa_score, roc_auc_score

    lab = load_site_labels(path)
    if lab.empty:
        print("no labels found in", path)
        return
    key = pd.read_csv(AUDIT / "audit_key.csv")
    sheet = pd.read_csv(AUDIT / "audit_sheet.csv")[["pair_id", "summary", "argument"]]
    anns = sorted(lab["annotator"].unique())
    out = dict(annotators=len(anns), labelled_pairs=int(lab["pair_id"].nunique()))
    for a in anns:
        la = lab[lab.annotator == a]
        out.update({f"{a}_n": len(la), f"{a}_share_0": float((la.covered == 0).mean()),
                    f"{a}_share_1": float((la.covered == 1).mean()), f"{a}_share_2": float((la.covered == 2).mean())})
        if la["distorted"].notna().any():
            out[f"{a}_share_distorted"] = float(la["distorted"].mean())

    # ---------------- inter-annotator agreement ----------------
    wide = lab.pivot_table(index="pair_id", columns="annotator", values="covered", aggfunc="first")
    if len(anns) >= 2:
        a, b = anns[0], anns[1]
        both = wide.dropna(subset=[a, b]).astype(int)
        x, y = both[a], both[b]
        out.update(
            pairs_both=len(both),
            exact_agreement=float((x == y).mean()),
            within_one_point=float(((x - y).abs() <= 1).mean()),
            kappa=float(cohen_kappa_score(x, y)),
            kappa_quadratic=float(cohen_kappa_score(x, y, weights="quadratic")),
            agreement_covered_any=float(((x >= 1) == (y >= 1)).mean()),
            kappa_covered_any=float(cohen_kappa_score(x >= 1, y >= 1)),
            agreement_fully_covered=float(((x == 2) == (y == 2)).mean()),
            kappa_fully_covered=float(cohen_kappa_score(x == 2, y == 2)),
            spearman_between_annotators=float(spearmanr(x, y).correlation),
        )
        dw = lab.pivot_table(index="pair_id", columns="annotator", values="distorted", aggfunc="first")
        if {a, b} <= set(dw.columns) and dw[[a, b]].notna().all(axis=None):
            out["kappa_distorted"] = float(cohen_kappa_score(dw[a], dw[b]))
        pd.crosstab(x.rename(f"{a} covered"), y.rename(f"{b} covered"), margins=True).to_csv(
            TAB / "human_audit_confusion.csv")

    # ---------------- consensus vs. automatic scores ----------------
    cons = lab.groupby("pair_id").agg(covered=("covered", "mean"), distorted=("distorted", "max")).reset_index()
    m = cons.merge(key, on="pair_id")
    m = m.merge(wide.add_prefix("covered_").reset_index(), on="pair_id")
    m["r_bin"] = pd.cut(m["r_nli"], R_BINS, labels=R_BIN_LABELS)
    m["covered_any"] = (m["covered"] >= 1).astype(int)          # consensus says at least partly covered
    m["covered_clear"] = (m["covered"] >= 1.5).astype(int)      # at least one 2 and no 0
    m["retention_h"] = m["covered"] / 2                         # human retention on a 0-1 scale
    inp = m[m.role == "input"]
    pl = m[m.role == "placebo"]
    out.update(
        spearman_covered_r_nli=float(spearmanr(m["covered"], m["r_nli"]).correlation),
        spearman_covered_r_nli_shown=float(spearmanr(inp["covered"], inp["r_nli"]).correlation),
        auc_r_nli_covered_any=float(roc_auc_score(m["covered_any"], m["r_nli"])),
        auc_r_nli_covered_clear=float(roc_auc_score(m["covered_clear"], m["r_nli"])),
        auc_cos_covered_any=float(roc_auc_score(m["covered_any"], m["cos_sent"])),
        human_covered_any_shown=float(inp["covered_any"].mean()),
        human_covered_any_placebo=float(pl["covered_any"].mean()) if len(pl) else float("nan"),
        human_mean_shown=float(inp["covered"].mean()),
        human_mean_placebo=float(pl["covered"].mean()) if len(pl) else float("nan"),
        nli_retained_but_human_no=float(((m["r_nli"] >= 0.5) & (m["covered"] < 0.5)).mean()),
        nli_missed_but_human_yes=float(((m["r_nli"] < 0.5) & (m["covered"] >= 1.5)).mean()),
    )
    if "r_nli_robust" in m:
        out["auc_r_nli_robust_covered_any"] = float(roc_auc_score(m["covered_any"], m["r_nli_robust"]))
    for a in anns:
        out[f"spearman_{a}_r_nli"] = float(spearmanr(m[f"covered_{a}"], m["r_nli"]).correlation)

    strata = (m.groupby(["share_grp", "r_bin"], observed=True)
              .agg(n=("pair_id", "size"), mean_r_nli=("r_nli", "mean"), human_mean=("covered", "mean"),
                   **{f"{a}_mean": (f"covered_{a}", "mean") for a in anns})
              .reset_index())
    strata.to_csv(TAB / "human_audit_by_stratum.csv", index=False)

    # ---------------- does the human audit reproduce the minority/majority gap? ----------------
    pop = _strata(pd.read_parquet(SCORES / f"{design}__{summarizer}__claims.parquet"))
    pop = pop[(pop.role == "input") & pop.share_grp.isin(["majority", "minority"])]
    s = inp[inp.share_grp.isin(["majority", "minority"])].copy()
    rows = []
    measures = [("nli_population", None), ("nli_audit_weighted", "r_nli"), ("human_consensus", "retention_h"),
                ("human_covered_any", "covered_any")]
    measures += [(f"human_{a}", f"h_{a}") for a in anns]
    for a in anns:
        s[f"h_{a}"] = s[f"covered_{a}"] / 2
    for name, col in measures:
        if col is None:
            est = pop.groupby("share_grp")["r_nli"].mean()
            est = dict(majority=float(est["majority"]), minority=float(est["minority"]))
            est["gap"] = est["majority"] - est["minority"]
            ci = None
        else:
            est = _design_means(s, pop, col)
            ci = _stratified_boot(s, pop, col)
        for g in ("minority", "majority", "gap"):
            rows.append(dict(measure=name, group=g, estimate=est[g],
                             lo=float(ci[g].iloc[0]) if ci is not None else np.nan,
                             hi=float(ci[g].iloc[1]) if ci is not None else np.nan))
    groups = pd.DataFrame(rows)
    groups.to_csv(TAB / "human_audit_groups.csv", index=False)
    gi = groups.set_index(["measure", "group"])["estimate"]
    out.update(gap_nli_population=gi["nli_population", "gap"], gap_human_consensus=gi["human_consensus", "gap"])

    # differential measurement error: given the NLI score, do humans rate minority arguments differently?
    s["minority"] = (s["share_grp"] == "minority").astype(int)
    reg = []
    bins = pd.get_dummies(s["r_bin"].astype(str), prefix="bin", drop_first=True, dtype=float)
    bins.columns = [f"bin{k}" for k in range(bins.shape[1])]          # NLI-bin fixed effects
    s = pd.concat([s, bins], axis=1)
    fe = " + ".join(bins.columns)
    for name, f in (("linear r_nli", "covered ~ r_nli + minority"), ("NLI-bin FE", f"covered ~ minority + {fe}")):
        fit = smf.ols(f, data=s).fit(cov_type="HC1")
        reg.append(dict(model=name, n=int(fit.nobs), coef_minority=fit.params["minority"],
                        se=fit.bse["minority"], p=fit.pvalues["minority"]))
    pd.DataFrame(reg).to_csv(TAB / "human_audit_regression.csv", index=False)
    out["minority_coef_given_nli_bin"] = reg[1]["coef_minority"]
    out["minority_coef_given_nli_bin_p"] = reg[1]["p"]

    res = pd.Series(out)
    res.to_csv(TAB / "human_audit_agreement.csv")
    m.merge(sheet, on="pair_id").to_csv(AUDIT / "audit_consensus_with_scores.csv", index=False)
    if len(anns) >= 2:
        a, b = anns[0], anns[1]
        dis = m[m[f"covered_{a}"] != m[f"covered_{b}"]].merge(sheet, on="pair_id")
        dis = dis.assign(diff=(dis[f"covered_{a}"] - dis[f"covered_{b}"]).abs()).sort_values(["diff", "pair_id"],
                                                                                              ascending=[False, True])
        dis["agreed_label"] = ""
        dis["resolution_note"] = ""
        dis[["pair_id", f"covered_{a}", f"covered_{b}", "distorted", "summary", "argument", "agreed_label",
             "resolution_note"]].to_csv(AUDIT / "disagreements_for_adjudication.csv", index=False)
    _audit_figure(m, groups, len(pop))
    print(res.round(3).to_string())
    print("\n", groups.round(3).to_string(index=False))
    print("\n", pd.DataFrame(reg).round(3).to_string(index=False))


def _audit_figure(m, groups, n_pop):
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "Arial", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.7), dpi=200, gridspec_kw=dict(width_ratios=[1.35, 1]))
    rng = np.random.default_rng(SEED)
    x = np.arange(len(R_BIN_LABELS))
    style = {"majority": (C["teal"], "o", "Majority side (80%)", -0.08),
             "minority": (C["rust"], "s", "Minority side (20%)", 0.08)}
    for g, (col, mk, lab, dx) in style.items():
        z = m[m.share_grp == g]
        means, lo, hi = [], [], []
        for b in R_BIN_LABELS:
            v = z.loc[z.r_bin == b, "covered"].to_numpy()
            bs = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(2000)]
            means.append(v.mean()); lo.append(np.quantile(bs, 0.025)); hi.append(np.quantile(bs, 0.975))
        means, lo, hi = map(np.array, (means, lo, hi))
        ax1.errorbar(x + dx, means, yerr=[means - lo, hi - means], color=col, marker=mk, ms=6, lw=2, capsize=3,
                     elinewidth=1, label=lab)
    pl = m[m.role == "placebo"]["covered"].to_numpy()
    if len(pl):
        bs = [pl[rng.integers(0, len(pl), len(pl))].mean() for _ in range(2000)]
        xp = len(R_BIN_LABELS) + 0.4
        ax1.errorbar([xp], [pl.mean()], yerr=[[pl.mean() - np.quantile(bs, 0.025)], [np.quantile(bs, 0.975) - pl.mean()]],
                     color=C["grey"], marker="D", ms=6, capsize=3, elinewidth=1, label="Never shown (placebo)")
        ax1.axvline(len(R_BIN_LABELS) - 0.3, color=C["line"], lw=1)
        ax1.set_xticks(list(x) + [xp], ["< 0.1", "0.1–0.5", "0.5–0.9", "≥ 0.9", "all\nplacebos"])
    ax1.set_ylim(0, 2.1)
    ax1.set_yticks([0, 1, 2], ["0 no", "1 partly", "2 yes"])
    ax1.set_xlabel("NLI retention score r of the pair")
    ax1.set_ylabel("Human coverage (mean of annotators)")
    ax1.set_title("Human labels vs. NLI score", loc="left", fontsize=10, color=C["ink"])
    ax1.legend(frameon=False, fontsize=8, loc="lower right")

    n_aud = int(m.share_grp.isin(["majority", "minority"]).sum())
    show = [("nli_population", f"NLI\n(all {n_pop:,} pairs)"), ("human_consensus", f"Human\n({n_aud} audited pairs, weighted)")]
    xb = np.arange(len(show))
    for k, g in enumerate(("minority", "majority")):
        col = style[g][0]
        for i, (meas, _) in enumerate(show):
            r = groups[(groups.measure == meas) & (groups.group == g)].iloc[0]
            pos = xb[i] + (k - 0.5) * 0.36
            err = None if np.isnan(r.lo) else [[r.estimate - r.lo], [r.hi - r.estimate]]
            ax2.bar(pos, r.estimate, width=0.34, color=col, edgecolor="white", linewidth=1.5,
                    yerr=err, capsize=3, error_kw=dict(elinewidth=1, ecolor=C["ink"]),
                    label=style[g][2] if i == 0 else None)
            ax2.text(pos, 0.02, f"{r.estimate:.2f}", ha="center", va="bottom", fontsize=8, color="white")
    ax2.set_xticks(xb, [s for _, s in show])
    ax2.set_ylim(0, 1.05)
    ax2.set_ylabel("Retention (0–1 scale)")
    ax2.set_title("Minority vs. majority retention", loc="left", fontsize=10, color=C["ink"])
    ax2.legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIG / "fig_human_audit.png")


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
                         "records saved with ArtifactData; without a path, outputs/audit/labels/"
                         "retention_audit_labels.csv (or the filled-in audit_sheet.csv)")
    a = ap.parse_args()
    if a.score_labels is not None:
        path = a.score_labels or (LABELS if LABELS.exists() else "")
        score_site_labels(path, a.design, a.summarizer) if path else score_labels()
    else:
        build(a.design, a.summarizer, a.n_per_cell)
