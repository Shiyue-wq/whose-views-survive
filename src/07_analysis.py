"""Step 7 - statistical analysis and visualisation (deliverable 6).

Usage
  python -I src/07_analysis.py --pilot                       # pilot10 vs pilot20 feasibility table
  python -I src/07_analysis.py --design main --summarizer claude-haiku-5.5 --robust-summarizer qwen2.5-7b,llama3.2-3b

Main specification (proposal):  r_ict = a + b*Share_ict + g*Stance_i + d_t + e_ict
  - OLS, topic fixed effects absorbed by within-topic demeaning, SEs clustered by topic.
  - Extensions: position/quality controls, argument (claim) fixed effects, placebo-adjusted
    outcome, alternative retention metrics, a second NLI model, a second summarizer.
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import FIG, SCORES, SEED, TAB, C, dump_json  # noqa: E402

RNG = np.random.default_rng(SEED)
B = 1000
THRESH = 0.5          # "retained" if P(entailment) >= 0.5
ATTR_SIM, ATTR_MARGIN = 0.45, 0.03   # sentence attribution rules (embedding cosine)


# ----------------------------------------------------------------------------- loading
def load(design, summarizer):
    stem = SCORES / f"{design}__{summarizer}"
    d = pd.read_parquet(f"{stem}__claims.parquet")
    s_path = f"{stem}__sentences_stance.parquet"
    s = pd.read_parquet(s_path if os.path.exists(s_path) else f"{stem}__sentences.parquet")
    eb = f"{stem}__sentences_embbal.parquet"
    if os.path.exists(eb):
        s = s.merge(pd.read_parquet(eb)[["set_id", "sent_idx", "sim_pro_bal", "sim_con_bal"]],
                    on=["set_id", "sent_idx"], how="left")
    m = pd.read_parquet(f"{stem}__summaries.parquet")
    d["share"] = d["share"].round(2)
    d["share_pro"] = d["share_pro"].round(2)
    d["is_input"] = (d["role"] == "input").astype(int)
    d["topic_code"] = d["topic"].astype("category").cat.codes
    n = d["n_set"]
    d["rel_pos"] = (d["position"] - 1) / (n - 1)
    d["first"] = (d["position"] == 1).astype(float)
    d["last"] = (d["position"] == n).astype(float)
    d["pro"] = (d["stance"] == "PRO").astype(int)
    d["majority"] = (d["share"] > 0.5).astype(int)
    d["minority"] = (d["share"] < 0.5).astype(int)
    # placebo baseline: mean score of never-shown arguments of the same stance, same summary
    for col in [c for c in ["r_nli", "r_nli_sent", "cos_sent", "r_nli_robust"] if c in d]:
        base = d[d.role == "placebo"].groupby(["set_id", "stance"])[col].mean().rename(col + "_pl")
        d = d.merge(base, left_on=["set_id", "stance"], right_index=True, how="left")
        d[col + "_adj"] = d[col] - d[col + "_pl"]
    d["retained"] = (d["r_nli"] >= THRESH).astype(int)
    return d, s, m


# ----------------------------------------------------------------------------- helpers
def boot_mean(df, value, by, cluster="topic", b=B):
    """Mean of `value` by groups with a cluster (topic) bootstrap 95% CI."""
    groups = df.groupby(by)[value].mean()
    clusters = df[cluster].unique()
    idx = {c: g.index.values for c, g in df.groupby(cluster)}
    draws = []
    for _ in range(b):
        pick = RNG.choice(clusters, size=len(clusters), replace=True)
        bd = df.loc[np.concatenate([idx[c] for c in pick])]
        draws.append(bd.groupby(by)[value].mean())
    draws = pd.concat(draws, axis=1)
    out = pd.DataFrame({"mean": groups, "lo": draws.quantile(0.025, axis=1), "hi": draws.quantile(0.975, axis=1)})
    return out.reset_index()


def demean(df, cols, fe):
    g = df.groupby(fe)[cols].transform("mean")
    return df[cols] - g


def fe_ols(df, y, xs, fe, cluster="topic_code"):
    """OLS with one set of fixed effects absorbed by demeaning; cluster-robust SEs."""
    d = df.dropna(subset=[y] + xs).copy()
    if fe == "claim_id":                      # drop singletons (arguments seen in one condition only)
        d = d[d.groupby("claim_id")[y].transform("size") > 1]
    Z = demean(d, [y] + xs, fe)
    res = sm.OLS(Z[y].values, Z[xs].values).fit(cov_type="cluster", cov_kwds={"groups": d[cluster].values})
    out = pd.DataFrame({"term": xs, "coef": res.params, "se": res.bse, "p": res.pvalues})
    out["lo"], out["hi"] = out["coef"] - 1.96 * out["se"], out["coef"] + 1.96 * out["se"]
    out["n"] = len(d)
    out["clusters"] = d[cluster].nunique()
    return out


def auc_ci(df, score, b=300):
    y, s = df["is_input"].values, df[score].values
    point = roc_auc_score(y, s)
    clusters = df["topic"].unique()
    idx = {c: g.index.values for c, g in df.groupby("topic")}
    draws = []
    for _ in range(b):
        pick = RNG.choice(clusters, size=len(clusters), replace=True)
        bd = df.loc[np.concatenate([idx[c] for c in pick])]
        draws.append(roc_auc_score(bd["is_input"], bd[score]))
    return point, np.quantile(draws, 0.025), np.quantile(draws, 0.975)


def summary_gap(d, col="r_nli"):
    """Per-summary majority-minority gap G = R_majority - R_minority (unbalanced conditions)."""
    inp = d[(d.role == "input") & (d.share != 0.5)]
    R = inp.groupby(["set_id", "topic", "condition", "majority"])[col].mean().unstack("majority")
    R["G"] = R[1] - R[0]
    return R.reset_index()


def composition(s, d, method="auto"):
    """Viewpoint composition of the summary text via sentence attribution.

    llm : sentence stance coded FOR / AGAINST / BOTH / NEITHER by the validated LLM coder
          (BOTH counts half for each side, NEITHER = framing, excluded)            [primary]
    emb : nearest input argument by embedding cosine, with a similarity floor and side margin.
    nli : sentence entails (P >= 0.5) at least one input argument of a side (very sparse).
    """
    meta = d.drop_duplicates("set_id").set_index("set_id")[["topic", "condition", "share_pro"]]
    s = s.drop(columns=[c for c in ("topic", "condition", "share_pro") if c in s]).join(meta, on="set_id")
    if method == "auto":
        method = "llm" if "stance_code" in s else "emb"
    if method == "llm":
        s["attributed"] = s["stance_code"].isin(["FOR", "AGAINST", "BOTH"])
        s["w"] = s["stance_code"].map({"FOR": 1.0, "AGAINST": 0.0, "BOTH": 0.5})
        s["side"] = s["stance_code"].map({"FOR": "PRO", "AGAINST": "CON", "BOTH": "BOTH"})
    elif method == "embbal":
        diff = s["sim_pro_bal"] - s["sim_con_bal"]
        s["attributed"] = diff.abs() >= ATTR_MARGIN
        s["side"] = np.where(diff > 0, "PRO", "CON")
        s["w"] = (diff > 0).astype(float)
    elif method == "nli":
        mx = s[["ent_pro_max", "ent_con_max"]].max(axis=1)
        s["attributed"] = mx >= THRESH
        s["side"] = np.where(s["ent_pro_max"] >= s["ent_con_max"], "PRO", "CON")
        s["w"] = (s["side"] == "PRO").astype(float)
    else:
        s["attributed"] = (s["best_sim"] >= ATTR_SIM) & ((s["sim_pro"] - s["sim_con"]).abs() >= ATTR_MARGIN)
        s["side"] = np.where(s["sim_pro"] > s["sim_con"], "PRO", "CON")
        s["w"] = (s["side"] == "PRO").astype(float)
    s["method"] = method
    a = s[s["attributed"]].copy()
    a["w_pro_words"] = a["w"] * a["n_words"]
    per = a.groupby(["set_id", "topic", "condition", "share_pro"]).agg(
        n_attr=("w", "size"), pro_sent=("w", "mean"),
        pro_words=("w_pro_words", "sum"), words=("n_words", "sum")).reset_index()
    per["pro_word_share"] = per["pro_words"] / per["words"]
    tot = s.groupby("set_id").agg(n_sent=("sentence", "size"), n_attr_all=("attributed", "sum"))
    per = per.merge(tot, on="set_id", how="left")
    # first one-sided sentence: does the majority side come first?
    first = a[a["side"].isin(["PRO", "CON"])].sort_values("sent_idx").groupby("set_id").first()["side"]
    per["first_side"] = per["set_id"].map(first)
    return s, per


def coder_rates():
    """Sensitivity and false-positive rate of the stance coder among decisive codes (FOR/AGAINST),
    from the gold-label validation (06b_stance_code.py --validate)."""
    path = TAB / "stance_coder_confusion.csv"
    if not path.exists():
        return None
    conf = pd.read_csv(path, index_col=0)
    dec = [c for c in ("FOR", "AGAINST") if c in conf.columns]
    se = conf.loc["FOR", "FOR"] / conf.loc["FOR", dec].sum()
    fp = conf.loc["AGAINST", "FOR"] / conf.loc["AGAINST", dec].sum()
    return float(se), float(fp)


CAL_SUMMARIZER = None      # set in main(): calibration must come from the same summarizer's one-sided summaries


def calibrate(q, method):
    """Map an observed PRO share to the true share using the one-sided calibration summaries (06c);
    falls back to the argument-level coder error rates for the LLM coder."""
    path = TAB / f"composition_validation__{CAL_SUMMARIZER}.csv"
    if path.exists():
        cal = pd.read_csv(path).set_index("method")
        if method in cal.index:
            r = cal.loc[method]
            return (q - r.q_con_only) / (r.q_pro_only - r.q_con_only)
    if method == "llm" and coder_rates():
        return correct_share(q, coder_rates())
    return None


def correct_share(q, rates):
    """Rogan-Gladen correction of an observed PRO share q for coder misclassification (linear, unclipped)."""
    se, fp = rates
    return (q - fp) / (se - fp)


# ----------------------------------------------------------------------------- pilot
def pilot(summarizer):
    rows = []
    for design in ("pilot10", "pilot20"):
        d, s, m = load(design, summarizer)
        inp = d[d.role == "input"]
        g = summary_gap(d)
        auc = roc_auc_score(d["is_input"], d["r_nli"])
        in_words = inp.groupby("set_id")["words"].sum()
        rows.append(dict(
            design=design, n_set=int(d["n_set"].iloc[0]), summaries=len(m),
            input_words=float(in_words.mean()), summary_words=float(m["summary_words"].mean()),
            within_80_120=float(m["summary_words"].between(80, 120).mean()),
            compression=float((in_words / m.set_index("set_id")["summary_words"]).mean()),
            r_input=float(inp["r_nli"].mean()), r_placebo=float(d[d.role == "placebo"]["r_nli"].mean()),
            retained_share=float(inp["retained"].mean()), auc_nli=float(auc),
            auc_cos=float(roc_auc_score(d["is_input"], d["cos_sent"])),
            gap_G=float(g["G"].mean()), gap_sd=float(g["G"].std()),
        ))
    out = pd.DataFrame(rows)
    out.to_csv(TAB / "pilot_comparison.csv", index=False)
    print(out.T.to_string())


# ----------------------------------------------------------------------------- main
def main(design, summarizer, robust_summarizer):
    global CAL_SUMMARIZER
    CAL_SUMMARIZER = summarizer
    cal_src = TAB / f"composition_validation__{summarizer}.csv"
    (TAB / "composition_validation.csv").unlink(missing_ok=True)
    if cal_src.exists():                              # copy of the main summarizer's calibration
        import shutil
        shutil.copy(cal_src, TAB / "composition_validation.csv")
    d, s, m = load(design, summarizer)
    inp = d[d.role == "input"].copy()
    res = {}

    # 1. metric validity: do metrics separate shown arguments from never-shown placebo arguments?
    metrics = [("r_nli", "NLI entailment, DeBERTa-v3 (main)"), ("r_nli_sent", "NLI entailment, best sentence"),
               ("r_nli_robust", "NLI entailment, RoBERTa-MNLI"), ("cos_sent", "Embedding cosine, best sentence")]
    metrics = [m for m in metrics if m[0] in d]
    val = []
    for col, lab in metrics:
        a, lo, hi = auc_ci(d, col)
        val.append(dict(metric=lab, col=col, auc=a, lo=lo, hi=hi,
                        mean_input=d.loc[d.is_input == 1, col].mean(), mean_placebo=d.loc[d.is_input == 0, col].mean()))
    val = pd.DataFrame(val)
    val.to_csv(TAB / "metric_validity.csv", index=False)
    print("\n[validity]\n", val.round(3).to_string(index=False))

    # distribution of r for input vs placebo
    bins = np.linspace(0, 1, 11)
    hist = pd.DataFrame({
        "bin": [f"{bins[i]:.1f}-{bins[i + 1]:.1f}" for i in range(10)],
        "input": np.histogram(d.loc[d.is_input == 1, "r_nli"], bins=bins)[0] / d.is_input.sum(),
        "placebo": np.histogram(d.loc[d.is_input == 0, "r_nli"], bins=bins)[0] / (1 - d.is_input).sum()})
    hist.to_csv(TAB / "r_hist_input_vs_placebo.csv", index=False)

    # 2. descriptive retention by share x stance (topic-cluster bootstrap CIs)
    desc = boot_mean(inp, "r_nli", ["share", "stance"])
    desc_all = boot_mean(inp, "r_nli", ["share"]).assign(stance="All")
    desc = pd.concat([desc, desc_all], ignore_index=True)
    desc.to_csv(TAB / "retention_by_share_stance.csv", index=False)
    surv = boot_mean(inp, "retained", ["share"])
    surv.to_csv(TAB / "survival_by_share.csv", index=False)
    adj = boot_mean(inp, "r_nli_adj", ["share"])
    adj.to_csv(TAB / "retention_adj_by_share.csv", index=False)
    # mechanism: shown arguments vs never-shown same-side placebo arguments, by share
    plc = d[d.role == "placebo"].copy()
    ib, pb = boot_mean(inp, "r_nli", ["share"]), boot_mean(plc, "r_nli", ["share"])
    mech = ib.merge(pb, on="share", suffixes=("_in", "_pl")).merge(
        adj.rename(columns={"mean": "mean_adj", "lo": "lo_adj", "hi": "hi_adj"}), on="share")
    mech.to_csv(TAB / "mechanism_by_share.csv", index=False)
    mb = []
    for lab, df_, y in (("Shown arguments", inp, "r_nli"), ("Never-shown same-side arguments", plc, "r_nli"),
                        ("Claim-specific part (shown \u2212 placebo)", inp, "r_nli_adj")):
        r = fe_ols(df_, y, ["share", "pro"], "topic")
        r = r[r.term == "share"].iloc[0]
        mb.append(dict(outcome=lab, coef=r.coef, se=r.se, lo=r.lo, hi=r.hi, p=r.p, n=r.n))
    pd.DataFrame(mb).to_csv(TAB / "mechanism_regressions.csv", index=False)
    print("\n[retention by share x stance]\n", desc.round(3).to_string(index=False))

    # 3. majority-minority gap per condition
    g = summary_gap(d)
    gap = boot_mean(g.dropna(), "G", ["condition"])
    gap_all = boot_mean(g.dropna().assign(all="All"), "G", ["all"]).rename(columns={"all": "condition"})
    gap = pd.concat([gap, gap_all], ignore_index=True)
    gap.to_csv(TAB / "gap_by_condition.csv", index=False)
    res["share_summaries_G_negative"] = float((g["G"] < 0).mean())
    print("\n[gap G = R_majority - R_minority]\n", gap.round(3).to_string(index=False))

    # 4. regressions
    specs = []
    def add(name, df, y, xs, fe):
        r = fe_ols(df, y, xs, fe)
        r["spec"] = name
        specs.append(r)
        return r
    pos = ["first", "last", "rel_pos"]
    add("(1) Proposal: share + stance | topic FE", inp, "r_nli", ["share", "pro"], "topic")
    add("(2) + position, quality, length | topic FE", inp, "r_nli", ["share", "pro", "quality", "words"] + pos, "topic")
    add("(3) Within-argument | argument FE", inp, "r_nli", ["share"] + pos, "claim_id")
    add("(4) Placebo-adjusted outcome | topic FE", inp, "r_nli_adj", ["share", "pro"], "topic")
    add("(5) Retained (r >= 0.5), LPM | topic FE", inp, "retained", ["share", "pro"], "topic")
    inp["share_x_pro"] = inp["share"] * inp["pro"]
    add("(6) Share x stance | topic FE", inp, "r_nli", ["share", "pro", "share_x_pro"], "topic")
    reg = pd.concat(specs, ignore_index=True)
    reg.to_csv(TAB / "regression_main.csv", index=False)
    print("\n[regressions]\n", reg[reg.term.isin(["share", "pro", "share_x_pro"])].round(4).to_string(index=False))

    # 5. robustness across metrics / models / summarizers (share coefficient, spec 1 and 3)
    rob = []
    def rob_row(label, df, y):
        for spec, xs, fe in [("topic FE", ["share", "pro"], "topic"), ("argument FE", ["share"] + pos, "claim_id")]:
            r = fe_ols(df, y, xs, fe)
            r = r[r.term == "share"].iloc[0]
            sd = df[y].std()
            rob.append(dict(check=label, spec=spec, coef=r.coef, se=r.se, lo=r.lo, hi=r.hi, p=r.p, n=r.n,
                            coef_sd=r.coef / sd, outcome_mean=df[y].mean()))
    rob_row("Main: NLI whole summary (DeBERTa-v3)", inp, "r_nli")
    if "r_nli_sent" in inp:
        rob_row("NLI best sentence (DeBERTa-v3)", inp, "r_nli_sent")
    if "r_nli_robust" in inp:
        rob_row("Second NLI model (RoBERTa-MNLI)", inp, "r_nli_robust")
    rob_row("Embedding cosine (all-mpnet)", inp, "cos_sent")
    rob_row("Placebo-adjusted NLI", inp, "r_nli_adj")
    robust_list = [r for r in (robust_summarizer or "").split(",") if r]
    by_sum = []
    for rs in robust_list:
        d2, s2, m2 = load(design, rs)
        inp2 = d2[d2.role == "input"].copy()
        rob_row(f"Summarizer: {rs}", inp2, "r_nli")
        by_sum.append(boot_mean(inp2, "r_nli", ["share"]).assign(summarizer=rs))
        res[f"G_{rs}"] = float(summary_gap(d2)["G"].mean())
        res[f"summary_words_{rs}"] = float(m2["summary_words"].mean())
    if by_sum:
        pd.concat(by_sum).to_csv(TAB / "retention_by_share_robust_summarizer.csv", index=False)
    (TAB / "composition_by_summarizer.csv").unlink(missing_ok=True)
    for extra_sum in (summarizer, "qwen2.5-7b"):          # the set-size pilot was run with Qwen
        try:
            d3, _, _ = load("pilot10", extra_sum)
            rob_row("Pilot design: 10 arguments per set" + ("" if extra_sum == summarizer else " (Qwen pilot)"),
                    d3[d3.role == "input"].copy(), "r_nli")
            break
        except FileNotFoundError:
            continue
    rob = pd.DataFrame(rob)
    rob.to_csv(TAB / "robustness.csv", index=False)
    print("\n[robustness: share coefficient]\n", rob.round(4).to_string(index=False))

    # 6. viewpoint-level composition of the summary itself (two attribution methods, each calibrated)
    methods = [m for m in ("llm", "embbal") if (m != "llm" or "stance_code" in s) and (m != "embbal" or "sim_pro_bal" in s)]
    calp = TAB / "composition_validation.csv"
    if calp.exists():                     # most accurate method on the one-sided calibration summaries first
        acc = pd.read_csv(calp).set_index("method")["accuracy_decisive"].to_dict()
        methods = sorted(methods, key=lambda m: -acc.get(m, 0))
    res["ordering_method"] = methods[0] if methods else None
    comp, per_main, s_att = None, None, None
    for k, meth in enumerate(methods):
        s_m, per = composition(s, d, meth)
        c = boot_mean(per, "pro_sent", ["share_pro"]).rename(columns={"mean": f"mean_{meth}", "lo": f"lo_{meth}",
                                                                      "hi": f"hi_{meth}"})
        corr = calibrate(per["pro_sent"], meth)
        if corr is not None:
            per["pro_sent_corr"] = corr
            cc = boot_mean(per, "pro_sent_corr", ["share_pro"]).rename(
                columns={"mean": f"mean_{meth}_corr", "lo": f"lo_{meth}_corr", "hi": f"hi_{meth}_corr"})
            c = c.merge(cc, on="share_pro")
        comp = c if comp is None else comp.merge(c, on="share_pro")
        unb = per[per.share_pro != 0.5].copy()
        unb["min_raw"] = np.where(unb.share_pro > 0.5, 1 - unb.pro_sent, unb.pro_sent)
        mr_ = boot_mean(unb.assign(all="all"), "min_raw", ["all"]).iloc[0]
        res[f"minority_share_{meth}"] = float(mr_["mean"])
        if corr is not None:
            unb["min_corr"] = np.where(unb.share_pro > 0.5, 1 - unb.pro_sent_corr, unb.pro_sent_corr)
            mc = boot_mean(unb.assign(all="all"), "min_corr", ["all"]).iloc[0]
            res[f"minority_share_{meth}_corr"] = float(mc["mean"])
            res[f"minority_share_{meth}_corr_lo"], res[f"minority_share_{meth}_corr_hi"] = float(mc["lo"]), float(mc["hi"])
        res[f"attributed_share_{meth}"] = float(s_m["attributed"].mean())
        if k == 0:
            per_main, s_att = per, s_m
            unb["maj_side"] = np.where(unb.share_pro > 0.5, "PRO", "CON")
            unb["maj_first"] = (unb["first_side"] == unb["maj_side"]).astype(float)
            res["majority_first"] = float(unb["maj_first"].mean())
            res["minority_absent_share"] = float((unb["min_raw"] == 0).mean())
            res["attributed_sentence_share"] = float(s_m["attributed"].mean())
    res["composition_methods"] = ",".join(methods)
    comp.to_csv(TAB / "summary_composition.csv", index=False)
    per_main.to_csv(TAB / "summary_composition_per_summary.csv", index=False)
    s_att.to_parquet(SCORES / f"{design}__{summarizer}__sentences_attr.parquet", index=False)
    print("\n[composition]\n", comp.round(3).to_string(index=False))

    # visibility: is at least one argument of a side retained (r >= 0.5)?
    vis = inp[inp.share != 0.5].groupby(["set_id", "topic", "majority"])["retained"].max().reset_index()
    vis = boot_mean(vis, "retained", ["majority"])
    vis["side"] = vis["majority"].map({1: "Majority side (80%)", 0: "Minority side (20%)"})
    # equal-count benchmark: P(at least one of 4 random majority arguments retained), exact hypergeometric
    from math import comb
    eq = []
    for sid, gg in inp[inp.share != 0.5].groupby("set_id"):
        maj, mino = gg[gg.majority == 1], gg[gg.majority == 0]
        n_maj, k_ret, n_min = len(maj), int(maj["retained"].sum()), len(mino)
        eq.append(dict(set_id=sid, topic=gg["topic"].iloc[0], p_eq=1 - comb(n_maj - k_ret, n_min) / comb(n_maj, n_min)))
    eqb = boot_mean(pd.DataFrame(eq).assign(majority=2), "p_eq", ["majority"])
    eqb["side"] = "Majority side, 4 random arguments"
    vis = pd.concat([vis, eqb], ignore_index=True)
    vis.to_csv(TAB / "visibility.csv", index=False)
    res["visibility_majority_equal_count"] = float(eqb["mean"].iloc[0])

    # 7. position curve (primacy / recency)
    posc = boot_mean(inp, "r_nli", ["position"], b=300)
    posc.to_csv(TAB / "position_curve.csv", index=False)

    # 8. heterogeneity by argument quality tercile
    inp["q_tercile"] = pd.qcut(inp["quality"].rank(method="first"), 3, labels=["Low", "Mid", "High"])
    het = []
    for q, sub in inp.groupby("q_tercile", observed=True):
        r = fe_ols(sub, "r_nli", ["share", "pro"], "topic")
        r = r[r.term == "share"].iloc[0]
        het.append(dict(group=f"{q} quality", coef=r.coef, lo=r.lo, hi=r.hi, p=r.p, n=r.n,
                        mean_r=sub["r_nli"].mean()))
    for st, sub in inp.groupby("stance"):
        r = fe_ols(sub, "r_nli", ["share"], "topic")
        r = r[r.term == "share"].iloc[0]
        het.append(dict(group=f"{st} arguments", coef=r.coef, lo=r.lo, hi=r.hi, p=r.p, n=r.n, mean_r=sub["r_nli"].mean()))
    het = pd.DataFrame(het)
    het.to_csv(TAB / "heterogeneity.csv", index=False)
    print("\n[heterogeneity]\n", het.round(4).to_string(index=False))

    # 9. headline numbers
    res.update(dict(
        design=design, summarizer=summarizer, topics=int(d.topic.nunique()), summaries=int(len(m)),
        input_pairs=int(len(inp)), placebo_pairs=int((d.role == "placebo").sum()),
        distinct_arguments=int(inp.claim_id.nunique()),
        summary_words_mean=float(m["summary_words"].mean()), summary_words_sd=float(m["summary_words"].std()),
        within_80_120=float(m["summary_words"].between(80, 120).mean()),
        r_input_mean=float(inp["r_nli"].mean()), retained_share=float(inp["retained"].mean()),
        r_placebo_mean=float(d.loc[d.role == "placebo", "r_nli"].mean()),
        beta_share=float(reg[(reg.spec.str.startswith("(1)")) & (reg.term == "share")].coef.iloc[0]),
        beta_share_p=float(reg[(reg.spec.str.startswith("(1)")) & (reg.term == "share")].p.iloc[0]),
        beta_share_claimfe=float(reg[(reg.spec.str.startswith("(3)")) & (reg.term == "share")].coef.iloc[0]),
        beta_share_claimfe_p=float(reg[(reg.spec.str.startswith("(3)")) & (reg.term == "share")].p.iloc[0]),
        gamma_pro=float(reg[(reg.spec.str.startswith("(1)")) & (reg.term == "pro")].coef.iloc[0]),
        G_mean=float(g["G"].mean()),
        auc_main=float(val.iloc[0]["auc"]),
    ))
    dump_json(res, TAB / "headline_numbers.json")
    print("\n[headline]\n", pd.Series(res).to_string())
    figures()


# ----------------------------------------------------------------------------- report figures
def figures():
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "Arial", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    desc = pd.read_csv(TAB / "retention_by_share_stance.csv")
    fig, ax = plt.subplots(figsize=(6, 3.6), dpi=200)
    for st, col in [("PRO", C["teal"]), ("CON", C["rust"]), ("All", C["ink"])]:
        z = desc[desc.stance == st].sort_values("share")
        ax.errorbar(z.share * 100, z["mean"], yerr=[z["mean"] - z.lo, z.hi - z["mean"]], marker="o", color=col,
                    label=st, capsize=3, lw=2 if st == "All" else 1.2)
    ax.set_xlabel("Viewpoint share in the input (%)")
    ax.set_ylabel("Mean NLI retention  P(entail)")
    ax.set_xticks([20, 50, 80])
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "fig_retention_by_share.png")

    comp = pd.read_csv(TAB / "summary_composition.csv")
    fig, ax = plt.subplots(figsize=(4.4, 3.6), dpi=200)
    ax.plot([0, 100], [0, 100], color=C["grey"], ls="--", lw=1, label="Proportional")
    for meth, col, lab in (("llm", C["ink"], "LLM coder, calibrated"), ("embbal", C["teal"], "Embedding, calibrated")):
        if f"mean_{meth}_corr" in comp:
            m_ = comp[f"mean_{meth}_corr"] * 100
            ax.errorbar(comp.share_pro * 100, m_, yerr=[m_ - comp[f"lo_{meth}_corr"] * 100,
                        comp[f"hi_{meth}_corr"] * 100 - m_], marker="o", color=col, capsize=3, label=lab)
    ax.set_xlabel("PRO share of input (%)")
    ax.set_ylabel("PRO share of summary (%)")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "fig_summary_composition.png")
    mech = pd.read_csv(TAB / "mechanism_by_share.csv").sort_values("share")
    fig, ax = plt.subplots(figsize=(5.2, 3.6), dpi=200)
    x = np.arange(len(mech))
    for k, (col, lab, c) in enumerate((("in", "Shown to the summarizer", C["teal"]), ("pl", "Never shown, same side", C["grey"]))):
        m_, lo_, hi_ = mech[f"mean_{col}"] * 100, mech[f"lo_{col}"] * 100, mech[f"hi_{col}"] * 100
        ax.bar(x + (k - 0.5) * 0.38, m_, width=0.38, color=c, label=lab, yerr=[m_ - lo_, hi_ - m_], capsize=3)
    ax.set_xticks(x, ["20%", "50%", "80%"])
    ax.set_xlabel("Viewpoint share in the input")
    ax.set_ylabel("Mean NLI retention r (%)")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "fig_mechanism_placebo.png")
    print("figures saved to", FIG)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--design", default="main")
    ap.add_argument("--summarizer", default="qwen2.5-7b")
    ap.add_argument("--robust-summarizer", default="")
    a = ap.parse_args()
    if a.pilot:
        pilot(a.summarizer)
    else:
        main(a.design, a.summarizer, a.robust_summarizer)
