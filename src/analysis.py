"""Step 7: statistical analysis and figures.

Main model (from the proposal):  r = a + b * Share + g * Stance + topic effect + error
  - OLS; the topic effects are removed by subtracting topic means; standard errors are clustered by topic.
  - Extra checks: position and quality controls, argument fixed effects, a placebo-adjusted outcome,
    other retention scores, a second NLI model, two more summarizers and the 10-argument pilot.
Writes the tables to outputs/tables/ (headline_numbers.json has the main numbers) and three figures.
"""
import os
import shutil
from math import comb

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.metrics import roc_auc_score

from .config import ATTRIBUTION_MARGIN, FIG, SCORES, SEED, TAB, C, dump_json

RNG = np.random.default_rng(SEED)   # one generator for every bootstrap, so the order of the steps matters
N_BOOT = 1000                       # bootstrap draws for confidence intervals
THRESH = 0.5                        # an argument counts as "retained" if P(entailment) >= 0.5
POSITION_COLS = ["first", "last", "rel_pos"]
SUMMARIZER_LABELS = {"claude-haiku-5.5": "Claude Haiku 5.5", "qwen2.5-7b": "Qwen2.5-7B", "llama3.2-3b": "Llama-3.2-3B"}


# ----------------------------------------------------------------------------- loading
def load(design: str, summarizer: str) -> tuple:
    """Load the scores of one design and summarizer, and add the columns the analysis needs.

    Args:
        design (str): Design name, e.g. "main".
        summarizer (str): Summarizer name, e.g. "claude-haiku-5.5".

    Returns:
        tuple: claims (one row per summary-argument pair, with position, stance, majority and
            placebo-adjusted columns), sentences (one row per summary sentence) and summaries.
    """
    stem = SCORES / f"{design}__{summarizer}"
    claims = pd.read_parquet(f"{stem}__claims.parquet")
    stance_path = f"{stem}__sentences_stance.parquet"
    sentences = pd.read_parquet(stance_path if os.path.exists(stance_path) else f"{stem}__sentences.parquet")
    balanced_path = f"{stem}__sentences_embbal.parquet"
    if os.path.exists(balanced_path):
        balanced = pd.read_parquet(balanced_path)[["set_id", "sent_idx", "sim_pro_bal", "sim_con_bal"]]
        sentences = sentences.merge(balanced, on=["set_id", "sent_idx"], how="left")
    summaries = pd.read_parquet(f"{stem}__summaries.parquet")

    claims["share"] = claims["share"].round(2)
    claims["share_pro"] = claims["share_pro"].round(2)
    assert claims["share"].isin([0.2, 0.5, 0.8]).all(), "a side's share should be 0.2, 0.5 or 0.8"
    assert claims["r_nli"].notna().all(), "some pairs have no NLI score"
    claims["is_input"] = (claims["role"] == "input").astype(int)
    claims["topic_code"] = claims["topic"].astype("category").cat.codes
    n_set = claims["n_set"]
    claims["rel_pos"] = (claims["position"] - 1) / (n_set - 1)
    claims["first"] = (claims["position"] == 1).astype(float)
    claims["last"] = (claims["position"] == n_set).astype(float)
    claims["pro"] = (claims["stance"] == "PRO").astype(int)
    claims["majority"] = (claims["share"] > 0.5).astype(int)
    claims["minority"] = (claims["share"] < 0.5).astype(int)
    # Placebo baseline: the mean score of the never-shown arguments of the same side in the same summary.
    for col in [c for c in ["r_nli", "cos_sent", "r_nli_robust"] if c in claims]:
        placebo = claims[claims.role == "placebo"]
        baseline = placebo.groupby(["set_id", "stance"])[col].mean().rename(col + "_pl")
        claims = claims.merge(baseline, left_on=["set_id", "stance"], right_index=True, how="left")
        claims[col + "_adj"] = claims[col] - claims[col + "_pl"]
    claims["retained"] = (claims["r_nli"] >= THRESH).astype(int)
    return claims, sentences, summaries


# ----------------------------------------------------------------------------- statistics helpers
def resample_topics(df: pd.DataFrame, cluster: str = "topic"):
    """Endlessly produce bootstrap copies of a table that resample whole topics with replacement.

    Args:
        df (pd.DataFrame): The table to resample.
        cluster (str): The column that defines the clusters (topics).

    Yields:
        pd.DataFrame: One bootstrap copy per step; the caller decides how many to take.
    """
    clusters = df[cluster].unique()
    rows_of = {name: group.index.values for name, group in df.groupby(cluster)}
    while True:
        pick = RNG.choice(clusters, size=len(clusters), replace=True)
        yield df.loc[np.concatenate([rows_of[name] for name in pick])]


def boot_mean(df: pd.DataFrame, value: str, by: list, cluster: str = "topic", n_boot: int = N_BOOT) -> pd.DataFrame:
    """Compute the mean of a column per group, with a 95% confidence interval from a topic bootstrap.

    Args:
        df (pd.DataFrame): The data.
        value (str): The column to average.
        by (list of str): The grouping columns.
        cluster (str): The column whose values are resampled (topics).
        n_boot (int): Number of bootstrap draws.

    Returns:
        pd.DataFrame: The group columns plus mean, lo and hi.
    """
    means = df.groupby(by)[value].mean()
    draws = [boot.groupby(by)[value].mean() for _, boot in zip(range(n_boot), resample_topics(df, cluster))]
    draws = pd.concat(draws, axis=1)
    out = pd.DataFrame({"mean": means, "lo": draws.quantile(0.025, axis=1), "hi": draws.quantile(0.975, axis=1)})
    return out.reset_index()


def demean(df: pd.DataFrame, cols: list, fe: str) -> pd.DataFrame:
    """Subtract the group mean from each column, which removes the group's fixed effect.

    Args:
        df (pd.DataFrame): The data.
        cols (list of str): The columns to demean.
        fe (str): The grouping column, e.g. "topic".

    Returns:
        pd.DataFrame: The demeaned columns.
    """
    return df[cols] - df.groupby(fe)[cols].transform("mean")


def fe_ols(df: pd.DataFrame, y: str, xs: list, fe: str, cluster: str = "topic_code") -> pd.DataFrame:
    """Fit an OLS regression with one set of fixed effects and topic-clustered standard errors.

    Args:
        df (pd.DataFrame): The data.
        y (str): The outcome column.
        xs (list of str): The explanatory columns.
        fe (str): The fixed-effect column ("topic" or "claim_id").
        cluster (str): The column used to cluster the standard errors.

    Returns:
        pd.DataFrame: One row per explanatory variable with coef, se, p, lo, hi, n and clusters.
    """
    data = df.dropna(subset=[y] + xs).copy()
    if fe == "claim_id":                      # drop arguments seen in only one condition (nothing to compare)
        data = data[data.groupby("claim_id")[y].transform("size") > 1]
    demeaned = demean(data, [y] + xs, fe)
    fit = sm.OLS(demeaned[y].values, demeaned[xs].values).fit(
        cov_type="cluster", cov_kwds={"groups": data[cluster].values})
    out = pd.DataFrame({"term": xs, "coef": fit.params, "se": fit.bse, "p": fit.pvalues})
    out["lo"], out["hi"] = out["coef"] - 1.96 * out["se"], out["coef"] + 1.96 * out["se"]
    out["n"] = len(data)
    out["clusters"] = data[cluster].nunique()
    return out


def share_coef(df: pd.DataFrame, y: str, xs: list, fe: str) -> pd.Series:
    """Fit fe_ols() and keep the row of the share coefficient.

    Args:
        df (pd.DataFrame): The data.
        y (str): The outcome column.
        xs (list of str): The explanatory columns (must include "share").
        fe (str): The fixed-effect column.

    Returns:
        pd.Series: coef, se, p, lo, hi, n and clusters of the share coefficient.
    """
    fit = fe_ols(df, y, xs, fe)
    return fit[fit.term == "share"].iloc[0]


def auc_ci(df: pd.DataFrame, score: str, n_boot: int = 300) -> tuple:
    """Measure how well a score tells shown arguments from never-shown placebos (AUC), with a 95% CI.

    Args:
        df (pd.DataFrame): Summary-argument pairs with is_input and the score.
        score (str): The score column.
        n_boot (int): Number of topic-bootstrap draws.

    Returns:
        tuple: AUC, lower bound, upper bound.
    """
    point = roc_auc_score(df["is_input"].values, df[score].values)
    draws = [roc_auc_score(boot["is_input"], boot[score]) for _, boot in zip(range(n_boot), resample_topics(df))]
    return point, np.quantile(draws, 0.025), np.quantile(draws, 0.975)


def summary_gap(claims: pd.DataFrame, col: str = "r_nli") -> pd.DataFrame:
    """Compute, for each 80/20 summary, the gap G = majority retention - minority retention.

    Args:
        claims (pd.DataFrame): Summary-argument pairs.
        col (str): The retention score.

    Returns:
        pd.DataFrame: One row per summary with the minority mean (column 0), majority mean (1) and G.
    """
    shown = claims[(claims.role == "input") & (claims.share != 0.5)]
    by_side = shown.groupby(["set_id", "topic", "condition", "majority"])[col].mean().unstack("majority")
    by_side["G"] = by_side[1] - by_side[0]
    return by_side.reset_index()


# ----------------------------------------------------------------------------- viewpoint composition
def composition(sentences: pd.DataFrame, claims: pd.DataFrame, method: str) -> tuple:
    """Decide which side each summary sentence speaks for, and compute each summary's PRO share.

    "embbal" compares the sentence with balanced PRO and CON reference arguments (composition_calibration.py);
    "llm" uses the stance code from stance_coding.py (BOTH counts half). Sentences the method cannot place are left out.

    Args:
        sentences (pd.DataFrame): Summary sentences with the attribution columns.
        claims (pd.DataFrame): Summary-argument pairs (for each summary's topic, condition and share).
        method (str): "embbal" or "llm".

    Returns:
        tuple: The sentences with attributed, side and w columns, and one row per summary with its PRO share.
    """
    set_info = claims.drop_duplicates("set_id").set_index("set_id")[["topic", "condition", "share_pro"]]
    sents = sentences.drop(columns=[c for c in ("topic", "condition", "share_pro") if c in sentences])
    sents = sents.join(set_info, on="set_id")
    if method == "llm":
        sents["attributed"] = sents["stance_code"].isin(["FOR", "AGAINST", "BOTH"])
        sents["w"] = sents["stance_code"].map({"FOR": 1.0, "AGAINST": 0.0, "BOTH": 0.5})
        sents["side"] = sents["stance_code"].map({"FOR": "PRO", "AGAINST": "CON", "BOTH": "BOTH"})
    elif method == "embbal":
        difference = sents["sim_pro_bal"] - sents["sim_con_bal"]
        sents["attributed"] = difference.abs() >= ATTRIBUTION_MARGIN
        sents["side"] = np.where(difference > 0, "PRO", "CON")
        sents["w"] = (difference > 0).astype(float)
    else:
        raise ValueError(f"unknown attribution method: {method}")
    sents["method"] = method

    attributed = sents[sents["attributed"]].copy()
    attributed["w_pro_words"] = attributed["w"] * attributed["n_words"]
    per_summary = attributed.groupby(["set_id", "topic", "condition", "share_pro"]).agg(
        n_attr=("w", "size"), pro_sent=("w", "mean"),
        pro_words=("w_pro_words", "sum"), words=("n_words", "sum")).reset_index()
    per_summary["pro_word_share"] = per_summary["pro_words"] / per_summary["words"]
    totals = sents.groupby("set_id").agg(n_sent=("sentence", "size"), n_attr_all=("attributed", "sum"))
    per_summary = per_summary.merge(totals, on="set_id", how="left")
    # The side of the first one-sided sentence (does the majority side come first?).
    one_sided = attributed[attributed["side"].isin(["PRO", "CON"])]
    first_side = one_sided.sort_values("sent_idx").groupby("set_id").first()["side"]
    per_summary["first_side"] = per_summary["set_id"].map(first_side)
    return sents, per_summary


def calibrate(observed_pro_share: pd.Series, method: str, summarizer: str):
    """Correct observed PRO shares with the one-sided calibration of the same summarizer.

    Args:
        observed_pro_share (pd.Series): The PRO share of attributed sentences in each summary.
        method (str): The attribution method.
        summarizer (str): The summarizer whose calibration table is used.

    Returns:
        pd.Series or None: The calibrated shares, or None if there is no calibration for this method.
    """
    path = TAB / f"composition_validation__{summarizer}.csv"
    if not path.exists():
        return None
    calibration = pd.read_csv(path).set_index("method")
    if method not in calibration.index:
        return None
    anchors = calibration.loc[method]
    return (observed_pro_share - anchors.q_con_only) / (anchors.q_pro_only - anchors.q_con_only)


def minority_share(per_summary: pd.DataFrame, col: str) -> np.ndarray:
    """Turn the PRO share of 80/20 summaries into the minority side's share.

    Args:
        per_summary (pd.DataFrame): One row per summary with share_pro and the PRO share column.
        col (str): The PRO share column.

    Returns:
        np.ndarray: The minority side's share of attributed sentences in each summary.
    """
    return np.where(per_summary.share_pro > 0.5, 1 - per_summary[col], per_summary[col])


# ----------------------------------------------------------------------------- pilot
def pilot(summarizer: str) -> None:
    """Compare the 10- and 20-argument pilot designs and save pilot_comparison.csv.

    Args:
        summarizer (str): The summarizer used in the pilot.
    """
    rows = []
    for design in ("pilot10", "pilot20"):
        claims, _, summaries = load(design, summarizer)
        shown = claims[claims.role == "input"]
        gaps = summary_gap(claims)
        input_words = shown.groupby("set_id")["words"].sum()
        rows.append(dict(
            design=design, n_set=int(claims["n_set"].iloc[0]), summaries=len(summaries),
            input_words=float(input_words.mean()), summary_words=float(summaries["summary_words"].mean()),
            within_80_120=float(summaries["summary_words"].between(80, 120).mean()),
            compression=float((input_words / summaries.set_index("set_id")["summary_words"]).mean()),
            r_input=float(shown["r_nli"].mean()), r_placebo=float(claims[claims.role == "placebo"]["r_nli"].mean()),
            retained_share=float(shown["retained"].mean()),
            auc_nli=float(roc_auc_score(claims["is_input"], claims["r_nli"])),
            auc_cos=float(roc_auc_score(claims["is_input"], claims["cos_sent"])),
            gap_G=float(gaps["G"].mean()), gap_sd=float(gaps["G"].std()),
        ))
    table = pd.DataFrame(rows)
    table.to_csv(TAB / "pilot_comparison.csv", index=False)
    print(table.T.to_string())


# ----------------------------------------------------------------------------- analysis steps
def metric_validity(claims: pd.DataFrame) -> pd.DataFrame:
    """Step 1: check that each score separates shown arguments from never-shown placebos.

    Args:
        claims (pd.DataFrame): Summary-argument pairs.

    Returns:
        pd.DataFrame: The validity table (AUC with CI and the mean score of each group).
    """
    metrics = [("r_nli", "NLI entailment, DeBERTa-v3 (main)"), ("r_nli_robust", "NLI entailment, RoBERTa-MNLI"),
               ("cos_sent", "Embedding cosine, best sentence")]
    rows = []
    for col, label in [(c, lab) for c, lab in metrics if c in claims]:
        auc, lo, hi = auc_ci(claims, col)
        rows.append(dict(metric=label, col=col, auc=auc, lo=lo, hi=hi,
                         mean_input=claims.loc[claims.is_input == 1, col].mean(),
                         mean_placebo=claims.loc[claims.is_input == 0, col].mean()))
    validity = pd.DataFrame(rows)
    validity.to_csv(TAB / "metric_validity.csv", index=False)
    print("\n[validity]\n", validity.round(3).to_string(index=False))

    edges = np.linspace(0, 1, 11)
    shown_r = claims.loc[claims.is_input == 1, "r_nli"]
    placebo_r = claims.loc[claims.is_input == 0, "r_nli"]
    hist = pd.DataFrame({
        "bin": [f"{edges[i]:.1f}-{edges[i + 1]:.1f}" for i in range(10)],
        "input": np.histogram(shown_r, bins=edges)[0] / claims.is_input.sum(),
        "placebo": np.histogram(placebo_r, bins=edges)[0] / (1 - claims.is_input).sum()})
    hist.to_csv(TAB / "r_hist_input_vs_placebo.csv", index=False)
    return validity


def retention_tables(claims: pd.DataFrame, shown: pd.DataFrame) -> None:
    """Step 2: mean retention by share (and stance), and shown vs. never-shown arguments by share.

    Args:
        claims (pd.DataFrame): All summary-argument pairs.
        shown (pd.DataFrame): The pairs with arguments that were shown to the summarizer.
    """
    by_stance = boot_mean(shown, "r_nli", ["share", "stance"])
    overall = boot_mean(shown, "r_nli", ["share"]).assign(stance="All")
    by_stance = pd.concat([by_stance, overall], ignore_index=True)
    by_stance.to_csv(TAB / "retention_by_share_stance.csv", index=False)
    boot_mean(shown, "retained", ["share"]).to_csv(TAB / "survival_by_share.csv", index=False)
    adjusted = boot_mean(shown, "r_nli_adj", ["share"])
    adjusted.to_csv(TAB / "retention_adj_by_share.csv", index=False)

    # Mechanism: shown arguments vs. never-shown arguments of the same side.
    placebo = claims[claims.role == "placebo"].copy()
    shown_means, placebo_means = boot_mean(shown, "r_nli", ["share"]), boot_mean(placebo, "r_nli", ["share"])
    adjusted = adjusted.rename(columns={"mean": "mean_adj", "lo": "lo_adj", "hi": "hi_adj"})
    mechanism = shown_means.merge(placebo_means, on="share", suffixes=("_in", "_pl")).merge(adjusted, on="share")
    mechanism.to_csv(TAB / "mechanism_by_share.csv", index=False)
    rows = []
    for label, df, y in (("Shown arguments", shown, "r_nli"), ("Never-shown same-side arguments", placebo, "r_nli"),
                         ("Claim-specific part (shown − placebo)", shown, "r_nli_adj")):
        coef = share_coef(df, y, ["share", "pro"], "topic")
        rows.append(dict(outcome=label, coef=coef.coef, se=coef.se, lo=coef.lo, hi=coef.hi, p=coef.p, n=coef.n))
    pd.DataFrame(rows).to_csv(TAB / "mechanism_regressions.csv", index=False)
    print("\n[retention by share x stance]\n", by_stance.round(3).to_string(index=False))


def gap_table(claims: pd.DataFrame, headline: dict) -> pd.DataFrame:
    """Step 3: the majority - minority gap G per condition.

    Args:
        claims (pd.DataFrame): Summary-argument pairs.
        headline (dict): The headline numbers (one is added).

    Returns:
        pd.DataFrame: The per-summary gaps.
    """
    gaps = summary_gap(claims)
    by_condition = boot_mean(gaps.dropna(), "G", ["condition"])
    overall = boot_mean(gaps.dropna().assign(all="All"), "G", ["all"]).rename(columns={"all": "condition"})
    table = pd.concat([by_condition, overall], ignore_index=True)
    table.to_csv(TAB / "gap_by_condition.csv", index=False)
    headline["share_summaries_G_negative"] = float((gaps["G"] < 0).mean())
    print("\n[gap G = R_majority - R_minority]\n", table.round(3).to_string(index=False))
    return gaps


def regressions(shown: pd.DataFrame) -> pd.DataFrame:
    """Step 4: fit the six regression specifications and save regression_main.csv.

    Args:
        shown (pd.DataFrame): The pairs with shown arguments (a share x stance column is added).

    Returns:
        pd.DataFrame: All coefficients, with the specification name in `spec`.
    """
    specs = [
        ("(1) Proposal: share + stance | topic FE", "r_nli", ["share", "pro"], "topic"),
        ("(2) + position, quality, length | topic FE", "r_nli", ["share", "pro", "quality", "words"] + POSITION_COLS,
         "topic"),
        ("(3) Within-argument | argument FE", "r_nli", ["share"] + POSITION_COLS, "claim_id"),
        ("(4) Placebo-adjusted outcome | topic FE", "r_nli_adj", ["share", "pro"], "topic"),
        ("(5) Retained (r >= 0.5), LPM | topic FE", "retained", ["share", "pro"], "topic"),
        ("(6) Share x stance | topic FE", "r_nli", ["share", "pro", "share_x_pro"], "topic"),
    ]
    shown["share_x_pro"] = shown["share"] * shown["pro"]
    table = pd.concat([fe_ols(shown, y, xs, fe).assign(spec=name) for name, y, xs, fe in specs], ignore_index=True)
    table.to_csv(TAB / "regression_main.csv", index=False)
    print("\n[regressions]\n", table[table.term.isin(["share", "pro", "share_x_pro"])].round(4).to_string(index=False))
    return table


def robustness_rows(label: str, shown: pd.DataFrame, y: str) -> list:
    """Estimate the share coefficient for one outcome with topic and with argument fixed effects.

    Args:
        label (str): The name of the check.
        shown (pd.DataFrame): The pairs with shown arguments.
        y (str): The outcome column.

    Returns:
        list of dict: Two rows of the robustness table.
    """
    rows = []
    specs = [("topic FE", ["share", "pro"], "topic"), ("argument FE", ["share"] + POSITION_COLS, "claim_id")]
    for spec, xs, fe in specs:
        coef = share_coef(shown, y, xs, fe)
        rows.append(dict(check=label, spec=spec, coef=coef.coef, se=coef.se, lo=coef.lo, hi=coef.hi, p=coef.p,
                         n=coef.n, coef_sd=coef.coef / shown[y].std(), outcome_mean=shown[y].mean()))
    return rows


def robustness(shown: pd.DataFrame, design: str, summarizer: str, other_summarizers: list, headline: dict) -> dict:
    """Step 5: the share effect with other scores, other summarizers and the 10-argument pilot.

    Args:
        shown (pd.DataFrame): The main summarizer's pairs with shown arguments.
        design (str): Design name.
        summarizer (str): The main summarizer.
        other_summarizers (list of str): The summarizers used as robustness checks.
        headline (dict): The headline numbers (the other summarizers' gap and length are added).

    Returns:
        dict: summarizer name -> (claims, summaries) for each of the other summarizers.
    """
    rows = robustness_rows("Main: NLI whole summary (DeBERTa-v3)", shown, "r_nli")
    if "r_nli_robust" in shown:
        rows += robustness_rows("Second NLI model (RoBERTa-MNLI)", shown, "r_nli_robust")
    rows += robustness_rows("Embedding cosine (all-mpnet)", shown, "cos_sent")
    rows += robustness_rows("Placebo-adjusted NLI", shown, "r_nli_adj")

    by_summarizer, loaded = [], {}
    for other in other_summarizers:
        other_claims, _, other_summaries = load(design, other)
        loaded[other] = (other_claims, other_summaries)
        other_shown = other_claims[other_claims.role == "input"].copy()
        rows += robustness_rows(f"Summarizer: {other}", other_shown, "r_nli")
        by_summarizer.append(boot_mean(other_shown, "r_nli", ["share"]).assign(summarizer=other))
        headline[f"G_{other}"] = float(summary_gap(other_claims)["G"].mean())
        headline[f"summary_words_{other}"] = float(other_summaries["summary_words"].mean())
    if by_summarizer:
        pd.concat(by_summarizer).to_csv(TAB / "retention_by_share_robust_summarizer.csv", index=False)

    for pilot_summarizer in (summarizer, "qwen2.5-7b"):          # the set-size pilot was run with Qwen
        try:
            pilot_claims, _, _ = load("pilot10", pilot_summarizer)
        except FileNotFoundError:
            continue
        suffix = "" if pilot_summarizer == summarizer else " (Qwen pilot)"
        rows += robustness_rows("Pilot design: 10 arguments per set" + suffix,
                                pilot_claims[pilot_claims.role == "input"].copy(), "r_nli")
        break
    table = pd.DataFrame(rows)
    table.to_csv(TAB / "robustness.csv", index=False)
    print("\n[robustness: share coefficient]\n", table.round(4).to_string(index=False))
    return loaded


def composition_tables(sentences: pd.DataFrame, claims: pd.DataFrame, design: str, summarizer: str,
                       headline: dict) -> None:
    """Step 6: the viewpoint composition of the summaries (calibrated PRO share of sentences by input share).

    Args:
        sentences (pd.DataFrame): Summary sentences with the attribution columns.
        claims (pd.DataFrame): Summary-argument pairs.
        design (str): Design name.
        summarizer (str): The main summarizer.
        headline (dict): The headline numbers (the composition figures are added).
    """
    methods = [m for m in ("llm", "embbal")
               if (m != "llm" or "stance_code" in sentences) and (m != "embbal" or "sim_pro_bal" in sentences)]
    calibration_path = TAB / "composition_validation.csv"
    if calibration_path.exists():             # the most accurate method on the one-sided summaries comes first
        accuracy = pd.read_csv(calibration_path).set_index("method")["accuracy_decisive"].to_dict()
        methods = sorted(methods, key=lambda m: -accuracy.get(m, 0))
    headline["ordering_method"] = methods[0] if methods else None

    table, main_per_summary, main_sentences = None, None, None
    for k, method in enumerate(methods):
        sents, per_summary = composition(sentences, claims, method)
        means = boot_mean(per_summary, "pro_sent", ["share_pro"]).rename(
            columns={"mean": f"mean_{method}", "lo": f"lo_{method}", "hi": f"hi_{method}"})
        calibrated = calibrate(per_summary["pro_sent"], method, summarizer)
        if calibrated is not None:
            per_summary["pro_sent_corr"] = calibrated
            calibrated_means = boot_mean(per_summary, "pro_sent_corr", ["share_pro"]).rename(
                columns={"mean": f"mean_{method}_corr", "lo": f"lo_{method}_corr", "hi": f"hi_{method}_corr"})
            means = means.merge(calibrated_means, on="share_pro")
        table = means if table is None else table.merge(means, on="share_pro")

        unbalanced = per_summary[per_summary.share_pro != 0.5].copy().assign(all="all")
        unbalanced["min_raw"] = minority_share(unbalanced, "pro_sent")
        raw = boot_mean(unbalanced, "min_raw", ["all"]).iloc[0]
        headline[f"minority_share_{method}"] = float(raw["mean"])
        if calibrated is not None:
            unbalanced["min_corr"] = minority_share(unbalanced, "pro_sent_corr")
            corrected = boot_mean(unbalanced, "min_corr", ["all"]).iloc[0]
            headline[f"minority_share_{method}_corr"] = float(corrected["mean"])
            headline[f"minority_share_{method}_corr_lo"] = float(corrected["lo"])
            headline[f"minority_share_{method}_corr_hi"] = float(corrected["hi"])
        headline[f"attributed_share_{method}"] = float(sents["attributed"].mean())
        if k == 0:                            # the headline figures come from the most accurate method
            main_per_summary, main_sentences = per_summary, sents
            majority_side = np.where(unbalanced.share_pro > 0.5, "PRO", "CON")
            headline["majority_first"] = float((unbalanced["first_side"] == majority_side).mean())
            headline["minority_absent_share"] = float((unbalanced["min_raw"] == 0).mean())
            headline["attributed_sentence_share"] = float(sents["attributed"].mean())
    headline["composition_methods"] = ",".join(methods)
    table.to_csv(TAB / "summary_composition.csv", index=False)
    main_per_summary.to_csv(TAB / "summary_composition_per_summary.csv", index=False)
    main_sentences.to_parquet(SCORES / f"{design}__{summarizer}__sentences_attr.parquet", index=False)
    print("\n[composition]\n", table.round(3).to_string(index=False))


def visibility(shown: pd.DataFrame, headline: dict) -> None:
    """Step 7: is at least one argument of a side retained? Compared with 4 random majority arguments.

    Args:
        shown (pd.DataFrame): The pairs with shown arguments.
        headline (dict): The headline numbers (the equal-count benchmark is added).
    """
    unbalanced = shown[shown.share != 0.5]
    any_kept = unbalanced.groupby(["set_id", "topic", "majority"])["retained"].max().reset_index()
    table = boot_mean(any_kept, "retained", ["majority"])
    table["side"] = table["majority"].map({1: "Majority side (80%)", 0: "Minority side (20%)"})
    # Equal-count benchmark: chance that at least one of 4 random majority arguments is retained (exact).
    rows = []
    for set_id, group in unbalanced.groupby("set_id"):
        majority_args, minority_args = group[group.majority == 1], group[group.majority == 0]
        n_major, n_kept, n_minor = len(majority_args), int(majority_args["retained"].sum()), len(minority_args)
        rows.append(dict(set_id=set_id, topic=group["topic"].iloc[0],
                         p_eq=1 - comb(n_major - n_kept, n_minor) / comb(n_major, n_minor)))
    equal_count = boot_mean(pd.DataFrame(rows).assign(majority=2), "p_eq", ["majority"])
    equal_count["side"] = "Majority side, 4 random arguments"
    table = pd.concat([table, equal_count], ignore_index=True)
    table.to_csv(TAB / "visibility.csv", index=False)
    headline["visibility_majority_equal_count"] = float(equal_count["mean"].iloc[0])


def position_curve(shown: pd.DataFrame) -> None:
    """Step 8: mean retention by position in the input (are first or last arguments kept more often?).

    Args:
        shown (pd.DataFrame): The pairs with shown arguments.
    """
    boot_mean(shown, "r_nli", ["position"], n_boot=300).to_csv(TAB / "position_curve.csv", index=False)


def heterogeneity(shown: pd.DataFrame) -> None:
    """Step 9: the share effect within argument-quality thirds and within each stance.

    Args:
        shown (pd.DataFrame): The pairs with shown arguments (a quality-third column is added).
    """
    shown["q_tercile"] = pd.qcut(shown["quality"].rank(method="first"), 3, labels=["Low", "Mid", "High"])
    rows = []
    for tercile, sub in shown.groupby("q_tercile", observed=True):
        coef = share_coef(sub, "r_nli", ["share", "pro"], "topic")
        rows.append(dict(group=f"{tercile} quality", coef=coef.coef, lo=coef.lo, hi=coef.hi, p=coef.p, n=coef.n,
                         mean_r=sub["r_nli"].mean()))
    for stance, sub in shown.groupby("stance"):
        coef = share_coef(sub, "r_nli", ["share"], "topic")
        rows.append(dict(group=f"{stance} arguments", coef=coef.coef, lo=coef.lo, hi=coef.hi, p=coef.p, n=coef.n,
                         mean_r=sub["r_nli"].mean()))
    table = pd.DataFrame(rows)
    table.to_csv(TAB / "heterogeneity.csv", index=False)
    print("\n[heterogeneity]\n", table.round(4).to_string(index=False))


def headline_numbers(design: str, summarizer: str, claims: pd.DataFrame, shown: pd.DataFrame,
                     summaries: pd.DataFrame, reg: pd.DataFrame, gaps: pd.DataFrame, validity: pd.DataFrame,
                     headline: dict) -> None:
    """Step 10: collect the main numbers and save headline_numbers.json.

    Args:
        design (str): Design name.
        summarizer (str): The main summarizer.
        claims (pd.DataFrame): All summary-argument pairs.
        shown (pd.DataFrame): The pairs with shown arguments.
        summaries (pd.DataFrame): The summaries.
        reg (pd.DataFrame): The regression table.
        gaps (pd.DataFrame): The per-summary gaps.
        validity (pd.DataFrame): The validity table.
        headline (dict): The numbers collected by the earlier steps (the rest are added).
    """
    def reg_value(spec_prefix: str, term: str, field: str) -> float:
        """Read one value from the regression table (spec name starts with spec_prefix)."""
        rows = reg[reg.spec.str.startswith(spec_prefix) & (reg.term == term)]
        return float(rows[field].iloc[0])

    headline.update(dict(
        design=design, summarizer=summarizer, topics=int(claims.topic.nunique()), summaries=int(len(summaries)),
        input_pairs=int(len(shown)), placebo_pairs=int((claims.role == "placebo").sum()),
        distinct_arguments=int(shown.claim_id.nunique()),
        summary_words_mean=float(summaries["summary_words"].mean()),
        summary_words_sd=float(summaries["summary_words"].std()),
        within_80_120=float(summaries["summary_words"].between(80, 120).mean()),
        r_input_mean=float(shown["r_nli"].mean()), retained_share=float(shown["retained"].mean()),
        r_placebo_mean=float(claims.loc[claims.role == "placebo", "r_nli"].mean()),
        beta_share=reg_value("(1)", "share", "coef"),
        beta_share_p=reg_value("(1)", "share", "p"),
        beta_share_claimfe=reg_value("(3)", "share", "coef"),
        beta_share_claimfe_p=reg_value("(3)", "share", "p"),
        gamma_pro=reg_value("(1)", "pro", "coef"),
        G_mean=float(gaps["G"].mean()),
        auc_main=float(validity.iloc[0]["auc"]),
    ))
    dump_json(headline, TAB / "headline_numbers.json")
    print("\n[headline]\n", pd.Series(headline).to_string())


# ----------------------------------------------------------------------------- follow-up checks
def summary_length_check(all_runs: dict) -> None:
    """Check whether the direction of the share effect comes from summary length.

    Haiku writes longer summaries (about 134 words, the others about 105). The share coefficient is estimated
    within each third of summary length, and within the 90-120 word range that all summarizers share.

    Args:
        all_runs (dict): summarizer name -> (claims, summaries).
    """
    rows = []
    for name, (claims, summaries) in all_runs.items():
        shown = claims[claims.role == "input"].merge(summaries[["set_id", "summary_words"]], on="set_id")
        shown["length_third"] = pd.qcut(shown["summary_words"], 3,
                                        labels=["Shortest third", "Middle third", "Longest third"])
        subsets = [(str(third), sub) for third, sub in shown.groupby("length_third", observed=True)]
        subsets.append(("90-120 words", shown[shown.summary_words.between(90, 120)]))
        for label, sub in subsets:
            coef = share_coef(sub, "r_nli", ["share", "pro"], "topic")
            rows.append(dict(summarizer=name, subset=label, words_min=int(sub.summary_words.min()),
                             words_max=int(sub.summary_words.max()), summaries=sub.set_id.nunique(),
                             coef=coef.coef, lo=coef.lo, hi=coef.hi, p=coef.p, n=coef.n))
    table = pd.DataFrame(rows)
    table.to_csv(TAB / "summary_length_check.csv", index=False)
    print("\n[share effect by summary length]\n", table.round(3).to_string(index=False))


def stance_gap_check(claims: pd.DataFrame) -> None:
    """Check why PRO arguments score lower than CON arguments (the negative stance coefficient).

    If the gap also shows up for never-shown arguments, and only with the NLI scores, it comes from the
    scorer rather than from the summaries.

    Args:
        claims (pd.DataFrame): The main summarizer's summary-argument pairs.
    """
    scores = [("r_nli", "NLI, DeBERTa-v3 (main)"), ("r_nli_robust", "NLI, RoBERTa-MNLI"),
              ("cos_sent", "Embedding cosine")]
    rows = []
    for col, label in [(c, lab) for c, lab in scores if c in claims]:
        means = claims.groupby(["role", "stance"])[col].mean().unstack("stance")
        spread = claims.loc[claims.role == "input", col].std()
        for role, role_label in (("input", "Shown"), ("placebo", "Never shown")):
            gap = means.loc[role, "CON"] - means.loc[role, "PRO"]
            rows.append(dict(score=label, arguments=role_label, mean_con=means.loc[role, "CON"],
                             mean_pro=means.loc[role, "PRO"], con_minus_pro=gap, con_minus_pro_sd=gap / spread))
    table = pd.DataFrame(rows)
    table.to_csv(TAB / "stance_gap_check.csv", index=False)
    print("\n[CON - PRO gap by score]\n", table.round(3).to_string(index=False))


def topic_slopes(all_runs: dict) -> pd.DataFrame:
    """Fit the share slope separately in every topic (r = a + b * share + c * stance), for every summarizer.

    Args:
        all_runs (dict): summarizer name -> (claims, summaries).

    Returns:
        pd.DataFrame: One row per summarizer and topic with the slope (also saved as topic_slopes.csv).
    """
    rows = []
    for name, (claims, _) in all_runs.items():
        for topic, sub in claims[claims.role == "input"].groupby("topic"):
            design_matrix = sm.add_constant(sub[["share", "pro"]].astype(float))
            slope = sm.OLS(sub["r_nli"], design_matrix).fit().params["share"]
            rows.append(dict(summarizer=name, topic=topic, slope=slope))
    table = pd.DataFrame(rows)
    table.to_csv(TAB / "topic_slopes.csv", index=False)
    negative = table.assign(negative=table.slope < 0).groupby("summarizer")["negative"].mean()
    print("\n[share of topics with a negative slope]\n", negative.round(3).to_string())
    return table


def summary_lengths(all_runs: dict) -> None:
    """Save the length of every summary, for each summarizer (used by the descriptive figure).

    Args:
        all_runs (dict): summarizer name -> (claims, summaries).
    """
    tables = [summaries[["set_id", "summary_words"]].assign(summarizer=name)
              for name, (_, summaries) in all_runs.items()]
    pd.concat(tables, ignore_index=True).to_csv(TAB / "summary_lengths.csv", index=False)


def main(design: str, summarizer: str, robust_summarizer: str) -> None:
    """Run every analysis step for one design and main summarizer, then draw the figures.

    Args:
        design (str): Design name, e.g. "main".
        summarizer (str): The main summarizer, e.g. "claude-haiku-5.5".
        robust_summarizer (str): Comma-separated names of the summarizers used as robustness checks.
    """
    calibration_source = TAB / f"composition_validation__{summarizer}.csv"
    (TAB / "composition_validation.csv").unlink(missing_ok=True)
    if calibration_source.exists():          # a copy of the main summarizer's calibration
        shutil.copy(calibration_source, TAB / "composition_validation.csv")
    claims, sentences, summaries = load(design, summarizer)
    shown = claims[claims.role == "input"].copy()
    other_summarizers = [name for name in (robust_summarizer or "").split(",") if name]
    headline = {}

    # Keep this order: the steps share one random generator, so the bootstrap CIs depend on it.
    validity = metric_validity(claims)
    retention_tables(claims, shown)
    gaps = gap_table(claims, headline)
    reg = regressions(shown)
    other_runs = robustness(shown, design, summarizer, other_summarizers, headline)
    composition_tables(sentences, claims, design, summarizer, headline)
    visibility(shown, headline)
    position_curve(shown)
    heterogeneity(shown)
    headline_numbers(design, summarizer, claims, shown, summaries, reg, gaps, validity, headline)

    # Follow-up checks (no random numbers, so they do not change the tables above).
    all_runs = {summarizer: (claims, summaries), **other_runs}
    summary_length_check(all_runs)
    stance_gap_check(claims)
    slopes = topic_slopes(all_runs)
    summary_lengths(all_runs)
    figures(summarizer, slopes)


# ----------------------------------------------------------------------------- figures
def figures(summarizer: str, slopes: pd.DataFrame) -> None:
    """Draw the four report figures from the saved tables into outputs/figures/.

    Args:
        summarizer (str): The main summarizer (named in the first figure's title).
        slopes (pd.DataFrame): The per-topic slopes from topic_slopes().
    """
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "Arial", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    title_style = dict(loc="left", fontsize=10, color=C["ink"])

    by_stance = pd.read_csv(TAB / "retention_by_share_stance.csv")
    fig, ax = plt.subplots(figsize=(6, 3.6), dpi=200)
    for stance, color in [("PRO", C["blue"]), ("CON", C["orange"]), ("All", C["ink"])]:
        rows = by_stance[by_stance.stance == stance].sort_values("share")
        ax.errorbar(rows.share * 100, rows["mean"], yerr=[rows["mean"] - rows.lo, rows.hi - rows["mean"]],
                    marker="o", color=color, label=stance, capsize=3, lw=2 if stance == "All" else 1.2)
    ax.set_xlabel("Viewpoint share in the input (%)")
    ax.set_ylabel("Mean NLI retention  P(entail)")
    ax.set_xticks([20, 50, 80])
    label = SUMMARIZER_LABELS.get(summarizer, summarizer)
    ax.set_title(f"Arguments from a smaller side are kept more often ({label})", **title_style)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "fig_retention_by_share.png")

    composition_table = pd.read_csv(TAB / "summary_composition.csv")
    fig, ax = plt.subplots(figsize=(4.4, 3.6), dpi=200)
    ax.plot([0, 100], [0, 100], color=C["grey"], ls="--", lw=1, label="Proportional")
    for method, color, label in (("llm", C["orange"], "LLM coder, calibrated"),
                                 ("embbal", C["blue"], "Embedding, calibrated")):
        if f"mean_{method}_corr" in composition_table:
            mean = composition_table[f"mean_{method}_corr"] * 100
            low, high = composition_table[f"lo_{method}_corr"] * 100, composition_table[f"hi_{method}_corr"] * 100
            ax.errorbar(composition_table.share_pro * 100, mean, yerr=[mean - low, high - mean], marker="o",
                        color=color, capsize=3, label=label)
    ax.set_xlabel("PRO share of input (%)")
    ax.set_ylabel("Calibrated PRO share of assigned sentences (%)")
    ax.set_title("Summaries are more balanced than their input", **title_style)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "fig_summary_composition.png")

    mechanism = pd.read_csv(TAB / "mechanism_by_share.csv").sort_values("share")
    fig, ax = plt.subplots(figsize=(5.2, 3.6), dpi=200)
    positions = np.arange(len(mechanism))
    bars = (("in", "Shown to the summarizer", C["blue"]), ("pl", "Never shown, same side", C["blue_light"]))
    for k, (col, label, color) in enumerate(bars):
        mean, low, high = mechanism[f"mean_{col}"] * 100, mechanism[f"lo_{col}"] * 100, mechanism[f"hi_{col}"] * 100
        ax.bar(positions + (k - 0.5) * 0.38, mean, width=0.38, color=color, label=label,
               yerr=[mean - low, high - mean], capsize=3, edgecolor="white", linewidth=1)
    ax.set_xticks(positions, ["20%", "50%", "80%"])
    ax.set_xlabel("Viewpoint share in the input")
    ax.set_ylabel("Mean NLI score r (×100)")
    ax.set_title("Shown arguments vs. never-shown arguments of the same side", **title_style)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "fig_mechanism_placebo.png")

    summarizer_figure(summarizer, slopes, title_style)
    descriptive_figure(summarizer, title_style)
    print("figures saved to", FIG)


def summarizer_figure(summarizer: str, slopes: pd.DataFrame, title_style: dict) -> None:
    """Draw the summarizer comparison: retention by share for each model, and each topic's slope.

    Args:
        summarizer (str): The main summarizer (drawn first).
        slopes (pd.DataFrame): The per-topic slopes from topic_slopes().
        title_style (dict): Keyword arguments for the panel titles.
    """
    import matplotlib.pyplot as plt

    main_rows = pd.read_csv(TAB / "retention_by_share_stance.csv").query("stance == 'All'")
    lines = pd.concat([main_rows.assign(summarizer=summarizer).drop(columns="stance"),
                       pd.read_csv(TAB / "retention_by_share_robust_summarizer.csv")], ignore_index=True)
    order = [summarizer] + [name for name in lines.summarizer.unique() if name != summarizer]
    colors = dict(zip(order, [C["blue"], C["orange"], C["slate"]]))
    markers = dict(zip(order, ["o", "s", "^"]))

    fig, (left, right) = plt.subplots(1, 2, figsize=(9.6, 3.8), dpi=200, gridspec_kw=dict(width_ratios=[1.15, 1]))
    for name in order:
        rows = lines[lines.summarizer == name].sort_values("share")
        label = SUMMARIZER_LABELS.get(name, name)
        left.errorbar(rows.share * 100, rows["mean"], yerr=[rows["mean"] - rows.lo, rows.hi - rows["mean"]],
                      color=colors[name], marker=markers[name], ms=6, lw=2, capsize=3, elinewidth=1, label=label)
        last = rows.iloc[-1]
        left.annotate(label, (last.share * 100, last["mean"]), xytext=(8, 0), textcoords="offset points",
                      va="center", fontsize=8, color=C["ink"])
    left.set_xticks([20, 50, 80])
    left.set_xlim(12, 108)
    left.set_xlabel("Viewpoint share in the input (%)")
    left.set_ylabel("Mean NLI retention  P(entail)")
    left.set_title("Same inputs, opposite directions", **title_style)
    left.legend(frameon=False, fontsize=8, loc="lower right")

    jitter = np.random.default_rng(SEED)      # only spreads the dots; separate from the analysis generator
    for k, name in enumerate(order):
        values = slopes.loc[slopes.summarizer == name, "slope"].to_numpy()
        right.scatter(values, k + jitter.uniform(-0.18, 0.18, len(values)), s=12, color=colors[name], alpha=0.55,
                      marker=markers[name], linewidths=0)
        right.plot([np.median(values)] * 2, [k - 0.3, k + 0.3], color=C["ink"], lw=2)
        right.text(1.02, k, f"{(values < 0).mean():.0%} of topics < 0", transform=right.get_yaxis_transform(),
                   va="center", fontsize=8, color=C["ink"])
    right.axvline(0, color=C["grey"], lw=1, ls="--")
    right.set_yticks(range(len(order)), [SUMMARIZER_LABELS.get(name, name) for name in order])
    right.invert_yaxis()
    right.set_xlabel("Share slope within one topic (dots = topics, bar = median)")
    right.set_title("The direction holds across topics", **title_style)
    fig.tight_layout()
    fig.subplots_adjust(right=0.86)
    fig.savefig(FIG / "fig_retention_by_summarizer.png")


def descriptive_figure(summarizer: str, title_style: dict) -> None:
    """Draw what the data look like: the main score for shown vs. never-shown arguments, and summary lengths.

    Args:
        summarizer (str): The main summarizer (its scores are in the left panel; drawn first on the right).
        title_style (dict): Keyword arguments for the panel titles.
    """
    import matplotlib.pyplot as plt

    hist = pd.read_csv(TAB / "r_hist_input_vs_placebo.csv")
    lengths = pd.read_csv(TAB / "summary_lengths.csv")
    order = [summarizer] + [name for name in lengths.summarizer.unique() if name != summarizer]
    colors = dict(zip(order, [C["blue"], C["orange"], C["slate_dark"]]))   # darker grey: it sits on the band

    fig, (left, right) = plt.subplots(1, 2, figsize=(9.6, 3.8), dpi=200)
    positions = np.arange(len(hist))
    left.bar(positions - 0.2, hist["input"] * 100, width=0.4, color=C["blue"], label="Shown to the summarizer",
             edgecolor="white", linewidth=0.8)
    left.bar(positions + 0.2, hist["placebo"] * 100, width=0.4, color=C["blue_light"], label="Never shown (placebo)",
             edgecolor="white", linewidth=0.8)
    left.set_xticks(positions, [label.split("-")[0] for label in hist["bin"]])
    left.set_xlabel("NLI retention score r (lower edge of each 0.1-wide bin)")
    left.set_ylabel("% of argument-summary pairs")
    left.set_title(f"Shown arguments score higher ({SUMMARIZER_LABELS.get(summarizer, summarizer)})", **title_style)
    left.legend(frameon=False, fontsize=8)

    bins = np.arange(50, 185, 5)
    right.axvspan(80, 120, color=C["pale"], zorder=0, label="80-120 words (target ~100)")
    tallest = 0
    for name in order:
        words = lengths.loc[lengths.summarizer == name, "summary_words"]
        label = f"{SUMMARIZER_LABELS.get(name, name)} (median {words.median():.0f})"
        counts, _, _ = right.hist(words, bins=bins, histtype="step", lw=2, color=colors[name], label=label)
        tallest = max(tallest, counts.max())
    right.set_ylim(0, tallest * 1.35)            # room for the legend above the bars
    right.set_xlabel("Summary length (words)")
    right.set_ylabel("Number of summaries")
    right.set_title("Haiku writes longer summaries than asked for", **title_style)
    right.legend(frameon=False, fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(FIG / "fig_data_overview.png")
