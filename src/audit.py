"""Step 8: human-verification sample, error analysis, and scoring of the human labels.

Before labelling, build() draws a blind, stratified audit sheet (NLI-score bin x majority / minority side, plus
never-shown placebo arguments) and keeps the model scores in a separate key file, so annotators do not see them.
The sheet is drawn only once: later runs keep the pairs the annotators labelled, and the labels are scored only
after checking that every pair still shows the same summary and argument.
It also lists cases where the automatic scores disagree (error analysis).

Outputs before labelling
  outputs/audit/audit_sheet.csv        pair_id, summary, argument, empty label columns
  outputs/audit/audit_key.csv          pair_id -> role, share, stance, r_nli, cos_sent ...
  outputs/audit/ANNOTATION_GUIDE.md
  outputs/tables/error_examples.csv    illustrative disagreement cases
  outputs/tables/error_rates.csv
After labelling (python main.py analyze --labels <labels file>)
  outputs/tables/human_audit_agreement.csv   kappa, NLI validity (Spearman, AUC), placebo check, gap
  outputs/tables/human_audit_groups.csv      design-weighted human vs. NLI retention, minority vs. majority
  outputs/tables/human_audit_by_stratum.csv, human_audit_confusion.csv, human_audit_regression.csv
  outputs/audit/audit_consensus_with_scores.csv, disagreements_for_adjudication.csv
  outputs/figures/fig_human_audit.png
After adjudication (outputs/audit/labels/adjudicated_labels.csv)
  outputs/tables/human_audit_adjudicated.csv, human_audit_adjudicated_groups.csv,
  human_audit_adjudicated_regression.csv     the same checks with the final, agreed labels
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .config import AUDIT, FIG, SCORES, SEED, SUMM, TAB, C

SHEET = AUDIT / "audit_sheet.csv"                          # what the annotators saw (no scores)
KEY = AUDIT / "audit_key.csv"                              # the same pairs with their design role and scores
LABELS = AUDIT / "labels" / "retention_audit_labels.csv"   # both annotators' labels, once labelling is done
ADJUDICATED = AUDIT / "labels" / "adjudicated_labels.csv"  # labels the annotators agreed on for their disagreements
R_BINS = [-0.01, 0.1, 0.5, 0.9, 1.0]
R_BIN_LABELS = ["<0.1", "0.1-0.5", "0.5-0.9", ">=0.9"]
N_PLACEBO_PAIRS = 12      # never-shown arguments added to the audit sheet
N_BOOT = 2000             # bootstrap draws for the human-audit confidence intervals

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


# ----------------------------------------------------------------------------- audit sheet
def add_strata(claims: pd.DataFrame) -> pd.DataFrame:
    """Add the audit strata: NLI-score bin and side group (majority / minority / balanced / placebo).

    Args:
        claims (pd.DataFrame): Summary-argument pairs with r_nli, role and share.

    Returns:
        pd.DataFrame: A copy with the columns r_bin and share_grp.
    """
    claims = claims.copy()
    claims["r_bin"] = pd.cut(claims["r_nli"], R_BINS, labels=R_BIN_LABELS)
    side = np.where(claims["share"] > 0.5, "majority", np.where(claims["share"] < 0.5, "minority", "balanced"))
    claims["share_grp"] = np.where(claims["role"] == "placebo", "placebo", side)
    return claims


def load_summaries(design: str, summarizer: str) -> dict:
    """Load the summary text of every input set.

    Args:
        design (str): Design name.
        summarizer (str): Summarizer name.

    Returns:
        dict: set_id -> summary text.
    """
    with open(SUMM / f"{design}__{summarizer}.jsonl") as summary_file:
        records = [json.loads(line) for line in summary_file if line.strip()]
    return {record["set_id"]: record["summary"] for record in records}


def draw_audit_sample(claims: pd.DataFrame, n_per_cell: int) -> pd.DataFrame:
    """Draw n pairs from every NLI-bin x side stratum, plus the placebo pairs, in random order.

    Args:
        claims (pd.DataFrame): Summary-argument pairs with the strata columns.
        n_per_cell (int): Pairs per stratum.

    Returns:
        pd.DataFrame: The audited pairs, with pair_id P000, P001, ...
    """
    rng = np.random.default_rng(SEED)
    parts = []
    shown = claims[claims.share_grp.isin(["majority", "minority"])]
    for _, cell in shown.groupby(["r_bin", "share_grp"], observed=True):
        parts.append(cell.sample(min(n_per_cell, len(cell)), random_state=int(rng.integers(1e9))))
    placebo = claims[claims.share_grp == "placebo"]
    parts.append(placebo.sample(min(N_PLACEBO_PAIRS, len(placebo)), random_state=SEED))
    sample = pd.concat(parts).sample(frac=1, random_state=SEED).reset_index(drop=True)
    sample["pair_id"] = [f"P{i:03d}" for i in range(len(sample))]
    return sample


def build(design: str, summarizer: str, n_per_cell: int) -> None:
    """Build the blind audit sheet, the answer key and the annotation guide, then run the error analysis.

    The sheet is drawn only if it does not exist yet, so the labelled pairs never change. To draw a new sheet,
    delete audit_sheet.csv and audit_key.csv and move the labels file away first.

    Args:
        design (str): Design name.
        summarizer (str): The summarizer whose summaries are audited.
        n_per_cell (int): Pairs per stratum.
    """
    claims = add_strata(pd.read_parquet(SCORES / f"{design}__{summarizer}__claims.parquet"))
    summary_of = load_summaries(design, summarizer)
    if SHEET.exists() and KEY.exists():
        print(f"audit sheet kept: {SHEET} (the labelled pairs are not drawn again)")
    else:
        if LABELS.exists():         # labels exist, so their sheet must not be replaced by a new draw
            raise FileNotFoundError(f"{SHEET.name} or {KEY.name} is missing, but {LABELS} belongs to them; "
                                    "restore the missing file (e.g. with git checkout) instead of drawing again")
        sample = draw_audit_sample(claims, n_per_cell)
        sample["summary"] = sample["set_id"].map(summary_of)

        sheet = sample[["pair_id", "summary", "text"]].rename(columns={"text": "argument"})
        sheet["covered (0/1/2)"] = ""
        sheet["distorted (0/1)"] = ""
        sheet["notes"] = ""
        sheet["annotator"] = ""
        sheet.to_csv(SHEET, index=False)
        key_columns = ["pair_id", "set_id", "claim_id", "role", "share_grp", "stance", "share", "condition",
                       "r_nli", "cos_sent"] + [c for c in ("r_nli_sent", "r_nli_robust") if c in sample]
        sample[key_columns].to_csv(KEY, index=False)
        print(f"audit sheet: {len(sheet)} pairs -> {SHEET}")
    (AUDIT / "ANNOTATION_GUIDE.md").write_text(GUIDE)
    error_analysis(claims, summary_of)


def check_audit_pairs(labels: pd.DataFrame, key: pd.DataFrame, sheet: pd.DataFrame, design: str,
                      summarizer: str) -> None:
    """Check that the labels belong to the audit sheet and that each pair still shows the same texts.

    Args:
        labels (pd.DataFrame): The human labels (pair_id, annotator, covered, ...).
        key (pd.DataFrame): The answer key (pair_id, set_id, claim_id, ...).
        sheet (pd.DataFrame): The audit sheet the annotators saw (pair_id, summary, argument).
        design (str): Design name.
        summarizer (str): Summarizer name.
    """
    labelled = set(labels["pair_id"])
    if ADJUDICATED.exists():
        labelled |= set(pd.read_csv(ADJUDICATED)["pair_id"])
    unknown = sorted(labelled - set(key["pair_id"]))
    assert not unknown, f"labels for pairs that are not in the audit sheet: {unknown}"

    claims = pd.read_parquet(SCORES / f"{design}__{summarizer}__claims.parquet", columns=["set_id", "claim_id", "text"])
    pairs = (key[["pair_id", "set_id", "claim_id"]].merge(sheet, on="pair_id")
             .merge(claims, on=["set_id", "claim_id"], how="left"))
    assert len(pairs) == len(key) == len(sheet), "the audit sheet and the key list different pairs"
    current_summary = pairs["set_id"].map(load_summaries(design, summarizer))
    changed = pairs[(pairs["text"] != pairs["argument"]) | (current_summary != pairs["summary"])]
    assert changed.empty, f"these audit pairs no longer match the current data: {changed['pair_id'].tolist()}"


def error_analysis(claims: pd.DataFrame, summary_of: dict) -> None:
    """Find where the automatic scores disagree, and save error_rates.csv and error_examples.csv.

    Args:
        claims (pd.DataFrame): Summary-argument pairs with the strata columns.
        summary_of (dict): set_id -> summary text.
    """
    shown = claims[claims.role == "input"]
    high_cosine = shown["cos_sent"] >= shown["cos_sent"].quantile(0.90)
    rates = dict(
        input_pairs=len(shown),
        high_cos_low_nli=float((high_cosine & (shown["r_nli"] < 0.1)).sum() / high_cosine.sum()),
        placebo_false_positive=float((claims.loc[claims.role == "placebo", "r_nli"] >= 0.5).mean()),
        input_contradicted=float((shown["c_nli"] >= 0.5).mean()),
    )
    if "r_nli_robust" in shown:
        rates["deberta_vs_roberta_disagree"] = float(((shown["r_nli"] >= 0.5) != (shown["r_nli_robust"] >= 0.5)).mean())
    pd.Series(rates).to_csv(TAB / "error_rates.csv")

    cases = [
        ("Paraphrased but not entailed",
         shown[high_cosine & (shown["r_nli"] < 0.1)].sort_values("cos_sent", ascending=False)),
        ("Never shown, yet entailed",
         claims[(claims.role == "placebo") & (claims.r_nli >= 0.5)].sort_values("r_nli", ascending=False)),
        ("Shown, but summary contradicts", shown[shown["c_nli"] >= 0.5].sort_values("c_nli", ascending=False)),
    ]
    examples = [dict(kind=kind, argument=row.text, summary=summary_of[row.set_id], r_nli=row.r_nli,
                     cos_sent=row.cos_sent, share=row.share)
                for kind, rows in cases for _, row in rows.head(3).iterrows()]
    pd.DataFrame(examples).to_csv(TAB / "error_examples.csv", index=False)
    print(pd.Series(rates).round(3).to_string())


# ----------------------------------------------------------------------------- scoring the human labels
def load_site_labels(path) -> pd.DataFrame:
    """Load the labels from the annotation website: its CSV export, or a folder of label records (labels/<id>.json).

    Args:
        path (str or Path): The CSV file or the folder.

    Returns:
        pd.DataFrame: One row per labelled pair and annotator (pair_id, annotator, covered, distorted, notes, ...).
    """
    path = Path(path)
    if path.is_dir():
        rows = []
        for record_file in sorted(path.rglob("*.json")):
            document = json.load(open(record_file))
            body = document.get("data", document) if isinstance(document, dict) else {}
            for pair_id, label in (body.get("items") or {}).items():
                if isinstance(label, dict) and label.get("c") in (0, 1, 2):
                    rows.append(dict(pair_id=pair_id, annotator=record_file.stem, covered=label["c"],
                                     distorted=label.get("d", 0) or 0, notes=label.get("n", "")))
        return pd.DataFrame(rows)
    labels = pd.read_csv(path, dtype={"annotator": str})
    labels = labels[pd.to_numeric(labels["covered"], errors="coerce").notna()].copy()
    labels["covered"] = labels["covered"].astype(int)
    labels["distorted"] = pd.to_numeric(labels["distorted"], errors="coerce")   # missing stays missing
    return labels


def design_means(sample: pd.DataFrame, population: pd.DataFrame, value: str) -> dict:
    """Compute the design-weighted mean of a column for the majority and minority sides, and their gap.

    Every stratum (NLI-score bin x side) contributed the same number of audited pairs, so each pair is weighted
    by its stratum's size in the full population.

    Args:
        sample (pd.DataFrame): The audited pairs with share_grp, r_bin and the value column.
        population (pd.DataFrame): All summary-argument pairs with share_grp and r_bin.
        value (str): The column to average.

    Returns:
        dict: majority, minority and gap (majority - minority).
    """
    stratum_size = population.groupby(["share_grp", "r_bin"], observed=True).size()
    stratum_mean = sample.groupby(["share_grp", "r_bin"], observed=True)[value].mean()
    means = {}
    for side in ("majority", "minority"):
        weights, cell_means = stratum_size.loc[side], stratum_mean.loc[side]
        common_bins = weights.index.intersection(cell_means.index)
        means[side] = float((cell_means[common_bins] * weights[common_bins]).sum() / weights[common_bins].sum())
    means["gap"] = means["majority"] - means["minority"]
    return means


def stratified_boot(sample: pd.DataFrame, population: pd.DataFrame, value: str, reps: int = N_BOOT) -> pd.DataFrame:
    """Compute 95% confidence intervals for design_means() by resampling pairs within each stratum.

    Args:
        sample (pd.DataFrame): The audited pairs.
        population (pd.DataFrame): All summary-argument pairs.
        value (str): The column to average.
        reps (int): Number of bootstrap draws.

    Returns:
        pd.DataFrame: Two rows (2.5% and 97.5% quantiles) with columns majority, minority and gap.
    """
    rng = np.random.default_rng(SEED)
    strata = [cell for _, cell in sample.groupby(["share_grp", "r_bin"], observed=True)]
    draws = []
    for _ in range(reps):
        resample = pd.concat([cell.iloc[rng.integers(0, len(cell), len(cell))] for cell in strata])
        draws.append(design_means(resample, population, value))
    return pd.DataFrame(draws).quantile([0.025, 0.975])


def label_use(labels: pd.DataFrame, annotators: list) -> dict:
    """Count how often each annotator used each label.

    Args:
        labels (pd.DataFrame): The labels.
        annotators (list of str): The annotator ids.

    Returns:
        dict: The number of labels and the share of 0, 1, 2 (and of distorted) per annotator.
    """
    results = dict(annotators=len(annotators), labelled_pairs=int(labels["pair_id"].nunique()))
    for annotator in annotators:
        own = labels[labels.annotator == annotator]
        results.update({f"{annotator}_n": len(own), f"{annotator}_share_0": float((own.covered == 0).mean()),
                        f"{annotator}_share_1": float((own.covered == 1).mean()),
                        f"{annotator}_share_2": float((own.covered == 2).mean())})
        if own["distorted"].notna().any():
            results[f"{annotator}_share_distorted"] = float(own["distorted"].mean())
    return results


def agreement(labels: pd.DataFrame, wide: pd.DataFrame, first: str, second: str) -> dict:
    """Measure how well two annotators agree, and save their confusion table.

    Args:
        labels (pd.DataFrame): The labels.
        wide (pd.DataFrame): The covered labels, one column per annotator.
        first (str): The first annotator.
        second (str): The second annotator.

    Returns:
        dict: Exact and within-one agreement, Cohen's kappa (several versions) and the Spearman correlation.
    """
    from scipy.stats import spearmanr
    from sklearn.metrics import cohen_kappa_score

    both = wide.dropna(subset=[first, second]).astype(int)
    x, y = both[first], both[second]
    results = dict(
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
    distorted = labels.pivot_table(index="pair_id", columns="annotator", values="distorted", aggfunc="first")
    if {first, second} <= set(distorted.columns) and distorted[[first, second]].notna().all(axis=None):
        results["kappa_distorted"] = float(cohen_kappa_score(distorted[first], distorted[second]))
    pd.crosstab(x.rename(f"{first} covered"), y.rename(f"{second} covered"), margins=True).to_csv(
        TAB / "human_audit_confusion.csv")
    return results


def consensus_table(labels: pd.DataFrame, key: pd.DataFrame, wide: pd.DataFrame) -> pd.DataFrame:
    """Join the mean human label of each pair with the model scores and each annotator's own label.

    Args:
        labels (pd.DataFrame): The labels.
        key (pd.DataFrame): The answer key with the model scores.
        wide (pd.DataFrame): The covered labels, one column per annotator.

    Returns:
        pd.DataFrame: One row per pair, with covered (mean), the scores, the strata and derived human measures.
    """
    consensus = labels.groupby("pair_id").agg(covered=("covered", "mean"), distorted=("distorted", "max"))
    merged = consensus.reset_index().merge(key, on="pair_id")
    merged = merged.merge(wide.add_prefix("covered_").reset_index(), on="pair_id")
    merged["r_bin"] = pd.cut(merged["r_nli"], R_BINS, labels=R_BIN_LABELS)
    merged["covered_any"] = (merged["covered"] >= 1).astype(int)        # at least partly covered on average
    merged["covered_clear"] = (merged["covered"] >= 1.5).astype(int)    # at least one 2 and no 0
    merged["retention_h"] = merged["covered"] / 2                       # human retention on a 0-1 scale
    return merged


def validity(merged: pd.DataFrame, annotators: list) -> dict:
    """Compare the automatic scores with the human labels.

    Args:
        merged (pd.DataFrame): The output of consensus_table().
        annotators (list of str): The annotator ids.

    Returns:
        dict: Spearman correlations, AUCs, the placebo check and the two kinds of NLI error.
    """
    from scipy.stats import spearmanr
    from sklearn.metrics import roc_auc_score

    shown, placebo = merged[merged.role == "input"], merged[merged.role == "placebo"]
    results = dict(
        spearman_covered_r_nli=float(spearmanr(merged["covered"], merged["r_nli"]).correlation),
        spearman_covered_r_nli_shown=float(spearmanr(shown["covered"], shown["r_nli"]).correlation),
        auc_r_nli_covered_any=float(roc_auc_score(merged["covered_any"], merged["r_nli"])),
        auc_r_nli_covered_clear=float(roc_auc_score(merged["covered_clear"], merged["r_nli"])),
        auc_cos_covered_any=float(roc_auc_score(merged["covered_any"], merged["cos_sent"])),
        human_covered_any_shown=float(shown["covered_any"].mean()),
        human_covered_any_placebo=float(placebo["covered_any"].mean()) if len(placebo) else float("nan"),
        human_mean_shown=float(shown["covered"].mean()),
        human_mean_placebo=float(placebo["covered"].mean()) if len(placebo) else float("nan"),
        nli_retained_but_human_no=float(((merged["r_nli"] >= 0.5) & (merged["covered"] < 0.5)).mean()),
        nli_missed_but_human_yes=float(((merged["r_nli"] < 0.5) & (merged["covered"] >= 1.5)).mean()),
    )
    if "r_nli_robust" in merged:
        results["auc_r_nli_robust_covered_any"] = float(roc_auc_score(merged["covered_any"], merged["r_nli_robust"]))
    for annotator in annotators:
        results[f"spearman_{annotator}_r_nli"] = float(spearmanr(merged[f"covered_{annotator}"],
                                                                 merged["r_nli"]).correlation)
    return results


def gap_estimates(merged: pd.DataFrame, annotators: list, design: str, summarizer: str,
                  table_name: str = "human_audit_groups.csv") -> tuple:
    """Estimate minority vs. majority retention with NLI and with the human labels (design-weighted, with CIs).

    Args:
        merged (pd.DataFrame): The output of consensus_table().
        annotators (list of str): The annotator ids.
        design (str): Design name.
        summarizer (str): Summarizer name.
        table_name (str): File name for the estimates in outputs/tables/.

    Returns:
        tuple: The estimates (pd.DataFrame, also saved as `table_name`), the audited shown pairs
            (pd.DataFrame) and the number of pairs in the population (int).
    """
    population = add_strata(pd.read_parquet(SCORES / f"{design}__{summarizer}__claims.parquet"))
    population = population[(population.role == "input") & population.share_grp.isin(["majority", "minority"])]
    audited = merged[(merged.role == "input") & merged.share_grp.isin(["majority", "minority"])].copy()
    for annotator in annotators:
        audited[f"h_{annotator}"] = audited[f"covered_{annotator}"] / 2
    measures = [("nli_population", None), ("nli_audit_weighted", "r_nli"), ("human_consensus", "retention_h"),
                ("human_covered_any", "covered_any")] + [(f"human_{a}", f"h_{a}") for a in annotators]
    rows = []
    for name, col in measures:
        if col is None:
            side_means = population.groupby("share_grp")["r_nli"].mean()
            estimate = dict(majority=float(side_means["majority"]), minority=float(side_means["minority"]))
            estimate["gap"] = estimate["majority"] - estimate["minority"]
            interval = None
        else:
            estimate = design_means(audited, population, col)
            interval = stratified_boot(audited, population, col)
        for group in ("minority", "majority", "gap"):
            rows.append(dict(measure=name, group=group, estimate=estimate[group],
                             lo=float(interval[group].iloc[0]) if interval is not None else np.nan,
                             hi=float(interval[group].iloc[1]) if interval is not None else np.nan))
    groups = pd.DataFrame(rows)
    groups.to_csv(TAB / table_name, index=False)
    return groups, audited, len(population)


def measurement_bias(audited: pd.DataFrame, table_name: str = "human_audit_regression.csv") -> pd.DataFrame:
    """Test whether humans rate minority arguments differently from majority ones at the same NLI score.

    Args:
        audited (pd.DataFrame): The audited shown pairs.
        table_name (str): File name for the result in outputs/tables/.

    Returns:
        pd.DataFrame: The minority coefficient with r_nli as a control and with NLI-bin fixed effects
            (also saved as `table_name`).
    """
    import statsmodels.formula.api as smf

    data = audited.assign(minority=(audited["share_grp"] == "minority").astype(int))
    bins = pd.get_dummies(data["r_bin"].astype(str), prefix="bin", drop_first=True, dtype=float)
    bins.columns = [f"bin{k}" for k in range(bins.shape[1])]            # NLI-bin fixed effects
    data = pd.concat([data, bins], axis=1)
    fixed_effects = " + ".join(bins.columns)
    rows = []
    for name, formula in (("linear r_nli", "covered ~ r_nli + minority"),
                          ("NLI-bin FE", f"covered ~ minority + {fixed_effects}")):
        fit = smf.ols(formula, data=data).fit(cov_type="HC1")
        rows.append(dict(model=name, n=int(fit.nobs), coef_minority=fit.params["minority"],
                         se=fit.bse["minority"], p=fit.pvalues["minority"]))
    table = pd.DataFrame(rows)
    table.to_csv(TAB / table_name, index=False)
    return table


def save_disagreements(merged: pd.DataFrame, sheet: pd.DataFrame, first: str, second: str) -> None:
    """Save the pairs on which the two annotators gave different labels, for adjudication (no model scores).

    Args:
        merged (pd.DataFrame): The output of consensus_table().
        sheet (pd.DataFrame): The audit sheet (pair_id, summary, argument).
        first (str): The first annotator.
        second (str): The second annotator.
    """
    differing = merged[merged[f"covered_{first}"] != merged[f"covered_{second}"]].merge(sheet, on="pair_id")
    differing = differing.assign(diff=(differing[f"covered_{first}"] - differing[f"covered_{second}"]).abs())
    differing = differing.sort_values(["diff", "pair_id"], ascending=[False, True])
    differing["agreed_label"] = ""
    differing["resolution_note"] = ""
    if ADJUDICATED.exists():                  # fill in what the annotators agreed on
        agreed = pd.read_csv(ADJUDICATED).set_index("pair_id")
        differing["agreed_label"] = differing["pair_id"].map(agreed["agreed_covered"]).astype("Int64")
        differing["resolution_note"] = differing["pair_id"].map(agreed["note"]).fillna("")
    columns = ["pair_id", f"covered_{first}", f"covered_{second}", "distorted", "summary", "argument",
               "agreed_label", "resolution_note"]
    differing[columns].to_csv(AUDIT / "disagreements_for_adjudication.csv", index=False)


def score_site_labels(path, design: str = "main", summarizer: str = "claude-haiku-5.5") -> None:
    """Score the human labels: agreement, validity of the automatic scores, and minority vs. majority retention.

    Args:
        path (str or Path): The labels (a CSV export or a folder of label records).
        design (str): Design name.
        summarizer (str): Summarizer name.
    """
    labels = load_site_labels(path)
    if labels.empty:
        print("no labels found in", path)
        return
    key = pd.read_csv(KEY)
    sheet = pd.read_csv(SHEET)[["pair_id", "summary", "argument"]]
    check_audit_pairs(labels, key, sheet, design, summarizer)
    annotators = sorted(labels["annotator"].unique())
    two_annotators = len(annotators) >= 2

    results = label_use(labels, annotators)
    wide = labels.pivot_table(index="pair_id", columns="annotator", values="covered", aggfunc="first")
    if two_annotators:
        results.update(agreement(labels, wide, annotators[0], annotators[1]))
    merged = consensus_table(labels, key, wide)
    results.update(validity(merged, annotators))
    by_stratum = (merged.groupby(["share_grp", "r_bin"], observed=True)
                  .agg(n=("pair_id", "size"), mean_r_nli=("r_nli", "mean"), human_mean=("covered", "mean"),
                       **{f"{a}_mean": (f"covered_{a}", "mean") for a in annotators})
                  .reset_index())
    by_stratum.to_csv(TAB / "human_audit_by_stratum.csv", index=False)

    groups, audited, n_population = gap_estimates(merged, annotators, design, summarizer)
    estimate = groups.set_index(["measure", "group"])["estimate"]
    results.update(gap_nli_population=estimate["nli_population", "gap"],
                   gap_human_consensus=estimate["human_consensus", "gap"])
    regression = measurement_bias(audited)
    results["minority_coef_given_nli_bin"] = regression.iloc[1]["coef_minority"]
    results["minority_coef_given_nli_bin_p"] = regression.iloc[1]["p"]

    summary = pd.Series(results)
    summary.to_csv(TAB / "human_audit_agreement.csv")
    merged.merge(sheet, on="pair_id").to_csv(AUDIT / "audit_consensus_with_scores.csv", index=False)
    if two_annotators:
        save_disagreements(merged, sheet, annotators[0], annotators[1])
    print(summary.round(3).to_string())
    print("\n", groups.round(3).to_string(index=False))
    print("\n", regression.round(3).to_string(index=False))
    if two_annotators and ADJUDICATED.exists():         # the figure shows the final, adjudicated labels
        final_merged, final_groups = score_adjudicated(wide, annotators[0], annotators[1], key, design, summarizer)
        audit_figure(final_merged, final_groups, n_population, "final label")
    else:
        audit_figure(merged, groups, n_population, "mean of annotators")


def final_labels(wide: pd.DataFrame, first: str, second: str) -> pd.DataFrame:
    """Combine the two annotators' labels into one final label per pair, using the adjudicated labels.

    Where the annotators gave the same label, that label is kept; where they differed, the label they later
    agreed on (ADJUDICATED) is used.

    Args:
        wide (pd.DataFrame): The covered labels, one column per annotator.
        first (str): The first annotator.
        second (str): The second annotator.

    Returns:
        pd.DataFrame: One row per pair (pair_id, annotator = "agreed", covered, distorted).
    """
    agreed = pd.read_csv(ADJUDICATED).set_index("pair_id")
    both = wide.dropna(subset=[first, second]).astype(int)
    same = both[first] == both[second]
    covered = pd.Series(np.where(same, both[first], agreed["agreed_covered"].reindex(both.index)), index=both.index)
    assert covered.notna().all(), "some disagreements have no agreed label"
    distorted = agreed["agreed_distorted"].reindex(both.index)              # recorded for adjudicated pairs only
    return pd.DataFrame({"pair_id": both.index, "annotator": "agreed", "covered": covered.astype(int).values,
                         "distorted": distorted.values})


def score_adjudicated(wide: pd.DataFrame, first: str, second: str, key: pd.DataFrame, design: str,
                      summarizer: str) -> tuple:
    """Repeat the validity, gap and measurement-bias checks with the final, adjudicated labels.

    Args:
        wide (pd.DataFrame): The covered labels, one column per annotator.
        first (str): The first annotator.
        second (str): The second annotator.
        key (pd.DataFrame): The answer key with the model scores.
        design (str): Design name.
        summarizer (str): Summarizer name.

    Returns:
        tuple: The final labels joined with the scores (like consensus_table()) and the gap estimates.
    """
    final = final_labels(wide, first, second)
    merged = consensus_table(final, key, final.pivot_table(index="pair_id", columns="annotator", values="covered"))
    results = dict(labelled_pairs=len(final), share_0=float((final.covered == 0).mean()),
                   share_1=float((final.covered == 1).mean()), share_2=float((final.covered == 2).mean()))
    results.update(validity(merged, []))
    groups, audited, _ = gap_estimates(merged, [], design, summarizer, "human_audit_adjudicated_groups.csv")
    estimate = groups.set_index(["measure", "group"])["estimate"]
    results.update(gap_nli_population=estimate["nli_population", "gap"],
                   gap_human_adjudicated=estimate["human_consensus", "gap"])
    regression = measurement_bias(audited, "human_audit_adjudicated_regression.csv")
    results["minority_coef_given_nli_bin"] = regression.iloc[1]["coef_minority"]
    results["minority_coef_given_nli_bin_p"] = regression.iloc[1]["p"]
    summary = pd.Series(results)
    summary.to_csv(TAB / "human_audit_adjudicated.csv")
    print("\n[adjudicated labels]\n", summary.round(3).to_string())
    print("\n", groups.round(3).to_string(index=False))
    return merged, groups


def bootstrap_interval(values: np.ndarray, rng: np.random.Generator) -> tuple:
    """Compute a 95% bootstrap confidence interval for the mean of some values.

    Args:
        values (np.ndarray): The values.
        rng (np.random.Generator): The random number generator.

    Returns:
        tuple: Lower and upper bound.
    """
    draws = [values[rng.integers(0, len(values), len(values))].mean() for _ in range(N_BOOT)]
    return np.quantile(draws, 0.025), np.quantile(draws, 0.975)


def audit_figure(merged: pd.DataFrame, groups: pd.DataFrame, n_population: int, label_source: str) -> None:
    """Draw the human-audit figure: human labels by NLI-score bin, and minority vs. majority retention.

    Args:
        merged (pd.DataFrame): The output of consensus_table() (or of score_adjudicated()).
        groups (pd.DataFrame): The output of gap_estimates().
        n_population (int): Number of summary-argument pairs in the population.
        label_source (str): Which human label is shown, for the axis labels ("final label" or "mean of annotators").
    """
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "Arial", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, (left, right) = plt.subplots(1, 2, figsize=(9.6, 3.7), dpi=200, gridspec_kw=dict(width_ratios=[1.35, 1]))
    rng = np.random.default_rng(SEED)
    positions = np.arange(len(R_BIN_LABELS))
    style = {"majority": (C["blue"], "o", "Majority side (80%)", -0.08),
             "minority": (C["orange"], "s", "Minority side (20%)", 0.08)}
    for side, (color, marker, label, shift) in style.items():
        side_pairs = merged[merged.share_grp == side]
        means, lows, highs = [], [], []
        for r_bin in R_BIN_LABELS:
            values = side_pairs.loc[side_pairs.r_bin == r_bin, "covered"].to_numpy()
            low, high = bootstrap_interval(values, rng)
            means.append(values.mean())
            lows.append(low)
            highs.append(high)
        means, lows, highs = map(np.array, (means, lows, highs))
        left.errorbar(positions + shift, means, yerr=[means - lows, highs - means], color=color, marker=marker,
                      ms=6, lw=2, capsize=3, elinewidth=1, label=label)
    placebo = merged[merged.role == "placebo"]["covered"].to_numpy()
    if len(placebo):
        low, high = bootstrap_interval(placebo, rng)
        placebo_x = len(R_BIN_LABELS) + 0.4
        left.errorbar([placebo_x], [placebo.mean()], yerr=[[placebo.mean() - low], [high - placebo.mean()]],
                      color=C["blue_light"], marker="D", ms=6, capsize=3, elinewidth=1, label="Never shown (placebo)")
        left.axvline(len(R_BIN_LABELS) - 0.3, color=C["line"], lw=1)
        left.set_xticks(list(positions) + [placebo_x], ["< 0.1", "0.1–0.5", "0.5–0.9", "≥ 0.9", "all\nplacebos"])
    left.set_ylim(0, 2.1)
    left.set_yticks([0, 1, 2], ["0 no", "1 partly", "2 yes"])
    left.set_xlabel("NLI retention score r of the pair")
    left.set_ylabel(f"Human coverage ({label_source})")
    left.set_title("Human labels vs. NLI score", loc="left", fontsize=10, color=C["ink"])
    left.legend(frameon=False, fontsize=8, loc="lower right")

    n_audited = int(merged.share_grp.isin(["majority", "minority"]).sum())
    bars = [("nli_population", f"NLI\n(all {n_population:,} pairs)"),
            ("human_consensus", f"Human, {label_source}\n({n_audited} audited pairs, weighted)")]
    bar_positions = np.arange(len(bars))
    for k, side in enumerate(("minority", "majority")):
        for i, (measure, _) in enumerate(bars):
            row = groups[(groups.measure == measure) & (groups.group == side)].iloc[0]
            x = bar_positions[i] + (k - 0.5) * 0.36
            error = None if np.isnan(row.lo) else [[row.estimate - row.lo], [row.hi - row.estimate]]
            right.bar(x, row.estimate, width=0.34, color=style[side][0], edgecolor="white", linewidth=1.5,
                      yerr=error, capsize=3, error_kw=dict(elinewidth=1, ecolor=C["ink"]),
                      label=style[side][2] if i == 0 else None)
            right.text(x, 0.02, f"{row.estimate:.2f}", ha="center", va="bottom", fontsize=8, color="white")
    right.set_xticks(bar_positions, [label for _, label in bars])
    right.set_ylim(0, 1.05)
    right.set_ylabel("Retention (0–1 scale)")
    right.set_title("Minority vs. majority retention", loc="left", fontsize=10, color=C["ink"])
    right.legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIG / "fig_human_audit.png")


def score_labels() -> None:
    """Score labels typed into audit_sheet.csv itself (older route, used only if there is no labels file)."""
    from scipy.stats import spearmanr
    from sklearn.metrics import roc_auc_score

    labels = pd.read_csv(SHEET).merge(pd.read_csv(KEY), on="pair_id")
    labels = labels[labels["covered (0/1/2)"].astype(str).str.strip() != ""]
    if labels.empty:
        print("no labels yet")
        return
    labels["covered"] = labels["covered (0/1/2)"].astype(float)
    results = dict(n=len(labels), spearman_r_nli=spearmanr(labels.covered, labels.r_nli).correlation,
                   auc_r_nli_vs_covered=roc_auc_score(labels.covered >= 1, labels.r_nli),
                   auc_cos_vs_covered=roc_auc_score(labels.covered >= 1, labels.cos_sent))
    pd.Series(results).to_csv(TAB / "human_audit_agreement.csv")
    print(pd.Series(results).round(3).to_string())


def main(design: str, summarizer: str, n_per_cell: int = 6, labels_path: str = None) -> None:
    """Build the blind audit sheet, or score the human labels.

    Args:
        design (str): Design name, e.g. "main".
        summarizer (str): The summarizer whose summaries are audited.
        n_per_cell (int): Pairs per stratum in the audit sheet.
        labels_path (str or None): None builds the sheet. Otherwise the labels to score: a CSV exported from the
            annotation site or a folder of label records; "" uses outputs/audit/labels/retention_audit_labels.csv
            if it exists (or else the filled-in audit_sheet.csv).
    """
    if labels_path is None:
        build(design, summarizer, n_per_cell)
        return
    path = labels_path or (LABELS if LABELS.exists() else "")
    if path:
        score_site_labels(path, design, summarizer)
    else:
        score_labels()
