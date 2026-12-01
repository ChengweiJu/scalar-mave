"""Does the allele-recurrence model also separate clinical outcome?

Four groups, fixed from the discovery-cohort model before any outcome was read
(see data_prep/build_ar_survival_cohort.py). The question is whether the rare alleles the model
ranks highly behave like the dominant hotspots rather than like the rest.

Outcomes
  OS      overall survival from sequencing, the date the genotype was observed
  rwPFS   from the first ARSI started after sequencing to NLP-recorded
          radiographic progression or death
  ToT     time on that ARSI line

Everything is written to outcome_analysis/tables/.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from statsmodels.duration.hazard_regression import PHReg
from statsmodels.duration.survfunc import SurvfuncRight, survdiff

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent.parent
PROCESSED = ROOT / "data/processed"
OUT = ROOT / "outcome_analysis"
TABLES = OUT / "tables"

GROUPS = ["A", "B", "C", "D"]
LABELS = {
    "A": "A: dominant hotspots (L702H/H875Y/T878A)",
    "B": "B: other LBD missense, model top 50",
    "C": "C: other LBD missense, outside top 50",
    "D": "D: no AR LBD missense",
}
# Two adjustment sets, deliberately. Everything in the second is downstream of
# the resistance trajectory that produces the mutation: hotspot carriers sit at
# 4.4 prior agents against 2.4, 96% metastatic samples against 62%, and three
# times the tumour mutational burden. Conditioning on those adjusts away the
# clinical state that carries the allele, so the first set holds only what was
# true before any of it.
BASELINE = ["age", "gleason", "stage4"]
FULL = BASELINE + [
    "liver",
    "lung",
    "bone",
    "fga",
    "tmb",
    "metastatic",
    "prior_arsi",
    "prior_taxane",
    "n_prior_agents",
]


def km_summary(frame: pd.DataFrame, time: str, event: str) -> pd.DataFrame:
    """Median and 24-month survival per group, with confidence intervals."""
    records = []
    for group in GROUPS:
        part = frame[frame["ar_group"].eq(group)].dropna(subset=[time, event])
        if len(part) < 3:
            records.append({"group": group, "label": LABELS[group], "n": len(part)})
            continue
        func = SurvfuncRight(part[time].to_numpy(float), part[event].to_numpy(float))
        if func.surv_prob.size and func.surv_prob.min() > 0.5:
            # The curve never reaches half; a "median" here is the last follow-up
            # time, not an estimate.
            median, low, high = np.nan, np.nan, np.nan
        else:
            try:
                median = func.quantile(0.5)
                low, high = func.quantile_ci(0.5)
            except (ValueError, IndexError):
                median, low, high = np.nan, np.nan, np.nan
        at24 = np.nan
        if func.surv_times.size:
            reached = func.surv_times <= 24
            at24 = float(func.surv_prob[reached][-1]) if reached.any() else 1.0
        records.append(
            {
                "group": group,
                "label": LABELS[group],
                "n": len(part),
                "events": int(part[event].sum()),
                "median_months": median,
                "ci_low": low,
                "ci_high": high,
                "survival_at_24m": at24,
            }
        )
    return pd.DataFrame(records)


def logrank(frame: pd.DataFrame, time: str, event: str, groups: Sequence[str]) -> Dict[str, float]:
    part = frame[frame["ar_group"].isin(groups)].dropna(subset=[time, event])
    if part["ar_group"].nunique() < 2:
        return {"chisq": np.nan, "p": np.nan, "n": len(part)}
    chisq, pvalue = survdiff(
        part[time].to_numpy(float),
        part[event].to_numpy(float),
        part["ar_group"].to_numpy(),
    )
    return {"chisq": float(chisq), "p": float(pvalue), "n": len(part)}


def cox(
    frame: pd.DataFrame,
    time: str,
    event: str,
    covariates: Sequence[str] = (),
    strata: Optional[str] = None,
    reference: str = "D",
) -> pd.DataFrame:
    """Hazard ratios for each group against the reference, optionally adjusted."""
    part = frame.dropna(subset=[time, event]).copy()
    part = part[part[time] > 0]
    design = pd.DataFrame(index=part.index)
    for group in GROUPS:
        if group != reference and (part["ar_group"] == group).sum() >= 3:
            design[f"group_{group}"] = (part["ar_group"] == group).astype(float)
    used = []
    for column in covariates:
        if column not in part.columns:
            continue
        values = pd.to_numeric(part[column], errors="coerce")
        if values.notna().sum() < 0.5 * len(part) or values.nunique() < 2:
            continue
        design[column] = values.fillna(values.median())
        used.append(column)
    if design.empty:
        return pd.DataFrame()

    keep = design.notna().all(axis=1)
    design, part = design[keep], part[keep]
    kwargs = {}
    if strata is not None:
        kwargs["strata"] = part[strata].to_numpy()
    model = PHReg(
        part[time].to_numpy(float),
        design.to_numpy(float),
        status=part[event].to_numpy(float),
        **kwargs,
    )
    fit = model.fit()
    table = pd.DataFrame(
        {
            "term": design.columns,
            "hr": np.exp(fit.params),
            "ci_low": np.exp(fit.params - 1.96 * fit.bse),
            "ci_high": np.exp(fit.params + 1.96 * fit.bse),
            "p": fit.pvalues,
        }
    )
    table["n"] = len(part)
    table["events"] = int(part[event].sum())
    table["adjusted"] = bool(used)
    table["covariates"] = ";".join(used)
    return table


def carrier_trend(frame: pd.DataFrame, time: str, event: str) -> pd.DataFrame:
    """Among carriers only: does the model's own ranking order the outcome?

    Carriers are all sequenced at a moment when the allele is present, so this
    comparison is free of the detection-timing asymmetry that dogs any
    mutant-versus-wild-type contrast.
    """
    carriers = frame[frame["ar_group"].ne("D")].dropna(subset=[time, event]).copy()
    carriers = carriers[carriers[time] > 0]
    if len(carriers) < 20:
        return pd.DataFrame()

    records = []
    specs_ct = [("unadjusted", (), False), ("adjusted, baseline", BASELINE, False)]
    if "cohort" in carriers.columns and carriers["cohort"].nunique() > 1:
        specs_ct.append(("adjusted, cohort-stratified", BASELINE, True))
    for label, covariates, use_strata in specs_ct:
        design = pd.DataFrame(
            {"model_top50": carriers["ar_group"].isin(["A", "B"]).astype(float)},
            index=carriers.index,
        )
        for column in covariates:
            values = pd.to_numeric(carriers.get(column), errors="coerce")
            if values is None or values.notna().sum() < 0.5 * len(carriers) or values.nunique() < 2:
                continue
            design[column] = values.fillna(values.median())
        fit = PHReg(
            carriers[time].to_numpy(float),
            design.to_numpy(float),
            status=carriers[event].to_numpy(float),
            strata=carriers["cohort"].to_numpy() if use_strata else None,
        ).fit()
        records.append(
            {
                "model": label,
                "term": "model_top50_vs_rest",
                "hr": float(np.exp(fit.params[0])),
                "ci_low": float(np.exp(fit.params[0] - 1.96 * fit.bse[0])),
                "ci_high": float(np.exp(fit.params[0] + 1.96 * fit.bse[0])),
                "p": float(fit.pvalues[0]),
                "n": len(carriers),
                "events": int(carriers[event].sum()),
            }
        )
    return pd.DataFrame(records)


def sensitivity(frame: pd.DataFrame, time: str, event: str) -> pd.DataFrame:
    """Is the ordering test carried by one residue, or by the rank itself?

    Group B is mostly W742C and W742L, so the headline contrast is re-run with
    the hotspots removed (rare alleles only, the clinically live question) and
    with every W742 carrier removed.
    """
    records = []
    scenarios = {
        "all carriers, top 50 vs rest": lambda f: f[f["ar_group"].ne("D")],
        "rare alleles only, B vs C": lambda f: f[f["ar_group"].isin(["B", "C"])],
        "carriers excluding W742": lambda f: f[f["ar_group"].ne("D") & f["w742"].ne(1)],
    }
    for name, select in scenarios.items():
        part = select(frame).dropna(subset=[time, event]).copy()
        part = part[part[time] > 0]
        for adj_lbl, covs in (("unadjusted", ()), ("adjusted, baseline", BASELINE)):
            design = pd.DataFrame(
                {"model_top50": part["ar_group"].isin(["A", "B"]).astype(float)}, index=part.index
            )
            if len(part) < 15 or design["model_top50"].nunique() < 2 or part[event].sum() < 5:
                records.append({"scenario": name, "model": adj_lbl, "n": len(part), "hr": np.nan})
                continue
            for column in covs:
                values = pd.to_numeric(part.get(column), errors="coerce")
                if values is not None and values.notna().sum() >= 0.5 * len(part) and values.nunique() >= 2:
                    design[column] = values.fillna(values.median())
            fit = PHReg(
                part[time].to_numpy(float),
                design.to_numpy(float),
                status=part[event].to_numpy(float),
            ).fit()
            records.append(
                {
                    "scenario": name,
                    "model": adj_lbl,
                    "n": len(part),
                    "events": int(part[event].sum()),
                    "n_top50": int(design["model_top50"].sum()),
                    "hr": float(np.exp(fit.params[0])),
                    "ci_low": float(np.exp(fit.params[0] - 1.96 * fit.bse[0])),
                    "ci_high": float(np.exp(fit.params[0] + 1.96 * fit.bse[0])),
                    "p": float(fit.pvalues[0]),
                }
            )
    return pd.DataFrame(records)


def w742_check(frame: pd.DataFrame, time: str, event: str) -> pd.DataFrame:
    """The paper's own falsifiable prediction: W742 alleles are not enzalutamide hits."""
    part = frame.dropna(subset=[time, event]).copy()
    part = part[part[time] > 0]
    part["stratum"] = np.where(
        part["w742"].eq(1), "W742C/L", np.where(part["ar_group"].eq("D"), "no LBD missense", "other carrier")
    )
    records = []
    for name in ("W742C/L", "no LBD missense", "other carrier"):
        subset = part[part["stratum"].eq(name)]
        if len(subset) < 3:
            continue
        func = SurvfuncRight(subset[time].to_numpy(float), subset[event].to_numpy(float))
        try:
            median = func.quantile(0.5)
        except (ValueError, IndexError):
            median = np.nan
        records.append(
            {"stratum": name, "n": len(subset), "events": int(subset[event].sum()),
             "median_months": median}
        )
    table = pd.DataFrame(records)
    pair = part[part["stratum"].isin(["W742C/L", "no LBD missense"])]
    if pair["stratum"].nunique() == 2:
        chisq, pvalue = survdiff(
            pair[time].to_numpy(float), pair[event].to_numpy(float), pair["stratum"].to_numpy()
        )
        table["logrank_vs_wildtype_p"] = float(pvalue)
    return table


def run(name: str, frame: pd.DataFrame, time: str, event: str, **kwargs) -> List[pd.DataFrame]:
    """One analysis: KM table, omnibus log-rank, unadjusted and adjusted Cox."""
    logger.info("--- %s: %d patients, %d events", name, len(frame.dropna(subset=[time, event])),
                int(frame[event].sum()))
    pieces = []
    km = km_summary(frame, time, event)
    km.insert(0, "analysis", name)
    pieces.append(("km", km))

    tests = [{"analysis": name, "comparison": "A/B/C/D omnibus", **logrank(frame, time, event, GROUPS)}]
    for group in ("A", "B", "C"):
        tests.append(
            {"analysis": name, "comparison": f"{group} vs D", **logrank(frame, time, event, [group, "D"])}
        )
    pieces.append(("logrank", pd.DataFrame(tests)))

    for label, covariates in (
        ("unadjusted", ()),
        ("adjusted, baseline", BASELINE),
        ("adjusted, incl. treatment burden", FULL),
    ):
        table = cox(frame, time, event, covariates=covariates, **kwargs)
        if len(table):
            table.insert(0, "analysis", name)
            table.insert(1, "model", label)
            pieces.append(("cox", table))
    return pieces


def main() -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    patients = pd.read_csv(PROCESSED / "ar_survival_patients.csv", low_memory=False)
    chord = patients[patients["cohort"].eq("msk_chord_2024")].copy()
    arsi = chord[chord["prior_arsi"].eq(1) | chord["next_arsi"].notna()].copy()
    nextline = chord[chord["next_arsi"].notna()].copy()

    collected: Dict[str, List[pd.DataFrame]] = {"km": [], "logrank": [], "cox": []}
    analyses = [
        ("CHORD, OS, all prostate", chord, "os_months", "os_event", {}),
        ("CHORD, OS, antiandrogen-exposed", arsi, "os_months", "os_event", {}),
        ("CHORD, rwPFS on next ARSI", nextline, "rwpfs_months", "rwpfs_event", {}),
        ("CHORD, time on next ARSI", nextline, "tot_months", "tot_event", {}),
        ("Pooled six cohorts, OS", patients, "os_months", "os_event", {"strata": "cohort"}),
    ]
    for name, frame, time, event, kwargs in analyses:
        if time not in frame.columns:
            logger.warning("skip %s: no %s", name, time)
            continue
        for kind, table in run(name, frame, time, event, **kwargs):
            collected[kind].append(table)

    for kind, pieces in collected.items():
        if pieces:
            pd.concat(pieces, ignore_index=True).to_csv(TABLES / f"outcome_{kind}.csv", index=False)

    trends, checks, sensitivities = [], [], []
    for name, frame, time, event in (
        ("CHORD, OS", chord, "os_months", "os_event"),
        ("CHORD, rwPFS on next ARSI", nextline, "rwpfs_months", "rwpfs_event"),
        ("Pooled six cohorts, OS", patients, "os_months", "os_event"),
    ):
        if time not in frame.columns:
            continue
        trend = carrier_trend(frame, time, event)
        if len(trend):
            trend.insert(0, "analysis", name)
            trends.append(trend)
        check = w742_check(frame, time, event)
        if len(check):
            check.insert(0, "analysis", name)
            checks.append(check)
        rows = sensitivity(frame, time, event)
        if len(rows):
            rows.insert(0, "analysis", name)
            sensitivities.append(rows)
    if sensitivities:
        pd.concat(sensitivities, ignore_index=True).to_csv(
            TABLES / "outcome_sensitivity.csv", index=False
        )
    if trends:
        pd.concat(trends, ignore_index=True).to_csv(TABLES / "outcome_carrier_trend.csv", index=False)
    if checks:
        pd.concat(checks, ignore_index=True).to_csv(TABLES / "outcome_w742.csv", index=False)

    composition = (
        patients.assign(carrier=patients["ar_group"].ne("D"))
        .groupby(["cohort", "ar_group"])
        .size()
        .unstack(fill_value=0)
    )
    composition.to_csv(TABLES / "outcome_composition.csv")

    # Why the two adjustment sets differ: the groups are not exchangeable on
    # anything downstream of treatment.
    baseline_table = chord.groupby("ar_group")[FULL + ["prior_enzalutamide"]].mean().T
    baseline_table["n_A"], baseline_table["n_B"] = len(chord[chord.ar_group.eq("A")]), len(
        chord[chord.ar_group.eq("B")]
    )
    baseline_table["n_C"], baseline_table["n_D"] = len(chord[chord.ar_group.eq("C")]), len(
        chord[chord.ar_group.eq("D")]
    )
    baseline_table.to_csv(TABLES / "outcome_baseline_characteristics.csv")

    alleles = (
        patients[patients["ar_group"].ne("D")]
        .groupby(["ar_group", "aa_changes"])
        .size()
        .rename("patients")
        .reset_index()
        .sort_values(["ar_group", "patients"], ascending=[True, False])
    )
    alleles.to_csv(TABLES / "outcome_alleles_by_group.csv", index=False)
    logger.info("tables written to %s", TABLES)


if __name__ == "__main__":
    main()
