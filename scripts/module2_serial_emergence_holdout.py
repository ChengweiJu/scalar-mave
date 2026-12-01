"""Fit on men sampled once; predict what newly appears in men sampled again.

Every earlier validation here predicts which alleles a second set of patients
carries. This one predicts which alleles a second set of patients acquires
between two draws, which is the event a treating clinician would want
forecast. The split is by patient: the 1,145 men with a single draw fit the
model, and the 850 men with serial draws are never seen by it.

The outcome is then split by what was started in the interval, and the
treatment labels are permuted across intervals. If the model's skill were
specific to the intervals in which an enzalutamide-class drug was begun, it
would fall when those labels are shuffled; if it is a property of the alleles,
it would not move.

Output: results/longitudinal_holdout.csv
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

from model_utils import (
    RESULTS,
    TERMS_INVITRO,
    TERMS_JOINT,
    fit_binomial,
    load_modelled,
    predict_count,
)

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent.parent
VIRTANEN = ROOT / "data/external/virtanen2025/mmc2.xlsx"
CALLS = ROOT / "data/processed/ar_discovery_calls.csv"

MIN_CTDNA_PCT = 2.0
EXPOSED = ("Yes", "Partial")
N_PERMUTATIONS = 5000
SEED = 20260103
OUTCOME = "n_single_draw_enz"
ENZ = ("enzalutamide class", "both")


def training_counts(frame: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Per-variant counts among enzalutamide-class patients sampled exactly once."""
    samples = pd.read_excel(VIRTANEN, sheet_name="S1 - Cohort", header=1)
    samples["patient"] = samples["Sample"].str.split("-").str[0]
    draws = samples.groupby("patient")["Sample"].nunique()
    single = set(draws[draws == 1].index)
    samples["ctdna_pct"] = pd.to_numeric(samples["ctDNA%"], errors="coerce")
    exposed = samples[["Enzalutamide", "Apalutamide"]].isin(EXPOSED).any(axis=1)
    at_risk = samples[
        samples["patient"].isin(single)
        & exposed
        & (samples["ctdna_pct"] >= MIN_CTDNA_PCT)
    ]["patient"].nunique()

    calls = pd.read_csv(CALLS)
    calls["patient"] = calls["Sample"].str.split("-").str[0]
    kept = calls[
        calls["patient"].isin(single)
        & calls["passes_uniform"]
        & calls["prior_enz_class"]
    ]
    counts = kept.groupby("snv_id")["patient"].nunique()
    frame = frame.copy()
    frame[OUTCOME] = frame["snv_id"].map(counts).fillna(0.0)
    logger.info(
        "training: %d single-draw patients at risk, %d carriers, "
        "%d patient-variant observations in the modelled set",
        at_risk, kept["patient"].nunique(), int(frame[OUTCOME].sum()),
    )
    return frame, int(at_risk)


def lock_scores(frame: pd.DataFrame, at_risk: int) -> pd.DataFrame:
    """Scores per amino-acid change from fits that never saw a serial patient."""
    frame = frame.copy()
    for name, terms in (("joint", TERMS_JOINT), ("invitro", TERMS_INVITRO)):
        fit = fit_binomial(frame, OUTCOME, terms, name, n_at_risk=at_risk)
        frame[f"score_{name}"] = predict_count(frame, fit, terms, n_at_risk=at_risk)
        logger.info("%s: %s", name, {k: round(v, 3) for k, v in fit.params.items()})
    table = frame.groupby("aa_change").agg(
        score_joint=("score_joint", "sum"),
        score_invitro=("score_invitro", "sum"),
        score_history=(OUTCOME, "max"),
    )
    return table


def emergence_counts(events: pd.DataFrame, classes) -> pd.Series:
    """Distinct patients in whom each allele newly appears, in the given classes."""
    kept = events[events["treatment_class"].isin(classes)]
    return kept.groupby("aa_change")["patient"].nunique()


def score_rows(table: pd.DataFrame, outcome: pd.Series, label: str,
               subset: str) -> List[Dict[str, object]]:
    counts = outcome.reindex(table.index).fillna(0.0)
    carried = counts > 0
    rows = []
    for name in ("history", "invitro", "joint"):
        score = table[f"score_{name}"]
        usable = carried.any() and not carried.all() and score.nunique() > 1
        top50 = (
            float(carried[score.sort_values(ascending=False).index[:50]].sum()
                  / carried.sum())
            if carried.any() and score.nunique() > 1 else np.nan
        )
        rows.append({
            "outcome": label, "candidate_set": subset, "score": name,
            "n_candidates": len(table), "n_emergent_alleles": int(carried.sum()),
            "n_emergence_events": int(counts.sum()),
            "auc": float(roc_auc_score(carried.astype(int), score)) if usable else np.nan,
            "recall_top50": top50,
        })
    return rows


def label_permutation(table: pd.DataFrame, events: pd.DataFrame,
                      intervals: pd.DataFrame) -> Dict[str, object]:
    """Is the model's skill tied to which intervals were the enzalutamide ones?

    The interval labels are shuffled and the alleles emerging across the
    intervals now labelled enzalutamide class are rescored. The number of such
    intervals is held fixed, so only the assignment changes.
    """
    rng = np.random.default_rng(SEED)
    score = table["score_joint"]
    labels = intervals.set_index("interval")["treatment_class"]

    def auc_for(assignment: pd.Series) -> float:
        flagged = set(assignment.index[assignment.isin(ENZ)])
        kept = events[events["interval"].isin(flagged)]
        carried = pd.Series(False, index=table.index)
        carried[carried.index.isin(kept["aa_change"])] = True
        if not carried.any():
            return np.nan
        return float(roc_auc_score(carried.astype(int), score))

    observed = auc_for(labels)
    draws = np.array([
        auc_for(pd.Series(rng.permutation(labels.to_numpy()), index=labels.index))
        for _ in range(N_PERMUTATIONS)
    ])
    draws = draws[~np.isnan(draws)]
    return {
        "outcome": "emergence across enzalutamide-class intervals",
        "candidate_set": "interval labels permuted",
        "score": "joint",
        "n_candidates": len(table),
        "auc": observed,
        "null_median_auc": float(np.median(draws)),
        "null_low": float(np.quantile(draws, 0.025)),
        "null_high": float(np.quantile(draws, 0.975)),
        "p_value": float((draws >= observed - 1e-12).mean()),
        "n_draws": int(draws.size),
    }


def main() -> None:
    frame, at_risk = training_counts(load_modelled())
    table = lock_scores(frame, at_risk)

    intervals = pd.read_csv(RESULTS / "longitudinal_intervals.csv", dtype={"patient": str})
    events = pd.read_csv(RESULTS / "longitudinal_events.csv", dtype={"patient": str})
    intervals = intervals[intervals["informative"]]
    events = events[events["informative"] & (events["kind"] == "emergent")]
    events = events[events["aa_change"].isin(table.index)]
    logger.info("held out: %d emergent events in %d serial patients, %d alleles",
                len(events), events["patient"].nunique(), events["aa_change"].nunique())

    outcomes = {
        "emergence across any interval": sorted(events["treatment_class"].unique()),
        "emergence across enzalutamide-class intervals": list(ENZ),
        "emergence across abiraterone intervals": ["abiraterone"],
        "emergence across taxane or no-new-agent intervals": ["taxane", "no new agent"],
    }
    rows: List[Dict[str, object]] = []
    unseen = table[table["score_history"] == 0]
    for label, classes in outcomes.items():
        counts = emergence_counts(events, classes)
        rows.extend(score_rows(table, counts, label, "whole domain"))
        rows.extend(score_rows(unseen, counts, label, "training count zero"))
    rows.append(label_permutation(table, events, intervals))

    result = pd.DataFrame(rows)
    result.to_csv(RESULTS / "longitudinal_holdout.csv", index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 60)
    logger.info("\n%s", result.round(3).to_string())


if __name__ == "__main__":
    main()
