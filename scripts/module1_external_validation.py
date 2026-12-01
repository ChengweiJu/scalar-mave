"""Second external validation, and a prospective check, in 6,202 public patients.

The held-out trial contributes four observed amino-acid changes, enough to show
the model finds the recurrent alleles and too few to test how it orders them. A
pooled set of 21 public prostate cohorts contributes 40, which supports both.

It also provides the first prospective check on the alleles the model ranks
highly and no patient in our two cohorts carries: either they appear here, or
they do not.

Output: results/external_validation.csv, results/external_prospective.csv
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
    HOTSPOTS,
    PRIMARY_OUTCOME,
    RESULTS,
    TERMS_JOINT,
    fit_binomial,
    load_modelled,
    predict_count,
)

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent.parent
EXTERNAL = ROOT / "data/processed/ar_external_cbioportal_counts.csv"


def aggregate_predictions(frame: pd.DataFrame) -> pd.DataFrame:
    """Predicted counts summed to the amino-acid level, as the data are reported."""
    fit = fit_binomial(frame, PRIMARY_OUTCOME, TERMS_JOINT, "joint")
    frame = frame.copy()
    frame["predicted"] = predict_count(frame, fit, TERMS_JOINT)
    missense = frame[frame["consequence"] == "missense"]
    by_aa = missense.groupby("aa_change").agg(
        predicted=("predicted", "sum"),
        codon=("codon", "first"),
        discovery=(PRIMARY_OUTCOME, "max"),
        discovery_any=("n_patients_all", "max"),
        heldout=("n_patients_heldout", "max"),
        enz_resid=("enz_resid", "first"),
        function_score=("function_score", "first"),
    )
    return by_aa


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    if not EXTERNAL.exists():
        logger.error("external counts missing: %s", EXTERNAL)
        return

    external = pd.read_csv(EXTERNAL)
    by_aa = aggregate_predictions(load_modelled())

    merged = by_aa.join(
        external.set_index("aa_change")[["patients_total"]], how="left"
    )
    merged["patients_total"] = merged["patients_total"].fillna(0).astype(int)
    # Codon 878 is absent from the model, so its external counts cannot be scored.
    in_model = merged.index.notna()
    observed = (merged["patients_total"] > 0).astype(int)

    logger.info(
        "external cohort: %d of %d scored amino-acid changes observed, "
        "carrying %d patients",
        int(observed.sum()),
        len(merged),
        int(merged["patients_total"].sum()),
    )
    unscorable = set(external["aa_change"]) - set(merged.index)
    if unscorable:
        logger.info(
            "observed externally but outside the model (codon 878 or non-LBD): %s",
            ", ".join(sorted(unscorable)),
        )

    rows: List[Dict[str, object]] = []
    auc = float(roc_auc_score(observed, merged["predicted"]))
    seen = merged["patients_total"] > 0
    spearman = stats.spearmanr(
        merged.loc[seen, "predicted"], merged.loc[seen, "patients_total"]
    )
    rows.append(
        {
            "cohort": "pooled public cohorts",
            "n_amino_acid_changes": len(merged),
            "n_observed": int(observed.sum()),
            "n_patients": int(merged["patients_total"].sum()),
            "auc": auc,
            "spearman_rho_observed": float(spearman.statistic),
            "spearman_p_observed": float(spearman.pvalue),
        }
    )

    # Same two statistics with the dominant alleles removed, so the ranking test
    # is not carried by the three everyone already knows.
    without = merged[~merged.index.isin(HOTSPOTS)]
    observed_without = (without["patients_total"] > 0).astype(int)
    seen_without = without["patients_total"] > 0
    spearman_without = stats.spearmanr(
        without.loc[seen_without, "predicted"],
        without.loc[seen_without, "patients_total"],
    )
    rows.append(
        {
            "cohort": "pooled public cohorts, dominant alleles deleted",
            "n_amino_acid_changes": len(without),
            "n_observed": int(observed_without.sum()),
            "n_patients": int(without["patients_total"].sum()),
            "auc": float(roc_auc_score(observed_without, without["predicted"])),
            "spearman_rho_observed": float(spearman_without.statistic),
            "spearman_p_observed": float(spearman_without.pvalue),
        }
    )
    validation = pd.DataFrame(rows)
    validation.to_csv(RESULTS / "external_validation.csv", index=False)
    logger.info("\n%s", validation.round(4).to_string(index=False))

    # Recall of the ranked list.
    ranked = merged.sort_values("predicted", ascending=False)
    for k in (10, 25, 50, 100):
        hit = int((ranked["patients_total"].head(k) > 0).sum())
        logger.info(
            "top %3d predicted: %2d of %d externally observed alleles recovered "
            "(precision %.2f)",
            k,
            hit,
            int(observed.sum()),
            hit / k,
        )

    # Prospective check: alleles the model ranks highly that neither of our two
    # cohorts carried. Do they appear in 6,202 further patients?
    # Not the enzalutamide subset: an allele carried by any discovery patient
    # has been observed, whatever treatment that patient received, so the same
    # filter is used here as for the prospective list in module1_prospective_watchlist.py.
    novel = merged[
        (merged["discovery_any"] == 0) & (merged["heldout"] == 0)
    ]
    novel = novel.sort_values("predicted", ascending=False).head(20)
    novel = novel.assign(external_patients=novel["patients_total"])
    novel[
        ["codon", "predicted", "discovery_any", "enz_resid", "function_score",
         "external_patients"]
    ].to_csv(RESULTS / "external_prospective.csv")
    confirmed = int((novel["external_patients"] > 0).sum())
    logger.info(
        "\nprospective check: %d of the 20 highest-ranked previously unobserved "
        "alleles appear in the external cohort",
        confirmed,
    )
    logger.info(
        "\n%s",
        novel[["codon", "predicted", "external_patients"]].round(3).to_string(),
    )

    # Where the external cohort's own observed alleles sit in the ranking.
    external_only = merged[(merged["patients_total"] > 0) & (merged["discovery"] == 0)]
    logger.info(
        "\nalleles seen externally but not in the discovery cohort (%d):\n%s",
        len(external_only),
        external_only.sort_values("patients_total", ascending=False)[
            ["codon", "predicted", "patients_total"]
        ].round(3).to_string(),
    )


if __name__ == "__main__":
    main()
