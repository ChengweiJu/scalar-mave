"""What the screening background hides, and what the drug's co-medication reveals.

1. Reverse editing at codon 878. The screen was performed in LNCaP, which
   carries AR T878A, so T878A itself cannot be measured in the forward
   direction. The library does, however, contain the reversion A878T, which
   converts the screening line back to wild type at that residue. Scores are
   anchored at the parental line - synonymous entries score near zero on both
   axes - so under an additive approximation the effect of T878A in a wild-type
   background is the negative of the measured A878T score. Whether that
   recovers T878A's clinical recurrence is a direct test of how far a
   saturation map made in one genotype can be extrapolated to another.

   Note the published table labels codon 878 in the LNCaP background: its
   A878T, A878D and A878G are the hg38-referenced T878A, T878N and T878S.

2. Mutual exclusivity with T878A. If the screening line's own T878A suppressed
   particular alleles through epistasis, the alleles it suppresses should be
   the ones that avoid co-occurring with T878A in patients.

3. The glucocorticoid axis. Abiraterone is given with prednisone; enzalutamide
   and apalutamide are not. Alleles that gain activity from glucocorticoids or
   from the steroids that accumulate under CYP17A1 blockade therefore have a
   selective advantage in abiraterone-exposed patients that no enzalutamide
   assay can measure. Comparing allele frequencies between abiraterone-exposed
   patients and enzalutamide-exposed patients who never received abiraterone
   isolates that advantage.

Output: results/reversion_878.csv, results/comutation.csv, results/steroid_axis.csv
"""

from __future__ import annotations

import itertools
import logging
from typing import Dict, List

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

from model_utils import (
    PRIMARY_OUTCOME,
    RESULTS,
    ROOT,
    TERMS_JOINT,
    at_risk_for,
    fit_binomial,
    load_modelled,
    predict_count,
    standardise,
)

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger(__name__)

OH = ROOT / "data/external/oh2026/41551_2026_1647_MOESM4_ESM.xlsx"
COUNTS = ROOT / "data/processed/ar_discovery_counts.csv"
CALLS = ROOT / "data/processed/ar_discovery_calls.csv"
COHORT = ROOT / "data/processed/ar_cohort_summary.csv"
REVERSION_ID = "AR_E8_G24A"  # labelled A878T in the LNCaP background
COMMON_ALLELES = ("L702H", "H875Y", "T878A", "W742C", "W742L", "V716M", "F877L")


def reversion_estimate() -> pd.DataFrame:
    """Score T878A by negating the measured reversion, then predict its count."""
    function = pd.read_excel(OH, sheet_name="Supplementary Table 2", header=1)
    drug = pd.read_excel(OH, sheet_name="Supplementary Table 3", header=1)
    row_f = function[function["ID"] == REVERSION_ID].iloc[0]
    row_d = drug[drug["ID"] == REVERSION_ID].iloc[0]
    logger.info(
        "reversion %s (%s): function %.3f, enzalutamide %.3f",
        REVERSION_ID,
        row_f["AA_Change"],
        row_f["Function score"],
        row_d["Enzalutamide_Resistance_Score"],
    )

    counts = pd.read_csv(COUNTS)
    modelled = counts[counts["modelled"] & (counts["consequence"] == "missense")]
    # The T878A SNV is in the enumeration but carries no score; give it the
    # negated reversion scores and rank it against the modelled set.
    target = counts[
        (counts["codon"] == 878) & (counts["aa_change"] == "T878A")
    ].copy()
    if target.empty:
        raise ValueError("T878A row absent from the variant table")
    target = target.head(1)
    target["function_score"] = -float(row_f["Function score"])
    target["enz_score"] = -float(row_d["Enzalutamide_Resistance_Score"])
    target["bav_score"] = -float(row_d["Bavdegalutamide_Resistance_Score"])

    combined = standardise(pd.concat([modelled, target], ignore_index=True))
    at_risk = at_risk_for(PRIMARY_OUTCOME)
    # Fit on the modelled variants only, so the row being scored never informs
    # the coefficients it is scored by.
    train = combined.iloc[:-1]
    fit = fit_binomial(train, PRIMARY_OUTCOME, TERMS_JOINT, "joint", n_at_risk=at_risk)
    predicted = predict_count(combined, fit, TERMS_JOINT, n_at_risk=at_risk)
    inferred = float(predicted[len(combined) - 1])
    rank = int((predicted[:-1] > inferred).sum()) + 1

    observed_enz = int(target[PRIMARY_OUTCOME].iloc[0])
    observed_all = int(target["n_patients_all"].iloc[0])
    row = combined.iloc[-1]
    return pd.DataFrame(
        [
            {
                "allele": "T878A",
                "source": "negated reversion A878T",
                "function_score": row["function_score"],
                "enz_score": row["enz_score"],
                "q_function": row["q_function"],
                "q_enz_resid": row["q_enz_resid"],
                "q_log_mu": row["q_log_mu"],
                "function_percentile": float(
                    (train["function_score"] < row["function_score"]).mean()
                ),
                "enz_resid_percentile": float(
                    (train["enz_resid"] < row["enz_resid"]).mean()
                ),
                "predicted_patients": inferred,
                "predicted_rank_of_1940": rank,
                "observed_patients_enz": observed_enz,
                "observed_patients_all": observed_all,
                "max_predicted_among_modelled": float(predicted[:-1].max()),
            }
        ]
    )


def comutation() -> pd.DataFrame:
    """Do particular alleles avoid co-occurring with T878A in the same patient?"""
    calls = pd.read_csv(CALLS)
    calls = calls[calls["passes_uniform"]]
    carried = calls.groupby("patient")["aa_change"].apply(set)
    rows: List[Dict[str, object]] = []
    for first, second in itertools.combinations(COMMON_ALLELES, 2):
        both = int(sum((first in s) and (second in s) for s in carried))
        only_first = int(sum((first in s) and (second not in s) for s in carried))
        only_second = int(sum((second in s) and (first not in s) for s in carried))
        neither = int(len(carried) - both - only_first - only_second)
        if both + only_first + only_second < 5:
            continue
        odds, p_value = stats.fisher_exact(
            [[both, only_first], [only_second, neither]]
        )
        rows.append(
            {
                "allele_a": first,
                "allele_b": second,
                "both": both,
                "only_a": only_first,
                "only_b": only_second,
                "neither": neither,
                "odds_ratio": float(odds),
                "p_value": float(p_value),
            }
        )
    table = pd.DataFrame(rows)
    table["q_value"] = multipletests(table["p_value"], method="fdr_bh")[1]
    return table.sort_values("p_value")


def steroid_axis() -> pd.DataFrame:
    """Allele frequency in steroid-exposed versus steroid-naive patients."""
    calls = pd.read_csv(CALLS)
    calls = calls[calls["passes_uniform"]]
    cohort = pd.read_csv(COHORT).set_index("cohort")["patients_informative"]
    exposed_n = int(cohort["discovery_abiraterone_any"])
    naive_n = int(cohort["discovery_enz_no_steroid"])
    logger.info(
        "steroid contrast: %d abiraterone-exposed and %d enzalutamide-class "
        "patients who never received abiraterone",
        exposed_n,
        naive_n,
    )

    rows: List[Dict[str, object]] = []
    for allele in COMMON_ALLELES:
        carriers = calls[calls["aa_change"] == allele]
        exposed = int(carriers.loc[carriers["prior_abiraterone"], "patient"].nunique())
        naive = int(
            carriers.loc[carriers["prior_enz_no_steroid"], "patient"].nunique()
        )
        odds, p_value = stats.fisher_exact(
            [[exposed, exposed_n - exposed], [naive, naive_n - naive]]
        )
        rows.append(
            {
                "allele": allele,
                "steroid_exposed": exposed,
                "steroid_exposed_n": exposed_n,
                "steroid_exposed_rate": exposed / exposed_n,
                "steroid_naive": naive,
                "steroid_naive_n": naive_n,
                "steroid_naive_rate": naive / naive_n,
                "odds_ratio": float(odds),
                "p_value": float(p_value),
            }
        )
    table = pd.DataFrame(rows)
    table["q_value"] = multipletests(table["p_value"], method="fdr_bh")[1]
    return table.sort_values("p_value")


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    reversion = reversion_estimate()
    reversion.to_csv(RESULTS / "reversion_878.csv", index=False)
    logger.info("\n%s", reversion.round(4).to_string(index=False))

    pairs = comutation()
    pairs.to_csv(RESULTS / "comutation.csv", index=False)
    logger.info("\n%s", pairs.round(4).to_string(index=False))

    steroid = steroid_axis()
    steroid.to_csv(RESULTS / "steroid_axis.csv", index=False)
    logger.info("\n%s", steroid.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
