"""Descriptive analyses, controls and calibration for the AR hotspot study.

Produces the observational tables the modelling rests on:

* the allele-level recurrence table for both cohorts
* consequence-class controls, showing clinical recurrence is confined to
  protein-altering changes
* allele-level drug specificity, by exact test between treatment cohorts
* calibration of the joint model against the observed concentration of
  recurrence, which is where the three-quantity account falls short
* the gap left by the screening cell line's own genotype

Outputs: results/allele_table.csv, consequence_controls.csv,
allele_specificity.csv, calibration.csv, descriptive_report.md
"""

from __future__ import annotations

import logging
from typing import Dict, List

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

from model_utils import (
    COUNTS,
    HOTSPOTS,
    PRIMARY_OUTCOME,
    RESULTS,
    TERMS_JOINT,
    at_risk_for,
    describe_fit,
    fit_binomial,
    load_modelled,
    predict_count,
    standardise,
)

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def allele_table(data: pd.DataFrame) -> pd.DataFrame:
    """Per-SNV recurrence across cohorts, for every clinically observed allele."""
    observed = data[
        (data["n_patients_all"] > 0)
        | (data["n_patients_raw"] > 0)
        | (data["n_patients_heldout"] > 0)
    ].copy()
    columns = [
        "aa_change",
        "snv_id",
        "codon",
        "consequence",
        "channel",
        "mu",
        "function_score",
        "function_class",
        "enz_score",
        "enz_class",
        "bav_score",
        "relaxed_site",
        "n_patients_raw",
        "n_patients_all",
        "n_patients_enz",
        "n_patients_abi_only",
        "n_patients_heldout",
        "clinvar_class",
        "mcgill_class",
    ]
    return observed[columns].sort_values("n_patients_all", ascending=False)


def consequence_controls(data: pd.DataFrame) -> pd.DataFrame:
    """Clinical recurrence by predicted protein consequence."""
    rows: List[Dict[str, object]] = []
    for consequence, group in data.groupby("consequence"):
        rows.append(
            {
                "consequence": consequence,
                "n_snvs": len(group),
                "snvs_observed": int((group["n_patients_all"] > 0).sum()),
                "observations_all": int(group["n_patients_all"].sum()),
                "observations_enz": int(group["n_patients_enz"].sum()),
                "mean_function_score": float(group["function_score"].mean()),
                "mean_enz_score": float(group["enz_score"].mean()),
            }
        )
    table = pd.DataFrame(rows)
    missense = data[data["consequence"] == "missense"]
    silent = data[data["consequence"].isin(["synonymous", "nonsense"])]
    odds, p_value = stats.fisher_exact(
        [
            [
                int((missense["n_patients_all"] > 0).sum()),
                int((missense["n_patients_all"] == 0).sum()),
            ],
            [
                int((silent["n_patients_all"] > 0).sum()),
                int((silent["n_patients_all"] == 0).sum()),
            ],
        ]
    )
    logger.info(
        "recurrence confined to missense: %d/%d missense vs %d/%d "
        "synonymous+nonsense SNVs observed, Fisher p=%.3g",
        int((missense["n_patients_all"] > 0).sum()),
        len(missense),
        int((silent["n_patients_all"] > 0).sum()),
        len(silent),
        p_value,
    )
    table.attrs["fisher_p"] = float(p_value)
    return table


def allele_specificity(data: pd.DataFrame) -> pd.DataFrame:
    """Exact tests of enzalutamide versus abiraterone-only recurrence per allele.

    Counts come from the amino-acid-level columns, which deduplicate patients at
    that level. Summing the per-SNV counts would double-count anyone carrying
    the same residue change through two different nucleotide substitutions.
    """
    n_enz = at_risk_for(PRIMARY_OUTCOME)
    n_abi = at_risk_for("n_patients_abi_only")
    rows = []
    for aa_change, group in data.groupby("aa_change"):
        enz = int(group["aa_patients_enz"].max())
        abi = int(group["aa_patients_abi_only"].max())
        if enz + abi == 0:
            continue
        odds, p_value = stats.fisher_exact(
            [[enz, n_enz - enz], [abi, n_abi - abi]]
        )
        rows.append(
            {
                "aa_change": aa_change,
                "patients_enz": enz,
                "at_risk_enz": n_enz,
                "patients_abi_only": abi,
                "at_risk_abi_only": n_abi,
                "odds_ratio": float(odds),
                "fisher_p": float(p_value),
                "modelled": bool(group["modelled"].any()),
            }
        )
    table = pd.DataFrame(rows).sort_values("fisher_p")
    table["fisher_q_bh"] = stats.false_discovery_control(
        table["fisher_p"].to_numpy(), method="bh"
    )
    return table


def calibration(frame: pd.DataFrame) -> pd.DataFrame:
    """Compare the observed and predicted concentration of recurrence."""
    fit = fit_binomial(frame, PRIMARY_OUTCOME, TERMS_JOINT, "joint")
    predicted = predict_count(frame, fit, TERMS_JOINT)
    observed = frame[PRIMARY_OUTCOME].to_numpy(float)
    # Rescale predictions to the observed total so that only the shape of the
    # distribution, not its level, is compared.
    scaled = predicted * observed.sum() / predicted.sum()

    def top_share(values: np.ndarray, k: int) -> float:
        return float(np.sort(values)[::-1][:k].sum() / values.sum())

    rows = []
    for k in (1, 3, 5, 10, 25):
        rows.append(
            {
                "statistic": f"share of observations in top {k} alleles",
                "observed": top_share(observed, k),
                "predicted": top_share(scaled, k),
            }
        )
    rows.append(
        {
            "statistic": "distinct SNVs carrying 90% of patients",
            "observed": float(
                np.searchsorted(
                    np.cumsum(np.sort(observed)[::-1]) / observed.sum(), 0.9
                )
                + 1
            ),
            "predicted": float(
                np.searchsorted(np.cumsum(np.sort(scaled)[::-1]) / scaled.sum(), 0.9)
                + 1
            ),
        }
    )
    for hotspot in HOTSPOTS:
        subset = frame[frame["aa_change"] == hotspot]
        if subset.empty:
            continue
        index = subset.index
        rows.append(
            {
                "statistic": f"patients carrying {hotspot}",
                "observed": float(observed[index].sum()),
                "predicted": float(scaled[index].sum()),
            }
        )
    return pd.DataFrame(rows)


def screening_gap(data: pd.DataFrame) -> pd.DataFrame:
    """Quantify the alleles lost because the screen's host line carries T878A."""
    codon878 = data[data["codon"] == 878]
    rows = [
        {
            "quantity": "SNVs at codon 878 excluded from modelling",
            "value": float(len(codon878)),
        },
        {
            "quantity": "codon 878 patient-allele observations (all patients)",
            "value": float(codon878["n_patients_all"].sum()),
        },
        {
            "quantity": "codon 878 patient-allele observations (enzalutamide-exposed)",
            "value": float(codon878["n_patients_enz"].sum()),
        },
        {
            "quantity": "codon 878 patient-allele observations (abiraterone only)",
            "value": float(codon878["n_patients_abi_only"].sum()),
        },
        {
            "quantity": "codon 878 patient-allele observations (held-out trial)",
            "value": float(codon878["n_patients_heldout"].sum()),
        },
        {
            "quantity": "share of all AR LBD patient-variant observations lost",
            "value": float(
                codon878["n_patients_all"].sum() / data["n_patients_all"].sum()
            ),
        },
    ]
    return pd.DataFrame(rows)


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    data = standardise(pd.read_csv(COUNTS))
    missense = load_modelled()

    alleles = allele_table(data)
    controls = consequence_controls(data[data["modelled"]])
    specificity = allele_specificity(data)
    calib = calibration(missense)
    gap = screening_gap(data)

    # Does the joint model, fitted on missense, separate missense from silent
    # changes? It should not be trusted to, which is why its scope is restricted.
    # Rank-normal scores are relative to the rows they are computed over, so the
    # scope check ranks every modelled variant once and fits on the missense
    # rows of that same scale; otherwise the fitted and applied scales differ.
    all_variants = standardise(pd.read_csv(COUNTS))
    all_variants = all_variants[all_variants["modelled"]].reset_index(drop=True)
    common_missense = all_variants[all_variants["consequence"] == "missense"]
    fit = fit_binomial(common_missense, PRIMARY_OUTCOME, TERMS_JOINT, "joint")
    all_variants["predicted"] = predict_count(all_variants, fit, TERMS_JOINT)
    pair = all_variants[all_variants["consequence"].isin(["missense", "synonymous"])]
    pair = pair[pair["predicted"].notna()]
    scope_auc = float(
        roc_auc_score(
            (pair["consequence"] == "missense").astype(int), pair["predicted"]
        )
    )
    logger.info(
        "model scope check: AUC separating missense from synonymous by predicted "
        "count = %.3f (0.5 is chance); the in vitro scores do not encode protein "
        "consequence, so the model is applied to missense variants only",
        scope_auc,
    )

    for table, path in [
        (alleles, "allele_table.csv"),
        (controls, "consequence_controls.csv"),
        (specificity, "allele_specificity.csv"),
        (calib, "calibration.csv"),
        (gap, "screening_gap.csv"),
    ]:
        table.to_csv(RESULTS / path, index=False)
    logger.info("wrote 5 tables to %s", RESULTS)

    logger.info("\n=== calibration ===\n%s", calib.round(3).to_string(index=False))
    logger.info("\n=== screening gap ===\n%s", gap.round(3).to_string(index=False))
    logger.info(
        "\n=== allele specificity ===\n%s",
        specificity.round(4).to_string(index=False),
    )

    report = [
        "# Descriptive report",
        "",
        "## Clinically observed AR LBD alleles",
        alleles.to_markdown(index=False),
        "",
        "## Recurrence by protein consequence",
        controls.to_markdown(index=False),
        "",
        f"Fisher exact test, missense versus synonymous and nonsense: "
        f"p = {controls.attrs['fisher_p']:.3g}.",
        "",
        f"Model scope check: predicted counts separate missense from synonymous "
        f"SNVs with AUC = {scope_auc:.3f}. The in vitro scores do not encode "
        f"protein consequence, so the model is fitted and applied to missense "
        f"variants only.",
        "",
        "## Allele-level drug specificity",
        specificity.to_markdown(index=False),
        "",
        "## Calibration of the joint model",
        calib.to_markdown(index=False),
        "",
        "## Alleles unmeasurable because the screen's host line carries T878A",
        gap.to_markdown(index=False),
        "",
    ]
    (RESULTS / "descriptive_report.md").write_text("\n".join(report))
    logger.info("wrote %s", RESULTS / "descriptive_report.md")


if __name__ == "__main__":
    main()
