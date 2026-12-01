"""Specificity, collinearity and robustness checks for the AR hotspot models.

Four questions are addressed:

1. Collinearity. The published in vitro function and resistance scores correlate
   strongly, because a variant depleted in the untreated arm shows apparent
   enrichment under drug. Diagnostics and the orthogonal reparameterisation used
   throughout are reported here.
2. Drug specificity. Does the enzalutamide advantage predict recurrence
   preferentially in enzalutamide-exposed patients rather than in patients
   exposed only to abiraterone?
3. Negative control. Bavdegalutamide is an investigational AR degrader that no
   patient in either cohort received. Its resistance score should not predict
   clinical recurrence better than the enzalutamide score does.
4. Robustness. Mutation-signature weights and the variant-calling threshold.

Outputs: results/collinearity.csv, variance_inflation.csv, drug_specificity.csv,
drug_interaction.csv, negative_control.csv, signature_sensitivity.csv,
ascertainment_sensitivity.csv
"""

from __future__ import annotations

import logging
import os
import subprocess
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import optimize, stats
from statsmodels.stats.outliers_influence import variance_inflation_factor

from model_utils import (
    COSMIC,
    PRIMARY_OUTCOME,
    PROSTATE_SIGNATURES,
    RESULTS,
    TERMS_JOINT,
    at_risk_for,
    channel,
    cross_validate,
    describe_fit,
    fit_binomial,
    load_modelled,
    rank_metrics,
    standardise,
)

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent.parent
VIRTANEN = ROOT / "data/external/virtanen2025/mmc2.xlsx"
HG38 = Path(os.environ.get("SCALAR_HG38_FASTA", "/helabdata/public/reference/genome/Homo_sapiens/hg38.fa"))


def collinearity_report(frame: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Pairwise correlations and variance inflation for the candidate predictors."""
    pairs = [
        ("function_score", "enz_score"),
        ("function_score", "bav_score"),
        ("enz_score", "bav_score"),
        ("log_mu", "function_score"),
        ("log_mu", "enz_score"),
        ("function_score", "enz_resid"),
        ("log_mu", "enz_resid"),
        ("q_function", "q_enz_resid"),
    ]
    correlations = pd.DataFrame(
        [
            {
                "variable_a": a,
                "variable_b": b,
                "pearson_r": float(stats.pearsonr(frame[a], frame[b]).statistic),
                "spearman_rho": float(stats.spearmanr(frame[a], frame[b]).statistic),
            }
            for a, b in pairs
        ]
    )

    vif_rows = []
    for label, terms in [
        ("raw scores", ["q_log_mu", "q_function", "q_enz"]),
        ("function-adjusted (primary)", TERMS_JOINT),
    ]:
        design = sm.add_constant(frame[terms].astype(float), has_constant="add")
        for index, term in enumerate(design.columns):
            if term == "const":
                continue
            vif_rows.append(
                {
                    "specification": label,
                    "term": term,
                    "vif": float(variance_inflation_factor(design.to_numpy(), index)),
                }
            )
    return correlations, pd.DataFrame(vif_rows)


def drug_specificity(frame: pd.DataFrame) -> pd.DataFrame:
    """Fit the joint model separately in each treatment-defined cohort."""
    rows = []
    for outcome, label in [
        (PRIMARY_OUTCOME, "enzalutamide or apalutamide exposed"),
        ("n_patients_abi_only", "abiraterone only"),
        ("n_patients_all", "all patients"),
    ]:
        fit = fit_binomial(frame, outcome, TERMS_JOINT, label)
        row: Dict[str, object] = {
            "cohort": label,
            "outcome": outcome,
            "patients_at_risk": fit.n_at_risk,
            "patient_variant_observations": int(frame[outcome].sum()),
            "n_snvs_observed": int((frame[outcome] > 0).sum()),
            "coefficients": describe_fit(fit),
        }
        for term in TERMS_JOINT:
            low, high = fit.conf_int[term]
            row[f"{term}_beta"] = fit.params[term]
            row[f"{term}_lo"] = low
            row[f"{term}_hi"] = high
            row[f"{term}_p"] = fit.pvalues[term]
        rows.append(row)
    return pd.DataFrame(rows)


def drug_interaction(frame: pd.DataFrame) -> pd.DataFrame:
    """Test whether the drug advantage acts more strongly under enzalutamide.

    The two treatment cohorts are stacked, each row carrying its own binomial
    denominator, and an interaction between cohort and each predictor is fitted.
    A positive interaction on the enzalutamide advantage term would mean the in
    vitro enzalutamide axis is specific to patients who received that drug class.
    """
    n_enz = at_risk_for(PRIMARY_OUTCOME)
    n_abi = at_risk_for("n_patients_abi_only")

    blocks = []
    for outcome, total, is_enz in [
        (PRIMARY_OUTCOME, n_enz, 1.0),
        ("n_patients_abi_only", n_abi, 0.0),
    ]:
        block = frame.copy()
        block["successes"] = np.minimum(block[outcome].astype(float), total)
        block["failures"] = total - block["successes"]
        block["is_enz"] = is_enz
        blocks.append(block)
    stacked = pd.concat(blocks, ignore_index=True)

    terms = list(TERMS_JOINT) + ["is_enz"]
    for term in TERMS_JOINT:
        name = f"{term}_x_enz"
        stacked[name] = stacked[term] * stacked["is_enz"]
        terms.append(name)

    endog = stacked[["successes", "failures"]].to_numpy(float)
    design = sm.add_constant(stacked[terms].astype(float), has_constant="add")
    glm = sm.GLM(endog, design, family=sm.families.Binomial())
    # Each variant contributes one row per cohort, and patients can contribute to
    # both cohorts, so a variant's two rows are dependent. Cluster by variant.
    robust = glm.fit(
        cov_type="cluster",
        cov_kwds={"groups": stacked["snv_id"].to_numpy(), "use_correction": True},
    )
    intervals = np.asarray(robust.conf_int())
    names = list(design.columns)
    rows = [
        {
            "term": name,
            "beta": float(np.asarray(robust.params)[i]),
            "ci_lo": float(intervals[i][0]),
            "ci_hi": float(intervals[i][1]),
            "p_value": float(np.asarray(robust.pvalues)[i]),
        }
        for i, name in enumerate(names)
    ]
    interaction = next(r for r in rows if r["term"] == "q_enz_resid_x_enz")
    logger.info(
        "enzalutamide-specific drug effect: beta=%+.3f [%+.3f,%+.3f] p=%.3g",
        interaction["beta"],
        interaction["ci_lo"],
        interaction["ci_hi"],
        interaction["p_value"],
    )
    return pd.DataFrame(rows)


def negative_control(frame: pd.DataFrame) -> pd.DataFrame:
    """Compare the enzalutamide and bavdegalutamide advantage terms."""
    specs = {
        "enzalutamide advantage (drug administered)": [
            "q_log_mu",
            "q_function",
            "q_enz_resid",
        ],
        "bavdegalutamide advantage (never administered)": [
            "q_log_mu",
            "q_function",
            "q_bav_resid",
        ],
        "both drug axes": [
            "q_log_mu",
            "q_function",
            "q_enz_resid",
            "q_bav_resid",
        ],
    }
    rows = []
    for label, terms in specs.items():
        fit = fit_binomial(frame, PRIMARY_OUTCOME, terms, label)
        row: Dict[str, object] = {
            "specification": label,
            "terms": ",".join(terms),
            "loglik": fit.loglik,
            "aic": fit.aic,
            "coefficients": describe_fit(fit),
        }
        row.update(cross_validate(frame, PRIMARY_OUTCOME, terms))
        row.update(rank_metrics(frame, fit, terms, PRIMARY_OUTCOME))
        rows.append(row)
        logger.info("%-48s %s", label, describe_fit(fit))
    return pd.DataFrame(rows)


def trinucleotide_contexts(loci: pd.DataFrame) -> List[str]:
    """Fetch the reference trinucleotide context for each chrom/position row."""
    regions = [
        f"{row.Chrom}:{int(row.Position) - 1}-{int(row.Position) + 1}"
        for row in loci.itertuples()
    ]
    contexts: List[str] = []
    chunk = 4000
    for start in range(0, len(regions), chunk):
        result = subprocess.run(
            ["samtools", "faidx", str(HG38), *regions[start : start + chunk]],
            capture_output=True,
            text=True,
            check=True,
        )
        current: List[str] = []
        for line in result.stdout.split("\n"):
            if line.startswith(">"):
                if current:
                    contexts.append("".join(current).upper())
                current = []
            elif line:
                current.append(line)
        if current:
            contexts.append("".join(current).upper())
    return contexts


def fit_cohort_signature_weights() -> Optional[Dict[str, float]]:
    """Fit prostate signature weights to the cohort's own non-AR substitutions."""
    calls = pd.read_excel(VIRTANEN, sheet_name="S3 - Mutations")
    single = calls[
        (calls["Gene"] != "AR")
        & (calls["Ref allele"].str.len() == 1)
        & (calls["Mut allele"].str.len() == 1)
    ].copy()
    single = single.drop_duplicates(subset=["Chrom", "Position", "Mut allele"])
    contexts = trinucleotide_contexts(single[["Chrom", "Position"]])
    if len(contexts) != len(single):
        logger.warning("context fetch mismatch; skipping cohort signature fit")
        return None
    single["channel"] = [
        channel(c, r, a)
        for c, r, a in zip(contexts, single["Ref allele"], single["Mut allele"])
    ]
    single = single[single["channel"].notna()]
    sbs = pd.read_csv(COSMIC, sep="\t").set_index("Type")
    spectrum = single["channel"].value_counts().reindex(sbs.index).fillna(0.0)
    weights, _ = optimize.nnls(
        sbs[PROSTATE_SIGNATURES].to_numpy(), spectrum.to_numpy(float)
    )
    if weights.sum() <= 0:
        return None
    weights = weights / weights.sum()
    logger.info(
        "cohort-fitted weights from %d substitutions: %s",
        len(single),
        {s: round(float(w), 3) for s, w in zip(PROSTATE_SIGNATURES, weights)},
    )
    return dict(zip(PROSTATE_SIGNATURES, weights))


def signature_sensitivity(frame: pd.DataFrame) -> pd.DataFrame:
    """Refit the joint model under alternative mutation-signature weightings."""
    sbs = pd.read_csv(COSMIC, sep="\t").set_index("Type")
    weight_sets: Dict[str, Dict[str, float]] = {
        "equal weights, prostate set (primary)": {
            s: 1 / len(PROSTATE_SIGNATURES) for s in PROSTATE_SIGNATURES
        }
    }
    for signature in PROSTATE_SIGNATURES:
        weight_sets[f"{signature} alone"] = {signature: 1.0}
    cohort = fit_cohort_signature_weights()
    if cohort:
        weight_sets["fitted to cohort spectrum"] = cohort

    rows = []
    for label, weights in weight_sets.items():
        variant = frame.copy()
        mixed = sum(w * variant["channel"].map(sbs[s]) for s, w in weights.items())
        variant["log_mu"] = np.log10(mixed)
        variant = standardise(variant)
        fit = fit_binomial(variant, PRIMARY_OUTCOME, TERMS_JOINT, label)
        row: Dict[str, object] = {
            "weights": label,
            "aic": fit.aic,
            "coefficients": describe_fit(fit),
        }
        for term in TERMS_JOINT:
            low, high = fit.conf_int[term]
            row[f"{term}_beta"] = fit.params[term]
            row[f"{term}_lo"] = low
            row[f"{term}_hi"] = high
            row[f"{term}_p"] = fit.pvalues[term]
        row.update(cross_validate(variant, PRIMARY_OUTCOME, TERMS_JOINT))
        rows.append(row)
    return pd.DataFrame(rows)


def ascertainment_sensitivity(frame: pd.DataFrame) -> pd.DataFrame:
    """Refit with and without the uniform variant-calling threshold."""
    rows = []
    for outcome, label in [
        (PRIMARY_OUTCOME, "uniform VAF floor, enzalutamide-exposed (primary)"),
        ("n_patients_all", "uniform VAF floor, all patients"),
        ("n_patients_raw", "published calls, no uniform floor, all patients"),
    ]:
        fit = fit_binomial(frame, outcome, TERMS_JOINT, label)
        row: Dict[str, object] = {
            "counting": label,
            "outcome": outcome,
            "patient_variant_observations": int(frame[outcome].sum()),
            "coefficients": describe_fit(fit),
        }
        row.update(rank_metrics(frame, fit, TERMS_JOINT, outcome))
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    frame = load_modelled()

    correlations, vif = collinearity_report(frame)
    logger.info("\n%s", correlations.to_string(index=False))
    logger.info("\n%s", vif.to_string(index=False))

    specificity = drug_specificity(frame)
    interaction = drug_interaction(frame)
    control = negative_control(frame)
    signatures = signature_sensitivity(frame)
    ascertainment = ascertainment_sensitivity(frame)

    for table, path in [
        (correlations, "collinearity.csv"),
        (vif, "variance_inflation.csv"),
        (specificity, "drug_specificity.csv"),
        (interaction, "drug_interaction.csv"),
        (control, "negative_control.csv"),
        (signatures, "signature_sensitivity.csv"),
        (ascertainment, "ascertainment_sensitivity.csv"),
    ]:
        table.to_csv(RESULTS / path, index=False)
    logger.info("wrote 7 tables to %s", RESULTS)

    report = [
        "# Specificity and robustness report",
        "",
        "## Predictor collinearity",
        correlations.to_markdown(index=False),
        "",
        vif.to_markdown(index=False),
        "",
        "## Joint model by treatment exposure",
        specificity[
            [
                "cohort",
                "patients_at_risk",
                "patient_variant_observations",
                "n_snvs_observed",
                "coefficients",
            ]
        ].to_markdown(index=False),
        "",
        "## Cohort-by-predictor interaction (enzalutamide vs abiraterone only)",
        interaction.to_markdown(index=False),
        "",
        "## Negative control: administered vs never-administered drug",
        control.drop(columns=["coefficients"]).to_markdown(index=False),
        "",
        control[["specification", "coefficients"]].to_markdown(index=False),
        "",
        "## Mutation-signature weight sensitivity",
        signatures.to_markdown(index=False),
        "",
        "## Variant-calling threshold sensitivity",
        ascertainment.to_markdown(index=False),
        "",
    ]
    (RESULTS / "specificity_report.md").write_text("\n".join(report))
    logger.info("wrote %s", RESULTS / "specificity_report.md")


if __name__ == "__main__":
    main()
