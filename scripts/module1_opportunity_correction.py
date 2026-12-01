"""Correct fitted mutational-signature weights for the panel's sequence composition.

COSMIC signature probabilities are normalised to the trinucleotide composition of
the whole genome. The substitutions used to fit them here were observed on a
targeted, coding-only capture panel, whose composition is not the genome's: CpG
contexts are enriched 2.33-fold. SBS1 is almost entirely CpG C>T, so fitting
genome-normalised signatures directly to panel counts inflates SBS1 by roughly
that factor and deflates signatures loaded on A/T-rich contexts.

The fix is to fit in panel space and report in genome space. Each signature is
multiplied channel-wise by the panel-to-genome opportunity ratio and renormalised,
giving the spectrum that signature would produce *on this panel*. Weights fitted
against those are genome-space weights, and can be used directly with the
unadjusted signatures to compute the per-site probability for AR.

Outputs: results/opportunity_corrected_weights.csv,
         results/opportunity_corrected_model.csv
"""

from __future__ import annotations

import logging
import os
import subprocess
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from scipy import optimize

from model_utils import (
    COSMIC,
    PRIMARY_OUTCOME,
    PROSTATE_SIGNATURES,
    RESULTS,
    TERMS_JOINT,
    channel,
    cross_validate,
    describe_fit,
    fit_binomial,
    load_modelled,
    standardise,
)

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent.parent
VIRTANEN = ROOT / "data/external/virtanen2025/mmc2.xlsx"
PANEL_OPP = ROOT / "data/processed/panel_trinucleotide_opportunity.csv"
GENOME_OPP = ROOT / "data/processed/grch38_trinucleotide_counts.tsv"
HG38 = Path(os.environ.get("SCALAR_HG38_FASTA", "/helabdata/public/reference/genome/Homo_sapiens/hg38.fa"))


def opportunity_ratio(sbs_index: pd.Index) -> pd.Series:
    """Panel-to-genome opportunity ratio per 96-channel key, mean-normalised."""
    panel = pd.read_csv(PANEL_OPP).set_index("channel")
    genome = pd.read_csv(
        GENOME_OPP, sep="\t", header=None, names=["trinucleotide", "count", "fraction"]
    ).set_index("trinucleotide")
    tri = panel["trinucleotide"]
    panel_fraction = panel["panel_opportunity"] / panel["panel_opportunity"].sum()
    genome_fraction = tri.map(genome["count"]) / genome["count"].sum()
    ratio = (panel_fraction / genome_fraction).reindex(sbs_index)
    if ratio.isna().any():
        raise ValueError("opportunity ratio missing channels")
    return ratio / ratio.mean()


def observed_spectrum() -> pd.Series:
    """96-channel spectrum of the cohort's non-AR substitutions."""
    calls = pd.read_excel(VIRTANEN, sheet_name="S3 - Mutations")
    single = calls[
        (calls["Gene"] != "AR")
        & (calls["Ref allele"].str.len() == 1)
        & (calls["Mut allele"].str.len() == 1)
    ].drop_duplicates(subset=["Chrom", "Position", "Mut allele"]).copy()
    regions = [
        f"{row.Chrom}:{int(row.Position) - 1}-{int(row.Position) + 1}"
        for row in single.itertuples()
    ]
    contexts: List[str] = []
    for start in range(0, len(regions), 4000):
        result = subprocess.run(
            ["samtools", "faidx", str(HG38), *regions[start : start + 4000]],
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
    single["channel"] = [
        channel(c, r, a)
        for c, r, a in zip(contexts, single["Ref allele"], single["Mut allele"])
    ]
    single = single[single["channel"].notna()]
    logger.info("spectrum from %d non-AR substitutions", len(single))
    return single["channel"].value_counts()


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    sbs = pd.read_csv(COSMIC, sep="\t").set_index("Type")
    dictionary = sbs[PROSTATE_SIGNATURES]
    ratio = opportunity_ratio(dictionary.index)
    spectrum = observed_spectrum().reindex(dictionary.index).fillna(0.0)

    # Uncorrected fit: genome-normalised signatures against panel counts.
    naive, _ = optimize.nnls(dictionary.to_numpy(), spectrum.to_numpy(float))
    naive = naive / naive.sum()

    # Corrected fit: signatures expressed in panel space, renormalised.
    panel_space = dictionary.mul(ratio, axis=0)
    panel_space = panel_space / panel_space.sum()
    corrected, _ = optimize.nnls(panel_space.to_numpy(), spectrum.to_numpy(float))
    corrected = corrected / corrected.sum()

    weights = pd.DataFrame(
        {
            "signature": PROSTATE_SIGNATURES,
            "weight_uncorrected": naive,
            "weight_opportunity_corrected": corrected,
            "fold_change": np.divide(
                corrected, naive, out=np.full_like(corrected, np.nan), where=naive > 0
            ),
            "cpg_share_of_signature": [
                float(dictionary.loc[dictionary.index.str.contains(r"\[C>T\]G"), s].sum())
                for s in PROSTATE_SIGNATURES
            ],
        }
    )
    weights.to_csv(RESULTS / "opportunity_corrected_weights.csv", index=False)
    logger.info("\n%s", weights.round(4).to_string(index=False))

    # Does the corrected supply term behave better in the model?
    frame = load_modelled()
    rows: List[Dict[str, object]] = []
    weight_sets = {
        "equal weights (primary)": dict(
            zip(PROSTATE_SIGNATURES, np.ones(len(PROSTATE_SIGNATURES)) / len(PROSTATE_SIGNATURES))
        ),
        "fitted, uncorrected": dict(zip(PROSTATE_SIGNATURES, naive)),
        "fitted, opportunity-corrected": dict(zip(PROSTATE_SIGNATURES, corrected)),
    }
    for label, weight in weight_sets.items():
        variant = frame.copy()
        mixed = sum(w * variant["channel"].map(sbs[s]) for s, w in weight.items())
        variant["log_mu"] = np.log10(mixed)
        variant = standardise(variant)
        fit = fit_binomial(variant, PRIMARY_OUTCOME, TERMS_JOINT, label)
        row: Dict[str, object] = {
            "weights": label,
            "supply_beta": fit.params["q_log_mu"],
            "supply_p": fit.pvalues["q_log_mu"],
            "drug_beta": fit.params["q_enz_resid"],
            "drug_p": fit.pvalues["q_enz_resid"],
            "coefficients": describe_fit(fit),
        }
        row.update(cross_validate(variant, PRIMARY_OUTCOME, TERMS_JOINT))
        rows.append(row)
        logger.info("%-30s %s", label, describe_fit(fit))
    table = pd.DataFrame(rows)
    table.drop(columns=["coefficients"]).to_csv(
        RESULTS / "opportunity_corrected_model.csv", index=False
    )
    logger.info(
        "\n%s",
        table[["weights", "supply_beta", "supply_p", "cv_auc"]].round(4).to_string(index=False),
    )


if __name__ == "__main__":
    main()
