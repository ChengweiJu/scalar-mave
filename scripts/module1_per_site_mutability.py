"""Two different quantities both get called "mutation probability".

A COSMIC signature is a distribution over 96 channels: it says what share of a
tumour's substitutions fall in each channel. That share depends on how often the
corresponding trinucleotide occurs in the genome as well as on how mutable it
is. What a per-variant model needs is the second thing on its own - given this
particular site, with this particular context, how likely is this substitution -
and that is the channel's share divided by how many sites in the genome carry
that context.

The two agree on the ranking only if every context were equally common, and they
are not: ACG occurs 15.1 million times in the genome and ACA 117.9 million, an
eight-fold difference that the raw channel share folds into the score.

This refits the model under the per-site definition and reports what changes.

Output: results/per_site_mutability.csv
"""

from __future__ import annotations

import logging
from typing import Dict, List

import numpy as np
import pandas as pd
from scipy import stats

from model_utils import (
    COSMIC,
    PRIMARY_OUTCOME,
    PROSTATE_SIGNATURES,
    RESULTS,
    ROOT,
    TERMS_JOINT,
    at_risk_for,
    cross_validate,
    describe_fit,
    fit_binomial,
    load_modelled,
    standardise,
    test_mutation_supply_exponent,
)

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger(__name__)

GENOME = ROOT / "data/processed/grch38_trinucleotide_counts.tsv"


def context_share() -> pd.Series:
    """Genome frequency of each pyrimidine-centred trinucleotide."""
    genome = pd.read_csv(
        GENOME, sep="\t", header=None, names=["trinucleotide", "count", "share"]
    )
    return genome.set_index("trinucleotide")["share"]


def trinucleotide(channel: str) -> str:
    """A[C>T]G -> ACG."""
    return channel[0] + channel[2] + channel[6]


def rebuild(frame: pd.DataFrame, per_site: bool) -> pd.DataFrame:
    """Recompute mutation probability under one of the two definitions."""
    sbs = pd.read_csv(COSMIC, sep="\t").set_index("Type")
    mixed = sum(
        frame["channel"].map(sbs[s]) for s in PROSTATE_SIGNATURES
    ) / len(PROSTATE_SIGNATURES)
    if per_site:
        share = context_share()
        denominator = frame["channel"].map(lambda c: share[trinucleotide(c)])
        mixed = mixed / denominator
    rebuilt = frame.copy()
    rebuilt["log_mu"] = np.log10(mixed.astype(float))
    return standardise(rebuilt)


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    frame = load_modelled()
    at_risk = at_risk_for(PRIMARY_OUTCOME)

    share = context_share()
    logger.info(
        "context frequency spans %.1f-fold (%s %.4f to %s %.4f)",
        share.max() / share.min(),
        share.idxmin(), share.min(), share.idxmax(), share.max(),
    )

    rows: List[Dict[str, object]] = []
    scores = {}
    for label, per_site in (("channel share (primary)", False),
                            ("per-site mutability", True)):
        rebuilt = rebuild(frame, per_site)
        scores[label] = rebuilt["q_log_mu"].to_numpy()
        fit = fit_binomial(
            rebuilt, PRIMARY_OUTCOME, TERMS_JOINT, label, n_at_risk=at_risk
        )
        exponent = test_mutation_supply_exponent(rebuilt, n_at_risk=at_risk)
        row: Dict[str, object] = {
            "definition": label,
            "aic": fit.aic,
            "coefficients": describe_fit(fit),
            "exponent": exponent["beta_ln_mu"],
            "exponent_lo": exponent["ci_lo"],
            "exponent_hi": exponent["ci_hi"],
            "exponent_p_vs_one": exponent["p_vs_one"],
        }
        for term in TERMS_JOINT:
            row[f"{term}_beta"] = fit.params[term]
            row[f"{term}_lo"] = fit.conf_int[term][0]
            row[f"{term}_hi"] = fit.conf_int[term][1]
            row[f"{term}_p"] = fit.pvalues[term]
        row.update(
            cross_validate(rebuilt, PRIMARY_OUTCOME, TERMS_JOINT, n_at_risk=at_risk)
        )
        rows.append(row)

    agreement = stats.spearmanr(
        scores["channel share (primary)"], scores["per-site mutability"]
    )
    logger.info(
        "the two definitions rank the 1,940 variants at Spearman %.3f",
        agreement.statistic,
    )
    table = pd.DataFrame(rows)
    table["spearman_between_definitions"] = float(agreement.statistic)
    table.drop(columns=["coefficients"]).to_csv(
        RESULTS / "per_site_mutability.csv", index=False
    )
    for row in rows:
        logger.info("[%s] %s", row["definition"], row["coefficients"])
    logger.info(
        "\n%s",
        table[["definition", "q_log_mu_beta", "q_log_mu_lo", "q_log_mu_hi",
               "q_log_mu_p", "exponent", "cv_auc", "cv_spearman_observed"]]
        .round(4).to_string(index=False),
    )


if __name__ == "__main__":
    main()
