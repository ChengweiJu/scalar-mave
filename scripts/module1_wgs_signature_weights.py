"""Signature weights taken from whole genomes instead of fitted to this panel.

The weights used in the primary specification are equal across four signatures,
and the alternative reported alongside it is fitted by non-negative least
squares to 2,209 non-AR substitutions seen on a 233 kb capture panel. Neither
is an empirical measurement of what operates in this disease. Published whole
genomes are: metastatic prostate cancer from the Hartwig cohort, and primary
prostate adenocarcinoma from PCAWG, both with per-sample signature exposures in
the open. Those exposures fix the weights with no fitting at all, and refitting
under them asks whether any conclusion depended on the choice.

Two cautions carry into the reading. SBS5, SBS8 and SBS40 are a poorly
identified block - cohorts that agree on their total disagree on the split -
while SBS1 is stable at 12-15% across every cohort. And whole-genome exposures
are genome-wide, so they are applied here to per-variant probabilities computed
from signatures in genome space, which is the space they were measured in.

Output: results/empirical_weights.csv
"""

from __future__ import annotations

import logging
from typing import Dict, List

import numpy as np
import pandas as pd

from model_utils import (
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
)

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger(__name__)

RAW = ROOT / "data/external/wgs_signatures"
HMF = RAW / "hmf_prostate_sbs.tsv"
PCAWG = RAW / "pcawg_sbs_in_samples.csv"
PCAWG_TYPE = "Prost-AdenoCA"


def hartwig_weights() -> Dict[str, float]:
    """Burden-weighted exposures across 119 metastatic prostate genomes."""
    frame = pd.read_csv(HMF, sep="\t")
    frame = frame.drop_duplicates("sample")
    burden = frame["SBS_burden"].astype(float)
    weights = {}
    for signature in PROSTATE_SIGNATURES:
        if signature not in frame.columns:
            raise KeyError(f"{signature} absent from the Hartwig table")
        weights[signature] = float((frame[signature].astype(float) * burden).sum())
    logger.info("Hartwig metastatic prostate: %d genomes", len(frame))
    return weights


def pcawg_weights() -> Dict[str, float]:
    """Pooled mutation counts across 286 primary prostate genomes.

    The PCAWG attributions predate the v3.4 split of SBS40, so its SBS40 column
    stands in for SBS40a; the two are the same flat component before the split.
    """
    frame = pd.read_csv(PCAWG)
    frame = frame[frame["Cancer Types"] == PCAWG_TYPE]
    renamed = {"SBS40a": "SBS40"}
    weights = {}
    for signature in PROSTATE_SIGNATURES:
        column = renamed.get(signature, signature)
        weights[signature] = float(frame[column].astype(float).sum())
    logger.info("PCAWG %s: %d genomes", PCAWG_TYPE, len(frame))
    return weights


def refit(frame: pd.DataFrame, weights: Dict[str, float], label: str) -> Dict:
    """Recompute mutation probability under a weighting and refit the model."""
    total = sum(weights.values())
    share = {k: v / total for k, v in weights.items()}
    mixed = sum(
        share[s] * frame[f"mu_{s}"].astype(float) for s in PROSTATE_SIGNATURES
    )
    rebuilt = frame.copy()
    rebuilt["log_mu"] = np.log10(mixed)
    rebuilt = standardise(rebuilt)
    at_risk = at_risk_for(PRIMARY_OUTCOME)
    fit = fit_binomial(rebuilt, PRIMARY_OUTCOME, TERMS_JOINT, label, n_at_risk=at_risk)
    row: Dict[str, object] = {
        "weights": label,
        "aic": fit.aic,
        "coefficients": describe_fit(fit),
    }
    for signature in PROSTATE_SIGNATURES:
        row[f"w_{signature}"] = share[signature]
    for term in TERMS_JOINT:
        row[f"{term}_beta"] = fit.params[term]
        row[f"{term}_lo"] = fit.conf_int[term][0]
        row[f"{term}_hi"] = fit.conf_int[term][1]
        row[f"{term}_p"] = fit.pvalues[term]
    row.update(cross_validate(rebuilt, PRIMARY_OUTCOME, TERMS_JOINT, n_at_risk=at_risk))
    return row


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    frame = load_modelled()
    equal = {s: 1.0 for s in PROSTATE_SIGNATURES}
    rows: List[Dict] = [
        refit(frame, equal, "equal weights (primary)"),
        refit(
            frame, hartwig_weights(),
            "Hartwig metastatic prostate WGS, 119 genomes",
        ),
        refit(frame, pcawg_weights(), "PCAWG primary prostate WGS, 286 genomes"),
    ]
    table = pd.DataFrame(rows)
    table.to_csv(RESULTS / "empirical_weights.csv", index=False)
    logger.info(
        "\n%s",
        table[
            ["weights"]
            + [f"w_{s}" for s in PROSTATE_SIGNATURES]
            + ["q_log_mu_beta", "q_log_mu_lo", "q_log_mu_hi", "q_log_mu_p",
               "q_enz_resid_beta", "q_enz_resid_p", "cv_auc"]
        ].round(4).to_string(index=False),
    )


if __name__ == "__main__":
    main()
