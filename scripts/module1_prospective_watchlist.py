"""Rank AR alleles the model expects but that no patient has yet been seen to carry.

These are the study's falsifiable predictions: substitutions scoring highly on all
three quantities that are absent from both clinical cohorts.

Output: results/prospective_predictions.csv
"""

from __future__ import annotations

import logging

import pandas as pd

from model_utils import PRIMARY_OUTCOME, RESULTS, at_risk_for

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger(__name__)

COLUMNS = [
    "aa_change",
    "snv_id",
    "codon",
    "channel",
    "mu",
    "function_score",
    "function_class",
    "enz_score",
    "enz_class",
    "bav_class",
    "predicted_joint",
]


def main() -> None:
    predictions = pd.read_csv(RESULTS / "per_variant_predictions.csv")
    ranked = predictions.sort_values("predicted_joint", ascending=False).reset_index(
        drop=True
    )
    ever_seen = (ranked["n_patients_all"] > 0) | (ranked["n_patients_heldout"] > 0)
    base_rate = ever_seen.mean()
    for k in (5, 10, 25, 50):
        precision = ever_seen.head(k).mean()
        logger.info(
            "top %2d: precision %.2f (%.0f-fold over the %.4f base rate)",
            k,
            precision,
            precision / base_rate,
            base_rate,
        )

    unseen = ranked[~ever_seen].head(20).copy()
    unseen["predicted_per_1000_patients"] = (
        1000 * unseen["predicted_joint"] / at_risk_for(PRIMARY_OUTCOME)
    )
    target = RESULTS / "prospective_predictions.csv"
    unseen[COLUMNS + ["predicted_per_1000_patients"]].to_csv(target, index=False)
    logger.info("wrote %s", target)
    logger.info("\n%s", unseen[COLUMNS].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
