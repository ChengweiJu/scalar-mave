"""What does the experimental map buy over a model that costs nothing?

A saturation prime-editing screen is expensive. Mutation probability comes from
a published signature catalogue, a predicted pathogenicity score comes from a
public model, and a distance to the ligand comes from a crystal structure, all
free. If those three rank clinical recurrence as well as the screen does, the
screen is not earning its cost. Fitting both on identical rows and identical
cross-validation folds is the only way to answer that.

A caveat has to be stated rather than discovered in the numbers: a pathogenicity
predictor is trained to separate disease-associated variants from benign ones,
and in a ligand-binding domain nearly everything is disease-associated. It is
not built to say which variant keeps a working receptor while escaping a drug,
which is the quantity that matters here.

Output: results/computational_baseline.csv
"""

from __future__ import annotations

import logging
from typing import Dict, List

import numpy as np
import pandas as pd
from scipy import stats

from model_utils import (
    PRIMARY_OUTCOME,
    RESULTS,
    ROOT,
    TERMS_JOINT,
    at_risk_for,
    cross_validate,
    fit_binomial,
    load_modelled,
    rank_normal,
)

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger(__name__)

ALPHAMISSENSE = ROOT / "data/processed/ar_alphamissense_lbd.tsv"
STRUCTURE = ROOT / "data/processed/ar_lbd_structure.csv"

SPECIFICATIONS = {
    "mutation supply alone": ["q_log_mu"],
    "AlphaMissense alone": ["q_alphamissense"],
    "supply + AlphaMissense": ["q_log_mu", "q_alphamissense"],
    "supply + AlphaMissense + structure": [
        "q_log_mu", "q_alphamissense", "q_dist_ligand",
    ],
    "supply + experimental map": TERMS_JOINT,
    "everything": TERMS_JOINT + ["q_alphamissense", "q_dist_ligand"],
}


def assemble() -> pd.DataFrame:
    """Modelled variants that carry a score from every source."""
    frame = load_modelled()
    scores = pd.read_csv(ALPHAMISSENSE, sep="\t")
    scores["aa_change"] = (
        scores["aa_ref"].astype(str)
        + scores["aa_pos"].astype(str)
        + scores["aa_alt"].astype(str)
    )
    merged = frame.merge(
        scores[["aa_change", "am_pathogenicity", "am_class"]].drop_duplicates(
            "aa_change"
        ),
        on="aa_change",
        how="left",
    )
    structure = pd.read_csv(STRUCTURE)
    merged = merged.merge(
        structure[["codon", "dist_ligand"]].drop_duplicates("codon"),
        on="codon",
        how="left",
    )
    complete = merged.dropna(subset=["am_pathogenicity", "dist_ligand"]).copy()
    logger.info(
        "%d of %d modelled variants carry AlphaMissense and structure; "
        "%d observed, %d patient-variant observations",
        len(complete),
        len(merged),
        int((complete[PRIMARY_OUTCOME] > 0).sum()),
        int(complete[PRIMARY_OUTCOME].sum()),
    )
    complete["q_alphamissense"] = rank_normal(complete["am_pathogenicity"])
    # Nearer the ligand should raise the score, so the distance is negated.
    complete["q_dist_ligand"] = rank_normal(-complete["dist_ligand"])
    return complete


def describe_range(frame: pd.DataFrame) -> Dict[str, object]:
    """How much of a spread does the predictor actually have here?"""
    classes = frame["am_class"].value_counts()
    return {
        "specification": "AlphaMissense dynamic range in the AR LBD",
        "n_variants": len(frame),
        "pathogenic_fraction": float(
            classes.get("pathogenic", 0) / len(frame)
        ),
        "benign_fraction": float(classes.get("benign", 0) / len(frame)),
        "median_score": float(frame["am_pathogenicity"].median()),
        "iqr": float(
            frame["am_pathogenicity"].quantile(0.75)
            - frame["am_pathogenicity"].quantile(0.25)
        ),
        "spearman_vs_function": float(
            stats.spearmanr(
                frame["am_pathogenicity"], frame["function_score"]
            ).statistic
        ),
        "spearman_vs_drug": float(
            stats.spearmanr(frame["am_pathogenicity"], frame["enz_resid"]).statistic
        ),
    }


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    frame = assemble()
    at_risk = at_risk_for(PRIMARY_OUTCOME)

    rows: List[Dict[str, object]] = [describe_range(frame)]
    for name, terms in SPECIFICATIONS.items():
        fit = fit_binomial(frame, PRIMARY_OUTCOME, terms, name, n_at_risk=at_risk)
        row: Dict[str, object] = {
            "specification": name,
            "n_terms": len(terms),
            "n_variants": len(frame),
            "loglik": fit.loglik,
            "aic": fit.aic,
        }
        row.update(
            cross_validate(frame, PRIMARY_OUTCOME, terms, n_at_risk=at_risk)
        )
        for term in terms:
            row[f"{term}_beta"] = fit.params[term]
            row[f"{term}_p"] = fit.pvalues[term]
        rows.append(row)

    table = pd.DataFrame(rows)
    table.to_csv(RESULTS / "computational_baseline.csv", index=False)
    logger.info(
        "\n%s",
        table[
            ["specification", "n_terms", "cv_auc", "cv_spearman_observed",
             "cv_loglik", "aic"]
        ].round(4).to_string(index=False),
    )
    logger.info("\n%s", pd.DataFrame([rows[0]]).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
