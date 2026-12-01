"""Does the screening line's own mutation distort the map through physical contact?

The saturation map was made in LNCaP, which carries AR T878A, so every score in
it is really a T878A+X double mutant. If that background matters, it should
matter most for residues that physically touch position 878. Two predictions
follow, and the crystal structure tests both:

1. Variants the model ranks highly but that no patient carries should sit closer
   to residue 878 than variants of comparable rank that do recur, because their
   apparent resistance depends on the background the screen supplied.
2. H875Y, which the model under-predicts most severely, should be explained by
   structure rather than by its in vitro score. It is not a ligand-contact
   residue; it packs against 878 and against helix 12.

Structural features come from PDB 3L3X (1.55 A, dihydrotestosterone-bound, wild
type at 878), renumbered to the modern convention.

Outputs: results/structure_tests.csv, results/structure_model.csv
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
    PRIMARY_OUTCOME,
    RESULTS,
    TERMS_JOINT,
    cross_validate,
    describe_fit,
    fit_binomial,
    load_modelled,
    predict_count,
    rank_normal,
)

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent.parent
STRUCTURE = ROOT / "data/processed/ar_lbd_structure.csv"


def attach_structure(frame: pd.DataFrame) -> pd.DataFrame:
    """Join per-residue structural features onto the variant table."""
    structure = pd.read_csv(STRUCTURE)
    keep = ["codon", "dist_ligand", "dist_codon878", "dist_helix12"]
    if "rsa" in structure.columns:
        keep.append("rsa")
    merged = frame.merge(structure[keep], on="codon", how="left")
    covered = merged["dist_ligand"].notna()
    logger.info(
        "structure covers %d of %d modelled SNVs (%d codons)",
        int(covered.sum()),
        len(merged),
        structure["codon"].nunique(),
    )
    return merged


def false_positive_test(frame: pd.DataFrame) -> pd.DataFrame:
    """Are highly-ranked but never-observed variants closer to residue 878?"""
    frame = frame.copy()
    fit = fit_binomial(frame, PRIMARY_OUTCOME, TERMS_JOINT, "joint")
    frame["predicted"] = predict_count(frame, fit, TERMS_JOINT)
    frame["rank"] = frame["predicted"].rank(ascending=False)
    ever_seen = (frame["n_patients_all"] > 0) | (frame["n_patients_heldout"] > 0)
    frame["ever_seen"] = ever_seen

    rows: List[Dict[str, object]] = []
    # The whole-domain contrast, which is what Figure 6c shows.
    whole = frame.dropna(subset=["dist_ligand"])
    unseen_all = whole.loc[~whole["ever_seen"], "dist_ligand"]
    seen_all = whole.loc[whole["ever_seen"], "dist_ligand"]
    statistic, p_value = stats.mannwhitneyu(
        unseen_all, seen_all, alternative="two-sided"
    )
    rows.append(
        {
            "comparison": "distance to ligand, all modelled variants",
            "n_unseen": len(unseen_all),
            "median_unseen": float(unseen_all.median()),
            "n_seen": len(seen_all),
            "median_seen": float(seen_all.median()),
            "mannwhitney_p": float(p_value),
        }
    )
    for top_n in (50, 100, 200):
        head = frame[frame["rank"] <= top_n].dropna(subset=["dist_codon878"])
        unseen = head.loc[~head["ever_seen"], "dist_codon878"]
        seen = head.loc[head["ever_seen"], "dist_codon878"]
        if len(unseen) < 3 or len(seen) < 3:
            continue
        statistic, p_value = stats.mannwhitneyu(
            unseen, seen, alternative="two-sided"
        )
        rows.append(
            {
                "comparison": f"distance to residue 878, top {top_n} ranked",
                "n_unseen": len(unseen),
                "median_unseen": float(unseen.median()),
                "n_seen": len(seen),
                "median_seen": float(seen.median()),
                "mannwhitney_p": float(p_value),
            }
        )

    # Same contrast for ligand distance, as a specificity check: a general
    # "buried residues score high" effect would show up here too.
    for top_n in (100,):
        head = frame[frame["rank"] <= top_n].dropna(subset=["dist_ligand"])
        unseen = head.loc[~head["ever_seen"], "dist_ligand"]
        seen = head.loc[head["ever_seen"], "dist_ligand"]
        if len(unseen) >= 3 and len(seen) >= 3:
            statistic, p_value = stats.mannwhitneyu(unseen, seen, alternative="two-sided")
            rows.append(
                {
                    "comparison": f"distance to ligand, top {top_n} ranked",
                    "n_unseen": len(unseen),
                    "median_unseen": float(unseen.median()),
                    "n_seen": len(seen),
                    "median_seen": float(seen.median()),
                    "mannwhitney_p": float(p_value),
                }
            )
    return pd.DataFrame(rows)


def structural_model(frame: pd.DataFrame) -> pd.DataFrame:
    """Does adding structural context improve the model, and rescue H875Y?"""
    frame = frame.dropna(subset=["dist_ligand", "dist_codon878", "dist_helix12"]).copy()
    for source, target in [
        ("dist_ligand", "q_dist_ligand"),
        ("dist_codon878", "q_dist_878"),
        ("dist_helix12", "q_dist_h12"),
    ]:
        frame[target] = rank_normal(frame[source])

    specs = {
        "three quantities": list(TERMS_JOINT),
        "+ ligand distance": list(TERMS_JOINT) + ["q_dist_ligand"],
        "+ 878 distance": list(TERMS_JOINT) + ["q_dist_878"],
        "+ helix 12 distance": list(TERMS_JOINT) + ["q_dist_h12"],
        "+ all structural": list(TERMS_JOINT)
        + ["q_dist_ligand", "q_dist_878", "q_dist_h12"],
    }
    observed = frame[PRIMARY_OUTCOME].to_numpy(float)
    rows: List[Dict[str, object]] = []
    for label, terms in specs.items():
        fit = fit_binomial(frame, PRIMARY_OUTCOME, terms, label)
        predicted = predict_count(frame, fit, terms)
        scaled = predicted * observed.sum() / predicted.sum()
        row: Dict[str, object] = {
            "specification": label,
            "n_terms": len(terms),
            "auc": float(roc_auc_score((observed > 0).astype(int), predicted)),
            "coefficients": describe_fit(fit),
        }
        for allele in ("H875Y", "L702H"):
            mask = (frame["aa_change"] == allele).to_numpy()
            if mask.any():
                row[f"predicted_{allele}"] = float(scaled[mask].sum())
                row[f"observed_{allele}"] = float(observed[mask].sum())
        row.update(cross_validate(frame, PRIMARY_OUTCOME, terms))
        rows.append(row)
        logger.info("%-20s %s", label, describe_fit(fit))
    return pd.DataFrame(rows)


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    if not STRUCTURE.exists():
        logger.error("structure table missing: %s", STRUCTURE)
        return
    frame = attach_structure(load_modelled())

    # Where do the two badly-predicted alleles sit?
    for allele in ("H875Y", "L702H", "T878A", "F877L", "W742C"):
        row = frame[frame["aa_change"] == allele]
        if len(row):
            r = row.iloc[0]
            logger.info(
                "%-6s codon %3d  ligand %5.2f A  to-878 %5.2f A  helix12 %5.2f A",
                allele,
                int(r["codon"]),
                r["dist_ligand"],
                r["dist_codon878"],
                r["dist_helix12"],
            )

    tests = false_positive_test(frame)
    tests.to_csv(RESULTS / "structure_tests.csv", index=False)
    logger.info("\n=== epistasis proximity test ===\n%s", tests.round(4).to_string(index=False))

    model = structural_model(frame)
    model.drop(columns=["coefficients"]).to_csv(
        RESULTS / "structure_model.csv", index=False
    )
    logger.info(
        "\n=== structural augmentation ===\n%s",
        model[
            [
                "specification",
                "auc",
                "cv_auc",
                "predicted_H875Y",
                "observed_H875Y",
                "predicted_L702H",
                "observed_L702H",
            ]
        ].round(3).to_string(index=False),
    )


if __name__ == "__main__":
    main()
