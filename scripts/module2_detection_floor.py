"""Two things the clonal-dominance result has to survive.

1. Left truncation. Every call must clear 1.0% variant allele fraction, so in a
   sample with low tumour content a subclonal allele is invisible while a
   dominant one is not: at 3% circulating tumour DNA an allele occupying 25% of
   the tumour reads at 0.74% and is lost, while one occupying 64% reads at 1.93%
   and is kept. That alone would manufacture both the higher detection rate and
   the higher apparent clonality of the leading alleles. The floor on the
   smallest detectable clone is 1.0 / ctDNA%, so restricting to high tumour
   content lowers that floor until it cannot bite: at 20% the floor is a clone
   occupying 5% of the tumour, at 40% it is 2.5%.

2. A comparison free of patient-level confounding. Patients differ in treatment
   history, disease burden and when they were sampled. Within one plasma sample
   carrying two or more alleles, all of that is held fixed by construction, so
   asking whether the allele with more in vitro drug advantage occupies more of
   the tumour is a paired test with no between-patient confounding left in it.
   Pairs drawn from the same sample are not independent, so significance comes
   from permuting the in vitro scores within each sample.

Output: results/detection_limit.csv, results/tournament.csv
"""

from __future__ import annotations

import itertools
import logging
from typing import Dict, List

import numpy as np
import pandas as pd
from scipy import stats

from model_utils import HOTSPOTS, RESULTS, ROOT, SEED

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger(__name__)

CALLS = RESULTS / "clonal_dominance_calls.csv"
CLINICAL = ROOT / "data/processed/ar_discovery_calls.csv"
MIN_VAF_PCT = 1.0
N_PERMUTATIONS = 20000


def detection_limit(calls: pd.DataFrame) -> pd.DataFrame:
    """Clonal dominance at tumour contents where the VAF floor cannot bite."""
    rows: List[Dict[str, object]] = []
    unamplified = calls[~calls["ar_any_gain"].fillna(False)].copy()
    unamplified["min_detectable_ccf"] = MIN_VAF_PCT / unamplified["ctdna_pct"]

    for label, threshold in [
        ("all informative samples", 0.0),
        ("ctDNA >= 10%", 10.0),
        ("ctDNA >= 20%", 20.0),
        ("ctDNA >= 30%", 30.0),
    ]:
        subset = unamplified[unamplified["ctdna_pct"] >= threshold]
        dominant = subset.loc[subset["is_hotspot"], "ccf_proxy"].dropna()
        other = subset.loc[~subset["is_hotspot"], "ccf_proxy"].dropna()
        if len(other) < 3 or len(dominant) < 3:
            continue
        test = stats.mannwhitneyu(dominant, other, alternative="two-sided")
        rows.append(
            {
                "stratum": label,
                "n_dominant": len(dominant),
                "n_other": len(other),
                "median_dominant": float(dominant.median()),
                "median_other": float(other.median()),
                "fold_difference": float(dominant.median() / other.median()),
                "p_value": float(test.pvalue),
                "worst_detectable_ccf": float(subset["min_detectable_ccf"].max()),
            }
        )

    # The truncation-proof comparison: keep only clones large enough that they
    # would have been detected in EVERY sample in the stratum, so the two groups
    # face an identical detection floor.
    high = unamplified[unamplified["ctdna_pct"] >= 20.0]
    floor = float(high["min_detectable_ccf"].max())
    above = high[high["ccf_proxy"] >= floor]
    dominant = above.loc[above["is_hotspot"], "ccf_proxy"].dropna()
    other = above.loc[~above["is_hotspot"], "ccf_proxy"].dropna()
    test = stats.mannwhitneyu(dominant, other, alternative="two-sided")
    rows.append(
        {
            "stratum": f"ctDNA >= 20% and CCF >= {floor:.3f} (uniform detection)",
            "n_dominant": len(dominant),
            "n_other": len(other),
            "median_dominant": float(dominant.median()),
            "median_other": float(other.median()),
            "fold_difference": float(dominant.median() / other.median()),
            "p_value": float(test.pvalue),
            "worst_detectable_ccf": floor,
        }
    )
    return pd.DataFrame(rows)


def concentration_by_burden() -> pd.DataFrame:
    """Does the top-three share survive when low-burden samples are dropped?"""
    calls = pd.read_csv(CLINICAL)
    calls = calls[calls["passes_uniform"] & calls["prior_enz_class"]]
    rows: List[Dict[str, object]] = []
    for label, threshold in [
        ("all informative samples", 0.0),
        ("ctDNA >= 10%", 10.0),
        ("ctDNA >= 20%", 20.0),
        ("ctDNA >= 30%", 30.0),
    ]:
        subset = calls[calls["ctdna_pct"] >= threshold]
        per_allele = subset.groupby("aa_change")["patient"].nunique()
        if per_allele.empty:
            continue
        total = int(per_allele.sum())
        top3 = int(per_allele.sort_values(ascending=False).head(3).sum())
        hotspot_patients = int(
            per_allele.reindex(list(HOTSPOTS)).fillna(0).sum()
        )
        rows.append(
            {
                "stratum": label,
                "patients_with_calls": int(subset["patient"].nunique()),
                "distinct_alleles": int(per_allele.size),
                "patient_allele_pairs": total,
                "top3_share": top3 / total,
                "named_hotspot_share": hotspot_patients / total,
            }
        )
    return pd.DataFrame(rows)


def tournament(calls: pd.DataFrame) -> pd.DataFrame:
    """Within one sample, does the allele with more drug advantage dominate?"""
    frame = calls.dropna(subset=["vaf", "enz_resid", "function_score"]).copy()
    # One row per sample and residue change; a residue reached by two different
    # substitutions is one clone's worth of evidence, not two.
    frame = (
        frame.sort_values("vaf", ascending=False)
        .drop_duplicates(["Sample", "aa_change"])
        .copy()
    )
    sizes = frame.groupby("Sample")["aa_change"].transform("size")
    frame = frame[sizes >= 2]
    logger.info(
        "tournament: %d samples carrying >=2 alleles, %d calls, %d patients",
        frame["Sample"].nunique(),
        len(frame),
        frame["patient"].nunique(),
    )

    rng = np.random.default_rng(SEED)
    rows: List[Dict[str, object]] = []
    for score in ("enz_resid", "function_score"):
        pairs = 0
        concordant = 0
        groups = []
        for _, group in frame.groupby("Sample"):
            vaf = group["vaf"].to_numpy(float)
            value = group[score].to_numpy(float)
            groups.append((vaf, value))
            for i, j in itertools.combinations(range(len(group)), 2):
                if value[i] == value[j] or vaf[i] == vaf[j]:
                    continue
                pairs += 1
                concordant += int((value[i] > value[j]) == (vaf[i] > vaf[j]))

        def statistic(shuffled: bool) -> float:
            hits = 0
            total = 0
            for vaf, value in groups:
                order = rng.permutation(len(value)) if shuffled else np.arange(len(value))
                permuted = value[order]
                for i, j in itertools.combinations(range(len(value)), 2):
                    if permuted[i] == permuted[j] or vaf[i] == vaf[j]:
                        continue
                    total += 1
                    hits += int((permuted[i] > permuted[j]) == (vaf[i] > vaf[j]))
            return hits / total if total else np.nan

        null = np.array([statistic(True) for _ in range(N_PERMUTATIONS)])
        observed = concordant / pairs
        # One-sided: the hypothesis is that advantage predicts dominance.
        p_value = float((np.sum(null >= observed) + 1) / (len(null) + 1))
        rows.append(
            {
                "score": score,
                "n_samples": int(frame["Sample"].nunique()),
                "n_patients": int(frame["patient"].nunique()),
                "n_pairs": pairs,
                "concordant": concordant,
                "concordance": observed,
                "null_mean": float(null.mean()),
                "null_sd": float(null.std(ddof=1)),
                "p_permutation": p_value,
                "n_permutations": N_PERMUTATIONS,
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    calls = pd.read_csv(CALLS)

    limits = detection_limit(calls)
    burden = concentration_by_burden()
    combined = pd.concat(
        [limits.assign(analysis="clonal dominance"),
         burden.assign(analysis="concentration")],
        ignore_index=True,
    )
    combined.to_csv(RESULTS / "detection_limit.csv", index=False)
    logger.info("\n%s", limits.round(4).to_string(index=False))
    logger.info("\n%s", burden.round(4).to_string(index=False))

    contest = tournament(calls)
    contest.to_csv(RESULTS / "tournament.csv", index=False)
    logger.info("\n%s", contest.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
