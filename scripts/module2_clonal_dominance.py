"""Turn three Discussion conjectures into measurements.

The manuscript localises a tumour-level process that sets how far the leading
alleles run, and names three candidates without testing any of them. All three
are testable from tables already in hand.

1. AR amplification. The discovery cohort records AR gene-body gain, upstream
   enhancer gain and AR copy number per sample. If amplification accompanies the
   dominant alleles preferentially, that is the amplifier. Copy number also
   multiplies mutation supply directly: two copies of the locus mutate twice as
   often as one.
2. Clonal dominance. Allele fraction divided by tumour-DNA fraction approximates
   the share of tumour cells carrying the allele. AR sits on the single male X,
   so for an unamplified locus that ratio is close to the cancer-cell fraction.
   If the dominant alleles are not merely more frequent across patients but
   occupy more of the tumour within a patient, sustained selection is amplifying
   them.
3. On-treatment emergence. The held-out trial has matched baseline and
   progression plasma from the same patients. An allele that appears only at
   progression was selected under drug; one present at both was already there.
   Comparing their in vitro drug advantage tests the selection term directly,
   without relying on a cross-cohort contrast.

Outputs: results/ar_amplification.csv, clonal_dominance.csv, emergence.csv
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats

from model_utils import HOTSPOTS, RESULTS, load_modelled

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent.parent
VIRTANEN = ROOT / "data/external/virtanen2025/mmc2.xlsx"
A031201 = ROOT / "data/external/a031201"
MIN_VAF_PCT, MIN_ALT_READS, MIN_CTDNA_PCT = 1.0, 8, 2.0


def load_discovery_calls() -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Discovery AR LBD calls passing the uniform floor, with sample annotation."""
    samples = pd.read_excel(VIRTANEN, sheet_name="S1 - Cohort", header=1)
    samples["patient"] = samples["Sample"].str.split("-").str[0]
    samples["ctdna_pct"] = pd.to_numeric(samples["ctDNA%"], errors="coerce")
    samples["ar_copy_number"] = pd.to_numeric(
        samples["AR gene copy number"], errors="coerce"
    )
    samples["ar_body_gain"] = samples["AR gene body gain"].eq("Yes")
    samples["ar_enhancer_gain"] = samples["AR upstream enhancer gain"].eq("Yes")
    samples["ar_any_gain"] = samples["ar_body_gain"] | samples["ar_enhancer_gain"]

    calls = pd.read_excel(VIRTANEN, sheet_name="S3 - Mutations")
    calls["vaf"] = calls["Mutant allele%"].str.extract(r"([\d.]+)%")[0].astype(float)
    calls["alt_reads"] = pd.to_numeric(
        calls["Mutant allele%"].str.extract(r"\((\d+)\s*/")[0], errors="coerce"
    )
    calls["patient"] = calls["Sample"].str.split("-").str[0]
    annotation = samples.set_index("Sample")
    for column in ["ctdna_pct", "ar_copy_number", "ar_any_gain", "ar_enhancer_gain"]:
        calls[column] = calls["Sample"].map(annotation[column])
    calls = calls[
        (calls["Gene"] == "AR")
        & (calls["vaf"] >= MIN_VAF_PCT)
        & (calls["alt_reads"] >= MIN_ALT_READS)
        & (calls["ctdna_pct"] >= MIN_CTDNA_PCT)
    ].copy()

    variants = load_modelled()
    lbd = variants[["position", "ref", "alt", "aa_change", "enz_resid", "function_score"]]
    calls = calls.merge(
        lbd,
        left_on=["Position", "Ref allele", "Mut allele"],
        right_on=["position", "ref", "alt"],
        how="inner",
    )
    calls["is_hotspot"] = calls["aa_change"].isin(HOTSPOTS)
    calls["ccf_proxy"] = calls["vaf"] / calls["ctdna_pct"]
    calls[
        [
            "Sample",
            "patient",
            "aa_change",
            "is_hotspot",
            "vaf",
            "ctdna_pct",
            "ccf_proxy",
            "ar_any_gain",
            "ar_copy_number",
            "enz_resid",
            "function_score",
        ]
    ].to_csv(RESULTS / "clonal_dominance_calls.csv", index=False)
    return calls, samples


def ar_amplification(calls: pd.DataFrame, samples: pd.DataFrame) -> pd.DataFrame:
    """Does AR amplification accompany the dominant alleles preferentially?"""
    rows: List[Dict[str, object]] = []
    informative = samples[samples["ctdna_pct"] >= MIN_CTDNA_PCT]
    background = float(informative["ar_any_gain"].mean())
    rows.append(
        {
            "comparison": "AR gain, all informative samples (background)",
            "group_a": "informative samples",
            "n_a": len(informative),
            "rate_a": background,
            "group_b": "",
            "n_b": np.nan,
            "rate_b": np.nan,
            "p_value": np.nan,
        }
    )

    hotspot = calls[calls["is_hotspot"]]
    other = calls[~calls["is_hotspot"]]
    table = [
        [int(hotspot["ar_any_gain"].sum()), int((~hotspot["ar_any_gain"]).sum())],
        [int(other["ar_any_gain"].sum()), int((~other["ar_any_gain"]).sum())],
    ]
    odds, p_value = stats.fisher_exact(table)
    rows.append(
        {
            "comparison": "AR gain, hotspot vs non-hotspot mutant samples",
            "group_a": "hotspot",
            "n_a": len(hotspot),
            "rate_a": float(hotspot["ar_any_gain"].mean()),
            "group_b": "non-hotspot",
            "n_b": len(other),
            "rate_b": float(other["ar_any_gain"].mean()),
            "p_value": float(p_value),
        }
    )

    mutant = set(calls["Sample"])
    with_mut = informative[informative["Sample"].isin(mutant)]
    without = informative[~informative["Sample"].isin(mutant)]
    odds, p_value = stats.fisher_exact(
        [
            [int(with_mut["ar_any_gain"].sum()), int((~with_mut["ar_any_gain"]).sum())],
            [int(without["ar_any_gain"].sum()), int((~without["ar_any_gain"]).sum())],
        ]
    )
    rows.append(
        {
            "comparison": "AR gain, AR-LBD-mutant vs non-mutant samples",
            "group_a": "mutant",
            "n_a": len(with_mut),
            "rate_a": float(with_mut["ar_any_gain"].mean()),
            "group_b": "non-mutant",
            "n_b": len(without),
            "rate_b": float(without["ar_any_gain"].mean()),
            "p_value": float(p_value),
        }
    )

    copy_hot = hotspot["ar_copy_number"].dropna()
    copy_other = other["ar_copy_number"].dropna()
    if len(copy_hot) > 2 and len(copy_other) > 2:
        statistic, p_value = stats.mannwhitneyu(
            copy_hot, copy_other, alternative="two-sided"
        )
        rows.append(
            {
                "comparison": "AR copy number, hotspot vs non-hotspot",
                "group_a": "hotspot",
                "n_a": len(copy_hot),
                "rate_a": float(copy_hot.median()),
                "group_b": "non-hotspot",
                "n_b": len(copy_other),
                "rate_b": float(copy_other.median()),
                "p_value": float(p_value),
            }
        )
    return pd.DataFrame(rows)


def clonal_dominance(calls: pd.DataFrame) -> pd.DataFrame:
    """Allele fraction relative to tumour fraction, as a cancer-cell-fraction proxy."""
    calls = calls.copy()
    calls["ccf_proxy"] = calls["vaf"] / calls["ctdna_pct"]
    # Amplification breaks the one-copy assumption, so report unamplified samples
    # separately rather than averaging the two regimes together.
    rows: List[Dict[str, object]] = []
    for label, subset in [
        ("all mutant samples", calls),
        ("AR-unamplified samples only", calls[~calls["ar_any_gain"].fillna(False)]),
    ]:
        hot = subset.loc[subset["is_hotspot"], "ccf_proxy"].dropna()
        other = subset.loc[~subset["is_hotspot"], "ccf_proxy"].dropna()
        if len(hot) < 3 or len(other) < 3:
            continue
        statistic, p_value = stats.mannwhitneyu(hot, other, alternative="two-sided")
        rows.append(
            {
                "stratum": label,
                "n_hotspot_calls": len(hot),
                "median_ccf_hotspot": float(hot.median()),
                "n_other_calls": len(other),
                "median_ccf_other": float(other.median()),
                "fold_difference": float(hot.median() / other.median()),
                "mannwhitney_p": float(p_value),
            }
        )
    table = pd.DataFrame(rows)

    per_allele = (
        calls.groupby("aa_change")
        .agg(
            n_calls=("ccf_proxy", "size"),
            median_ccf=("ccf_proxy", "median"),
            median_vaf=("vaf", "median"),
            is_hotspot=("is_hotspot", "max"),
            enz_resid=("enz_resid", "first"),
        )
        .sort_values("n_calls", ascending=False)
    )
    per_allele.to_csv(RESULTS / "clonal_dominance_per_allele.csv")
    return table


def emergence() -> Optional[pd.DataFrame]:
    """Are alleles that appear only at progression the ones with more advantage?"""
    pairs = pd.read_excel(A031201 / "ccr-25-2779_supplementary_data_s1_suppds1.xlsx", header=1)
    calls = pd.read_excel(A031201 / "ccr-25-2779_supplementary_data_s3_suppds3.xlsx", header=1)
    pairs = pairs.rename(columns=lambda c: c.strip())
    for column in pairs.columns:
        pairs[column] = pairs[column].astype(str).str.strip()

    baseline = dict(zip(pairs["Subject_Name"], pairs["Sample_name_baseline"]))
    progression = dict(zip(pairs["Subject_Name"], pairs["Sample_name_progression"]))

    ar = calls[calls["Hugo_Symbol"] == "AR"].copy()
    ar["aa_change"] = ar["HGVSp_Short"].str.replace("p.", "", regex=False)
    ar["sample_name"] = ar["sample_name"].astype(str).str.strip()
    ar["subject_name"] = ar["subject_name"].astype(str).str.strip()

    variants = load_modelled()
    scored = variants.drop_duplicates("aa_change").set_index("aa_change")
    rows: List[Dict[str, object]] = []
    for (subject, aa_change), group in ar.groupby(["subject_name", "aa_change"]):
        if subject not in baseline:
            continue
        seen = set(group["sample_name"])
        at_baseline = baseline[subject] in seen
        at_progression = progression[subject] in seen
        if not (at_baseline or at_progression):
            continue
        if at_baseline and at_progression:
            status = "shared"
        elif at_progression:
            status = "emergent"
        else:
            status = "baseline_only"
        rows.append(
            {
                "subject": subject,
                "aa_change": aa_change,
                "status": status,
                "enz_resid": float(scored["enz_resid"].get(aa_change, np.nan)),
                "function_score": float(scored["function_score"].get(aa_change, np.nan)),
                "modelled": aa_change in scored.index,
            }
        )
    if not rows:
        logger.warning("no matched baseline/progression AR calls found")
        return None
    events = pd.DataFrame(rows)
    events.to_csv(RESULTS / "emergence_events.csv", index=False)

    logger.info(
        "A031201 paired AR events: %s",
        events["status"].value_counts().to_dict(),
    )
    summary: List[Dict[str, object]] = []
    scored_events = events[events["modelled"] & events["enz_resid"].notna()]
    emergent = scored_events.loc[scored_events["status"] == "emergent", "enz_resid"]
    established = scored_events.loc[
        scored_events["status"].isin(["shared", "baseline_only"]), "enz_resid"
    ]
    if len(emergent) >= 3 and len(established) >= 3:
        statistic, p_value = stats.mannwhitneyu(
            emergent, established, alternative="two-sided"
        )
        summary.append(
            {
                "test": "drug advantage, emergent vs already present",
                "n_emergent": len(emergent),
                "median_emergent": float(emergent.median()),
                "n_established": len(established),
                "median_established": float(established.median()),
                "mannwhitney_p": float(p_value),
            }
        )
    else:
        summary.append(
            {
                "test": "drug advantage, emergent vs already present",
                "n_emergent": len(emergent),
                "median_emergent": float(emergent.median()) if len(emergent) else np.nan,
                "n_established": len(established),
                "median_established": float(established.median())
                if len(established)
                else np.nan,
                "mannwhitney_p": np.nan,
            }
        )
    return pd.DataFrame(summary)


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    calls, samples = load_discovery_calls()
    logger.info(
        "discovery: %d AR LBD calls passing the floor across %d patients",
        len(calls),
        calls["patient"].nunique(),
    )

    amplification = ar_amplification(calls, samples)
    amplification.to_csv(RESULTS / "ar_amplification.csv", index=False)
    logger.info("\n=== AR amplification ===\n%s", amplification.round(4).to_string(index=False))

    dominance = clonal_dominance(calls)
    dominance.to_csv(RESULTS / "clonal_dominance.csv", index=False)
    logger.info("\n=== clonal dominance ===\n%s", dominance.round(4).to_string(index=False))

    emerged = emergence()
    if emerged is not None:
        emerged.to_csv(RESULTS / "emergence.csv", index=False)
        logger.info("\n=== on-treatment emergence ===\n%s", emerged.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
