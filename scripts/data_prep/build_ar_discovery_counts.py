"""Count independent patients carrying each AR LBD SNV in two clinical cohorts.

Discovery cohort: Virtanen et al. 2026 mCRPC cfDNA meta-cohort (1,995 patients).
Held-out cohort: Alliance A031201 paired baseline/progression cfDNA (Valentin
Lopez et al. 2026).

Two ascertainment problems are handled explicitly:

1. The discovery cohort called a predefined list of hotspot SNVs with relaxed
   thresholds (down to 0.5% VAF / 4 alt reads) while all other calls required
   ~1.0% VAF / 8 alt reads. Counting raw calls would therefore manufacture the
   very hotspot enrichment the study sets out to explain. A uniform floor of
   VAF >= 1.0% and >= 8 supporting reads is applied to every call.
2. A variant can only be seen in a sample carrying enough tumour DNA. The
   at-risk denominator is restricted to samples above a ctDNA fraction floor.

Output: data/processed/ar_discovery_counts.csv
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger(__name__)

import sys
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts'))
VIRTANEN = ROOT / "data/external/virtanen2025/mmc2.xlsx"
A031201_MUT = ROOT / "data/external/a031201/ccr-25-2779_supplementary_data_s3_suppds3.xlsx"
A031201_CFDNA = ROOT / "data/external/a031201/ccr-25-2779_supplementary_data_s2_suppds2.xlsx"
VARIANTS = ROOT / "data/processed/ar_lbd_variants.csv"
OUT = ROOT / "data/processed/ar_discovery_counts.csv"
OUT_COHORT = ROOT / "data/processed/ar_cohort_summary.csv"
OUT_CALLS = ROOT / "data/processed/ar_discovery_calls.csv"

MIN_VAF_PCT = 1.0
MIN_ALT_READS = 8
MIN_CTDNA_PCT = 2.0
EXPOSED = ("Yes", "Partial")


def parse_allele_fraction(text: str) -> Tuple[float, float, float]:
    """Parse the discovery cohort's '19.7% (136 / 689)' allele-fraction strings."""
    vaf = np.nan
    match = re.match(r"\s*([\d.]+)%", str(text))
    if match:
        vaf = float(match.group(1))
    alt, depth = np.nan, np.nan
    match = re.search(r"\((\d+)\s*/\s*(\d+)\)", str(text))
    if match:
        alt, depth = float(match.group(1)), float(match.group(2))
    return vaf, alt, depth


def load_discovery_samples() -> pd.DataFrame:
    """Load per-sample clinical annotation for the discovery meta-cohort."""
    samples = pd.read_excel(VIRTANEN, sheet_name="S1 - Cohort", header=1)
    samples["patient"] = samples["Sample"].str.split("-").str[0]
    samples["ctdna_pct"] = pd.to_numeric(samples["ctDNA%"], errors="coerce")
    samples["depth"] = pd.to_numeric(
        samples["Median sequencing depth"], errors="coerce"
    )
    for drug, column in [
        ("enzalutamide", "Enzalutamide"),
        ("abiraterone", "Abiraterone"),
        ("apalutamide", "Apalutamide"),
        ("darolutamide", "Darolutamide"),
        ("bicalutamide", "Bicalutamide"),
        ("unspec_arpi", "Unspec ARPI"),
    ]:
        samples[f"prior_{drug}"] = samples[column].isin(EXPOSED)
    samples["prior_any_arpi"] = samples[
        [
            "prior_enzalutamide",
            "prior_abiraterone",
            "prior_apalutamide",
            "prior_darolutamide",
            "prior_unspec_arpi",
        ]
    ].any(axis=1)
    # Enzalutamide and apalutamide share the same binding mode; darolutamide and
    # abiraterone do not. "Abiraterone-only" is the drug-specificity contrast.
    samples["prior_enz_class"] = samples[
        ["prior_enzalutamide", "prior_apalutamide"]
    ].any(axis=1)
    samples["prior_abi_only"] = samples["prior_abiraterone"] & ~samples[
        "prior_enz_class"
    ]
    # Abiraterone is given with prednisone, enzalutamide and apalutamide are
    # not, so prior abiraterone is a proxy for glucocorticoid exposure and this
    # pair is the cleanest available steroid contrast.
    samples["prior_enz_no_steroid"] = samples["prior_enz_class"] & ~samples[
        "prior_abiraterone"
    ]
    samples["informative"] = samples["ctdna_pct"] >= MIN_CTDNA_PCT
    return samples


def load_discovery_calls(samples: pd.DataFrame) -> pd.DataFrame:
    """Load somatic AR calls, apply the uniform threshold, flag relaxed sites."""
    calls = pd.read_excel(VIRTANEN, sheet_name="S3 - Mutations")
    hotspots = pd.read_excel(VIRTANEN, sheet_name="S6 - Hotspot mutations")
    relaxed_keys = set(
        hotspots["Chrom"].astype(str)
        + ":"
        + hotspots["Position"].astype(str)
        + ":"
        + hotspots["Mutant allele"].astype(str)
    )
    parsed = calls["Mutant allele%"].map(parse_allele_fraction)
    calls[["vaf", "alt_reads", "call_depth"]] = pd.DataFrame(
        parsed.tolist(), index=calls.index
    )
    calls["key"] = (
        calls["Chrom"].astype(str)
        + ":"
        + calls["Position"].astype(str)
        + ":"
        + calls["Mut allele"].astype(str)
    )
    calls["relaxed_site"] = calls["key"].isin(relaxed_keys)
    calls["patient"] = calls["Sample"].str.split("-").str[0]

    annotation = samples.set_index("Sample")
    for column in [
        "prior_enz_class", "prior_abi_only", "prior_abiraterone",
        "prior_enz_no_steroid", "prior_any_arpi", "ctdna_pct",
    ]:
        calls[column] = calls["Sample"].map(annotation[column])

    n_before = len(calls)
    # The same ctDNA floor that defines the denominator must gate the numerator,
    # or a patient with no informative sample enters a rate's top line and not
    # its bottom line.
    calls["passes_uniform"] = (
        (calls["vaf"] >= MIN_VAF_PCT)
        & (calls["alt_reads"] >= MIN_ALT_READS)
        & (calls["ctdna_pct"] >= MIN_CTDNA_PCT)
    )
    logger.info(
        "discovery calls: %d total, %d pass the uniform floor (%d relaxed-site "
        "calls dropped)",
        n_before,
        int(calls["passes_uniform"].sum()),
        int((calls["relaxed_site"] & ~calls["passes_uniform"]).sum()),
    )
    return calls


def count_patients(
    calls: pd.DataFrame,
    variants: pd.DataFrame,
    mask: Optional[pd.Series],
    label: str,
    by: str = "snv_id",
) -> pd.Series:
    """Count distinct patients per SNV, or per amino-acid change.

    Counting per amino-acid change has to deduplicate at that level: summing
    per-SNV patient counts would double-count a patient who carries the same
    residue change through two different nucleotide substitutions.
    """
    subset = calls if mask is None else calls[mask]
    subset = subset[subset["Gene"] == "AR"]
    merged = subset.merge(
        variants[["position", "ref", "alt", "snv_id", "aa_change"]],
        left_on=["Position", "Ref allele", "Mut allele"],
        right_on=["position", "ref", "alt"],
        how="inner",
    )
    counts = merged.groupby(by)["patient"].nunique()
    logger.info(
        "%s: %d AR LBD calls, %d distinct %s, %d patient-%s pairs, "
        "%d distinct patients",
        label,
        len(merged),
        counts.size,
        by,
        int(counts.sum()),
        by,
        merged["patient"].nunique(),
    )
    return counts


def annotated_calls(calls: pd.DataFrame, variants: pd.DataFrame) -> pd.DataFrame:
    """Every AR LBD call joined to its variant, one row per sample and SNV.

    Downstream analyses that have to resample patients, or re-impose a tumour
    content floor, need the calls themselves rather than the counts derived
    from them; counts cannot be un-aggregated.
    """
    subset = calls[calls["Gene"] == "AR"]
    merged = subset.merge(
        variants[["position", "ref", "alt", "snv_id", "aa_change", "consequence"]],
        left_on=["Position", "Ref allele", "Mut allele"],
        right_on=["position", "ref", "alt"],
        how="inner",
    )
    columns = [
        "Sample", "patient", "snv_id", "aa_change", "consequence", "vaf",
        "alt_reads", "call_depth", "ctdna_pct", "prior_enz_class",
        "prior_abi_only", "prior_abiraterone", "prior_enz_no_steroid",
        "prior_any_arpi", "relaxed_site", "passes_uniform",
    ]
    return merged[columns].sort_values(["patient", "Sample", "snv_id"])


def load_heldout_counts(variants: pd.DataFrame) -> Tuple[pd.Series, Dict[str, int]]:
    """Count distinct A031201 subjects per AR LBD amino-acid change."""
    calls = pd.read_excel(A031201_MUT, header=1)
    cfdna = pd.read_excel(A031201_CFDNA, header=1)
    ar = calls[calls["Hugo_Symbol"] == "AR"].copy()
    ar["aa_change"] = ar["HGVSp_Short"].str.replace("p.", "", regex=False)
    lbd = set(variants.loc[variants["consequence"] == "missense", "aa_change"])
    ar = ar[ar["aa_change"].isin(lbd)]
    counts = ar.groupby("aa_change")["subject_name"].nunique()
    meta = {
        "subjects_total": int(cfdna["subject_name"].nunique()),
        "subjects_ctdna_pos": int(
            cfdna.loc[cfdna["ctDNA_status"] == "pos", "subject_name"].nunique()
        ),
        "patient_variant_pairs": int(counts.sum()),
    }
    logger.info("held-out cohort: %s, %d distinct SNAVs", meta, counts.size)
    return counts, meta


def main() -> None:
    variants = pd.read_csv(VARIANTS)
    variants["snv_id"] = (
        variants["position"].astype(str)
        + ":"
        + variants["ref"]
        + ">"
        + variants["alt"]
    )

    samples = load_discovery_samples()
    calls = load_discovery_calls(samples)

    passing = calls["passes_uniform"]
    variants["n_patients_all"] = variants["snv_id"].map(
        count_patients(calls, variants, passing, "all patients")
    )
    variants["n_patients_raw"] = variants["snv_id"].map(
        count_patients(calls, variants, None, "all patients, no VAF floor")
    )
    variants["n_patients_enz"] = variants["snv_id"].map(
        count_patients(
            calls, variants, passing & calls["prior_enz_class"], "enzalutamide-exposed"
        )
    )
    variants["n_patients_abi_only"] = variants["snv_id"].map(
        count_patients(
            calls, variants, passing & calls["prior_abi_only"], "abiraterone-only"
        )
    )
    # Amino-acid-level counts, deduplicated at that level rather than summed
    # from the per-SNV counts.
    for column, mask in [
        ("aa_patients_enz", passing & calls["prior_enz_class"]),
        ("aa_patients_abi_only", passing & calls["prior_abi_only"]),
        ("aa_patients_all", passing),
    ]:
        variants[column] = variants["aa_change"].map(
            count_patients(calls, variants, mask, f"{column} (per residue)", by="aa_change")
        )
    for column in [
        "n_patients_all",
        "n_patients_raw",
        "n_patients_enz",
        "n_patients_abi_only",
        "aa_patients_enz",
        "aa_patients_abi_only",
        "aa_patients_all",
    ]:
        variants[column] = variants[column].fillna(0).astype(int)

    relaxed_sites = set(
        calls.loc[calls["relaxed_site"], "key"].str.replace(
            r"^chrX:(\d+):(\w)$", r"\1:\2", regex=True
        )
    )
    variants["relaxed_site"] = (
        variants["position"].astype(str) + ":" + variants["alt"]
    ).isin(relaxed_sites)

    heldout, heldout_meta = load_heldout_counts(variants)
    variants["n_patients_heldout"] = (
        variants["aa_change"].map(heldout).fillna(0).astype(int)
    )
    # An amino-acid change reachable by several SNVs cannot be assigned to one of
    # them from protein-level calls; share the count by sequence-context weight.
    weights = variants.groupby("aa_change")["mu"].transform("sum")
    variants["heldout_weighted"] = np.where(
        variants["n_patients_heldout"] > 0,
        variants["n_patients_heldout"] * variants["mu"] / weights,
        0.0,
    )

    # Codon 878 is excluded from modelling: the screen's host line (LNCaP) carries
    # AR T878A, so no T878A measurement exists and the neighbouring SNVs were
    # scored in a different codon context.
    variants["codon878"] = variants["codon"] == 878
    variants["modelled"] = ~variants["codon878"] & variants["function_score"].notna()

    cohort = pd.DataFrame(
        [
            {
                "cohort": "discovery_all",
                "patients": samples["patient"].nunique(),
                "samples": len(samples),
                "patients_informative": samples.loc[
                    samples["informative"], "patient"
                ].nunique(),
            },
            {
                "cohort": "discovery_enz_class",
                "patients": samples.loc[
                    samples["prior_enz_class"], "patient"
                ].nunique(),
                "samples": int(samples["prior_enz_class"].sum()),
                "patients_informative": samples.loc[
                    samples["prior_enz_class"] & samples["informative"], "patient"
                ].nunique(),
            },
            {
                "cohort": "discovery_abi_only",
                "patients": samples.loc[samples["prior_abi_only"], "patient"].nunique(),
                "samples": int(samples["prior_abi_only"].sum()),
                "patients_informative": samples.loc[
                    samples["prior_abi_only"] & samples["informative"], "patient"
                ].nunique(),
            },
            {
                "cohort": "discovery_abiraterone_any",
                "patients": samples.loc[
                    samples["prior_abiraterone"], "patient"
                ].nunique(),
                "samples": int(samples["prior_abiraterone"].sum()),
                "patients_informative": samples.loc[
                    samples["prior_abiraterone"] & samples["informative"], "patient"
                ].nunique(),
            },
            {
                "cohort": "discovery_enz_no_steroid",
                "patients": samples.loc[
                    samples["prior_enz_no_steroid"], "patient"
                ].nunique(),
                "samples": int(samples["prior_enz_no_steroid"].sum()),
                "patients_informative": samples.loc[
                    samples["prior_enz_no_steroid"] & samples["informative"], "patient"
                ].nunique(),
            },
            {
                "cohort": "heldout_a031201",
                "patients": heldout_meta["subjects_total"],
                "samples": np.nan,
                "patients_informative": heldout_meta["subjects_ctdna_pos"],
            },
        ]
    )

    OUT.parent.mkdir(parents=True, exist_ok=True)
    variants.to_csv(OUT, index=False)
    cohort.to_csv(OUT_COHORT, index=False)
    calls_out = annotated_calls(calls, variants)
    calls_out.to_csv(OUT_CALLS, index=False)
    logger.info(
        "wrote %d annotated AR LBD calls (%d passing the uniform floor) to %s",
        len(calls_out),
        int(calls_out["passes_uniform"].sum()),
        OUT_CALLS,
    )
    logger.info("wrote %s and %s", OUT, OUT_COHORT)
    logger.info("\n%s", cohort.to_string(index=False))

    logger.info("modelled SNVs: %d of %d", int(variants["modelled"].sum()), len(variants))
    observed = variants[variants["n_patients_all"] > 0].sort_values(
        "n_patients_all", ascending=False
    )
    logger.info(
        "\n=== observed AR LBD SNVs (uniform floor) ===\n%s",
        observed[
            [
                "aa_change",
                "snv_id",
                "consequence",
                "n_patients_raw",
                "n_patients_all",
                "n_patients_enz",
                "n_patients_abi_only",
                "n_patients_heldout",
                "relaxed_site",
                "function_score",
                "enz_score",
            ]
        ].to_string(index=False),
    )


def demo() -> None:
    """Self-check for allele-fraction parsing and threshold logic."""
    assert parse_allele_fraction("19.7% (136 / 689)") == (19.7, 136.0, 689.0)
    assert parse_allele_fraction("0.5% (4 / 800)") == (0.5, 4.0, 800.0)
    vaf, alt, _ = parse_allele_fraction("1.0% (8 / 800)")
    assert (vaf >= MIN_VAF_PCT) and (alt >= MIN_ALT_READS)
    vaf, alt, _ = parse_allele_fraction("0.9% (7 / 800)")
    assert not ((vaf >= MIN_VAF_PCT) and (alt >= MIN_ALT_READS))
    nan_row = parse_allele_fraction("not available")
    assert all(np.isnan(x) for x in nan_row)
    print("demo ok")


if __name__ == "__main__":
    import sys

    if "--demo" in sys.argv:
        demo()
    else:
        main()
