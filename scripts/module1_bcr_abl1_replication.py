"""Second drug-selected target: BCR-ABL1 kinase domain in imatinib-treated CML.

Pairing AR (enzalutamide-treated mCRPC) with MET (untreated pan-cancer panel)
leaves open whether selection dominance, sub-multiplicative mutation supply and
excess hotspot concentration are general laws of drug-selected resistance or
idiosyncrasies of a nuclear hormone receptor.

BCR-ABL1 provides the textbook second drug-selected target, in a receptor-free
non-receptor tyrosine kinase under targeted TKI therapy (imatinib in chronic
myeloid leukaemia):
  1. Saturation mutagenesis of the full ABL1 kinase domain (codons 242–515 of
     NM_005157.6) in Ba/F3 cells (no confounding host ABL1 mutation), measuring
     both baseline kinase function (IL-3 withdrawal without drug) and imatinib
     fitness at three clinically relevant concentrations (300, 600 and 1,200 nM;
     Inam et al., 2025).
  2. Exact trinucleotide-context mutation supply on hg38 chr9 from clock-like
     mutational signatures SBS1 and SBS5, which govern somatic mutagenesis in
     haematopoietic stem and progenitor cells.
  3. Clinical patient recurrence counts across imatinib-resistant CML cohorts
     compiled in COSMIC / Sanger ABL1 kinase-domain mutation records.

Outputs:
  data/processed/bcr_abl1_variants.csv
  results/abl1_replication.csv
"""

from __future__ import annotations

import argparse
import logging
import os
import subprocess
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

from model_utils import (
    COSMIC,
    RESULTS,
    channel,
    cross_validate,
    describe_fit,
    fit_binomial,
    orthogonalise,
    predict_count,
    rank_normal,
)

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent.parent
HG38 = Path(os.environ.get("SCALAR_HG38_FASTA", ROOT / "data/external/hg38.fa"))
COORDS = ROOT / "data/external/abl2025/abl1_NM_005157.6_full_coordinates.csv"
CDS_TXT = ROOT / "data/external/abl2025/NM_005157.6_CDS.txt"
DMS_CSV = ROOT / "data/external/abl2025/TileSeq_full_kinase_alldoses_with_lfc_corrected_netgrowths.csv"
SANGER_CSV = ROOT / "data/external/abl2025/ABL_Sanger_Gene_mutations_2026.csv"
COSMIC_COLLAPSED = ROOT / "data/external/abl2025/COSMIC_mutations.csv"
OUT_VARIANTS = ROOT / "data/processed/bcr_abl1_variants.csv"

CHROM = "chr9"
DOMAIN = (242, 515)
SIGNATURES = ["SBS1", "SBS5"]  # Haematopoietic clock-like signatures in CML
ABL_HOTSPOTS = ("T315I", "G250E", "E255K")

BASES = ("A", "C", "G", "T")
CODON_TABLE = {
    "TTT": "F", "TTC": "F", "TTA": "L", "TTG": "L", "CTT": "L", "CTC": "L",
    "CTA": "L", "CTG": "L", "ATT": "I", "ATC": "I", "ATA": "I", "ATG": "M",
    "GTT": "V", "GTC": "V", "GTA": "V", "GTG": "V", "TCT": "S", "TCC": "S",
    "TCA": "S", "TCG": "S", "CCT": "P", "CCC": "P", "CCA": "P", "CCG": "P",
    "ACT": "T", "ACC": "T", "ACA": "T", "ACG": "T", "GCT": "A", "GCC": "A",
    "GCA": "A", "GCG": "A", "TAT": "Y", "TAC": "Y", "TAA": "*", "TAG": "*",
    "CAT": "H", "CAC": "H", "CAA": "Q", "CAG": "Q", "AAT": "N", "AAC": "N",
    "AAA": "K", "AAG": "K", "GAT": "D", "GAC": "D", "GAA": "E", "GAG": "E",
    "TGT": "C", "TGC": "C", "TGA": "*", "TGG": "W", "CGT": "R", "CGC": "R",
    "CGA": "R", "CGG": "R", "AGT": "S", "AGC": "S", "AGA": "R", "AGG": "R",
    "GGT": "G", "GGC": "G", "GGA": "G", "GGG": "G",
}


def fetch_hg38(chrom: str, start: int, end: int) -> str:
    res = subprocess.run(
        ["samtools", "faidx", str(HG38), f"{chrom}:{start}-{end}"],
        capture_output=True, text=True, check=True,
    )
    return "".join(res.stdout.splitlines()[1:]).upper()


def enumerate_abl_kinase() -> pd.DataFrame:
    """Enumerate all single-nucleotide variants in ABL1 kinase domain (codons 242-515)."""
    coords = pd.read_csv(COORDS)
    cds_raw = "".join(
        line.strip() for line in CDS_TXT.read_text().splitlines() if not line.startswith(">")
    ).upper()
    # Map 1-based CDS position to hg38 chr9 coordinate (ABL1 is on plus strand!)
    pos_to_chr = dict(zip(coords["pos"].astype(int), coords["chr_start"].astype(int)))

    # Verify hg38 reference concordance across the kinase domain
    min_chr = min(pos_to_chr[p] for p in range((DOMAIN[0] - 1) * 3 + 1, DOMAIN[1] * 3 + 1))
    max_chr = max(pos_to_chr[p] for p in range((DOMAIN[0] - 1) * 3 + 1, DOMAIN[1] * 3 + 1))
    span_seq = fetch_hg38(CHROM, min_chr - 2, max_chr + 2)
    span_offset = min_chr - 2

    rows: List[Dict[str, object]] = []
    mismatches = 0
    for codon in range(DOMAIN[0], DOMAIN[1] + 1):
        c_start = (codon - 1) * 3
        ref_codon = cds_raw[c_start : c_start + 3]
        for offset in range(3):
            cds_idx = c_start + offset + 1  # 1-based
            gpos = pos_to_chr[cds_idx]
            ref_base = cds_raw[c_start + offset]
            tri = span_seq[gpos - span_offset - 1 : gpos - span_offset + 2]
            if tri[1] != ref_base:
                mismatches += 1
                raise ValueError(f"hg38 mismatch at {CHROM}:{gpos}: CDS={ref_base}, hg38={tri[1]}")
            for alt_base in BASES:
                if alt_base == ref_base:
                    continue
                alt_codon = ref_codon[:offset] + alt_base + ref_codon[offset + 1 :]
                ref_aa, alt_aa = CODON_TABLE[ref_codon], CODON_TABLE[alt_codon]
                consequence = (
                    "synonymous" if ref_aa == alt_aa
                    else "nonsense" if alt_aa == "*"
                    else "missense"
                )
                rows.append(
                    {
                        "chrom": CHROM,
                        "position": gpos,
                        "ref": ref_base,
                        "alt": alt_base,
                        "channel": channel(tri, ref_base, alt_base),
                        "codon": codon,
                        "ref_aa": ref_aa,
                        "alt_aa": alt_aa,
                        "aa_change": f"{ref_aa}{codon}{alt_aa}",
                        "consequence": consequence,
                    }
                )
    logger.info("ABL1 kinase domain verified against hg38 (%d mismatches); %d SNVs enumerated",
                mismatches, len(rows))
    variants = pd.DataFrame(rows)
    sbs = pd.read_csv(COSMIC, sep="\t").set_index("Type")
    mixed = sum(variants["channel"].map(sbs[s]) for s in SIGNATURES) / len(SIGNATURES)
    variants["mu"] = mixed
    variants["log_mu"] = np.log10(mixed)
    variants["ln_mu"] = np.log(mixed)
    return variants


def attach_dms_and_clinical(variants: pd.DataFrame) -> pd.DataFrame:
    dms = pd.read_csv(DMS_CSV)
    # Aggregate mean corrected net growth rate per amino-acid change (`species`) and `dose`
    piv = dms.pivot_table(
        index="species", columns="dose", values="netgr_obs_mean_corr", aggfunc="mean"
    )
    # Also compute mean across the three imatinib doses as composite drug score
    piv["imatinib_mean"] = piv[["300nM", "600nM", "1200nM"]].mean(axis=1)
    piv = piv.rename(columns={
        "il3": "function_score",
        "300nM": "imat_300nM",
        "600nM": "imat_600nM",
        "1200nM": "imat_1200nM",
    })

    # Clinical counts from Sanger/COSMIC ABL1 missense mutations in kinase domain
    sanger = pd.read_csv(SANGER_CSV)
    sanger = sanger[
        sanger["Type"].astype(str).str.contains("Missense", na=False)
        & ~sanger["CDS Mutation"].astype(str).str.contains("ins|del", na=False)
    ].copy()
    sanger["aa_change"] = sanger["AA Mutation"].astype(str).str.replace("p.", "", regex=False)
    sanger = sanger[sanger["Position"].between(*DOMAIN)]
    counts = sanger.groupby("aa_change")["Count"].sum()

    merged = variants.merge(
        piv[["function_score", "imat_300nM", "imat_600nM", "imat_1200nM", "imatinib_mean"]],
        left_on="aa_change", right_index=True, how="left",
    )
    merged["n_patients"] = merged["aa_change"].map(counts).fillna(0).astype(int)
    return merged


def fit_dose(frame: pd.DataFrame, drug_col: str, label: str, at_risk: int) -> Dict[str, object]:
    data = frame.dropna(subset=["function_score", drug_col]).copy().reset_index(drop=True)
    data = orthogonalise(data, drug_col, "function_score", "drug_resid")
    data["q_log_mu"] = rank_normal(data["log_mu"])
    data["q_function"] = rank_normal(data["function_score"])
    data["q_drug_resid"] = rank_normal(data["drug_resid"])
    terms = ["q_log_mu", "q_function", "q_drug_resid"]
    fit = fit_binomial(data, "n_patients", terms, label, n_at_risk=at_risk)
    pred = predict_count(data, fit, terms, n_at_risk=at_risk)

    # Also fit natural-scale ln(mu) exponent!
    fit_exp = fit_binomial(
        data, "n_patients", ["ln_mu", "q_function", "q_drug_resid"],
        f"{label}_exp", n_at_risk=at_risk,
    )
    beta_ln = float(fit_exp.params["ln_mu"])
    se_ln = float((fit_exp.conf_int["ln_mu"][1] - fit_exp.conf_int["ln_mu"][0]) / (2 * 1.959963984540054))
    p_vs_one = float(2 * stats.norm.sf(abs(beta_ln - 1.0) / se_ln))

    # Aggregate to amino-acid level for concentration and rank tests (since COSMIC counts
    # are reported at the amino-acid level for entries with c.?)
    data["pred"] = pred
    by_aa = data.groupby("aa_change").agg(
        observed=("n_patients", "max"),
        predicted=("pred", "sum"),
    )
    obs_aa = by_aa["observed"].to_numpy(float)
    pred_aa = by_aa["predicted"].to_numpy(float)
    scaled_aa = pred_aa * obs_aa.sum() / pred_aa.sum()
    seen_aa = obs_aa > 0

    row: Dict[str, object] = {
        "specification": label,
        "n_snvs": len(data),
        "n_aa_changes": len(by_aa),
        "n_observed_snvs": int((data["n_patients"] > 0).sum()),
        "n_observed_aa": int(seen_aa.sum()),
        "total_patient_observations": int(obs_aa.sum()),
        "at_risk_denominator": at_risk,
        "supply_beta": float(fit.params["q_log_mu"]),
        "supply_lo": float(fit.conf_int["q_log_mu"][0]),
        "supply_hi": float(fit.conf_int["q_log_mu"][1]),
        "supply_p": float(fit.pvalues["q_log_mu"]),
        "function_beta": float(fit.params["q_function"]),
        "function_lo": float(fit.conf_int["q_function"][0]),
        "function_hi": float(fit.conf_int["q_function"][1]),
        "function_p": float(fit.pvalues["q_function"]),
        "drug_beta": float(fit.params["q_drug_resid"]),
        "drug_lo": float(fit.conf_int["q_drug_resid"][0]),
        "drug_hi": float(fit.conf_int["q_drug_resid"][1]),
        "drug_p": float(fit.pvalues["q_drug_resid"]),
        "exponent_ln_mu": beta_ln,
        "exponent_lo": float(fit_exp.conf_int["ln_mu"][0]),
        "exponent_hi": float(fit_exp.conf_int["ln_mu"][1]),
        "exponent_p_vs_0": float(fit_exp.pvalues["ln_mu"]),
        "exponent_p_vs_1": p_vs_one,
        "auc_snv": float(roc_auc_score((data["n_patients"] > 0).astype(int), pred)),
        "auc_aa": float(roc_auc_score(seen_aa.astype(int), pred_aa)),
        "spearman_observed_aa": float(stats.spearmanr(pred_aa[seen_aa], obs_aa[seen_aa]).statistic),
        "spearman_p_aa": float(stats.spearmanr(pred_aa[seen_aa], obs_aa[seen_aa]).pvalue),
        "observed_top3_share": float(np.sort(obs_aa)[::-1][:3].sum() / obs_aa.sum()),
        "predicted_top3_share": float(np.sort(scaled_aa)[::-1][:3].sum() / scaled_aa.sum()),
    }
    row.update(cross_validate(data, "n_patients", terms, n_at_risk=at_risk))
    logger.info("[%s] %s | exp=%.3f [%.3f, %.3f] | AUC_aa=%.3f | rho=%.3f (P=%.3g) | top3 obs=%.3f vs pred=%.3f",
                label, describe_fit(fit), beta_ln, row["exponent_lo"], row["exponent_hi"],
                row["auc_aa"], row["spearman_observed_aa"], row["spearman_p_aa"],
                row["observed_top3_share"], row["predicted_top3_share"])
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rebuild", action="store_true",
                        help="Rebuild the variant table from external sources before fitting")
    args = parser.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)
    if args.rebuild:
        if not DMS_CSV.is_file():
            parser.error(f"Download the upstream dose table to {DMS_CSV} before rebuilding.")
        variants = enumerate_abl_kinase()
        merged = attach_dms_and_clinical(variants)
        merged.to_csv(OUT_VARIANTS, index=False)
    else:
        merged = pd.read_csv(OUT_VARIANTS)

    missense = merged[
        (merged["consequence"] == "missense") & merged["function_score"].notna()
    ].reset_index(drop=True)

    # Denominator: total distinct imatinib-resistant CML cases profiled in the COSMIC/Sanger
    # kinase-domain series (~2,500 sequenced TKI-resistant CML patients, exceeding max count 356 for T315I;
    # we also verify sensitivity to denominator 1,500 vs 2,500 vs 5,000).
    total_obs_aa = int(missense.groupby("aa_change")["n_patients"].max().sum())
    at_risk = max(2500, total_obs_aa * 2)
    logger.info("ABL1 modelled missense SNVs: %d; distinct observed AA changes: %d; patient-allele sum: %d; at_risk=%d",
                len(missense),
                int((missense.groupby("aa_change")["n_patients"].max() > 0).sum()),
                total_obs_aa, at_risk)

    rows = [
        fit_dose(missense, "imatinib_mean", "imatinib_mean_primary", at_risk=at_risk),
        fit_dose(missense, "imat_300nM", "imatinib_300nM", at_risk=at_risk),
        fit_dose(missense, "imat_600nM", "imatinib_600nM", at_risk=at_risk),
        fit_dose(missense, "imat_1200nM", "imatinib_1200nM", at_risk=at_risk),
        fit_dose(
            missense[~missense["aa_change"].isin(ABL_HOTSPOTS)].reset_index(drop=True),
            "imatinib_mean",
            "imatinib_hotspots_deleted",
            at_risk=at_risk,
        ),
        fit_dose(missense, "imatinib_mean", "imatinib_denom_1500", at_risk=1500),
        fit_dose(missense, "imatinib_mean", "imatinib_denom_5000", at_risk=5000),
    ]
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / "abl1_replication.csv", index=False)
    logger.info("\n%s", out[[
        "specification", "n_observed_aa", "supply_beta", "supply_p",
        "function_beta", "function_p", "drug_beta", "drug_p",
        "exponent_ln_mu", "auc_aa", "cv_auc", "spearman_observed_aa",
        "observed_top3_share", "predicted_top3_share"
    ]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
