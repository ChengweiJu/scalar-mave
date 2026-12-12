"""Does the three-quantity account hold for a second gene and a second drug class?

The AR result could be a fact about one receptor. MET offers the cleanest
available replication: a saturation scan of the kinase domain assayed in Ba/F3
cells, which express no endogenous receptor tyrosine kinase, against a vehicle
arm and eleven inhibitors in one experiment. That gives retained function and
drug advantage from the same scan, in a host with no confounding genotype -
precisely what the AR map could not supply at codon 878.

One difference from AR is informative rather than awkward. The AR cohort was
treated with the drug the in vitro axis measures; the MET cohort is a pan-cancer
panel series that is not selected for MET-inhibitor exposure. Mutation supply and
retained function should therefore still predict which variants appear, while the
drug term has no treatment to track. That makes the comparison a built-in control
on what the drug axis measures.

Numbering: the scan reports positions 1-287 of the kinase domain; MET residue
= position + 1058 in NM_000245.4, confirmed by matching the scan's
wild-type residues to the translated transcript.

Outputs: data/processed/met_kinase_variants.csv, results/met_replication.csv
"""

from __future__ import annotations

import json
import argparse
import logging
import os
import subprocess
import urllib.request
from pathlib import Path
from typing import Dict, List, Tuple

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
GTF = Path(os.environ.get("SCALAR_HG38_GTF", ROOT / "data/external/hg38.gtf"))
DMS = ROOT / "data/external/met2025/met_scores_filtered.tsv"
OUT = ROOT / "data/processed/met_kinase_variants.csv"

TRANSCRIPT = "NM_000245"
OFFSET = 1058  # scan position + OFFSET = MET residue
DOMAIN = (1059, 1345)
# Clock-like signatures, active in every tissue; the MET cohort is pan-cancer.
SIGNATURES = ["SBS1", "SBS5"]
PRIMARY_DRUG = "Crizo"
STUDY = "msk_impact_50k_2026"
MET_ENTREZ = 4233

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


def cds_exons() -> List[Tuple[str, int, int]]:
    """Coding exons of the canonical MET transcript, ascending."""
    command = (
        f"awk -F'\\t' '$3==\"CDS\"' {GTF} | grep 'transcript_id \"{TRANSCRIPT}' "
        "| awk -F'\\t' '{print $1,$4,$5}' | sort -k2,2n"
    )
    rows = subprocess.run(
        command, shell=True, capture_output=True, text=True, check=True
    ).stdout.strip().split("\n")
    return [(c, int(s), int(e)) for c, s, e in (r.split() for r in rows)]


def fetch(region: str) -> str:
    result = subprocess.run(
        ["samtools", "faidx", str(HG38), region],
        capture_output=True,
        text=True,
        check=True,
    )
    return "".join(result.stdout.split("\n")[1:]).upper()


def enumerate_domain() -> pd.DataFrame:
    """Every SNV in the MET kinase domain, with context and consequence."""
    exons = cds_exons()
    sequence = "".join(fetch(f"{c}:{s}-{e}") for c, s, e in exons)
    protein = "".join(
        CODON_TABLE.get(sequence[i : i + 3], "X") for i in range(0, len(sequence) - 2, 3)
    )
    logger.info("MET CDS %d bp, protein %d aa", len(sequence), len(protein))

    # Genomic coordinate per CDS index.
    coordinates: List[Tuple[str, int]] = []
    for chrom, start, end in exons:
        coordinates.extend((chrom, p) for p in range(start, end + 1))

    rows: List[Dict[str, object]] = []
    for codon in range(DOMAIN[0], DOMAIN[1] + 1):
        codon_start = (codon - 1) * 3
        ref_codon = sequence[codon_start : codon_start + 3]
        for offset in range(3):
            index = codon_start + offset
            chrom, position = coordinates[index]
            ref = sequence[index]
            context = fetch(f"{chrom}:{position - 1}-{position + 1}")
            if context[1] != ref:
                raise ValueError(f"context mismatch at {chrom}:{position}")
            for alt in BASES:
                if alt == ref:
                    continue
                alt_codon = ref_codon[:offset] + alt + ref_codon[offset + 1 :]
                ref_aa, alt_aa = CODON_TABLE[ref_codon], CODON_TABLE[alt_codon]
                consequence = (
                    "synonymous"
                    if ref_aa == alt_aa
                    else "nonsense"
                    if alt_aa == "*"
                    else "missense"
                )
                rows.append(
                    {
                        "chrom": chrom,
                        "position": position,
                        "ref": ref,
                        "alt": alt,
                        "channel": channel(context, ref, alt),
                        "codon": codon,
                        "scan_position": codon - OFFSET,
                        "ref_aa": ref_aa,
                        "alt_aa": alt_aa,
                        "aa_change": f"{ref_aa}{codon}{alt_aa}",
                        "consequence": consequence,
                    }
                )
    variants = pd.DataFrame(rows)
    sbs = pd.read_csv(COSMIC, sep="\t").set_index("Type")
    mixed = sum(variants["channel"].map(sbs[s]) for s in SIGNATURES) / len(SIGNATURES)
    variants["mu"] = mixed
    variants["log_mu"] = np.log10(mixed)
    return variants, protein


def attach_scan(variants: pd.DataFrame, protein: str) -> pd.DataFrame:
    """Join the vehicle and drug arms, verifying the numbering offset."""
    scan = pd.read_csv(DMS, sep="\t")
    wild_type = (
        scan[(scan["key"] == "DMSO") & (scan["type"] == "synonymous")]
        .drop_duplicates("position")
        .set_index("position")["mutation"]
    )
    mismatches = [
        p for p, aa in wild_type.items() if protein[p + OFFSET - 1] != aa
    ]
    if mismatches:
        raise ValueError(f"numbering offset wrong at scan positions {mismatches[:5]}")
    logger.info(
        "numbering verified: %d scan positions match the transcript at offset +%d",
        len(wild_type),
        OFFSET,
    )

    scan["aa_change"] = (
        scan["position"].add(OFFSET).astype(str).radd(
            scan["position"].map(lambda p: protein[p + OFFSET - 1])
        )
        + scan["mutation"]
    )
    wide = scan.pivot_table(
        index="aa_change", columns="key", values="mean", aggfunc="first"
    )
    wide = wide.rename(columns={"DMSO": "function_score"})
    merged = variants.merge(wide, on="aa_change", how="left")
    scored = merged["function_score"].notna()
    logger.info(
        "scan scores joined for %d of %d SNVs (%d of %d missense)",
        int(scored.sum()),
        len(merged),
        int((scored & (merged["consequence"] == "missense")).sum()),
        int((merged["consequence"] == "missense").sum()),
    )
    return merged


def clinical_counts() -> pd.DataFrame:
    """Distinct patients per MET kinase-domain amino-acid change."""
    url = (
        f"https://www.cbioportal.org/api/molecular-profiles/{STUDY}_mutations/"
        "mutations/fetch?projection=DETAILED"
    )
    body = json.dumps(
        {"entrezGeneIds": [MET_ENTREZ], "sampleListId": f"{STUDY}_all"}
    ).encode()
    request = urllib.request.Request(
        url, data=body, headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(request, timeout=300) as response:
        records = json.loads(response.read())
    frame = pd.DataFrame(records)
    logger.info("cBioPortal returned %d MET mutation records", len(frame))
    frame = frame[frame["mutationType"].eq("Missense_Mutation")]
    frame["aa_change"] = frame["proteinChange"].str.replace("p.", "", regex=False)
    parsed = frame["aa_change"].str.extract(r"^([A-Z])(\d+)([A-Z])$")
    frame = frame[parsed[1].notna()].copy()
    frame["codon"] = parsed.loc[frame.index, 1].astype(int)
    frame = frame[frame["codon"].between(*DOMAIN)]
    counts = frame.groupby("aa_change")["patientId"].nunique()
    patients = frame["patientId"].nunique()
    logger.info(
        "MET kinase domain: %d distinct patients, %d distinct missense changes",
        patients,
        counts.size,
    )
    return counts, patients


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rebuild", action="store_true",
                        help="Rebuild the variant table from external sources before fitting")
    args = parser.parse_args(argv)
    RESULTS.mkdir(parents=True, exist_ok=True)
    if args.rebuild:
        variants, protein = enumerate_domain()
        variants = attach_scan(variants, protein)
        counts, at_risk = clinical_counts()
        variants["n_patients"] = variants["aa_change"].map(counts).fillna(0).astype(int)
        variants.to_csv(OUT, index=False)
    else:
        # Distinct MET kinase-domain carriers in the bundled MSK-IMPACT cohort.
        variants = pd.read_csv(OUT)
        at_risk = 186

    frame = variants[
        (variants["consequence"] == "missense")
        & variants["function_score"].notna()
        & variants[PRIMARY_DRUG].notna()
    ].reset_index(drop=True)
    logger.info(
        "modelling %d MET missense SNVs; %d observed, %d patient-variant observations",
        len(frame),
        int((frame["n_patients"] > 0).sum()),
        int(frame["n_patients"].sum()),
    )

    rows: List[Dict[str, object]] = []
    for drug in ["Crizo", "Camp", "Tepo", "Savo", "Cabo", "Mere", "Glu", "Gle",
                 "NVP", "Tiv", "A458"]:
        if drug not in frame.columns or frame[drug].isna().all():
            continue
        data = frame.dropna(subset=[drug]).copy()
        data = orthogonalise(data, drug, "function_score", "drug_resid")
        data["q_log_mu"] = rank_normal(data["log_mu"])
        data["q_function"] = rank_normal(data["function_score"])
        data["q_drug_resid"] = rank_normal(data["drug_resid"])
        terms = ["q_log_mu", "q_function", "q_drug_resid"]
        fit = fit_binomial(data, "n_patients", terms, drug, n_at_risk=at_risk)
        predicted = predict_count(data, fit, terms, n_at_risk=at_risk)
        observed = data["n_patients"].to_numpy(float)
        scaled = predicted * observed.sum() / predicted.sum()
        seen = observed > 0
        row: Dict[str, object] = {
            "drug": drug,
            "n_snvs": len(data),
            "n_observed": int(seen.sum()),
            "n_patients": int(observed.sum()),
            "supply_beta": fit.params["q_log_mu"],
            "supply_lo": fit.conf_int["q_log_mu"][0],
            "supply_hi": fit.conf_int["q_log_mu"][1],
            "supply_p": fit.pvalues["q_log_mu"],
            "function_beta": fit.params["q_function"],
            "function_lo": fit.conf_int["q_function"][0],
            "function_hi": fit.conf_int["q_function"][1],
            "function_p": fit.pvalues["q_function"],
            "drug_beta": fit.params["q_drug_resid"],
            "drug_lo": fit.conf_int["q_drug_resid"][0],
            "drug_hi": fit.conf_int["q_drug_resid"][1],
            "drug_p": fit.pvalues["q_drug_resid"],
            "auc": float(roc_auc_score(seen.astype(int), predicted)),
            "spearman_observed": float(
                stats.spearmanr(predicted[seen], observed[seen]).statistic
            ),
            "observed_top3_share": float(
                np.sort(observed)[::-1][:3].sum() / observed.sum()
            ),
            "predicted_top3_share": float(
                np.sort(scaled)[::-1][:3].sum() / scaled.sum()
            ),
            "coefficients": describe_fit(fit),
        }
        row.update(cross_validate(data, "n_patients", terms, n_at_risk=at_risk))
        rows.append(row)
        if drug == PRIMARY_DRUG:
            logger.info("[%s] %s", drug, describe_fit(fit))

    table = pd.DataFrame(rows)
    table.drop(columns=["coefficients"]).to_csv(
        RESULTS / "met_replication.csv", index=False
    )
    logger.info(
        "\n%s",
        table[
            [
                "drug",
                "n_observed",
                "supply_p",
                "function_p",
                "drug_p",
                "auc",
                "cv_auc",
                "observed_top3_share",
                "predicted_top3_share",
            ]
        ].round(4).to_string(index=False),
    )


if __name__ == "__main__":
    main()
