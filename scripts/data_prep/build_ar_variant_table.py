"""Build the AR ligand-binding-domain SNV table.

Enumerates every single-nucleotide variant in AR CDS exons 4-8 (hg38), annotates
each with its trinucleotide context, a sequence-context mutation probability
derived from COSMIC SBS signatures, and the in vitro function / enzalutamide
resistance scores from the prime-editing variant map (Oh et al. 2026).

Output: data/processed/ar_lbd_variants.csv
"""

from __future__ import annotations

import logging
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger(__name__)

import sys
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts'))
HG38 = Path(os.environ.get("SCALAR_HG38_FASTA", "/helabdata/public/reference/genome/Homo_sapiens/hg38.fa"))
COSMIC = ROOT / "data/external/cosmic/COSMIC_v3.4_SBS_GRCh38.txt"
OH_XLSX = ROOT / "data/external/oh2026/41551_2026_1647_MOESM4_ESM.xlsx"
OUT = ROOT / "data/processed/ar_lbd_variants.csv"

# AR canonical transcript NM_000044.6, hg38, plus strand. 1-based inclusive.
AR_CDS_EXONS: List[Tuple[int, int]] = [
    (67545147, 67546762),  # exon 1
    (67643256, 67643407),  # exon 2
    (67686010, 67686126),  # exon 3
    (67711402, 67711689),  # exon 4  -- LBD starts
    (67717478, 67717622),  # exon 5
    (67721833, 67721963),  # exon 6
    (67722827, 67722984),  # exon 7
    (67723686, 67723838),  # exon 8
]
LBD_EXON_INDICES = [3, 4, 5, 6, 7]  # Oh et al. label these E4..E8
CHROM = "chrX"

# Signatures reported as ubiquitous in prostate adenocarcinoma. Equal weights are
# an explicit assumption; scripts/module1_discovery_models.py re-fits weights as a sensitivity
# analysis and also tests each signature alone.
PROSTATE_SIGNATURES = ["SBS1", "SBS5", "SBS8", "SBS40a"]

COMPLEMENT = {"A": "T", "C": "G", "G": "C", "T": "A"}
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


@dataclass(frozen=True)
class CdsPosition:
    """One coding base: its genomic locus and its place in the protein."""

    genomic: int
    cds_index: int  # 0-based index along the CDS
    codon: int  # 1-based amino-acid position
    codon_offset: int  # 0, 1 or 2
    exon_number: int  # 1-based CDS exon
    exon_offset: int  # 0-based offset from exon start (Oh et al. convention)


def fetch_sequence(chrom: str, start: int, end: int) -> str:
    """Return the uppercase reference sequence for a 1-based inclusive range."""
    region = f"{chrom}:{start}-{end}"
    result = subprocess.run(
        ["samtools", "faidx", str(HG38), region],
        capture_output=True,
        text=True,
        check=True,
    )
    return "".join(result.stdout.split("\n")[1:]).upper()


def build_cds_map() -> Tuple[str, List[CdsPosition]]:
    """Return the full AR CDS sequence and a per-base coordinate map."""
    positions: List[CdsPosition] = []
    pieces: List[str] = []
    cds_index = 0
    for exon_number, (start, end) in enumerate(AR_CDS_EXONS, start=1):
        pieces.append(fetch_sequence(CHROM, start, end))
        for exon_offset, genomic in enumerate(range(start, end + 1)):
            positions.append(
                CdsPosition(
                    genomic=genomic,
                    cds_index=cds_index,
                    codon=cds_index // 3 + 1,
                    codon_offset=cds_index % 3,
                    exon_number=exon_number,
                    exon_offset=exon_offset,
                )
            )
            cds_index += 1
    sequence = "".join(pieces)
    if len(sequence) % 3 != 0:
        raise ValueError(f"CDS length {len(sequence)} is not a multiple of 3")
    return sequence, positions


def translate(sequence: str) -> str:
    """Translate a CDS sequence to one-letter amino acids."""
    return "".join(
        CODON_TABLE.get(sequence[i : i + 3], "X") for i in range(0, len(sequence), 3)
    )


def load_sbs_probabilities() -> pd.DataFrame:
    """Load COSMIC SBS signatures, indexed by 96-channel key (e.g. A[C>T]G)."""
    table = pd.read_csv(COSMIC, sep="\t").set_index("Type")
    missing = [s for s in PROSTATE_SIGNATURES if s not in table.columns]
    if missing:
        raise ValueError(f"signatures absent from COSMIC file: {missing}")
    return table


def mutation_channel(context: str, ref: str, alt: str) -> str:
    """Return the pyrimidine-normalised 96-channel key for one substitution."""
    if ref not in ("C", "T"):
        context = "".join(COMPLEMENT[b] for b in reversed(context))
        ref, alt = COMPLEMENT[ref], COMPLEMENT[alt]
    return f"{context[0]}[{ref}>{alt}]{context[2]}"


def enumerate_lbd_snvs(
    sequence: str, positions: List[CdsPosition], protein: str
) -> pd.DataFrame:
    """Enumerate every SNV in the LBD coding exons with its protein consequence."""
    by_genomic = {p.genomic: p for p in positions}
    rows: List[Dict[str, object]] = []
    for exon_index in LBD_EXON_INDICES:
        start, end = AR_CDS_EXONS[exon_index]
        # Pad by one base so the trinucleotide context of terminal bases is real
        padded = fetch_sequence(CHROM, start - 1, end + 1)
        for genomic in range(start, end + 1):
            pos = by_genomic[genomic]
            ref = padded[genomic - (start - 1)]
            context = padded[genomic - start : genomic - start + 3]
            if context[1] != ref:
                raise ValueError(f"context mismatch at {genomic}")
            codon_start = pos.cds_index - pos.codon_offset
            ref_codon = sequence[codon_start : codon_start + 3]
            for alt in BASES:
                if alt == ref:
                    continue
                alt_codon = (
                    ref_codon[: pos.codon_offset]
                    + alt
                    + ref_codon[pos.codon_offset + 1 :]
                )
                ref_aa = CODON_TABLE[ref_codon]
                alt_aa = CODON_TABLE[alt_codon]
                if ref_aa != protein[pos.codon - 1]:
                    raise ValueError(f"protein mismatch at codon {pos.codon}")
                if ref_aa == alt_aa:
                    consequence = "synonymous"
                elif alt_aa == "*":
                    consequence = "nonsense"
                else:
                    consequence = "missense"
                rows.append(
                    {
                        "chrom": CHROM,
                        "position": genomic,
                        "ref": ref,
                        "alt": alt,
                        "context": context,
                        "channel": mutation_channel(context, ref, alt),
                        "exon": pos.exon_number,
                        "exon_offset": pos.exon_offset,
                        "codon": pos.codon,
                        "codon_offset": pos.codon_offset,
                        "ref_aa": ref_aa,
                        "alt_aa": alt_aa,
                        "aa_change": f"{ref_aa}{pos.codon}{alt_aa}",
                        "consequence": consequence,
                        "oh_id": f"AR_E{pos.exon_number}_{ref}{pos.exon_offset}{alt}",
                    }
                )
    return pd.DataFrame(rows)


def add_mutation_probability(variants: pd.DataFrame) -> pd.DataFrame:
    """Attach per-signature and mixed sequence-context mutation probabilities."""
    sbs = load_sbs_probabilities()
    for signature in PROSTATE_SIGNATURES:
        variants[f"mu_{signature}"] = variants["channel"].map(sbs[signature])
    weights = np.ones(len(PROSTATE_SIGNATURES)) / len(PROSTATE_SIGNATURES)
    mixed = sum(
        w * variants[f"mu_{s}"] for w, s in zip(weights, PROSTATE_SIGNATURES)
    )
    variants["mu"] = mixed
    variants["log_mu"] = np.log10(variants["mu"])
    if variants["mu"].isna().any():
        raise ValueError("unmapped mutation channel")
    return variants


def load_oh_scores() -> pd.DataFrame:
    """Load in vitro function and drug-resistance scores from the AR variant map."""
    function = pd.read_excel(OH_XLSX, sheet_name="Supplementary Table 2", header=1)
    resistance = pd.read_excel(OH_XLSX, sheet_name="Supplementary Table 3", header=1)
    function = function.rename(
        columns={
            "ID": "oh_id",
            "Function score": "function_score",
            "Functional classification": "function_class",
            "McGill Classification": "mcgill_class",
            "ClinVar Classification": "clinvar_class",
        }
    )
    resistance = resistance.rename(
        columns={
            "ID": "oh_id",
            "Enzalutamide_Resistance_Score": "enz_score",
            "Enzalutamide_Classification": "enz_class",
            "Bavdegalutamide_Resistance_Score": "bav_score",
            "Bavdegalutamide_Classification": "bav_class",
        }
    )
    keep_f = [
        "oh_id",
        "function_score",
        "function_class",
        "mcgill_class",
        "clinvar_class",
    ]
    keep_r = ["oh_id", "enz_score", "enz_class", "bav_score", "bav_class"]
    merged = function[keep_f].merge(resistance[keep_r], on="oh_id", how="outer")
    for column in ("function_score", "enz_score", "bav_score"):
        merged[column] = pd.to_numeric(merged[column], errors="coerce")
    # The map reports one resistant call as "Resistant"; harmonise the label.
    merged["enz_class"] = merged["enz_class"].replace({"Resistant": "Resistance"})
    return merged


def reference_concordance(variants: pd.DataFrame) -> pd.DataFrame:
    """Compare the variant map's own reference base with hg38 at every position.

    The screen was performed in a cell line, so any position where its wild-type
    base differs from the reference genome marks a variant the host already
    carries, and therefore an allele the map cannot measure.

    The comparison joins on exon and offset, never on the variant identifier:
    an identifier embeds the reference base, so a discordant position would
    simply fail to match and the discordance would go unseen.
    """
    published = pd.read_excel(OH_XLSX, sheet_name="Supplementary Table 2", header=1)
    parsed = published["ID"].str.extract(r"AR_E(\d+)_([ACGT])(\d+)([ACGT])$")
    parsed.columns = ["exon", "oh_wt_base", "exon_offset", "oh_alt_base"]
    published = pd.concat(
        [published[["ID", "AA_Change"]].rename(columns={"AA_Change": "oh_aa_change"}),
         parsed],
        axis=1,
    ).dropna(subset=["exon"])
    published["exon"] = published["exon"].astype(int)
    published["exon_offset"] = published["exon_offset"].astype(int)

    reference = variants.drop_duplicates(subset=["exon", "exon_offset"])[
        ["exon", "exon_offset", "ref", "codon"]
    ]
    per_position = published.drop_duplicates(
        subset=["exon", "exon_offset"]
    ).merge(reference, on=["exon", "exon_offset"], how="inner")
    discordant = per_position[per_position["oh_wt_base"] != per_position["ref"]]

    scored = variants.merge(
        published[["ID", "oh_aa_change"]].rename(columns={"ID": "oh_id"}),
        on="oh_id",
        how="inner",
    )
    logger.info(
        "reference concordance: %d of %d coding positions disagree with hg38 (%s)",
        len(discordant),
        len(per_position),
        ", ".join(f"codon {int(c)}" for c in sorted(discordant["codon"].unique()))
        or "none",
    )
    mislabelled = scored[
        scored["aa_change"].str.replace("*", "X", regex=False)
        != scored["oh_aa_change"].astype(str).str.replace("*", "X", regex=False)
    ]
    logger.info(
        "protein-label disagreements: %d of %d scored SNVs, at codon(s) %s",
        len(mislabelled),
        len(scored),
        ", ".join(str(int(c)) for c in sorted(mislabelled["codon"].unique())) or "none",
    )
    return pd.DataFrame(
        [
            {
                "quantity": "coding positions compared",
                "value": len(per_position),
            },
            {"quantity": "positions discordant with hg38", "value": len(discordant)},
            {"quantity": "scored SNVs compared", "value": len(scored)},
            {"quantity": "SNVs with discordant protein label", "value": len(mislabelled)},
            {
                "quantity": "codon of every discordance",
                "value": (
                    int(discordant["codon"].iloc[0]) if len(discordant) else -1
                ),
            },
        ]
    )


def main() -> None:
    sequence, positions = build_cds_map()
    protein = translate(sequence)
    logger.info("AR CDS %d bp, protein %d aa", len(sequence), len(protein))
    logger.info(
        "sanity: codon 702=%s 742=%s 875=%s 878=%s",
        protein[701],
        protein[741],
        protein[874],
        protein[877],
    )

    variants = enumerate_lbd_snvs(sequence, positions, protein)
    logger.info("enumerated %d LBD SNVs", len(variants))
    variants = add_mutation_probability(variants)

    scores = load_oh_scores()
    variants = variants.merge(scores, on="oh_id", how="left")
    matched = variants["function_score"].notna().sum()
    logger.info(
        "in vitro scores matched for %d/%d SNVs (%.1f%%)",
        matched,
        len(variants),
        100 * matched / len(variants),
    )

    concordance = reference_concordance(variants)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    variants.to_csv(OUT, index=False)
    concordance_path = ROOT / "results/reference_concordance.csv"
    concordance_path.parent.mkdir(parents=True, exist_ok=True)
    concordance.to_csv(concordance_path, index=False)
    logger.info("wrote %s and %s", OUT, concordance_path)

    by_consequence = variants.groupby("consequence").size().to_dict()
    logger.info("consequences: %s", by_consequence)
    checks = ["L702H", "W742C", "H875Y", "T878A", "F877L"]
    logger.info(
        "\n%s",
        variants[variants["aa_change"].isin(checks)][
            [
                "position",
                "ref",
                "alt",
                "aa_change",
                "oh_id",
                "channel",
                "mu",
                "function_score",
                "enz_score",
            ]
        ].to_string(index=False),
    )


def demo() -> None:
    """Self-check for the coordinate and channel logic."""
    sequence, positions = build_cds_map()
    protein = translate(sequence)
    assert len(protein) == 920, len(protein)
    assert protein[701] == "L", protein[701]
    assert protein[741] == "W", protein[741]
    assert protein[874] == "H", protein[874]
    assert protein[877] == "T", protein[877]
    # Oh et al. exon offsets must reproduce the published genomic positions.
    by_genomic = {p.genomic: p for p in positions}
    assert by_genomic[67711621].exon_number == 4
    assert by_genomic[67711621].exon_offset == 219
    assert by_genomic[67717530].exon_offset == 52
    assert by_genomic[67723701].exon_offset == 15
    # Channel normalisation collapses reverse-complement equivalents.
    assert mutation_channel("ACG", "C", "T") == "A[C>T]G"
    assert mutation_channel("CGT", "G", "A") == "A[C>T]G"
    print("demo ok")


if __name__ == "__main__":
    import sys

    if "--demo" in sys.argv:
        demo()
    else:
        main()
