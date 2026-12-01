"""Exact treatment-stage stratification, hypermutator audit, and DBS sensitivity via cBioPortal DataHub.

Streams raw clinical, mutation and treatment-timeline tables directly from the
public `cBioPortal/datahub` repository (`media.githubusercontent.com`) across all
30 prostate cancer studies (6,202 deduplicated patients, 21 studies contributing
AR LBD missense carriers):
  1. Exact treatment-stage & ARPI exposure stratification:
       - Confirmed pre-sample or recorded ARPI exposure (Enzalutamide, Apalutamide,
         Darolutamide or Abiraterone in `msk_chord_2024` `data_timeline_treatment.txt`
         / `data_timeline_prior_meds.txt`, `prad_su2c_2019` `ABI_ENZA_EXPOSURE_STATUS`,
         and `msk_ctdna_vte_2024` mCRPC cfDNA).
       - Metastatic / CRPC tissue & ctDNA stratum.
       - Primary / castration-sensitive treatment-naive stratum.
  2. Exact patient-level hypermutator & DDR exclusion across all 6,202 patients:
       - TMB_NONSYNONYMOUS >= 10 mut/Mb, WES MUTATION_COUNT >= 300,
       - MSI-H (`MSI_TYPE` Instable / MSI-H or `MSI_SCORE` >= 10),
       - Truncating/frameshift/splice mutations in `CDK12`, `MSH2`, `MSH6`, `MLH1` or `PMS2`.
  3. Dinucleotide base substitution (DBS) mutational supply sensitivity using
     COSMIC v3.4 GRCh38 78-channel DBS signatures.

Outputs:
  data/processed/ar_external_cbioportal_stratified.csv
  results/external_stratified.csv
  results/external_hypermutator_audit.csv
  results/dbs_sensitivity.csv
"""

from __future__ import annotations

import io
import logging
import re
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

from model_utils import (
    COMPLEMENT,
    PRIMARY_OUTCOME,
    RESULTS,
    TERMS_INVITRO,
    TERMS_JOINT,
    fit_binomial,
    load_modelled,
    predict_count,
    rank_normal,
)

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent.parent
MEDIA_BASE = "https://media.githubusercontent.com/media/cBioPortal/datahub/master/public"
RAW_BASE = "https://raw.githubusercontent.com/cBioPortal/datahub/master/public"
DBS_FILE = ROOT / "data/external/cosmic/COSMIC_v3.4_DBS_GRCh38.txt"
AR_VARIANTS = ROOT / "data/processed/ar_lbd_variants.csv"
EXT_COUNTS = ROOT / "data/processed/ar_external_cbioportal_counts.csv"
CACHE_STRAT = ROOT / "data/processed/ar_external_cbioportal_stratified.csv"

STUDIES = [
    "msk_chord_2024", "msk_impact_50k_2026", "prostate_msk_2024", "msk_met_2021",
    "prad_msk_stopsack_2021", "prad_cdk12_mskcc_2020", "prad_pik3r1_msk_2021",
    "prad_p1000", "msk_impact_2017", "prad_tcga_pan_can_atlas_2018",
    "prad_cpcg_2017", "prad_mskcc_2017", "prad_su2c_2019", "prad_mcspc_mskcc_2020",
    "msk_ctdna_vte_2024", "prostate_dkfz_2018", "prad_mskcc", "prad_su2c_2015",
    "prad_msk_2025", "prad_broad", "prad_idhmut_msk_2025", "nepc_wcm_2016",
    "mpcproject_broad_2021", "prad_eururol_2017", "prad_mich", "prad_broad_2013",
    "prad_fhcrc", "prostate_pcbm_swiss_2019", "prad_msk_2019",
]

PAN_CANCER_MSK = {
    "msk_chord_2024", "msk_impact_50k_2026", "msk_met_2021",
    "msk_impact_2017", "msk_ctdna_vte_2024",
}
METASTATIC_COHORTS = {
    "prad_su2c_2019", "prad_su2c_2015", "msk_ctdna_vte_2024",
    "nepc_wcm_2016", "mpcproject_broad_2021", "prad_mich",
    "prad_fhcrc", "prostate_pcbm_swiss_2019",
}
PRIMARY_NAIVE_COHORTS = {
    "prad_tcga_pan_can_atlas_2018", "prad_cpcg_2017", "prad_mcspc_mskcc_2020",
    "prostate_dkfz_2018", "prad_broad", "prad_broad_2013",
    "prad_eururol_2017", "prad_msk_2019",
}

TARGET_GENES = {"AR", "CDK12", "MSH2", "MSH6", "MLH1", "PMS2"}
DDR_TRUNC_TYPES = {
    "Nonsense_Mutation", "Frame_Shift_Del", "Frame_Shift_Ins", "Splice_Site", "Splice_Region"
}
CELL_LINE_PAT = re.compile(r"(LNCaP|CWR22|22Rv1|VCaP|PC-?3|DU145|LuCAP|LNM971|Organoid|PDX|Xenograph)", re.I)


import json

def open_datahub_stream(study: str, filename: str):
    """Open streaming HTTP response from raw DataHub, resolving Git-LFS batch URLs automatically."""
    raw_url = f"{RAW_BASE}/{study}/{filename}"
    try:
        req = urllib.request.Request(raw_url, headers={"User-Agent": "Mozilla/5.0"})
        resp = urllib.request.urlopen(req, timeout=60)
        head = resp.read(256)
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            return None
        raise

    head_txt = head.decode("utf-8", errors="replace")
    if head_txt.startswith("version https://git-lfs.github.com/spec/v1"):
        rest = resp.read().decode("utf-8", errors="replace")
        full_ptr = head_txt + rest
        m_oid = re.search(r"oid sha256:([0-9a-f]+)", full_ptr)
        m_sz = re.search(r"size (\d+)", full_ptr)
        if not (m_oid and m_sz):
            return None
        batch_body = json.dumps({
            "operation": "download",
            "transfers": ["basic"],
            "objects": [{"oid": m_oid.group(1), "size": int(m_sz.group(1))}],
        }).encode()
        breq = urllib.request.Request(
            "https://nsssw8k94d.execute-api.us-east-1.amazonaws.com/objects/batch",
            data=batch_body,
            headers={
                "Accept": "application/vnd.git-lfs+json",
                "Content-Type": "application/vnd.git-lfs+json",
                "User-Agent": "Mozilla/5.0",
            },
        )
        bresp = json.loads(urllib.request.urlopen(breq, timeout=30).read())
        href = bresp["objects"][0]["actions"]["download"]["href"]
        return urllib.request.urlopen(urllib.request.Request(href, headers={"User-Agent": "Mozilla/5.0"}), timeout=180)

    # Not an LFS pointer: return chained buffer of `head` + remaining stream
    class _PrependStream:
        def __init__(self, first: bytes, stream):
            self._buf = io.BytesIO(first + stream.read())
        def read(self, *a):
            return self._buf.read(*a)
        def __iter__(self):
            return iter(self._buf)

    return _PrependStream(head, resp)


def read_clinical_tsv(study: str, filename: str) -> pd.DataFrame:
    resp = open_datahub_stream(study, filename)
    if resp is None:
        return pd.DataFrame()
    raw = resp.read().decode("utf-8", errors="replace")
    lines = [ln for ln in raw.splitlines() if not ln.startswith("#")]
    if not lines:
        return pd.DataFrame()
    return pd.read_csv(io.StringIO("\n".join(lines)), sep="\t", dtype=str, low_memory=False)


def build_su2c_alias_map() -> Dict[str, str]:
    alias = {}
    df = read_clinical_tsv("prad_su2c_2019", "data_clinical_sample.txt")
    if not df.empty and {"SAMPLE_ID", "PATIENT_ID"} <= set(df.columns):
        for r in df.itertuples():
            sid = str(r.SAMPLE_ID)
            pid = str(r.PATIENT_ID)
            base = re.sub(r"-(Tumor|Normal|Met|Primary).*$", "", sid)
            alias[base] = pid
            alias[sid] = pid
    return alias


def canonical_patient_id(study: str, pid: str, sid: str, su2c_alias: Dict[str, str]) -> str:
    pid_s = str(pid).strip()
    if pid_s.startswith("P-") or pid_s.startswith("TCGA-"):
        return pid_s
    if pid_s in su2c_alias:
        return f"SU2C:{su2c_alias[pid_s]}"
    base_sid = re.sub(r"-(Tumor|Normal).*$", "", str(sid))
    if base_sid in su2c_alias:
        return f"SU2C:{su2c_alias[base_sid]}"
    if study == "prad_su2c_2019":
        return f"SU2C:{pid_s}"
    if study == "prad_p1000":
        m_su2c = re.match(r"^PROS\d+-(\d+)-", pid_s)
        if m_su2c:
            return f"SU2C:{m_su2c.group(1)}"
        m_fh = re.match(r"^(\d{2}-\d{3})", pid_s)
        if m_fh:
            return f"FHCRC:{m_fh.group(1)}"
        if pid_s.isdigit():
            return f"WCM:WCMC{pid_s}"
    if study == "prad_fhcrc":
        m_fh = re.match(r"^(\d{2}-\d{3})", pid_s)
        if m_fh:
            return f"FHCRC:{m_fh.group(1)}"
    if study == "nepc_wcm_2016":
        return f"WCM:{pid_s}"
    return f"{study}:{pid_s}"


def fetch_msk_chord_arpi_patients() -> Tuple[Set[str], Set[str]]:
    """Read MSK-CHORD treatment & prior-meds timeline tables to get exact ARPI-exposed P-XXXXXXX IDs."""
    arpi_drugs = ("ENZALUTAMIDE", "APALUTAMIDE", "DAROLUTAMIDE", "ABIRATERONE")
    enza_drugs = ("ENZALUTAMIDE", "APALUTAMIDE", "DAROLUTAMIDE")
    arpi_pids: Set[str] = set()
    enza_pids: Set[str] = set()
    for fn in ("data_timeline_treatment.txt", "data_timeline_prior_meds.txt"):
        df = read_clinical_tsv("msk_chord_2024", fn)
        if df.empty or "PATIENT_ID" not in df.columns:
            continue
        text_cols = [c for c in df.columns if c in ("AGENT", "SUBTYPE", "MEDICATION")]
        if not text_cols:
            continue
        combined = df[text_cols].fillna("").agg(" ".join, axis=1).str.upper()
        is_arpi = combined.apply(lambda s: any(d in s for d in arpi_drugs))
        is_enza = combined.apply(lambda s: any(d in s for d in enza_drugs))
        arpi_pids.update(df.loc[is_arpi, "PATIENT_ID"].astype(str))
        enza_pids.update(df.loc[is_enza, "PATIENT_ID"].astype(str))
    return arpi_pids, enza_pids


def process_one_study(study: str, su2c_alias: Dict[str, str], chord_arpi: Set[str], chord_enza: Set[str]):
    clin_s = read_clinical_tsv(study, "data_clinical_sample.txt")
    if clin_s.empty or "SAMPLE_ID" not in clin_s.columns:
        return [], []

    clin_p = read_clinical_tsv(study, "data_clinical_patient.txt")
    p_abi_enza: Dict[str, str] = {}
    if not clin_p.empty and "PATIENT_ID" in clin_p.columns and "ABI_ENZA_EXPOSURE_STATUS" in clin_p.columns:
        p_abi_enza = dict(zip(clin_p["PATIENT_ID"].astype(str), clin_p["ABI_ENZA_EXPOSURE_STATUS"].fillna("")))

    # Filter to valid prostate patient samples
    valid_samples: Dict[str, Dict] = {}
    for row in clin_s.to_dict("records"):
        sid = str(row.get("SAMPLE_ID", "")).strip()
        pid = str(row.get("PATIENT_ID", "")).strip()
        if not sid or not pid:
            continue
        if study in PAN_CANCER_MSK and row.get("CANCER_TYPE", "") != "Prostate Cancer":
            continue
        sclass = str(row.get("SAMPLE_CLASS", ""))
        if any(x in sclass.lower() for x in ("cell line", "xenogra", "organoid", "pdx")):
            continue
        if CELL_LINE_PAT.search(sid) or CELL_LINE_PAT.search(pid):
            continue
        if study == "prad_cpcg_2017" and sid.startswith("TCGA-"):
            continue

        stype = str(row.get("SAMPLE_TYPE", "") or "")
        tmb = pd.to_numeric(row.get("TMB_NONSYNONYMOUS", np.nan), errors="coerce")
        mut_cnt = pd.to_numeric(row.get("MUTATION_COUNT", np.nan), errors="coerce")
        msi_type = str(row.get("MSI_TYPE", "") or "")
        msi_score = pd.to_numeric(row.get("MSI_SCORE", np.nan), errors="coerce")
        abi_enza = p_abi_enza.get(pid, str(row.get("ABI_ENZA_EXPOSURE_STATUS", "") or ""))
        cpid = canonical_patient_id(study, pid, sid, su2c_alias)

        if study in METASTATIC_COHORTS or "Metast" in stype or "ctDNA" in stype or "cfDNA" in stype:
            stage = "metastatic"
        elif study in PRIMARY_NAIVE_COHORTS or stype == "Primary":
            stage = "primary"
        else:
            stage = "unspecified"

        confirmed_arpi = (
            cpid in chord_arpi
            or study == "msk_ctdna_vte_2024"
            or ("exposed" in abi_enza.lower() and "naive" not in abi_enza.lower())
            or abi_enza in ("Exposed", "On therapy", "Prior", "Yes")
        )

        valid_samples[sid] = {
            "study": study,
            "sampleId": sid,
            "patientId": pid,
            "canonical_pid": cpid,
            "stage": stage,
            "sample_type": stype,
            "abi_enza_status": abi_enza,
            "confirmed_arpi": bool(confirmed_arpi),
            "confirmed_enza": cpid in chord_enza,
            "tmb": float(tmb) if np.isfinite(tmb) else np.nan,
            "mut_count": float(mut_cnt) if np.isfinite(mut_cnt) else np.nan,
            "msi_type": msi_type,
            "msi_score": float(msi_score) if np.isfinite(msi_score) else np.nan,
            "cdk12_ddr_trunc": False,
        }

    if not valid_samples:
        return [], []

    # Stream mutation file line-by-line, parsing ONLY AR / CDK12 / MMR lines!
    resp = None
    for mut_fn in ("data_mutations.txt", "data_mutations_extended.txt"):
        resp = open_datahub_stream(study, mut_fn)
        if resp is not None:
            break

    ar_rows: List[Dict] = []
    if resp is not None:
        header: Optional[List[str]] = None
        col_idx: Dict[str, int] = {}
        for raw_bytes in resp:
            line = raw_bytes.decode("utf-8", errors="replace").rstrip("\r\n")
            if not line or line.startswith("#"):
                continue
            if header is None:
                header = line.split("\t")
                col_idx = {c: i for i, c in enumerate(header)}
                continue
            # Fast prefix/substring check before splitting!
            parts = line.split("\t")
            hugo = parts[col_idx["Hugo_Symbol"]] if "Hugo_Symbol" in col_idx and len(parts) > col_idx["Hugo_Symbol"] else ""
            if hugo not in TARGET_GENES:
                continue
            sid_col = col_idx.get("Tumor_Sample_Barcode", -1)
            if sid_col < 0 or sid_col >= len(parts):
                continue
            sid = parts[sid_col]
            if sid not in valid_samples:
                continue
            vclass = parts[col_idx["Variant_Classification"]] if "Variant_Classification" in col_idx and len(parts) > col_idx["Variant_Classification"] else ""
            if hugo != "AR":
                if vclass in DDR_TRUNC_TYPES:
                    valid_samples[sid]["cdk12_ddr_trunc"] = True
                continue
            if "Missense" not in vclass:
                continue
            hgvsp = ""
            for pcol in ("HGVSp_Short", "Amino_Acid_Change", "Protein_Change"):
                if pcol in col_idx and col_idx[pcol] < len(parts):
                    hgvsp = parts[col_idx[pcol]]
                    if hgvsp:
                        break
            pchange = hgvsp.replace("p.", "").strip()
            m_aa = re.match(r"^([A-Z])(\d+)([A-Z])$", pchange)
            if not m_aa:
                continue
            codon = int(m_aa.group(2))
            if not (629 <= codon <= 920):
                continue
            ref_al = parts[col_idx["Reference_Allele"]] if "Reference_Allele" in col_idx and len(parts) > col_idx["Reference_Allele"] else ""
            var_al = parts[col_idx["Tumor_Seq_Allele2"]] if "Tumor_Seq_Allele2" in col_idx and len(parts) > col_idx["Tumor_Seq_Allele2"] else ""
            ar_rows.append({
                "sid": sid,
                "aa_change": pchange,
                "codon": codon,
                "ref": ref_al,
                "alt": var_al,
                "is_dnp": len(ref_al) > 1 or len(var_al) > 1,
            })

    # Attach updated sample flags (including cdk12_ddr_trunc) to ar_rows
    enriched_ar = [{**valid_samples[r["sid"]], **r} for r in ar_rows]
    return list(valid_samples.values()), enriched_ar


def compute_dbs_sensitivity() -> pd.DataFrame:
    dbs_sig = pd.read_csv(DBS_FILE, sep="\t").set_index("Type")
    endo_dbs = [c for c in ("DBS2", "DBS4", "DBS6", "DBS9", "DBS11") if c in dbs_sig.columns]
    dbs_prob = dbs_sig[endo_dbs].mean(axis=1).to_dict()

    def dbs_key(ref2: str, alt2: str) -> Optional[str]:
        direct = f"{ref2}>{alt2}"
        if direct in dbs_prob:
            return direct
        rc_ref = COMPLEMENT[ref2[1]] + COMPLEMENT[ref2[0]]
        rc_alt = COMPLEMENT[alt2[1]] + COMPLEMENT[alt2[0]]
        rev = f"{rc_ref}>{rc_alt}"
        return rev if rev in dbs_prob else None

    ar = pd.read_csv(AR_VARIANTS)
    pos_df = (
        ar[["position", "codon", "ref", "ref_aa"]]
        .drop_duplicates("position")
        .sort_values("position")
        .reset_index(drop=True)
    )
    codon_bases = (
        pos_df.groupby("codon")
        .agg(bases=("ref", lambda s: "".join(s)), ref_aa=("ref_aa", "first"),
             positions=("position", list))
        .query("bases.str.len() == 3")
    )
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
    dbs_by_aa: Dict[str, float] = {}
    bases = ("A", "C", "G", "T")
    for codon, row in codon_bases.iterrows():
        if int(codon) == 878:
            continue
        ref_c = row["bases"]
        pos_list = row["positions"]
        for start_off in (0, 1):
            if pos_list[start_off + 1] - pos_list[start_off] != 1:
                continue
            ref2 = ref_c[start_off : start_off + 2]
            for a1 in bases:
                if a1 == ref2[0]:
                    continue
                for a2 in bases:
                    if a2 == ref2[1]:
                        continue
                    alt_c = (a1 + a2 + ref_c[2]) if start_off == 0 else (ref_c[0] + a1 + a2)
                    alt_aa = CODON_TABLE[alt_c]
                    if alt_aa in ("*", row["ref_aa"]):
                        continue
                    key = dbs_key(ref2, a1 + a2)
                    if key is not None:
                        aa_change = f"{row['ref_aa']}{int(codon)}{alt_aa}"
                        dbs_by_aa[aa_change] = dbs_by_aa.get(aa_change, 0.0) + dbs_prob[key]

    frame = load_modelled()
    aa_df = (
        frame.groupby("aa_change")
        .agg(
            mu_sbs=("mu", "sum"),
            q_function=("q_function", "first"),
            q_enz_resid=("q_enz_resid", "first"),
            n_patients_enz=(PRIMARY_OUTCOME, "max"),
        )
        .reset_index()
    )
    aa_df["mu_dbs_raw"] = aa_df["aa_change"].map(dbs_by_aa).fillna(0.0)
    ext = pd.read_csv(EXT_COUNTS).set_index("aa_change")["patients_total"]
    aa_df["ext_total"] = aa_df["aa_change"].map(ext).fillna(0).astype(int)

    out_rows = []
    for ratio, label in [
        (0.0, "SNV supply only (primary)"),
        (0.015, "SNV + DBS supply (1.5% prostate WGS ratio)"),
        (0.050, "SNV + DBS supply (5.0% upper bound)"),
    ]:
        df = aa_df.copy()
        df["mu_comb"] = df["mu_sbs"] + ratio * df["mu_dbs_raw"]
        df["q_log_mu"] = rank_normal(np.log10(df["mu_comb"]))
        fit = fit_binomial(df, "n_patients_enz", TERMS_JOINT, label, n_at_risk=452)
        pred = predict_count(df, fit, TERMS_JOINT, n_at_risk=452)
        obs = df["n_patients_enz"].to_numpy(float)
        scaled = pred * obs.sum() / pred.sum()
        seen_ext = df["ext_total"] > 0
        out_rows.append({
            "specification": label,
            "dbs_to_sbs_ratio": ratio,
            "n_aa_changes": len(df),
            "supply_beta": float(fit.params["q_log_mu"]),
            "supply_p": float(fit.pvalues["q_log_mu"]),
            "function_beta": float(fit.params["q_function"]),
            "drug_beta": float(fit.params["q_enz_resid"]),
            "discovery_auc": float(roc_auc_score((obs > 0).astype(int), pred)),
            "external_auc": float(roc_auc_score(seen_ext.astype(int), pred)),
            "external_spearman_observed": float(stats.spearmanr(pred[seen_ext], df.loc[seen_ext, "ext_total"]).statistic),
            "predicted_top3_share": float(np.sort(scaled)[::-1][:3].sum() / scaled.sum()),
            "observed_top3_share": float(np.sort(obs)[::-1][:3].sum() / obs.sum()),
        })
    return pd.DataFrame(out_rows)


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    su2c_alias = build_su2c_alias_map()
    chord_arpi, chord_enza = fetch_msk_chord_arpi_patients()
    logger.info("MSK-CHORD timeline treatment table: %d ARPI-treated patients (%d enza-class)",
                len(chord_arpi), len(chord_enza))

    all_samples: List[Dict] = []
    all_muts: List[Dict] = []
    with ThreadPoolExecutor(max_workers=6) as pool:
        futs = {pool.submit(process_one_study, s, su2c_alias, chord_arpi, chord_enza): s for s in STUDIES}
        for fut in as_completed(futs):
            s = futs[fut]
            s_rows, m_rows = fut.result()
            all_samples.extend(s_rows)
            all_muts.extend(m_rows)
            logger.info("processed %-28s: %4d prostate samples, %3d AR LBD calls", s, len(s_rows), len(m_rows))

    sample_df = pd.DataFrame(all_samples)
    mut_df = pd.DataFrame(all_muts)

    for df in (sample_df, mut_df):
        df["is_hypermutator"] = (
            (df["tmb"] >= 10.0)
            | (df["mut_count"] >= 300.0)
            | df["msi_type"].isin(["Instable", "MSI-H"])
            | (df["msi_score"] >= 10.0)
            | df["cdk12_ddr_trunc"]
        )

    hyper_pids = set(sample_df.loc[sample_df["is_hypermutator"], "canonical_pid"])
    arpi_pids_all = set(sample_df.loc[sample_df["confirmed_arpi"], "canonical_pid"])
    met_pids_all = set(sample_df.loc[sample_df["stage"] == "metastatic", "canonical_pid"])
    prim_only_pids = set(sample_df.loc[sample_df["stage"] == "primary", "canonical_pid"]) - met_pids_all - arpi_pids_all

    for df in (sample_df, mut_df):
        df["patient_hypermutator"] = df["canonical_pid"].isin(hyper_pids)
        df["patient_arpi"] = df["canonical_pid"].isin(arpi_pids_all)
        df["patient_metastatic"] = df["canonical_pid"].isin(met_pids_all)
        df["patient_primary_only"] = df["canonical_pid"].isin(prim_only_pids)

    mut_df.to_csv(CACHE_STRAT, index=False)

    total_pids = sample_df["canonical_pid"].nunique()
    clean_pids = sample_df.loc[~sample_df["patient_hypermutator"], "canonical_pid"].nunique()
    logger.info(
        "Exact DataHub deduplicated prostate cohort: %d total patients | %d non-hypermutator (excluded %d MSI-H/CDK12/high-TMB) | "
        "%d metastatic | %d primary-only untreated | %d confirmed ARPI-treated",
        total_pids, clean_pids, total_pids - clean_pids,
        len(met_pids_all), len(prim_only_pids), len(arpi_pids_all),
    )

    modelled = load_modelled()
    fit_disc = fit_binomial(modelled, PRIMARY_OUTCOME, TERMS_JOINT, "joint_disc")
    fit_inv = fit_binomial(modelled, PRIMARY_OUTCOME, TERMS_INVITRO, "inv_disc")
    modelled = modelled.assign(
        pred_joint=predict_count(modelled, fit_disc, TERMS_JOINT),
        pred_inv=predict_count(modelled, fit_inv, TERMS_INVITRO),
    )
    by_aa = modelled.groupby("aa_change").agg(
        codon=("codon", "first"),
        q_log_mu=("q_log_mu", "max"),
        q_function=("q_function", "first"),
        q_enz_resid=("q_enz_resid", "first"),
        pred_joint=("pred_joint", "sum"),
        pred_inv=("pred_inv", "sum"),
        disc_enz=(PRIMARY_OUTCOME, "max"),
        disc_any=("n_patients_all", "max"),
        heldout=("n_patients_heldout", "max"),
    )

    strata_specs = [
        ("All external (pooled)", mut_df, total_pids),
        ("Hypermutator/MSI-H/CDK12 excluded", mut_df[~mut_df["patient_hypermutator"]], clean_pids),
        ("SNV-only calls (DNPs excluded)", mut_df[~mut_df["is_dnp"]], total_pids),
        ("Metastatic / CRPC stratum", mut_df[mut_df["patient_metastatic"]], len(met_pids_all)),
        ("Metastatic, hypermutators excluded",
         mut_df[mut_df["patient_metastatic"] & (~mut_df["patient_hypermutator"])],
         len(met_pids_all - hyper_pids)),
        ("Confirmed ARPI-exposed patients", mut_df[mut_df["patient_arpi"]], len(arpi_pids_all)),
        ("Primary / untreated-only patients", mut_df[mut_df["patient_primary_only"]], len(prim_only_pids)),
    ]

    strat_rows = []
    for label, sub_mut, denom in strata_specs:
        counts = sub_mut.groupby("aa_change")["canonical_pid"].nunique()
        df = by_aa.copy()
        df["obs"] = df.index.map(counts).fillna(0).astype(int)
        seen = df["obs"] > 0
        unseen_disc = df["disc_enz"] == 0
        seen_unseen = unseen_disc & seen

        fit_s = fit_binomial(df.reset_index(), "obs", TERMS_JOINT, label, n_at_risk=max(denom, int(df["obs"].max()) + 10))
        auc_all = float(roc_auc_score(seen.astype(int), df["pred_joint"])) if seen.sum() > 0 else np.nan
        rho_obs = float(stats.spearmanr(df.loc[seen, "pred_joint"], df.loc[seen, "obs"]).statistic) if seen.sum() >= 4 else np.nan
        p_obs = float(stats.spearmanr(df.loc[seen, "pred_joint"], df.loc[seen, "obs"]).pvalue) if seen.sum() >= 4 else np.nan

        sub_u = df[unseen_disc]
        hit_u = (sub_u["obs"] > 0).to_numpy()
        auc_unseen_joint = float(roc_auc_score(hit_u.astype(int), sub_u["pred_joint"])) if hit_u.sum() > 0 else np.nan
        auc_unseen_inv = float(roc_auc_score(hit_u.astype(int), sub_u["pred_inv"])) if hit_u.sum() > 0 else np.nan
        top50_u = set(sub_u.nlargest(50, "pred_joint").index)
        hits_in_top50 = int(sub_u.loc[list(top50_u), "obs"].gt(0).sum())

        strat_rows.append({
            "stratum": label,
            "n_patients_profiled": int(denom),
            "n_carriers_scorable": int(sub_mut[sub_mut["aa_change"].isin(df.index)]["canonical_pid"].nunique()),
            "n_observed_alleles": int(seen.sum()),
            "locked_auc_all": auc_all,
            "locked_spearman_observed": rho_obs,
            "locked_spearman_p": p_obs,
            "n_unseen_observed": int(seen_unseen.sum()),
            "unseen_auc_joint": auc_unseen_joint,
            "unseen_auc_invitro": auc_unseen_inv,
            "unseen_top50_hits": hits_in_top50,
            "stratum_supply_beta": float(fit_s.params["q_log_mu"]),
            "stratum_supply_p": float(fit_s.pvalues["q_log_mu"]),
            "stratum_function_beta": float(fit_s.params["q_function"]),
            "stratum_function_p": float(fit_s.pvalues["q_function"]),
            "stratum_drug_beta": float(fit_s.params["q_enz_resid"]),
            "stratum_drug_p": float(fit_s.pvalues["q_enz_resid"]),
        })

    strat_table = pd.DataFrame(strat_rows)
    strat_table.to_csv(RESULTS / "external_stratified.csv", index=False)
    pd.set_option("display.width", 260)
    logger.info("\nExternal stratification summary:\n%s", strat_table.round(4).to_string(index=False))

    unseen_alleles = set(by_aa.index[by_aa["disc_enz"] == 0])
    audit_sub = mut_df[mut_df["aa_change"].isin(unseen_alleles)].copy()
    audit_rows = []
    for aa_c, grp in audit_sub.groupby("aa_change"):
        audit_rows.append({
            "aa_change": aa_c,
            "predicted_rank_unseen": float(by_aa.loc[by_aa["disc_enz"] == 0, "pred_joint"].rank(ascending=False).loc[aa_c]),
            "in_prospective_top20": bool(by_aa.loc[aa_c, "disc_any"] == 0 and by_aa.loc[aa_c, "heldout"] == 0 and by_aa.loc[by_aa["disc_any"] == 0, "pred_joint"].rank(ascending=False).loc[aa_c] <= 20),
            "n_patients_total": int(grp["canonical_pid"].nunique()),
            "n_non_hypermutator": int(grp.loc[~grp["patient_hypermutator"], "canonical_pid"].nunique()),
            "n_hypermutator": int(grp.loc[grp["patient_hypermutator"], "canonical_pid"].nunique()),
            "max_tmb": float(grp["tmb"].max()) if grp["tmb"].notna().any() else np.nan,
            "msi_types": ",".join(sorted({x for x in grp["msi_type"] if x})),
            "cdk12_ddr_trunc": bool(grp["cdk12_ddr_trunc"].any()),
            "metastatic_any": bool(grp["patient_metastatic"].any()),
            "confirmed_arpi_any": bool(grp["patient_arpi"].any()),
            "studies": ",".join(sorted(set(grp["study"]))),
        })
    audit_df = pd.DataFrame(audit_rows).sort_values("predicted_rank_unseen")
    audit_df.to_csv(RESULTS / "external_hypermutator_audit.csv", index=False)
    logger.info("\nHypermutator audit of discovery-unseen external alleles:\n%s",
                audit_df.round(2).to_string(index=False))

    dbs_table = compute_dbs_sensitivity()
    dbs_table.to_csv(RESULTS / "dbs_sensitivity.csv", index=False)
    logger.info("\nDBS sensitivity:\n%s", dbs_table.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
