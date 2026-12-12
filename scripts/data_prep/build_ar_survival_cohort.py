"""Assemble the patient-level outcome cohort for the four-group test.

The model is a theory of which allele recurs. Whether it also separates
outcome is a different question, and answering it needs patients with both a
genotype and a follow-up clock. MSK-CHORD supplies both plus a treatment
timeline; the other public series supply survival alone.

Time origin. Every MSK study measures overall survival from the date of
sequencing, and the MSK-CHORD timeline is indexed to that same day (every
Sequencing event sits at day 0, diagnoses at negative days). The genotype is
therefore observed at time zero, which removes the immortal-time bias that
would follow from clocking survival at diagnosis while detecting a late
subclonal allele years later.

Groups, fixed before any outcome was read, from the discovery-cohort model:
  A  the three alleles patients carry most  (L702H, H875Y, T878A)
  B  other LBD missense inside the model's top 50
  C  other LBD missense outside it
  D  no AR LBD missense call
W742C and W742L are additionally flagged, because the paper predicts
enzalutamide suppresses them: under enzalutamide they should behave like D.

Output: data/processed/ar_survival_patients.csv
        data/processed/ar_survival_arpi_lines.csv
        results/outcome_group_definition.csv
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

from model_utils import (
    HOTSPOTS,
    PRIMARY_OUTCOME,
    RESULTS,
    TERMS_JOINT,
    fit_binomial,
    load_modelled,
    predict_count,
)

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger(__name__)

RAW = ROOT / "data/external"
PROCESSED = ROOT / "data/processed"

MISSENSE = re.compile(r"^([A-Z])(\d+)([A-Z])$")
TOP_K = 50
W742 = ("W742C", "W742L")

ARSI = ("ENZALUTAMIDE", "ABIRATERONE", "APALUTAMIDE", "DAROLUTAMIDE")
FIRST_GENERATION = ("BICALUTAMIDE", "FLUTAMIDE", "NILUTAMIDE")
TAXANE = ("DOCETAXEL", "CABAZITAXEL", "PACLITAXEL")

# Richest clinical biopsy study first (preclinical organoid panel excluded).
PRIORITY = [
    "msk_chord_2024",
    "prostate_msk_2024",
    "msk_met_2021",
    "prad_pik3r1_msk_2021",
    "prad_su2c_2019",
    "prad_msk_2025",
]


def model_ranking() -> pd.DataFrame:
    """Predicted recurrence per amino-acid change, from the discovery fit alone."""
    frame = load_modelled()
    fit = fit_binomial(frame, PRIMARY_OUTCOME, TERMS_JOINT, "joint")
    frame = frame.copy()
    frame["predicted"] = predict_count(frame, fit, TERMS_JOINT)
    missense = frame[frame["consequence"] == "missense"]
    by_aa = (
        missense.groupby("aa_change")
        .agg(predicted=("predicted", "sum"), codon=("codon", "first"))
        .sort_values("predicted", ascending=False)
    )
    by_aa["model_rank"] = np.arange(1, len(by_aa) + 1)
    return by_aa


def classify(changes: List[str], ranking: pd.DataFrame, lbd: range) -> str:
    """Group label for one patient's set of AR amino-acid changes."""
    top = set(ranking.index[: TOP_K])
    in_lbd = [c for c in changes if int(MISSENSE.match(c).group(2)) in lbd]
    if not in_lbd:
        return "D"
    if any(c in HOTSPOTS for c in in_lbd):
        return "A"
    if any(c in top for c in in_lbd):
        return "B"
    return "C"


def ar_calls(study: str, ranking: pd.DataFrame, lbd: range) -> pd.DataFrame:
    """One row per patient: their LBD missense changes and group label."""
    path = RAW / study / "ar_mutations.csv"
    if not path.exists():
        return pd.DataFrame(columns=["patientId", "aa_changes", "ar_group"])
    calls = pd.read_csv(path)
    if not len(calls):
        return pd.DataFrame(columns=["patientId", "aa_changes", "ar_group"])
    calls = calls.dropna(subset=["proteinChange"])
    calls["aa_change"] = calls["proteinChange"].str.replace("^p\\.", "", regex=True)
    calls = calls[calls["aa_change"].str.match(MISSENSE)]
    calls["codon"] = calls["aa_change"].str.extract(r"(\d+)").astype(int)
    calls = calls[calls["codon"].isin(lbd)]
    grouped = calls.groupby("patientId")["aa_change"].apply(lambda s: sorted(set(s)))
    return pd.DataFrame(
        {
            "patientId": grouped.index,
            "aa_changes": [";".join(v) for v in grouped],
            "ar_group": [classify(v, ranking, lbd) for v in grouped],
        }
    )


def numeric(frame: pd.DataFrame, column: str) -> pd.Series:
    return pd.to_numeric(frame.get(column), errors="coerce")


def survival_fields(study: str, patients: pd.DataFrame) -> pd.DataFrame:
    """Overall survival in months from sequencing, plus the death indicator."""
    out = pd.DataFrame({"patientId": patients["patientId"]})
    months = numeric(patients, "OS_MONTHS")
    status = patients.get("OS_STATUS")
    if months is None or status is None:
        return pd.DataFrame()
    out["os_months"] = months.values
    out["os_event"] = (
        status.astype(str).str.contains("DECEASED|1:", regex=True, na=False).astype(float).values
    )
    if "PFS_MONTHS" in patients.columns:
        out["pfs_months"] = numeric(patients, "PFS_MONTHS").values
        out["pfs_event"] = (
            patients["PFS_STATUS"].astype(str).str.startswith("1").astype(float).values
        )
    out["cohort"] = study
    return out


def covariates(study: str, patients: pd.DataFrame, samples: pd.DataFrame) -> pd.DataFrame:
    """The handful of confounders every study reports in some form."""
    out = pd.DataFrame({"patientId": patients["patientId"]})
    for target, options in {
        "age": ("CURRENT_AGE_DEID", "CURRENT_AGE", "AGE_AT_SEQUENCING", "AGE_AT_SEQ_REPORTED_YEARS",
                "AGE_AT_PROCUREMENT", "AGE_CURRENT"),
        "gleason": ("GLEASON_HIGHEST_REPORTED", "GLEASON_SCORE"),
    }.items():
        for option in options:
            if option in patients.columns:
                out[target] = numeric(patients, option).values
                break
        else:
            out[target] = np.nan
    out["stage4"] = (
        patients.get("STAGE_HIGHEST_RECORDED", pd.Series(index=patients.index, dtype=object))
        .astype(str)
        .str.contains("4|IV", regex=True)
        .astype(float)
        .values
    )
    for target, column in (("liver", "LIVER"), ("lung", "LUNG"), ("bone", "BONE")):
        if column in patients.columns:
            out[target] = (
                patients[column].astype(str).str.upper().isin(["YES", "Y", "1", "TRUE"])
                .astype(float).values
            )
        else:
            out[target] = np.nan

    wanted = {
        "tmb": ("TMB_NONSYNONYMOUS", lambda s: pd.to_numeric(s, errors="coerce").max()),
        "fga": ("FRACTION_GENOME_ALTERED", lambda s: pd.to_numeric(s, errors="coerce").max()),
        "metastatic": ("SAMPLE_TYPE", lambda s: float(s.astype(str).str.contains("Metasta").any())),
    }
    available = {k: v for k, v in wanted.items() if v[0] in samples.columns}
    per_patient = samples.groupby("patientId").agg(**available)
    for missing in set(wanted) - set(available):
        per_patient[missing] = np.nan
    return out.merge(per_patient, on="patientId", how="left")


def treatment_table(events: pd.DataFrame) -> pd.DataFrame:
    """Prior exposure, next-line ARSI, time on it, and real-world PFS."""
    treatment = events[events["eventType"].eq("Treatment")].dropna(subset=["AGENT"]).copy()
    treatment["start"] = pd.to_numeric(treatment["start"], errors="coerce")
    treatment["end"] = pd.to_numeric(treatment["end"], errors="coerce")
    treatment["agent"] = treatment["AGENT"].astype(str).str.upper()

    progression = events[
        events["eventType"].eq("Diagnosis")
        & events["PROGRESSION"].astype(str).str.upper().isin(["Y", "YES", "TRUE", "1"])
    ].copy()
    progression["start"] = pd.to_numeric(progression["start"], errors="coerce")
    first_progression: Dict[str, List[float]] = {
        pid: sorted(group["start"].dropna().tolist())
        for pid, group in progression.groupby("patientId")
    }
    last_contact = events.assign(start=pd.to_numeric(events["start"], errors="coerce")).groupby(
        "patientId"
    )["start"].max()

    def is_arsi(agent: str) -> bool:
        return any(name in agent for name in ARSI)

    records = []
    for pid, group in treatment.groupby("patientId"):
        prior = group[group["start"] < 0]
        later = group[(group["start"] >= 0) & group["agent"].map(is_arsi)]
        record = {
            "patientId": pid,
            "prior_arsi": float(prior["agent"].map(is_arsi).any()),
            "prior_firstgen": float(
                prior["agent"].str.contains("|".join(FIRST_GENERATION)).any()
            ),
            "prior_taxane": float(prior["agent"].str.contains("|".join(TAXANE)).any()),
            "n_prior_agents": float(prior["agent"].nunique()),
            "prior_enzalutamide": float(prior["agent"].str.contains("ENZALUTAMIDE").any()),
        }
        if len(later):
            line = later.sort_values("start").iloc[0]
            start = float(line["start"])
            stop = float(line["end"]) if np.isfinite(line["end"]) else np.nan
            horizon = float(last_contact.get(pid, np.nan))
            record["next_arsi"] = line["agent"]
            record["next_arsi_start"] = start
            # Time on treatment: discontinuation is observed unless the record runs
            # to the edge of follow-up, where it is censored.
            if np.isfinite(stop):
                record["tot_months"] = max(stop - start, 0.0) / 30.4375
                record["tot_event"] = float(np.isfinite(horizon) and stop < horizon - 30)
            else:
                record["tot_months"] = np.nan
                record["tot_event"] = np.nan
            after = [d for d in first_progression.get(pid, []) if d >= start]
            if after:
                record["rwpfs_months"] = (after[0] - start) / 30.4375
                record["rwpfs_event"] = 1.0
            elif np.isfinite(horizon):
                record["rwpfs_months"] = max(horizon - start, 0.0) / 30.4375
                record["rwpfs_event"] = 0.0
        records.append(record)
    return pd.DataFrame(records)


def main() -> None:
    PROCESSED.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)

    ranking = model_ranking()
    codons = sorted(ranking["codon"].unique())
    lbd = range(int(min(codons)), int(max(codons)) + 1)
    logger.info("model ranking over %d amino-acid changes, codons %d-%d",
                len(ranking), lbd.start, lbd.stop - 1)
    ranking.head(TOP_K).to_csv(RESULTS / "outcome_group_definition.csv")

    frames = []
    for study in PRIORITY:
        folder = RAW / study
        if not (folder / "patients.csv").exists():
            logger.warning("missing %s", study)
            continue
        patients = pd.read_csv(folder / "patients.csv", low_memory=False)
        samples = pd.read_csv(folder / "samples.csv", low_memory=False)
        survival = survival_fields(study, patients)
        if not len(survival):
            logger.warning("%s has no usable survival field", study)
            continue
        table = survival.merge(covariates(study, patients, samples), on="patientId", how="left")
        table = table.merge(ar_calls(study, ranking, lbd), on="patientId", how="left")
        table["ar_group"] = table["ar_group"].fillna("D")
        table["aa_changes"] = table["aa_changes"].fillna("")
        table["w742"] = table["aa_changes"].str.contains("|".join(W742)).astype(float)
        frames.append(table)
        logger.info("%s: %d patients, groups %s", study, len(table),
                    table["ar_group"].value_counts().to_dict())

    pooled = pd.concat(frames, ignore_index=True)
    pooled["cohort_order"] = pooled["cohort"].map({s: i for i, s in enumerate(PRIORITY)})
    pooled = (
        pooled.sort_values("cohort_order")
        .drop_duplicates("patientId", keep="first")
        .drop(columns="cohort_order")
    )

    events = pd.read_csv(RAW / "msk_chord_2024/events.csv", low_memory=False)
    lines = treatment_table(events)
    lines.to_csv(PROCESSED / "ar_survival_arpi_lines.csv", index=False)
    pooled = pooled.merge(lines, on="patientId", how="left")

    pooled.to_csv(PROCESSED / "ar_survival_patients.csv", index=False)
    chord = pooled[pooled["cohort"].eq("msk_chord_2024")]
    logger.info("pooled: %d patients, %d carriers", len(pooled),
                int((pooled["ar_group"] != "D").sum()))
    logger.info("pooled groups: %s", pooled["ar_group"].value_counts().to_dict())
    logger.info("CHORD: %d patients, groups %s, next-line ARSI %d",
                len(chord), chord["ar_group"].value_counts().to_dict(),
                int(chord["next_arsi"].notna().sum()))
    logger.info("CHORD carriers with a next-line ARSI: %s",
                chord[chord["next_arsi"].notna()]["ar_group"].value_counts().to_dict())


if __name__ == "__main__":
    main()
