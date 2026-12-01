"""Minimal client for the public cBioPortal REST API.

Only what the outcome analysis needs: paginated GETs, bulk POST fetches, the
long-to-wide reshape for clinical tables, and AR mutation calls by sample set.
No key, no registration; every endpoint used here is open.
"""

from __future__ import annotations

import json
import logging
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import pandas as pd

logger = logging.getLogger(__name__)

BASE = "https://www.cbioportal.org/api"
AR_ENTREZ = 367
PAGE = 100_000

MUTATION_FIELDS = [
    "patientId",
    "sampleId",
    "proteinChange",
    "mutationType",
    "proteinPosStart",
    "tumorAltCount",
    "tumorRefCount",
    "variantAllele",
    "referenceAllele",
    "startPosition",
]


def request(path: str, body: Optional[dict] = None, tries: int = 4):
    """One API call, with linear backoff on transient failures."""
    url = BASE + path
    for attempt in range(tries):
        try:
            if body is None:
                req = urllib.request.Request(url, headers={"Accept": "application/json"})
            else:
                req = urllib.request.Request(
                    url,
                    data=json.dumps(body).encode(),
                    headers={
                        "Content-Type": "application/json",
                        "Accept": "application/json",
                    },
                )
            with urllib.request.urlopen(req, timeout=300) as handle:
                return json.load(handle)
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as error:
            if attempt == tries - 1:
                raise
            logger.warning("retry %d for %s (%s)", attempt + 1, path[:60], error)
            time.sleep(2.0 * (attempt + 1))
    raise RuntimeError("unreachable")


def paged(path: str) -> Iterable[dict]:
    """Walk a paginated GET endpoint to exhaustion."""
    page = 0
    while True:
        joiner = "&" if "?" in path else "?"
        rows = request(f"{path}{joiner}pageSize={PAGE}&pageNumber={page}")
        if not rows:
            return
        yield from rows
        if len(rows) < PAGE:
            return
        page += 1


def wide(rows: Iterable[dict], key: str) -> pd.DataFrame:
    """Long cBioPortal clinical rows to one row per sample or patient."""
    table: Dict[str, Dict[str, str]] = {}
    for row in rows:
        ident = row[key]
        table.setdefault(ident, {key: ident, "patientId": row.get("patientId", ident)})
        table[ident][row["clinicalAttributeId"]] = row["value"]
    return pd.DataFrame(list(table.values()))


def ar_mutations(study: str, sample_ids: List[str]) -> pd.DataFrame:
    """AR mutation calls for a sample set, in chunks the API accepts."""
    frames = []
    for start in range(0, len(sample_ids), 5000):
        rows = request(
            f"/molecular-profiles/{study}_mutations/mutations/fetch?projection=DETAILED",
            {"entrezGeneIds": [AR_ENTREZ], "sampleIds": sample_ids[start : start + 5000]},
        )
        frames.append(pd.DataFrame(rows))
    frame = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    return frame[[c for c in MUTATION_FIELDS if c in frame.columns]]


def events_frame(study: str, patients: List[str], skip: tuple = ("STYLE_COLOR",)) -> pd.DataFrame:
    """Timeline events per patient; the API has no bulk filter by patient set."""
    records = []
    for index, patient in enumerate(patients, start=1):
        if index % 250 == 0:
            logger.info("  events %d/%d", index, len(patients))
        for event in request(f"/studies/{study}/patients/{patient}/clinical-events"):
            flat = {
                "patientId": patient,
                "eventType": event["eventType"],
                "start": event.get("startNumberOfDaysSinceDiagnosis"),
                "end": event.get("endNumberOfDaysSinceDiagnosis"),
            }
            for attribute in event.get("attributes", []):
                if attribute["key"] not in skip:
                    flat[attribute["key"]] = attribute["value"]
            records.append(flat)
    return pd.DataFrame(records)


def pull(
    study: str,
    out_root: Path,
    cancer_type: Optional[str] = None,
    with_events: bool = False,
) -> None:
    """Samples, patients and AR calls for one study, optionally with timelines."""
    out = out_root / study
    out.mkdir(parents=True, exist_ok=True)

    samples = wide(paged(f"/studies/{study}/clinical-data?clinicalDataType=SAMPLE"), "sampleId")
    if cancer_type is not None and "CANCER_TYPE" in samples.columns:
        samples = samples[samples["CANCER_TYPE"].eq(cancer_type)]
    samples.to_csv(out / "samples.csv", index=False)
    patients = sorted(samples["patientId"].unique())
    logger.info("%s: %d samples, %d patients", study, len(samples), len(patients))

    rows = request(
        f"/studies/{study}/clinical-data/fetch?clinicalDataType=PATIENT&projection=SUMMARY",
        {"ids": patients},
    )
    wide(rows, "patientId").to_csv(out / "patients.csv", index=False)

    calls = ar_mutations(study, sorted(samples["sampleId"].unique()))
    calls.to_csv(out / "ar_mutations.csv", index=False)
    logger.info("%s: %d AR calls in %d patients", study, len(calls),
                calls["patientId"].nunique() if len(calls) else 0)

    if with_events:
        frame = events_frame(study, patients)
        frame.to_csv(out / "events.csv", index=False)
        logger.info("%s: %d events, types %s", study, len(frame),
                    sorted(frame["eventType"].unique()))
