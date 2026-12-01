"""Serial plasma: what appeared, what cleared, and what was started in between.

The discovery cohort is 3,399 samples from 1,995 patients, so 850 men were
sampled more than once. Every other analysis here collapses those draws into
one row per patient. This one keeps them apart: each pair of consecutive draws
from one man is an interval, and the cohort sheet's prior-exposure flags say
which drug class was started inside it.

An allele is called emergent only if it clears the uniform floor at the later
draw and is absent from the published calls at the earlier one at any
threshold. Absence means something only where the earlier sample carried
enough tumour DNA to have shown it, so both ends are required to be
informative, and each emergent call is additionally flagged for whether a
clone of its later size would have been visible at the earlier draw.

Output: results/longitudinal_intervals.csv, results/longitudinal_events.csv
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Set, Tuple

import pandas as pd

from model_utils import RESULTS

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent.parent
VIRTANEN = ROOT / "data/external/virtanen2025/mmc2.xlsx"
CALLS = ROOT / "data/processed/ar_discovery_calls.csv"

MIN_CTDNA_PCT = 2.0
MIN_VAF_PCT = 1.0
EXPOSED = ("Yes", "Partial")
ENZ_CLASS = ("Enzalutamide", "Apalutamide")
TAXANES = ("Docetaxel", "Cabazitaxel")


def load_samples() -> pd.DataFrame:
    samples = pd.read_excel(VIRTANEN, sheet_name="S1 - Cohort", header=1)
    samples["patient"] = samples["Sample"].str.split("-").str[0]
    samples["draw"] = (
        samples["Sample"].str.extract(r"-(\d+)\w\w$")[0].astype(int)
    )
    samples["ctdna_pct"] = pd.to_numeric(samples["ctDNA%"], errors="coerce")
    return samples.sort_values(["patient", "draw"]).reset_index(drop=True)


def started(before: pd.Series, after: pd.Series, columns: Tuple[str, ...]) -> bool:
    """A drug counts as started if its flag moves from No to any exposure."""
    return any(
        before[column] == "No" and after[column] in EXPOSED for column in columns
    )


def classify(before: pd.Series, after: pd.Series) -> str:
    """Which drug class was begun between two draws.

    The exposure flags are the primary evidence. The treatment recorded at the
    earlier draw is used as well, because a man sampled at baseline for a drug
    and again before its flag was updated would otherwise read as untreated.
    """
    recorded = str(before["Treatment"])
    enz = started(before, after, ENZ_CLASS) or any(
        name.lower() in recorded.lower() for name in ENZ_CLASS
    )
    abi = started(before, after, ("Abiraterone",)) or "abiraterone" in recorded.lower()
    taxane = started(before, after, TAXANES) or "taxel" in recorded.lower()
    if enz and abi:
        return "both"
    if enz:
        return "enzalutamide class"
    if abi:
        return "abiraterone"
    if taxane:
        return "taxane"
    return "no new agent"


def build() -> Tuple[pd.DataFrame, pd.DataFrame]:
    samples = load_samples()
    calls = pd.read_csv(CALLS)
    calls = calls[calls["consequence"] == "missense"]
    # Two views of the same calls: the uniform floor decides what counts as
    # present, the unfiltered list decides what counts as absent.
    strict: Dict[str, Set[str]] = {
        sample: set(group)
        for sample, group in calls[calls["passes_uniform"]].groupby("Sample")[
            "aa_change"
        ]
    }
    loose: Dict[str, Set[str]] = {
        sample: set(group) for sample, group in calls.groupby("Sample")["aa_change"]
    }
    fraction = {
        (row.Sample, row.aa_change): row.vaf for row in calls.itertuples()
    }

    intervals: List[Dict[str, object]] = []
    events: List[Dict[str, object]] = []
    for patient, group in samples.groupby("patient"):
        if len(group) < 2:
            continue
        rows = list(group.itertuples(index=False))
        frames = [group.iloc[index] for index in range(len(group))]
        for index in range(len(rows) - 1):
            before, after = frames[index], frames[index + 1]
            first, second = before["Sample"], after["Sample"]
            label = classify(before, after)
            informative = (
                before["ctdna_pct"] >= MIN_CTDNA_PCT
                and after["ctdna_pct"] >= MIN_CTDNA_PCT
            )
            interval_id = f"{first}>{second}"
            present_before = strict.get(first, set())
            present_after = strict.get(second, set())
            emergent = present_after - loose.get(first, set())
            cleared = present_before - loose.get(second, set())
            persisting = present_before & present_after
            intervals.append({
                "interval": interval_id,
                "patient": patient,
                "draw_before": int(before["draw"]),
                "draw_after": int(after["draw"]),
                "ctdna_before": before["ctdna_pct"],
                "ctdna_after": after["ctdna_pct"],
                "treatment_class": label,
                "informative": bool(informative),
                "n_emergent": len(emergent),
                "n_cleared": len(cleared),
                "n_persisting": len(persisting),
            })
            for kind, alleles in (
                ("emergent", emergent), ("cleared", cleared),
                ("persisting", persisting),
            ):
                for allele in sorted(alleles):
                    vaf_before = fraction.get((first, allele))
                    vaf_after = fraction.get((second, allele))
                    share_after = (
                        vaf_after / after["ctdna_pct"]
                        if vaf_after is not None and after["ctdna_pct"] > 0
                        else None
                    )
                    # Would a clone of its later size have cleared the floor
                    # in the earlier sample? If not, "emergent" may only mean
                    # the earlier draw carried too little tumour DNA to show it.
                    visible = (
                        share_after is not None
                        and share_after * before["ctdna_pct"] >= MIN_VAF_PCT
                    )
                    events.append({
                        "interval": interval_id,
                        "patient": patient,
                        "aa_change": allele,
                        "kind": kind,
                        "treatment_class": label,
                        "informative": bool(informative),
                        "vaf_before": vaf_before,
                        "vaf_after": vaf_after,
                        "ctdna_before": before["ctdna_pct"],
                        "ctdna_after": after["ctdna_pct"],
                        "visible_at_start": bool(visible) if kind == "emergent" else None,
                    })
    return pd.DataFrame(intervals), pd.DataFrame(events)


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    intervals, events = build()
    intervals.to_csv(RESULTS / "longitudinal_intervals.csv", index=False)
    events.to_csv(RESULTS / "longitudinal_events.csv", index=False)
    logger.info("%d intervals from %d patients; %d with both ends informative",
                len(intervals), intervals["patient"].nunique(),
                int(intervals["informative"].sum()))
    logger.info("\n%s", pd.crosstab(
        intervals["treatment_class"], intervals["informative"]).to_string())
    kept = events[events["informative"]]
    logger.info("\n%s", pd.crosstab(kept["kind"], kept["treatment_class"]).to_string())


if __name__ == "__main__":
    main()
