"""Can MSK-CHORD supply a MET-inhibitor-treated resistance cohort? No, and why.

The proposal was to refit the MET model in patients who actually received
crizotinib, capmatinib or tepotinib, and ask whether the drug-advantage term
recovers the weight it lacks in the untreated pan-cancer read-out.

It cannot be done in this resource, and the reason is structural rather than a
matter of sample size: MSK sequences one tumour, near diagnosis, and targeted
therapy follows. A variant selected by a MET inhibitor is therefore invisible,
because the sample predates the drug.

Output: outcome_analysis/tables/met_treated_feasibility.csv
"""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd
from scipy import stats

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data/external/msk_chord_met"
TABLES = ROOT / "outcome_analysis/tables"

INHIBITORS = "CRIZOTINIB|CAPMATINIB|TEPOTINIB|SAVOLITINIB"
KINASE = range(1078, 1346)
RESISTANCE = (1092, 1094, 1163, 1195, 1200, 1228, 1230, 1250)


def main() -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    calls = pd.read_csv(RAW / "met_mutations.csv").dropna(subset=["proteinChange"])
    events = pd.read_csv(RAW / "events.csv", low_memory=False)

    treatment = events[events["eventType"].eq("Treatment")].dropna(subset=["AGENT"]).copy()
    treatment["agent"] = treatment["AGENT"].astype(str).str.upper()
    treatment["start"] = pd.to_numeric(treatment["start"], errors="coerce")
    inhibitor = treatment[treatment["agent"].str.contains(INHIBITORS)]
    before = set(inhibitor.loc[inhibitor["start"] < 0, "patientId"])
    after = set(inhibitor.loc[inhibitor["start"] >= 0, "patientId"]) - before

    calls = calls.copy()
    calls["aa_change"] = calls["proteinChange"].str.replace(r"^p\.", "", regex=True)
    missense = calls[calls["aa_change"].str.match(r"^[A-Z]\d+[A-Z]$")].copy()
    missense["codon"] = missense["aa_change"].str.extract(r"(\d+)").astype(int)
    kinase = missense[missense["codon"].isin(KINASE)]

    everyone = set(calls["patientId"])
    untreated = everyone - before
    hit_before = {p for p in before if p in set(
        kinase.loc[kinase["codon"].isin(RESISTANCE), "patientId"])}
    hit_untreated = {p for p in untreated if p in set(
        kinase.loc[kinase["codon"].isin(RESISTANCE), "patientId"])}

    table = [
        ("MET-mutant lung patients", len(everyone)),
        ("with any MET inhibitor recorded", inhibitor["patientId"].nunique()),
        ("inhibitor started before the sequenced sample", len(before)),
        ("inhibitor started only after the sequenced sample", len(after)),
        ("kinase-domain missense calls, all patients", len(kinase)),
        ("kinase-domain missense calls in post-inhibitor samples", int(
            kinase["patientId"].isin(before).sum())),
        ("established resistance codon, post-inhibitor patients",
         f"{len(hit_before)}/{len(before)}"),
        ("established resistance codon, other patients",
         f"{len(hit_untreated)}/{len(untreated)}"),
    ]

    odds, pvalue = stats.fisher_exact(
        [
            [len(hit_before), len(before) - len(hit_before)],
            [len(hit_untreated), len(untreated) - len(hit_untreated)],
        ]
    )
    table.append(("Fisher odds ratio, resistance codon by prior exposure", round(float(odds), 2)))
    table.append(("Fisher P", f"{pvalue:.3g}"))

    frame = pd.DataFrame(table, columns=["quantity", "value"])
    frame.to_csv(TABLES / "met_treated_feasibility.csv", index=False)
    print(frame.to_string(index=False))
    logger.info(
        "verdict: %d patients sequenced after a MET inhibitor, carrying %d kinase-domain "
        "calls between them; a three-term refit needs an order of magnitude more",
        len(before), int(kinase["patientId"].isin(before).sum()),
    )


if __name__ == "__main__":
    main()
