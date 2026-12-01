"""How much of the concentration gap does differential persistence account for?

Two results in this paper sit side by side without being joined. The three
leading alleles carry 75.0% of patient-allele observations where the
per-variant model predicts 37.3%; separately, an allele among the dominant
three is still detectable at the next draw in 75% of carriers against 31% for
everything else. This asks whether the second quantity is large enough to
produce the first.

It cannot be read off the two percentages directly. Patients are counted once
however many times they are sampled, and 310 of the 452 at-risk patients have
a single informative draw. A clone that persists longer is therefore more
likely to be caught by an intermittent sampling schedule even at the same
arrival rate, and how much more depends on that schedule. The accounting below
uses the real one: 452 patients, 637 informative draws.

Each variant is a two-state chain over a patient's draws, with per-interval
arrival probability a and per-interval persistence q. Its stationary
prevalence is a / (a + 1 - q), so the chance of being seen at least once in n
draws is 1 - (1 - prevalence)(1 - a)^(n-1). Arrival is taken proportional to
the joint model's predicted count, which is built from per-variant properties
alone; persistence is measured from the serial intervals. Comparing a common
persistence against a group-specific one isolates what persistence contributes.

This is a decomposition, not an independent prediction: the persistence
difference is measured on the same alleles whose counts it is asked to
explain. It is reported with L702H removed from the estimate, and with the
codon-742 alleles removed from the comparison group, because each carries much
of its own side.

Output: results/persistence_accounting.csv
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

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

ROOT = Path(__file__).resolve().parent.parent
VIRTANEN = ROOT / "data/external/virtanen2025/mmc2.xlsx"
MIN_CTDNA_PCT = 2.0
EXPOSED = ("Yes", "Partial")
N_BOOTSTRAP = 2000
SEED = 20260105


def sampling_schedule() -> np.ndarray:
    """Informative draws per at-risk patient, which sets the detection chances."""
    samples = pd.read_excel(VIRTANEN, sheet_name="S1 - Cohort", header=1)
    samples["patient"] = samples["Sample"].str.split("-").str[0]
    samples["ctdna"] = pd.to_numeric(samples["ctDNA%"], errors="coerce")
    exposed = samples[["Enzalutamide", "Apalutamide"]].isin(EXPOSED).any(axis=1)
    kept = samples[(samples["ctdna"] >= MIN_CTDNA_PCT) & exposed]
    draws = kept.groupby("patient")["Sample"].nunique().to_numpy()
    logger.info("%d patients, %d informative draws", draws.size, int(draws.sum()))
    return draws


def interval_persistence() -> pd.DataFrame:
    """Per-interval persistence, by allele group, from the serial data."""
    events = pd.read_csv(RESULTS / "longitudinal_events.csv", dtype={"patient": str})
    events = events[events["informative"]
                    & events["kind"].isin(["cleared", "persisting"])].copy()
    # A loss counts only where the clone would still have been visible.
    share = events["vaf_before"] / events["ctdna_before"]
    visible = share * events["ctdna_after"] >= 1.0
    events = events[(events["kind"] == "persisting") | visible]
    events["dominant"] = events["aa_change"].isin(HOTSPOTS)
    events["codon"] = events["aa_change"].str.extract(r"(\d+)")[0].astype(int)
    return events


def rate(events: pd.DataFrame) -> float:
    if events.empty:
        return float("nan")
    return float((events["kind"] == "persisting").mean())


def bootstrap_rates(events: pd.DataFrame, dominant: bool) -> np.ndarray:
    """Resample patients, not intervals: one man contributes several draws.

    Each patient reduces to how many of his intervals persisted and how many
    he contributed, so a resample is two sums over integer arrays rather than
    a thousand concatenations of small frames.
    """
    rng = np.random.default_rng(SEED)
    subset = events[events["dominant"] == dominant]
    per_patient = subset.groupby("patient")["kind"].agg(
        kept=lambda k: int((k == "persisting").sum()), total="size"
    )
    kept = per_patient["kept"].to_numpy(float)
    total = per_patient["total"].to_numpy(float)
    picks = rng.integers(0, len(kept), (N_BOOTSTRAP, len(kept)))
    return kept[picks].sum(axis=1) / total[picks].sum(axis=1)


def adjusted_persistence(events: pd.DataFrame) -> pd.DataFrame:
    """Does the group difference survive clone size and tumour content?

    A dominant allele is typically larger at the earlier draw, and a larger
    clone is easier to see again. The group term is therefore refitted beside
    the starting clone fraction, the tumour content at both ends and the drug
    class begun in the interval, with the interval resampled by patient.
    """
    import statsmodels.api as sm

    frame = events.copy()
    frame["persisting"] = (frame["kind"] == "persisting").astype(float)
    frame["log_start"] = np.log10(
        np.clip(frame["vaf_before"] / frame["ctdna_before"], 1e-3, None)
    )
    frame["arpi"] = frame["treatment_class"].isin(
        ["enzalutamide class", "abiraterone", "both"]
    ).astype(float)
    frame = frame.dropna(subset=["log_start", "ctdna_before", "ctdna_after"])
    terms = ["dominant", "log_start", "ctdna_before", "ctdna_after", "arpi"]
    design = sm.add_constant(frame[terms].astype(float))
    model = sm.GLM(frame["persisting"], design,
                   family=sm.families.Binomial()).fit(cov_type="HC0")

    rng = np.random.default_rng(SEED)
    patients = frame["patient"].unique()
    index = {p: frame.index[frame["patient"] == p] for p in patients}
    draws = []
    for _ in range(300):
        pick = rng.choice(patients, len(patients), replace=True)
        rows = np.concatenate([index[p] for p in pick])
        pooled = frame.loc[rows]
        if pooled["persisting"].nunique() < 2 or pooled["dominant"].nunique() < 2:
            continue
        try:
            boot = sm.GLM(
                pooled["persisting"],
                sm.add_constant(pooled[terms].astype(float), has_constant="add"),
                family=sm.families.Binomial(),
            ).fit()
            draws.append(float(boot.params["dominant"]))
        except Exception:
            continue
    draws = np.array(draws)
    rows_out = []
    for term in terms:
        rows_out.append({
            "term": term,
            "log_odds": float(model.params[term]),
            "odds_ratio": float(np.exp(model.params[term])),
            "p_robust": float(model.pvalues[term]),
            "n_intervals": len(frame),
        })
    if draws.size:
        rows_out[0]["odds_ratio_boot_low"] = float(np.exp(np.quantile(draws, 0.025)))
        rows_out[0]["odds_ratio_boot_high"] = float(np.exp(np.quantile(draws, 0.975)))
        rows_out[0]["p_boot"] = float(
            2 * min((draws <= 0).mean(), (draws > 0).mean())
        )
    return pd.DataFrame(rows_out)


def expected_counts(arrival: np.ndarray, persistence: np.ndarray,
                    draws: np.ndarray,
                    burn_in: Optional[int] = None) -> np.ndarray:
    """Expected distinct patients carrying each variant, given the schedule.

    Prevalence at the first draw is the chain's stationary value, which assumes
    the process has been running long enough to settle. Passing burn_in instead
    starts every patient variant-free that many intervals before the first
    draw, which is the pessimistic assumption for a long-lived clone: after B
    steps from absent the prevalence is only pi (1 - (q - a)^B).
    """
    # Arrival is a probability. The calibration bisection can propose scales
    # that push it past one, and an unbounded (q - a) then explodes when it is
    # raised to the burn-in power, so it is clipped before anything else.
    arrival = np.clip(arrival, 0.0, 1.0)
    prevalence = arrival / (arrival + 1.0 - persistence)
    if burn_in is not None:
        decay = np.clip(persistence - arrival, -1.0, 1.0)
        prevalence = prevalence * (1.0 - decay ** burn_in)
    counts = np.zeros_like(arrival)
    for n in draws:
        counts += 1.0 - (1.0 - prevalence) * (1.0 - arrival) ** (n - 1)
    return counts


def top_share(counts: np.ndarray, k: int = 3) -> float:
    ordered = np.sort(counts)[::-1]
    return float(ordered[:k].sum() / counts.sum())


TRACKED = ("L702H", "H875Y", "V716M")


def scenario(frame: pd.DataFrame, draws: np.ndarray, q_dominant: float,
             q_other: float, label: str, target: float,
             burn_in: Optional[int] = None,
             scale: Optional[float] = None) -> Dict[str, object]:
    """Expected counts under one pair of persistence probabilities.

    The arrival scale is recalibrated for every scenario so that the expected
    number of carriers matches the cohort, which makes the shares comparable:
    changing persistence then redistributes carriers rather than adding them.
    """
    persistence = np.where(frame["dominant"], q_dominant, q_other)
    # The shares are invariant to the arrival scale to first order, and
    # arrivals are of order 1e-4, so a resample can reuse a fixed scale
    # instead of recalibrating inside the loop.
    if scale is None:
        scale = calibrate(frame, draws, persistence, target, burn_in)
    arrival = frame["arrival"].to_numpy() * scale
    counts = expected_counts(arrival, persistence, draws, burn_in)
    tracked = frame["aa_change"].isin(TRACKED).to_numpy()
    row: Dict[str, object] = {
        "scenario": label,
        "burn_in_intervals": "stationary" if burn_in is None else burn_in,
        "persistence_dominant": q_dominant,
        "persistence_other": q_other,
        "expected_carriers": float(counts.sum()),
        # The three alleles patients actually carry most, held fixed across
        # scenarios rather than re-ranked, which is the comparison that matters.
        "tracked_share": float(counts[tracked].sum() / counts.sum()),
        "top3_share_self_ranked": top_share(counts),
    }
    for allele in TRACKED:
        row[f"predicted_{allele}"] = float(
            counts[frame["aa_change"] == allele].sum()
        )
    return row


def calibrate(frame: pd.DataFrame, draws: np.ndarray, persistence: np.ndarray,
              target: float, burn_in: Optional[int] = None) -> float:
    """Scale arrival so the expected number of carriers matches the cohort."""
    low, high = 1e-9, 1e9
    for _ in range(200):
        mid = np.sqrt(low * high)
        total = expected_counts(
            frame["arrival"].to_numpy() * mid, persistence, draws, burn_in,
        ).sum()
        if total > target:
            high = mid
        else:
            low = mid
    return float(np.sqrt(low * high))


def main() -> None:
    draws = sampling_schedule()
    events = interval_persistence()

    variants = load_modelled()
    fit = fit_binomial(variants, PRIMARY_OUTCOME, TERMS_JOINT, "joint")
    variants = variants.copy()
    variants["predicted"] = predict_count(variants, fit, TERMS_JOINT)
    frame = variants.groupby("aa_change").agg(
        arrival=("predicted", "sum"), observed=(PRIMARY_OUTCOME, "max"),
    ).reset_index()
    frame["dominant"] = frame["aa_change"].isin(HOTSPOTS)
    observed_total = float(frame["observed"].sum())
    observed_share = top_share(frame["observed"].to_numpy())
    logger.info("observed: %d carriers across amino-acid changes, top-3 share %.3f",
                observed_total, observed_share)

    pooled = rate(events)
    q_hot = rate(events[events["dominant"]])
    q_other = rate(events[~events["dominant"]])
    logger.info("per-interval persistence: dominant %.3f (n=%d), other %.3f (n=%d), "
                "pooled %.3f", q_hot, int(events["dominant"].sum()),
                q_other, int((~events["dominant"]).sum()), pooled)

    observed_tracked = float(
        frame.loc[frame["aa_change"].isin(TRACKED), "observed"].sum()
        / frame["observed"].sum()
    )
    logger.info("the three alleles patients carry most are %s, holding %.3f "
                "of carriers; the model's own top three are %s",
                ", ".join(TRACKED), observed_tracked,
                ", ".join(frame.nlargest(3, "arrival")["aa_change"]))

    rows: List[Dict[str, object]] = [
        scenario(frame, draws, pooled, pooled,
                 "one persistence for every allele", observed_total),
        scenario(frame, draws, q_hot, q_other,
                 "measured, by allele group", observed_total),
        scenario(frame, draws,
                 rate(events[(events["aa_change"] != "L702H")
                             & events["dominant"]]), q_other,
                 "measured, L702H out of the persistence estimate",
                 observed_total),
        scenario(frame, draws, q_hot,
                 rate(events[~events["dominant"]
                             & (events["codon"] != 742)]),
                 "measured, codon 742 out of the comparison group",
                 observed_total),
    ]

    # How much of this rests on assuming the process had settled before the
    # first draw? Starting every patient variant-free B intervals earlier is
    # the assumption least favourable to a long-lived clone.
    for burn_in in (1, 2, 5, 10):
        rows.append(scenario(frame, draws, pooled, pooled,
                             "one persistence for every allele",
                             observed_total, burn_in=burn_in))
        rows.append(scenario(frame, draws, q_hot, q_other,
                             "measured, by allele group",
                             observed_total, burn_in=burn_in))

    table = pd.DataFrame(rows)
    table["observed_tracked_share"] = observed_tracked
    base = float(table.loc[0, "tracked_share"])
    table["gap_closed"] = (
        (table["tracked_share"] - base) / (observed_tracked - base)
    )

    # Interval on the gap closed, resampling patients within each group.
    hot_draws = bootstrap_rates(events, True)
    other_draws = bootstrap_rates(events, False)
    fixed = calibrate(
        frame, draws,
        np.where(frame["dominant"], q_hot, q_other), observed_total,
    )
    shares = np.array([
        scenario(frame, draws, h, o, "boot", observed_total,
                 scale=fixed)["tracked_share"]
        for h, o in zip(hot_draws, other_draws)
    ])
    closed = (shares - base) / (observed_tracked - base)
    table.loc[1, "gap_closed_low"] = float(np.quantile(closed, 0.025))
    table.loc[1, "gap_closed_high"] = float(np.quantile(closed, 0.975))
    logger.info("gap closed on the tracked three: %.3f (95%% CI %.3f to %.3f)",
                float(table.loc[1, "gap_closed"]),
                float(np.quantile(closed, 0.025)),
                float(np.quantile(closed, 0.975)))

    adjusted = adjusted_persistence(events)
    adjusted.to_csv(RESULTS / "persistence_adjusted.csv", index=False)
    logger.info("\n%s", adjusted.round(4).to_string())

    table.to_csv(RESULTS / "persistence_accounting.csv", index=False)
    pd.set_option("display.width", 250)
    logger.info("\n%s", table.round(4).to_string())


if __name__ == "__main__":
    main()
