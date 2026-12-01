"""Pre-specified hold-out test of the ligand blind-spot correction.

Figure 4d of the manuscript reports that non-canonical steroid gain tracks the
discovery cohort's under-prediction (Spearman rho = 0.74, 0.59 with the two
hotspot anchors set aside). That is a correlation computed where the model was
fitted, and the steroid term is already inside the branching model's in vivo
drive, so it cannot settle whether the correction predicts anything.

This script turns it into a prediction made before the answer is seen:

  A. Freeze the test, using only the Lallous 2016 pharmacology panel. The
     dual-background collapse of a variant's steroid gain -- its gain on
     wild-type AR divided by its marginal gain on the already-saturated T878A
     host -- is measurable for exactly four single mutants. Two are clinical
     hotspots and serve as anchors; the other two, S889G and D891H, are the
     test set. The thirteen panel singles with no non-canonical steroid gain
     are the negative control, because a correction in log10(gain) leaves them
     untouched by construction.
  B. Calibrate the correction on one anchor alone, H875Y, in the discovery
     cohort. Nothing from the test variants or the external cohorts enters.
  C. Unblind on two cohorts that never contributed to the fit: 2,527
     timeline-confirmed post-ARPI mCRPC patients and the 621 ctDNA-positive
     patients of phase III Alliance A031201. Report expected carriers before
     correction, after correction, and observed.
  D. Test the direction that the correction asserts -- steroid-gain variants
     are under-predicted relative to no-gain variants -- by exact permutation
     over the fifteen non-anchor panel variants, in the discovery cohort where
     the claim was raised and in each held-out cohort where it is tested.
  E. Test the mechanism the correction names, by splitting the discovery cohort
     into abiraterone-exposed and steroid-naive arms.
  F. Ask the 555 informative serial plasma intervals whether steroid-gain
     clones emerge or persist preferentially under steroid-raising therapy.

Nothing here is written back into the manuscript or into results/.

Output: holdout_calibration/tables/*.csv
"""

from __future__ import annotations

import itertools
import logging
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import special, stats

from model_utils import (
    COUNTS,
    HOTSPOTS,
    PRIMARY_OUTCOME,
    TERMS_JOINT,
    fit_binomial,
    load_modelled,
    predict_count,
)

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data/external"
PROCESSED = ROOT / "data/processed"
OUT = ROOT / "holdout_calibration"
TABLES = OUT / "tables"

# The panel's wild-type reference EC50 per ligand, from Lallous 2016 Table 1.
# A censored reading (>500 nM) is held at 500 and flagged, so a "gain" built on
# it is a lower bound rather than a measurement.
LIGANDS = ("progesterone", "cortisol", "estradiol")
HOST = "T878A"
ANCHOR = "H875Y"          # pre-specified calibration anchor
N_DISCOVERY = 452         # informative enzalutamide-class discovery patients
N_ARPI = 2527             # timeline-confirmed post-ARPI external mCRPC
N_TRIAL = 621             # ctDNA-positive Alliance A031201


# ==============================================================================
# A. Freeze the test on in vitro data alone
# ==============================================================================


def dual_background_panel() -> pd.DataFrame:
    """Steroid gain on wild-type AR and marginal gain on the T878A host.

    For a variant v the panel measures EC50(v) on wild-type AR and EC50(T878A/v)
    on the T878A host. Gain is always relative to the host the variant sits on,
    so the wild-type gain is EC50(WT)/EC50(v) and the host gain is
    EC50(T878A)/EC50(T878A/v). Their ratio is how much of the variant's apparent
    steroid gain the activated host hides.
    """
    panel = pd.read_csv(ROOT / "results/ligand_panel.csv").set_index("construct")
    rows: List[Dict[str, object]] = []
    for construct in panel.index:
        if panel.loc[construct, "is_double"] or construct == "WT":
            continue
        # The panel names a double by the order the authors wrote it, so the
        # T878A host appears as either side of the slash.
        double = next(
            (name for name in (f"{HOST}/{construct}", f"{construct}/{HOST}")
             if name in panel.index),
            None,
        )
        record: Dict[str, object] = {"aa_change": construct}
        for ligand in LIGANDS:
            ec50 = f"ec50_{ligand}"
            wt_gain = float(panel.loc["WT", ec50]) / float(panel.loc[construct, ec50])
            record[f"wt_gain_{ligand}"] = wt_gain
            record[f"censored_{ligand}"] = bool(panel.loc[construct, f"censored_{ligand}"])
            if double is not None:
                host_gain = float(panel.loc[HOST, ec50]) / float(panel.loc[double, ec50])
                record[f"host_gain_{ligand}"] = host_gain
                record[f"collapse_{ligand}"] = wt_gain / host_gain
        record["double_construct"] = double
        rows.append(record)

    frame = pd.DataFrame(rows).set_index("aa_change")
    # The variant's non-canonical steroid gain is the strongest of the three
    # non-androgen ligands, floored at 1: a variant that only loses sensitivity
    # has no gain to unmask.
    frame["wt_steroid_gain"] = frame[[f"wt_gain_{l}" for l in LIGANDS]].max(axis=1).clip(lower=1.0)
    # The collapse is read on the ligand that carries the wild-type gain.
    best = frame[[f"wt_gain_{l}" for l in LIGANDS]].idxmax(axis=1).str.replace("wt_gain_", "")
    frame["driving_ligand"] = best
    frame["host_collapse"] = [
        frame.loc[v, f"collapse_{best[v]}"] if f"collapse_{best[v]}" in frame.columns
        and np.isfinite(frame.loc[v].get(f"collapse_{best[v]}", np.nan))
        else np.nan
        for v in frame.index
    ]
    # The gain on the host, read on whichever ligand carries the wild-type gain,
    # so panel a plots the pair that the collapse ratio is built from.
    frame["host_gain_driving"] = [
        frame.loc[v].get(f"host_gain_{best[v]}", np.nan) for v in frame.index
    ]
    frame["has_dual_background"] = frame["host_collapse"].notna()
    return frame


def prespecify() -> pd.DataFrame:
    """Assign every panel single mutant to a group, from in vitro data only."""
    panel = dual_background_panel()
    modelled = set(load_modelled()["aa_change"])

    def group(variant: str) -> str:
        gain = panel.loc[variant, "wt_steroid_gain"]
        if gain <= 1.0:
            return "control: no non-canonical steroid gain"
        if variant in HOTSPOTS:
            return "anchor: steroid gain, established hotspot"
        return "test: steroid gain, not a hotspot"

    panel["group"] = [group(v) for v in panel.index]
    panel["in_model"] = [v in modelled for v in panel.index]
    panel["is_calibration_anchor"] = panel.index == ANCHOR
    panel = panel[panel["in_model"]].copy()
    keep = [
        "group", "wt_steroid_gain", "driving_ligand", "host_gain_driving",
        "host_collapse", "has_dual_background", "is_calibration_anchor",
        "double_construct",
        "wt_gain_progesterone", "wt_gain_cortisol", "wt_gain_estradiol",
        "host_gain_progesterone", "censored_progesterone",
    ]
    out = panel[[c for c in keep if c in panel.columns]].sort_values(
        ["group", "wt_steroid_gain"], ascending=[True, False]
    )
    out.to_csv(TABLES / "prespecification.csv")
    logger.info("pre-specified groups:\n%s", out.to_string())
    return out


# ==============================================================================
# B. Per-cohort expected counts, and the single-anchor calibration
# ==============================================================================


def single_draw_arrival_fit(frame: pd.DataFrame) -> Tuple[pd.DataFrame, int]:
    """Refit on patients contributing exactly one plasma draw.

    The external cohorts sequence a patient once. A model fitted on the
    discovery cohort's repeated draws predicts the chance of ever seeing an
    allele in a patient followed over several draws, which over-states a
    single-sample cohort by roughly fourfold. Restricting the fit to the
    single-draw discovery patients puts both sides on the same footing; this is
    the same arrival-rate correction used in module1_calibration_and_met_clinical.py.
    """
    calls = pd.read_csv(PROCESSED / "ar_discovery_calls.csv")
    cohort = pd.read_excel(
        RAW / "virtanen2025/mmc2.xlsx", sheet_name="S1 - Cohort", header=1
    )
    cohort["patient"] = cohort["Sample"].astype(str).str.split("-").str[0]
    cohort["ctdna"] = pd.to_numeric(cohort["ctDNA%"], errors="coerce")
    exposed = cohort[["Enzalutamide", "Apalutamide"]].isin(("Yes", "Partial")).any(axis=1)
    draws = cohort[(cohort["ctdna"] >= 2.0) & exposed].groupby("patient")["Sample"].nunique()
    single = set(draws[draws == 1].index)
    n_single = len(single)

    subset = calls[
        calls["patient"].astype(str).isin(single)
        & calls["passes_uniform"]
        & calls["prior_enz_class"]
    ]
    per_snv = subset.groupby("snv_id")["patient"].nunique()
    frame = frame.copy()
    frame["k_single"] = frame["snv_id"].map(per_snv).fillna(0).astype(int)
    fit = fit_binomial(frame, "k_single", TERMS_JOINT, "single draw", n_at_risk=n_single)
    frame["p_single"] = (
        predict_count(frame, fit, TERMS_JOINT, n_at_risk=n_single) / n_single
    )
    logger.info(
        "single-draw arrival fit on %d patients, %d allele observations",
        n_single, int(frame["k_single"].sum()),
    )
    return frame, n_single


def observed_counts() -> Dict[str, pd.Series]:
    """Observed distinct carriers per amino-acid change, per cohort."""
    strat = pd.read_csv(PROCESSED / "ar_external_cbioportal_stratified.csv")
    arpi = strat[strat["patient_arpi"] == True]
    trial = pd.read_excel(
        RAW / "a031201/ccr-25-2779_supplementary_data_s3_suppds3.xlsx", header=1
    )
    trial = trial[trial["Hugo_Symbol"] == "AR"].copy()
    trial["aa_change"] = trial["HGVSp_Short"].str.replace("p.", "", regex=False)
    return {
        "external post-ARPI mCRPC": arpi.groupby("aa_change")["canonical_pid"].nunique(),
        "Alliance A031201 trial": trial.groupby("aa_change")["subject_name"].nunique(),
    }


def build_expectations() -> pd.DataFrame:
    """One row per panel variant: expected and observed carriers in each cohort."""
    spec = pd.read_csv(TABLES / "prespecification.csv", index_col=0)
    frame = load_modelled()

    # Discovery expectation uses the cohort's own multi-draw fit, because that
    # is the quantity Fig. 4d's residual was computed against.
    fit_discovery = fit_binomial(frame, PRIMARY_OUTCOME, TERMS_JOINT, "discovery")
    frame["p_discovery"] = (
        predict_count(frame, fit_discovery, TERMS_JOINT, n_at_risk=N_DISCOVERY)
        / N_DISCOVERY
    )
    frame, _ = single_draw_arrival_fit(frame)

    by_aa = frame.groupby("aa_change").agg(
        p_discovery=("p_discovery", "sum"),
        p_single=("p_single", "sum"),
        observed_discovery=(PRIMARY_OUTCOME, "max"),
    )
    for label, series in observed_counts().items():
        by_aa[f"observed::{label}"] = by_aa.index.map(series).fillna(0.0)

    table = spec.join(by_aa, how="left")
    table["expected::discovery (fit in sample)"] = N_DISCOVERY * table["p_discovery"]
    table["expected::external post-ARPI mCRPC"] = N_ARPI * table["p_single"]
    table["expected::Alliance A031201 trial"] = N_TRIAL * table["p_single"]
    table["observed::discovery (fit in sample)"] = table["observed_discovery"]
    return table


def calibrate_gamma(table: pd.DataFrame) -> pd.DataFrame:
    """Logit-scale correction coefficient implied by each steroid-gain variant.

    The correction is logit(p_corrected) = logit(p) + gamma * log10(steroid
    gain). Solving it for one variant whose observed and expected counts are
    both known gives the gamma that variant alone implies. The pre-specified
    primary value is the one implied by H875Y in the discovery cohort; the rest
    are reported so the spread between anchors is visible rather than buried.
    """
    rows: List[Dict[str, object]] = []
    for variant in table.index:
        gain = float(table.loc[variant, "wt_steroid_gain"])
        if gain <= 1.0:
            continue
        expected = float(table.loc[variant, "expected::discovery (fit in sample)"])
        observed = float(table.loc[variant, "observed::discovery (fit in sample)"])
        if expected <= 0 or observed <= 0:
            implied = np.nan
        else:
            shift = special.logit(observed / N_DISCOVERY) - special.logit(
                expected / N_DISCOVERY
            )
            implied = shift / np.log10(gain)
        rows.append({
            "variant": variant,
            "group": table.loc[variant, "group"],
            "wt_steroid_gain": gain,
            "host_collapse": table.loc[variant, "host_collapse"],
            "expected_discovery": expected,
            "observed_discovery": observed,
            "implied_gamma": implied,
            "is_primary_anchor": variant == ANCHOR,
        })
    frame = pd.DataFrame(rows).sort_values("wt_steroid_gain", ascending=False)
    frame.to_csv(TABLES / "anchor_calibration.csv", index=False)
    logger.info("implied gamma per steroid-gain variant:\n%s", frame.to_string(index=False))
    return frame


# ==============================================================================
# C. Unblind: expected before, expected after, observed
# ==============================================================================


def apply_correction(probability: np.ndarray, gain: np.ndarray, gamma: float) -> np.ndarray:
    """Raise a variant's arrival probability by gamma * log10(steroid gain)."""
    safe = np.clip(probability, 1e-12, 1 - 1e-12)
    return special.expit(special.logit(safe) + gamma * np.log10(np.clip(gain, 1.0, None)))


def unblind(table: pd.DataFrame, gamma: float) -> pd.DataFrame:
    """Carrier counts per variant, before and after the frozen correction.

    Alliance A031201 is intentionally excluded from VUS hold-out count evaluation
    because its published tables report only pre-curated actionable calls rather
    than unfiltered domain-wide VUS (such as S889G or D891H).
    """
    cohorts = [
        ("discovery (fit in sample)", N_DISCOVERY, "p_discovery"),
        ("external post-ARPI mCRPC", N_ARPI, "p_single"),
    ]
    rows: List[Dict[str, object]] = []
    for label, denom, column in cohorts:
        probability = table[column].to_numpy(float)
        gain = table["wt_steroid_gain"].to_numpy(float)
        corrected = apply_correction(probability, gain, gamma)
        observed = table[f"observed::{label}"].to_numpy(float)
        for i, variant in enumerate(table.index):
            before = denom * probability[i]
            after = denom * corrected[i]
            rows.append({
                "cohort": label,
                "n_at_risk": denom,
                "variant": variant,
                "group": table.loc[variant, "group"],
                "wt_steroid_gain": gain[i],
                "observed": observed[i],
                "expected_uncorrected": before,
                "expected_corrected": after,
                "abs_error_uncorrected": abs(before - observed[i]),
                "abs_error_corrected": abs(after - observed[i]),
                "error_reduction": abs(before - observed[i]) - abs(after - observed[i]),
            })
    frame = pd.DataFrame(rows)
    frame.to_csv(TABLES / "holdout_carrier_counts.csv", index=False)
    return frame


def summarise_unblinding(counts: pd.DataFrame, gamma: float) -> pd.DataFrame:
    """Group-level totals: does the correction move expectation toward truth?"""
    rows: List[Dict[str, object]] = []
    for (cohort, group), part in counts.groupby(["cohort", "group"], sort=False):
        rows.append({
            "cohort": cohort,
            "group": group,
            "gamma": gamma,
            "n_variants": len(part),
            "observed_total": part["observed"].sum(),
            "expected_total_uncorrected": part["expected_uncorrected"].sum(),
            "expected_total_corrected": part["expected_corrected"].sum(),
            "mae_uncorrected": part["abs_error_uncorrected"].mean(),
            "mae_corrected": part["abs_error_corrected"].mean(),
            "n_variants_improved": int((part["error_reduction"] > 1e-9).sum()),
            "n_variants_worsened": int((part["error_reduction"] < -1e-9).sum()),
        })
    frame = pd.DataFrame(rows)
    frame["verdict"] = np.where(
        frame["mae_corrected"] < frame["mae_uncorrected"] - 1e-9, "correction helps",
        np.where(
            frame["mae_corrected"] > frame["mae_uncorrected"] + 1e-9,
            "correction hurts", "no change by construction",
        ),
    )
    frame.to_csv(TABLES / "holdout_summary.csv", index=False)
    logger.info("unblinding summary:\n%s", frame.to_string(index=False))
    return frame


# ==============================================================================
# D. The direction the correction asserts, tested by exact permutation
# ==============================================================================


def log_ratio(observed: np.ndarray, expected: np.ndarray) -> np.ndarray:
    """log2 observed-to-expected with a half-count on both sides.

    Several panel variants are observed zero times and a few have expectations
    far below one, so a bare ratio is either infinite or undefined. The half
    stabilises both ends and is applied identically to every variant.
    """
    return np.log2((observed + 0.5) / (expected + 0.5))


def exact_permutation(values: np.ndarray, is_test: np.ndarray) -> Dict[str, float]:
    """One-sided exact test that the test group sits above the control group.

    With fifteen variants and two in the test set there are 105 possible
    assignments, so the null is enumerated rather than sampled. The statistic
    is the difference in means; the smallest attainable P is 1/105 = 0.0095.
    """
    n_test = int(is_test.sum())
    index = np.arange(len(values))
    observed = values[is_test].mean() - values[~is_test].mean()
    at_least = 0
    total = 0
    for combination in itertools.combinations(index, n_test):
        mask = np.zeros(len(values), dtype=bool)
        mask[list(combination)] = True
        statistic = values[mask].mean() - values[~mask].mean()
        total += 1
        if statistic >= observed - 1e-12:
            at_least += 1
    return {
        "difference_in_mean_log2_ratio": float(observed),
        "n_permutations": float(total),
        "p_one_sided": float(at_least / total),
    }


def directional_test(counts: pd.DataFrame) -> pd.DataFrame:
    """Are steroid-gain non-hotspots under-predicted, relative to no-gain ones?

    Two scalings of the expectation are reported. The single-draw arrival fit
    rests on only 23 calls in 13 patients, so its intercept is thin and the
    absolute level of every expected count inherits that noise. Rescaling the
    expectations within a cohort so that they sum to the observed total removes
    the intercept entirely and leaves only the question at issue: whether the
    steroid-gain variants are under-predicted *relative to* the no-gain
    variants. That scale-free version is the primary test; the raw version is
    kept so the two can be compared.
    """
    rows: List[Dict[str, object]] = []
    for cohort, part in counts.groupby("cohort", sort=False):
        part = part[~part["group"].str.startswith("anchor")].copy()
        observed = part["observed"].to_numpy(float)
        expected = part["expected_uncorrected"].to_numpy(float)
        is_test = part["group"].str.startswith("test").to_numpy()
        total_expected = expected.sum()
        scalings = [
            ("scale-free (expectations rescaled to the observed total)",
             expected * observed.sum() / total_expected if total_expected > 0 else expected),
            ("raw (absolute expected counts)", expected),
        ]
        for scaling, values in scalings:
            ratio = log_ratio(observed, values)
            result = exact_permutation(ratio, is_test)
            rows.append({
                "cohort": cohort,
                "scaling": scaling,
                "n_variants": len(part),
                "n_test": int(is_test.sum()),
                "n_control": int((~is_test).sum()),
                "mean_log2_ratio_test": float(ratio[is_test].mean()),
                "mean_log2_ratio_control": float(ratio[~is_test].mean()),
                "observed_test": float(observed[is_test].sum()),
                "expected_test": float(values[is_test].sum()),
                **result,
            })
    frame = pd.DataFrame(rows)
    frame.to_csv(TABLES / "directional_test.csv", index=False)
    logger.info("directional test:\n%s", frame.to_string(index=False))
    return frame


def secondary_panel_2021(table: pd.DataFrame) -> pd.DataFrame:
    """Repeat the directional test with the independent 2021 ligand panel.

    A second published panel scored a further 38 AR variants for steroid
    response. It is a different assay and so is kept out of the primary test,
    but it supplies one more non-hotspot variant with a clear non-canonical
    gain -- D891N, 3.7-fold on estradiol -- and the same prediction applies to
    it. Reporting it separately keeps the pre-specified test intact while
    showing what a third test variant does to the conclusion.
    """
    residuals = pd.read_csv(ROOT / "results/ligand_residuals.csv")
    panel = residuals[residuals["panel"].astype(str) == "2021"].set_index("construct")
    frame = load_modelled()
    fit = fit_binomial(frame, PRIMARY_OUTCOME, TERMS_JOINT, "discovery")
    frame["p_discovery"] = (
        predict_count(frame, fit, TERMS_JOINT, n_at_risk=N_DISCOVERY) / N_DISCOVERY
    )
    frame, _ = single_draw_arrival_fit(frame)
    by_aa = frame.groupby("aa_change").agg(
        p_discovery=("p_discovery", "sum"),
        p_single=("p_single", "sum"),
        observed_discovery=(PRIMARY_OUTCOME, "max"),
    )
    for label, series in observed_counts().items():
        by_aa[f"observed::{label}"] = by_aa.index.map(series).fillna(0.0)

    joined = panel.join(by_aa, how="inner")
    # A gain within a few per cent of 1 is assay noise, not an unmasked ligand
    # response; the threshold is set before the counts are looked at.
    joined["is_test"] = joined["atypical_steroid"] >= 1.5
    rows: List[Dict[str, object]] = []
    for cohort, denom, column in [
        ("discovery (fit in sample)", N_DISCOVERY, "p_discovery"),
        ("external post-ARPI mCRPC", N_ARPI, "p_single"),
        ("Alliance A031201 trial", N_TRIAL, "p_single"),
    ]:
        observed_column = (
            "observed_discovery" if cohort.startswith("discovery")
            else f"observed::{cohort}"
        )
        observed = joined[observed_column].to_numpy(float)
        expected = denom * joined[column].to_numpy(float)
        scaled = expected * observed.sum() / expected.sum() if expected.sum() > 0 else expected
        ratio = log_ratio(observed, scaled)
        is_test = joined["is_test"].to_numpy()
        if 0 < is_test.sum() < len(is_test):
            result = exact_permutation(ratio, is_test)
        else:
            result = {"difference_in_mean_log2_ratio": np.nan,
                      "n_permutations": np.nan, "p_one_sided": np.nan}
        rows.append({
            "cohort": cohort,
            "panel": "independent 2021 panel",
            "n_variants": len(joined),
            "n_test": int(is_test.sum()),
            "test_variants": ", ".join(joined.index[is_test]),
            "observed_test": float(observed[is_test].sum()),
            "expected_test_scaled": float(scaled[is_test].sum()),
            "mean_log2_ratio_test": float(ratio[is_test].mean()),
            "mean_log2_ratio_control": float(ratio[~is_test].mean()),
            **result,
        })
    out = pd.DataFrame(rows)
    out.to_csv(TABLES / "secondary_panel_2021.csv", index=False)
    logger.info("independent 2021 panel:\n%s", out.to_string(index=False))
    return out


# ==============================================================================
# E. The mechanism: abiraterone exposure against steroid-naive
# ==============================================================================


def steroid_stratification(table: pd.DataFrame) -> pd.DataFrame:
    """Carrier rates in abiraterone-exposed and steroid-naive discovery arms.

    The correction's premise is that abiraterone plus prednisone supplies the
    progesterone and cortisol these variants have gained sensitivity to. If so
    the test variants should be enriched in the exposed arm. Denominators are
    the informative patient counts for each arm, so a patient contributes to
    one arm only when a variant could have been called in them.
    """
    calls = pd.read_csv(PROCESSED / "ar_discovery_calls.csv")
    sizes = pd.read_csv(PROCESSED / "ar_cohort_summary.csv").set_index("cohort")
    arms = [
        ("abiraterone-exposed", "prior_abiraterone", "discovery_abiraterone_any"),
        ("steroid-naive", "prior_enz_no_steroid", "discovery_enz_no_steroid"),
    ]
    passing = calls[calls["passes_uniform"]]
    counts: Dict[str, pd.Series] = {}
    denominators: Dict[str, int] = {}
    for label, flag, cohort in arms:
        subset = passing[passing[flag] == True]
        counts[label] = subset.groupby("aa_change")["patient"].nunique()
        denominators[label] = int(sizes.loc[cohort, "patients_informative"])

    rows: List[Dict[str, object]] = []
    for variant in table.index:
        exposed = float(counts["abiraterone-exposed"].get(variant, 0))
        naive = float(counts["steroid-naive"].get(variant, 0))
        n_exposed = denominators["abiraterone-exposed"]
        n_naive = denominators["steroid-naive"]
        odds, p_value = stats.fisher_exact(
            [[exposed, n_exposed - exposed], [naive, n_naive - naive]]
        )
        rows.append({
            "variant": variant,
            "group": table.loc[variant, "group"],
            "wt_steroid_gain": table.loc[variant, "wt_steroid_gain"],
            "carriers_abiraterone_exposed": exposed,
            "n_abiraterone_exposed": n_exposed,
            "carriers_steroid_naive": naive,
            "n_steroid_naive": n_naive,
            "odds_ratio": float(odds),
            "fisher_p": float(p_value),
        })
    frame = pd.DataFrame(rows)

    # Pooled test across the pre-specified test group, and across controls.
    pooled: List[Dict[str, object]] = []
    for group, part in frame.groupby("group", sort=False):
        exposed = part["carriers_abiraterone_exposed"].sum()
        naive = part["carriers_steroid_naive"].sum()
        odds, p_value = stats.fisher_exact([
            [exposed, part["n_abiraterone_exposed"].iloc[0] - exposed],
            [naive, part["n_steroid_naive"].iloc[0] - naive],
        ])
        pooled.append({
            "variant": f"POOLED {group}",
            "group": group,
            "wt_steroid_gain": np.nan,
            "carriers_abiraterone_exposed": exposed,
            "n_abiraterone_exposed": part["n_abiraterone_exposed"].iloc[0],
            "carriers_steroid_naive": naive,
            "n_steroid_naive": part["n_steroid_naive"].iloc[0],
            "odds_ratio": float(odds),
            "fisher_p": float(p_value),
        })
    frame = pd.concat([frame, pd.DataFrame(pooled)], ignore_index=True)
    frame.to_csv(TABLES / "steroid_stratification.csv", index=False)
    logger.info(
        "steroid stratification (pooled rows):\n%s",
        frame[frame["variant"].str.startswith("POOLED")].to_string(index=False),
    )
    return frame


# ==============================================================================
# F. Serial plasma: emergence and persistence under steroid-raising therapy
# ==============================================================================


def longitudinal(table: pd.DataFrame) -> pd.DataFrame:
    """Clonal behaviour of steroid-gain alleles across the serial draws."""
    events = pd.read_csv(ROOT / "results/longitudinal_events.csv")
    intervals = pd.read_csv(ROOT / "results/longitudinal_intervals.csv")
    informative = intervals[intervals["informative"]]
    exposure = informative.groupby("treatment_class").size().to_dict()

    steroid_raising = ("abiraterone", "both")
    rows: List[Dict[str, object]] = []
    groups = {
        "anchor: steroid gain, established hotspot": None,
        "test: steroid gain, not a hotspot": None,
        "control: no non-canonical steroid gain": None,
    }
    for group in groups:
        members = set(table.index[table["group"] == group])
        part = events[events["aa_change"].isin(members) & events["informative"]]
        emergent = part[part["kind"] == "emergent"]
        persisting = part[part["kind"] == "persisting"]
        cleared = part[part["kind"] == "cleared"]
        on_steroid = emergent[emergent["treatment_class"].isin(steroid_raising)]
        rows.append({
            "group": group,
            "n_alleles_in_group": len(members),
            "n_alleles_ever_seen": int(part["aa_change"].nunique()),
            "emergent_events": len(emergent),
            "emergent_under_steroid_raising": len(on_steroid),
            "emergent_under_enzalutamide_class": int(
                (emergent["treatment_class"] == "enzalutamide class").sum()
            ),
            "emergent_under_taxane": int((emergent["treatment_class"] == "taxane").sum()),
            "emergent_under_no_new_agent": int(
                (emergent["treatment_class"] == "no new agent").sum()
            ),
            "persisting_events": len(persisting),
            "cleared_events": len(cleared),
            "retention_rate": (
                len(persisting) / (len(persisting) + len(cleared))
                if len(persisting) + len(cleared) else np.nan
            ),
        })
    frame = pd.DataFrame(rows)

    # Fisher test: do steroid-gain alleles emerge preferentially under
    # abiraterone, against the intervals where no steroid-raising agent began?
    test_members = set(table.index[table["group"].str.startswith("test")])
    anchor_members = set(table.index[table["group"].str.startswith("anchor")])
    extra: List[Dict[str, object]] = []
    for label, members in [
        ("test group (S889G, D891H)", test_members),
        ("anchors (L702H, H875Y)", anchor_members),
        ("test + anchors", test_members | anchor_members),
    ]:
        part = events[
            events["aa_change"].isin(members)
            & events["informative"]
            & (events["kind"] == "emergent")
        ]
        on_steroid = int(part["treatment_class"].isin(steroid_raising).sum())
        other = len(part) - on_steroid
        n_steroid = sum(exposure.get(k, 0) for k in steroid_raising)
        n_other = sum(v for k, v in exposure.items() if k not in steroid_raising)
        odds, p_value = stats.fisher_exact([
            [on_steroid, n_steroid - on_steroid], [other, n_other - other]
        ])
        extra.append({
            "group": f"EMERGENCE TEST: {label}",
            "n_alleles_in_group": len(members),
            "emergent_events": len(part),
            "emergent_under_steroid_raising": on_steroid,
            "n_steroid_raising_intervals": n_steroid,
            "n_other_intervals": n_other,
            "odds_ratio": float(odds),
            "fisher_p": float(p_value),
        })
    frame = pd.concat([frame, pd.DataFrame(extra)], ignore_index=True)
    frame.to_csv(TABLES / "longitudinal_steroid_alleles.csv", index=False)
    logger.info("longitudinal:\n%s", frame.to_string(index=False))
    return frame


# ==============================================================================
# Sensitivity across the choice of anchor
# ==============================================================================


def anchor_sensitivity(table: pd.DataFrame, implied: pd.DataFrame) -> pd.DataFrame:
    """Repeat the unblinding for every defensible choice of gamma."""
    anchors = implied[implied["group"].str.startswith("anchor")]
    options: List[Tuple[str, float]] = [
        (f"primary, {ANCHOR} anchor only", float(
            implied.loc[implied["variant"] == ANCHOR, "implied_gamma"].iloc[0])),
    ]
    for _, row in anchors.iterrows():
        if row["variant"] != ANCHOR:
            options.append((f"sensitivity, {row['variant']} anchor only",
                            float(row["implied_gamma"])))
    options.append(("sensitivity, mean of both anchors",
                    float(anchors["implied_gamma"].mean())))
    options.append(("sensitivity, no correction", 0.0))

    rows: List[Dict[str, object]] = []
    for label, gamma in options:
        counts = unblind(table, gamma)
        for cohort, part in counts.groupby("cohort", sort=False):
            test = part[part["group"].str.startswith("test")]
            rows.append({
                "anchor_choice": label,
                "gamma": gamma,
                "cohort": cohort,
                "test_observed": test["observed"].sum(),
                "test_expected": test["expected_corrected"].sum(),
                "test_mae": test["abs_error_corrected"].mean(),
                "all_nonanchor_mae": part[
                    ~part["group"].str.startswith("anchor")
                ]["abs_error_corrected"].mean(),
            })
    frame = pd.DataFrame(rows)
    frame.to_csv(TABLES / "anchor_sensitivity.csv", index=False)
    logger.info("anchor sensitivity:\n%s", frame.to_string(index=False))
    return frame


def main() -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    prespecify()
    table = build_expectations()
    table.to_csv(TABLES / "variant_expectations.csv")
    implied = calibrate_gamma(table)

    gamma = float(implied.loc[implied["variant"] == ANCHOR, "implied_gamma"].iloc[0])
    logger.info("pre-specified gamma from %s alone: %.3f", ANCHOR, gamma)
    counts = unblind(table, gamma)
    summarise_unblinding(counts, gamma)
    directional_test(counts)
    secondary_panel_2021(table)
    steroid_stratification(table)
    longitudinal(table)
    anchor_sensitivity(table, implied)
    # unblind() is called last with the primary gamma so the saved per-variant
    # table matches the pre-specified analysis rather than the final sensitivity.
    unblind(table, gamma)
    logger.info("tables written to %s", TABLES)


if __name__ == "__main__":
    main()
