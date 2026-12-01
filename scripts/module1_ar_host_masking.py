"""The screening background has a ceiling, and published dose-response shows it.

The variant map was built in LNCaP, which carries AR T878A. If a variant's
benefit runs through the same channel T878A already opens, that background has
nothing left to give it and the screen reads the variant as inert. This is
testable without any new experiment: one published panel measured twenty-four
AR mutants against four steroids, as single mutants and as double mutants on a
T878A background, so the marginal effect of adding a substitution can be read
on both backgrounds.

Two things follow. The marginal gain of H875Y on progesterone collapses from
tenfold on wild type to nothing on T878A, which is the quantitative form of
the blind spot. And across the single mutants, sensitivity to a steroid the
wild-type receptor barely responds to should predict which alleles our model
under-predicts, because that is the axis the enzalutamide screen does not read.

Source: Lallous et al., Genome Biology 17, 10 (2016), Table 2. Values are
EC50 in nM; the assay tested up to 500 nM, so ">500" is right-censored and is
entered at the 500 nM bound. Ranks are used throughout for that reason.

Output: results/ligand_panel.csv, results/ligand_epistasis.csv,
        results/ligand_residuals.csv
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from scipy import stats

from model_utils import PRIMARY_OUTCOME, RESULTS, TERMS_JOINT, fit_binomial, \
    load_modelled, predict_count

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger(__name__)

CEILING = 500.0

# Table 2 of ref. 41, transcribed in full. None marks ">500 nM".
PANEL: Dict[str, Dict[str, Optional[float]]] = {
    "WT":          {"dht": 0.05, "estradiol": None, "progesterone": 104.0, "cortisol": None},
    "L702H":       {"dht": 8.00, "estradiol": None, "progesterone": 172.0, "cortisol": 25.0},
    "V716M":       {"dht": 0.14, "estradiol": None, "progesterone": 329.0, "cortisol": None},
    "V731M":       {"dht": 0.09, "estradiol": None, "progesterone": 115.0, "cortisol": None},
    "W742L":       {"dht": 33.60, "estradiol": None, "progesterone": None, "cortisol": None},
    "W742C":       {"dht": 4.74, "estradiol": None, "progesterone": 293.0, "cortisol": None},
    "H875Y":       {"dht": 0.14, "estradiol": 68.0, "progesterone": 10.20, "cortisol": None},
    "H875Q":       {"dht": 0.43, "estradiol": None, "progesterone": None, "cortisol": None},
    "F877L":       {"dht": 0.08, "estradiol": None, "progesterone": None, "cortisol": None},
    "T878A":       {"dht": 0.06, "estradiol": 144.0, "progesterone": 0.57, "cortisol": None},
    "T878S":       {"dht": 0.02, "estradiol": 100.0, "progesterone": 0.53, "cortisol": None},
    "D880E":       {"dht": 0.11, "estradiol": None, "progesterone": 177.0, "cortisol": None},
    "L882I":       {"dht": 0.20, "estradiol": None, "progesterone": None, "cortisol": None},
    "S889G":       {"dht": 0.37, "estradiol": 230.0, "progesterone": 17.20, "cortisol": None},
    "D891H":       {"dht": 0.12, "estradiol": 173.0, "progesterone": 31.0, "cortisol": None},
    "E894K":       {"dht": 0.25, "estradiol": None, "progesterone": 143.0, "cortisol": None},
    "M896V":       {"dht": 4.50, "estradiol": None, "progesterone": None, "cortisol": None},
    "M896T":       {"dht": None, "estradiol": None, "progesterone": None, "cortisol": None},
    "E898G":       {"dht": 0.45, "estradiol": None, "progesterone": None, "cortisol": None},
    "T919S":       {"dht": 0.03, "estradiol": None, "progesterone": 123.0, "cortisol": None},
    "H875Q/T919S": {"dht": 0.18, "estradiol": None, "progesterone": None, "cortisol": None},
    "T878A/S889G": {"dht": 0.12, "estradiol": 94.0, "progesterone": 0.36, "cortisol": None},
    "T878A/D891H": {"dht": 0.40, "estradiol": 100.0, "progesterone": 0.49, "cortisol": None},
    "H875Y/T878A": {"dht": 1.26, "estradiol": 63.0, "progesterone": 0.66, "cortisol": 105.0},
    "F877L/T878A": {"dht": 0.81, "estradiol": None, "progesterone": 5.70, "cortisol": None},
}

STEROIDS = ("dht", "estradiol", "progesterone", "cortisol")

# Each double mutant pairs a substitution with the LNCaP background allele.
DOUBLES = {
    "H875Y/T878A": ("H875Y", "T878A"),
    "T878A/S889G": ("S889G", "T878A"),
    "T878A/D891H": ("D891H", "T878A"),
    "F877L/T878A": ("F877L", "T878A"),
}


def value(construct: str, steroid: str) -> float:
    """EC50 in nM, with the censored bound entered at 500."""
    raw = PANEL[construct][steroid]
    return CEILING if raw is None else float(raw)


def censored(construct: str, steroid: str) -> bool:
    return PANEL[construct][steroid] is None


def panel_frame() -> pd.DataFrame:
    rows = []
    for construct, values in PANEL.items():
        row: Dict[str, object] = {
            "construct": construct,
            "is_double": "/" in construct,
        }
        for steroid in STEROIDS:
            row[f"ec50_{steroid}"] = value(construct, steroid)
            row[f"censored_{steroid}"] = censored(construct, steroid)
            # Fold more sensitive than the wild-type receptor.
            row[f"gain_{steroid}"] = value("WT", steroid) / value(construct, steroid)
        rows.append(row)
    return pd.DataFrame(rows)


def epistasis() -> pd.DataFrame:
    """Marginal effect of one substitution on two backgrounds."""
    rows: List[Dict[str, object]] = []
    for double, (added, background) in DOUBLES.items():
        for steroid in STEROIDS:
            on_wt = value("WT", steroid) / value(added, steroid)
            on_background = value(background, steroid) / value(double, steroid)
            rows.append({
                "added_substitution": added,
                "background": background,
                "steroid": steroid,
                "ec50_wild_type": value("WT", steroid),
                "ec50_added_alone": value(added, steroid),
                "ec50_background": value(background, steroid),
                "ec50_double": value(double, steroid),
                "fold_gain_on_wild_type": on_wt,
                "fold_gain_on_background": on_background,
                "log2_masking": float(np.log2(on_background) - np.log2(on_wt)),
                "any_value_censored": any(
                    censored(c, steroid) for c in ("WT", added, background, double)
                ),
            })
    return pd.DataFrame(rows)


def residual_test() -> pd.DataFrame:
    """Does atypical-steroid sensitivity predict which alleles we under-predict?

    The model is fitted as everywhere else, and the residual is the observed
    patient count minus the predicted one summed over nucleotide routes. Only
    single mutants are used, and only those the map scores, so codon 878 is
    absent by construction.
    """
    frame = load_modelled()
    fit = fit_binomial(frame, PRIMARY_OUTCOME, TERMS_JOINT, "joint")
    frame = frame.copy()
    frame["predicted"] = predict_count(frame, fit, TERMS_JOINT)
    by_aa = frame.groupby("aa_change").agg(
        observed=(PRIMARY_OUTCOME, "max"), predicted=("predicted", "sum")
    )
    singles = [c for c in PANEL if "/" not in c and c != "WT"]
    rows = []
    for construct in singles:
        if construct not in by_aa.index:
            continue
        record = by_aa.loc[construct]
        rows.append({
            "construct": construct,
            "observed": float(record["observed"]),
            "predicted": float(record["predicted"]),
            "residual": float(record["observed"] - record["predicted"]),
            "progesterone_gain": value("WT", "progesterone") / value(construct, "progesterone"),
            "cortisol_gain": value("WT", "cortisol") / value(construct, "cortisol"),
            "estradiol_gain": value("WT", "estradiol") / value(construct, "estradiol"),
            "dht_gain": value("WT", "dht") / value(construct, "dht"),
            "atypical_steroid": max(
                value("WT", steroid) / value(construct, steroid)
                for steroid in ("progesterone", "cortisol", "estradiol")
            ),
        })
    return pd.DataFrame(rows)


# Table 1 of ref. 43: 44 further mutants, assayed by the same group in the same
# reporter system but with its own wild-type calibration (progesterone 144 nM
# against 104 nM in ref. 41), so fold gains are taken within each panel.
PANEL_2021_WT = {"dht": 0.14, "estradiol": None, "progesterone": 144.0,
                 "cortisol": None}
PANEL_2021: Dict[str, Dict[str, Optional[float]]] = {
    "T576A": {"dht": 0.12, "estradiol": None, "progesterone": 115.0},
    "K581R": {"dht": None, "estradiol": None, "progesterone": None},
    "A587V": {"dht": 0.06, "estradiol": None, "progesterone": 168.0},
    "A588S": {"dht": 1.15, "estradiol": None, "progesterone": None},
    "L595M": {"dht": 0.14, "estradiol": None, "progesterone": 167.0},
    "C620Y": {"dht": None, "estradiol": None, "progesterone": None},
    "R630Q": {"dht": 0.10, "estradiol": None, "progesterone": 151.0},
    "K631T": {"dht": 0.05, "estradiol": None, "progesterone": 118.0},
    "E666D": {"dht": 0.11, "estradiol": None, "progesterone": 269.0},
    "Q671R": {"dht": 0.05, "estradiol": None, "progesterone": 170.0},
    "G684A": {"dht": 0.17, "estradiol": None, "progesterone": 148.0},
    "K721E": {"dht": 0.27, "estradiol": None, "progesterone": None},
    "A722T": {"dht": 0.67, "estradiol": None, "progesterone": None},
    "L723F": {"dht": 42.66, "estradiol": None, "progesterone": None},
    "G725D": {"dht": 31.12, "estradiol": None, "progesterone": None},
    "L745F": {"dht": 23.27, "estradiol": None, "progesterone": None},
    "A749T": {"dht": 17.56, "estradiol": None, "progesterone": None},
    "A749V": {"dht": 140.3, "estradiol": None, "progesterone": None},
    "M750I": {"dht": None, "estradiol": None, "progesterone": None},
    "G751S": {"dht": 0.11, "estradiol": None, "progesterone": 134.0},
    "F755L": {"dht": 0.66, "estradiol": None, "progesterone": None},
    "T756A": {"dht": 0.43, "estradiol": None, "progesterone": None},
    "N757D": {"dht": 2.67, "estradiol": None, "progesterone": None},
    "V758A": {"dht": 0.07, "estradiol": None, "progesterone": None},
    "V758I": {"dht": 0.09, "estradiol": None, "progesterone": None},
    "S760P": {"dht": 3.33, "estradiol": None, "progesterone": None},
    "Y764C": {"dht": 0.40, "estradiol": None, "progesterone": None},
    "S783N": {"dht": 0.09, "estradiol": None, "progesterone": 162.0},
    "S792P": {"dht": None, "estradiol": None, "progesterone": None},
    "Q799E": {"dht": 0.05, "estradiol": None, "progesterone": 147.0},
    "I800T": {"dht": 0.55, "estradiol": None, "progesterone": None},
    "R847G": {"dht": 0.17, "estradiol": None, "progesterone": 267.0},
    "S866P": {"dht": None, "estradiol": None, "progesterone": None},
    "V867M": {"dht": 4.62, "estradiol": None, "progesterone": None},
    "E873Q": {"dht": None, "estradiol": None, "progesterone": None},
    "D880G": {"dht": 0.85, "estradiol": None, "progesterone": None},
    "L881Q": {"dht": 40.58, "estradiol": None, "progesterone": None},
    "M887I": {"dht": 0.17, "estradiol": None, "progesterone": 253.0},
    "D891N": {"dht": 0.07, "estradiol": 134.2, "progesterone": 135.0},
    "A897T": {"dht": 0.15, "estradiol": None, "progesterone": 154.0},
    "Q903R": {"dht": 0.74, "estradiol": None, "progesterone": None},
    "G910E": {"dht": 0.25, "estradiol": None, "progesterone": None},
    "K911R": {"dht": 0.11, "estradiol": None, "progesterone": 295.0},
    "Q920R": {"dht": 0.15, "estradiol": None, "progesterone": 320.0},
}


def extension_scores() -> pd.DataFrame:
    """Atypical-steroid score for the 2021 panel, normalised within that panel.

    Hydrocortisone is censored for every construct including the wild type, so
    it carries no information here and contributes a gain of one; estradiol is
    informative for a single mutant. The panel is therefore mostly a test of
    whether the measure's null predictions hold, not of its positives.
    """
    rows = []
    for construct, values in PANEL_2021.items():
        gains = {}
        for steroid in ("progesterone", "estradiol", "cortisol"):
            wild = PANEL_2021_WT.get(steroid)
            mutant = values.get(steroid)
            gains[steroid] = (CEILING if wild is None else wild) / (
                CEILING if mutant is None else mutant
            )
        rows.append({
            "construct": construct,
            "panel": "2021",
            "progesterone_gain": gains["progesterone"],
            "estradiol_gain": gains["estradiol"],
            "cortisol_gain": gains["cortisol"],
            "atypical_steroid": max(gains.values()),
        })
    return pd.DataFrame(rows)


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 250)

    panel = panel_frame()
    panel.to_csv(RESULTS / "ligand_panel.csv", index=False)

    masking = epistasis()
    masking.to_csv(RESULTS / "ligand_epistasis.csv", index=False)
    progesterone = masking[masking["steroid"] == "progesterone"]
    logger.info("\n%s", progesterone.round(3).to_string())
    direction = int((progesterone["log2_masking"] < 0).sum())
    logger.info(
        "progesterone: marginal gain is smaller on the T878A background for "
        "%d of %d substitutions", direction, len(progesterone),
    )

    residuals = residual_test()
    residuals["panel"] = "2016"

    # Out-of-sample extension: 44 further mutants from the same group, no
    # overlap with the panel the measure was built on.
    extension = extension_scores()
    frame = load_modelled()
    fit = fit_binomial(frame, PRIMARY_OUTCOME, TERMS_JOINT, "joint")
    frame = frame.copy()
    frame["predicted"] = predict_count(frame, fit, TERMS_JOINT)
    by_aa = frame.groupby("aa_change").agg(
        observed=(PRIMARY_OUTCOME, "max"), predicted=("predicted", "sum")
    )
    extension = extension[extension["construct"].isin(by_aa.index)].copy()
    extension["observed"] = extension["construct"].map(by_aa["observed"])
    extension["predicted"] = extension["construct"].map(by_aa["predicted"])
    extension["residual"] = extension["observed"] - extension["predicted"]
    logger.info("2021 panel: %d of %d constructs inside the modelled set, "
                "%d with any atypical gain above 1.2",
                len(extension), len(PANEL_2021),
                int((extension["atypical_steroid"] > 1.2).sum()))

    combined = pd.concat([residuals, extension], ignore_index=True)
    combined.to_csv(RESULTS / "ligand_residuals.csv", index=False)
    for scope, subset in (("2016 panel", residuals), ("2021 panel", extension),
                          ("both panels", combined)):
        if subset["atypical_steroid"].nunique() < 2:
            continue
        rho, pvalue = stats.spearmanr(subset["atypical_steroid"], subset["residual"])
        logger.info("%s: n = %d, rho = %.3f, P = %.4f", scope, len(subset), rho, pvalue)
    logger.info("\n%s", residuals.round(3).to_string())

    # Thirteen of the seventeen alleles are censored at no gain, so the
    # correlation rests on heavy ties and a permutation null is the honest
    # test. The anchors are then dropped: a measure that only recovers the two
    # alleles it was built to explain has predicted nothing.
    rng = np.random.default_rng(20260104)
    anchors = ("L702H", "H875Y")
    scopes = {
        "all single mutants": residuals,
        "anchors set aside": residuals[~residuals["construct"].isin(anchors)],
        "independent 2021 panel": extension,
        "both panels pooled": combined,
    }
    rows = []
    for scope, frame in scopes.items():
        for column in ("progesterone_gain", "cortisol_gain", "dht_gain",
                       "atypical_steroid"):
            # The 2021 panel reports no DHT-normalised gain of its own.
            if column not in frame.columns:
                continue
            x = frame[column].to_numpy(float)
            y = frame["residual"].to_numpy(float)
            if len(np.unique(x)) < 2:
                continue
            # A panel that does not report this steroid leaves NaNs, and a
            # permutation count against a NaN statistic silently returns zero.
            usable = ~(np.isnan(x) | np.isnan(y))
            if usable.sum() < 4 or len(np.unique(x[usable])) < 2:
                continue
            x, y = x[usable], y[usable]
            rho = float(stats.spearmanr(x, y).statistic)
            if not np.isfinite(rho):
                continue
            null = np.array([
                stats.spearmanr(rng.permutation(x), y).statistic
                for _ in range(20000)
            ])
            rows.append({
                "scope": scope,
                "predictor": column,
                "n": int(usable.sum()),
                "n_informative": int((x != 1.0).sum()),
                "n_carried": int((frame["observed"] > 0).sum()),
                "spearman_rho": rho,
                "p_permutation": float((np.abs(null) >= abs(rho) - 1e-12).mean()),
            })
    table = pd.DataFrame(rows)
    table.to_csv(RESULTS / "ligand_residual_tests.csv", index=False)
    logger.info("\n%s", table.round(4).to_string())


if __name__ == "__main__":
    main()
