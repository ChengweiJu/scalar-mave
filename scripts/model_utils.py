"""Shared fitting and evaluation utilities for the AR hotspot models.

The dependent variable is the number of independent patients carrying a given AR
variant, out of the patients at risk in that cohort. Models are therefore
binomial with a logit link, which keeps every predicted count inside the cohort
and prevents the log-linear blow-up that unbounded count models produce at the
tail of the in vitro resistance scale.

Two further choices follow from the shape of the data:

* The in vitro function and resistance scores are arbitrary assay units with
  heavy tails (resistance skew 1.4, four variants beyond 10 on a median of 0.5),
  so they enter as rank-based inverse-normal scores. This preserves the ordering
  the assay actually establishes while removing the leverage of a few extremes.
* Mutation supply has a meaningful scale, so its natural-scale coefficient is
  also reported and tested against the value of 1 predicted if mutation
  probability acts multiplicatively.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import special, stats
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent.parent
COUNTS = ROOT / "data/processed/ar_discovery_counts.csv"
COHORTS = ROOT / "data/processed/ar_cohort_summary.csv"
COSMIC = ROOT / "data/external/cosmic/COSMIC_v3.4_SBS_GRCh38.txt"
RESULTS = ROOT / "results"

PRIMARY_OUTCOME = "n_patients_enz"
HOTSPOTS = ("L702H", "H875Y", "T878A")
SEED = 42
PROSTATE_SIGNATURES = ["SBS1", "SBS5", "SBS8", "SBS40a"]
COMPLEMENT = {"A": "T", "C": "G", "G": "C", "T": "A"}

# Patients at risk per outcome: cohort members with enough circulating tumour DNA
# for a variant to be detectable at the uniform calling floor.
AT_RISK_COHORT = {
    "n_patients_enz": "discovery_enz_class",
    "n_patients_abi_only": "discovery_abi_only",
    "n_patients_all": "discovery_all",
    "n_patients_raw": "discovery_all",
    "n_patients_heldout": "heldout_a031201",
}

TERMS_JOINT = ["q_log_mu", "q_function", "q_enz_resid"]
TERMS_MUTATION = ["q_log_mu"]
TERMS_INVITRO = ["q_function", "q_enz_resid"]

MODEL_SPECS: Dict[str, List[str]] = {
    "intercept": [],
    "mutation_only": TERMS_MUTATION,
    "invitro_only": TERMS_INVITRO,
    "joint": TERMS_JOINT,
}

PRETTY_TERMS = {
    "q_log_mu": "mutation supply",
    "q_function": "AR function without drug",
    "q_enz_resid": "enzalutamide advantage",
    "q_bav_resid": "bavdegalutamide advantage",
    "ln_mu": "mutation supply (natural-log scale)",
}


@dataclass(frozen=True)
class FitResult:
    """Summary of one fitted binomial model."""

    name: str
    terms: Tuple[str, ...]
    loglik: float
    aic: float
    bic: float
    params: Dict[str, float]
    pvalues: Dict[str, float]
    conf_int: Dict[str, Tuple[float, float]]
    n: int
    n_at_risk: int
    dispersion: float


def rank_normal(values: pd.Series) -> np.ndarray:
    """Rank-based inverse-normal (van der Waerden) scores, ties averaged.

    Missing values stay missing; ranks are computed among the observed values.
    """
    raw = values.to_numpy(float)
    out = np.full(raw.shape, np.nan)
    complete = np.isfinite(raw)
    if complete.sum() == 0:
        return out
    ranks = stats.rankdata(raw[complete], method="average")
    out[complete] = stats.norm.ppf(ranks / (complete.sum() + 1.0))
    return out


def orthogonalise(
    frame: pd.DataFrame, target: str, against: str, name: str
) -> pd.DataFrame:
    """Store the residual of `target` after linear regression on `against`.

    Rows missing either score (variants the in vitro map could not measure) are
    left as NaN rather than dropped, so the caller keeps a row per variant.
    """
    frame = frame.copy()
    x = frame[against].astype(float).to_numpy()
    y = frame[target].astype(float).to_numpy()
    complete = np.isfinite(x) & np.isfinite(y)
    frame[name] = np.nan
    if complete.sum() < 3:
        return frame
    design = np.column_stack([np.ones(complete.sum()), x[complete]])
    coefficients, *_ = np.linalg.lstsq(design, y[complete], rcond=None)
    frame.loc[complete, name] = y[complete] - design @ coefficients
    return frame


def standardise(frame: pd.DataFrame) -> pd.DataFrame:
    """Add the orthogonalised drug terms and all rank-normal model predictors."""
    frame = frame.copy()
    if {"enz_score", "function_score"} <= set(frame.columns):
        frame = orthogonalise(frame, "enz_score", "function_score", "enz_resid")
    if {"bav_score", "function_score"} <= set(frame.columns):
        frame = orthogonalise(frame, "bav_score", "function_score", "bav_resid")
    frame["log10_mu"] = frame["log_mu"].astype(float)
    for source, target in [
        ("log_mu", "q_log_mu"),
        ("function_score", "q_function"),
        ("enz_score", "q_enz"),
        ("enz_resid", "q_enz_resid"),
        ("bav_score", "q_bav"),
        ("bav_resid", "q_bav_resid"),
    ]:
        if source in frame.columns:
            frame[target] = rank_normal(frame[source])
    return frame


def at_risk_for(outcome: str) -> int:
    """Number of patients at risk for an outcome, from the cohort summary.

    The published-call outcome is deliberately unfiltered, so it takes the
    unfiltered denominator; every other outcome is counted only in samples with
    enough circulating tumour DNA and takes the informative denominator.
    """
    sizes = pd.read_csv(COHORTS).set_index("cohort")
    key = AT_RISK_COHORT[outcome]
    column = "patients" if outcome == "n_patients_raw" else "patients_informative"
    return int(sizes.loc[key, column])


def fit_binomial(
    frame: pd.DataFrame,
    outcome: str,
    terms: Sequence[str],
    name: str,
    n_at_risk: Optional[int] = None,
    link: str = "logit",
) -> FitResult:
    """Fit a binomial GLM with robust standard errors.

    The link is a logit throughout the main analysis. A complementary log-log
    link is available because it is the exact link for a Poisson arrival
    process, p = 1 - exp(-Lambda): under cloglog a coefficient on ln(mu) is the
    exponent relating mu to the arrival rate with no small-probability
    approximation, which is what the mutation-supply exponent is meant to be.
    """
    links = {"logit": sm.families.links.Logit(), "cloglog": sm.families.links.CLogLog()}
    total = n_at_risk if n_at_risk is not None else at_risk_for(outcome)
    successes = frame[outcome].astype(float).to_numpy()
    successes = np.minimum(successes, total)
    endog = np.column_stack([successes, total - successes])
    predictors = (
        frame[list(terms)].astype(float) if terms else pd.DataFrame(index=frame.index)
    )
    design = sm.add_constant(predictors, has_constant="add")
    glm = sm.GLM(endog, design, family=sm.families.Binomial(link=links[link]))
    model = glm.fit()
    robust = glm.fit(cov_type="HC0")
    intervals = np.asarray(robust.conf_int())
    names = list(design.columns)
    # Deviance, not Pearson, is reported as the dispersion diagnostic: a single
    # variant with a near-zero fitted probability dominates the Pearson
    # statistic and makes it read as catastrophic overdispersion.
    dispersion = float(model.deviance / model.df_resid)
    return FitResult(
        name=name,
        terms=tuple(terms),
        loglik=float(model.llf),
        aic=float(model.aic),
        bic=float(model.bic_llf),
        params={k: float(v) for k, v in zip(names, np.asarray(robust.params))},
        pvalues={k: float(v) for k, v in zip(names, np.asarray(robust.pvalues))},
        conf_int={
            k: (float(intervals[i][0]), float(intervals[i][1]))
            for i, k in enumerate(names)
        },
        n=len(successes),
        n_at_risk=total,
        dispersion=dispersion,
    )


def predict_count(
    frame: pd.DataFrame,
    fit: FitResult,
    terms: Sequence[str],
    n_at_risk: Optional[int] = None,
) -> np.ndarray:
    """Predicted expected patient count per variant, bounded by the cohort."""
    total = n_at_risk if n_at_risk is not None else fit.n_at_risk
    linear = np.full(len(frame), fit.params.get("const", 0.0))
    for term in terms:
        linear = linear + fit.params[term] * frame[term].astype(float).to_numpy()
    return total * special.expit(linear)


def binomial_loglik(y: np.ndarray, mean: np.ndarray, total: int) -> np.ndarray:
    """Per-observation binomial log-likelihood for predicted counts."""
    probability = np.clip(mean / total, 1e-12, 1 - 1e-12)
    return stats.binom.logpmf(np.minimum(y, total), total, probability)


def cross_validate(
    frame: pd.DataFrame,
    outcome: str,
    terms: Sequence[str],
    folds: int = 10,
    n_at_risk: Optional[int] = None,
) -> Dict[str, float]:
    """K-fold out-of-sample predictive log-likelihood and discrimination."""
    total = n_at_risk if n_at_risk is not None else at_risk_for(outcome)
    splitter = KFold(n_splits=folds, shuffle=True, random_state=SEED)
    held: List[float] = []
    predictions = np.zeros(len(frame))
    for train_index, test_index in splitter.split(frame):
        fit = fit_binomial(
            frame.iloc[train_index], outcome, terms, "cv", n_at_risk=total
        )
        mean = predict_count(frame.iloc[test_index], fit, terms, n_at_risk=total)
        predictions[test_index] = mean
        held.extend(
            binomial_loglik(
                frame.iloc[test_index][outcome].to_numpy(float), mean, total
            ).tolist()
        )
    observed = frame[outcome].to_numpy(float)
    detected = (observed > 0).astype(int)
    metrics = {
        "cv_loglik": float(np.sum(held)),
        "cv_loglik_per_variant": float(np.mean(held)),
    }
    if not terms:
        # An intercept-only model predicts a constant; any apparent ranking is
        # fold-to-fold intercept jitter, so no discrimination metric is reported.
        return metrics
    if 0 < detected.sum() < len(detected):
        metrics["cv_auc"] = float(roc_auc_score(detected, predictions))
    if detected.sum() > 2:
        seen = observed > 0
        metrics["cv_spearman_observed"] = float(
            stats.spearmanr(predictions[seen], observed[seen]).statistic
        )
    return metrics


def rank_metrics(
    frame: pd.DataFrame, fit: FitResult, terms: Sequence[str], outcome: str
) -> Dict[str, float]:
    """In-sample discrimination and calibration of predicted counts."""
    predicted = predict_count(frame, fit, terms)
    observed = frame[outcome].to_numpy(float)
    detected = (observed > 0).astype(int)
    metrics = {
        "n_variants": float(len(frame)),
        "n_observed": float(detected.sum()),
        "n_patients": float(observed.sum()),
        "max_predicted_count": float(predicted.max()),
        "total_predicted": float(predicted.sum()),
    }
    if 0 < detected.sum() < len(detected):
        metrics["auc"] = float(roc_auc_score(detected, predicted))
        order = np.argsort(-predicted)
        for k in (10, 25, 50):
            metrics[f"recall_at_{k}"] = float(
                detected[order][:k].sum() / max(1, detected.sum())
            )
    if detected.sum() > 2:
        seen = observed > 0
        metrics["spearman_observed"] = float(
            stats.spearmanr(predicted[seen], observed[seen]).statistic
        )
    return metrics


def evaluate_heldout(
    frame: pd.DataFrame,
    fit: FitResult,
    terms: Sequence[str],
    outcome: str = "n_patients_heldout",
) -> Dict[str, float]:
    """Evaluate a locked model on the held-out trial at amino-acid resolution.

    Held-out calls are reported as protein changes, so predicted counts are summed
    over the SNVs that reach the same amino acid. Observed counts are never
    weighted by mutation probability, which keeps the test independent of the
    quantity being evaluated.
    """
    total = at_risk_for(outcome)
    frame = frame.copy()
    frame["predicted"] = predict_count(frame, fit, terms, n_at_risk=total)
    missense = frame[frame["consequence"] == "missense"]
    by_aa = missense.groupby("aa_change").agg(
        predicted=("predicted", "sum"), observed=(outcome, "max")
    )
    detected = (by_aa["observed"] > 0).astype(int)
    metrics = {
        "heldout_n_aa_changes": float(len(by_aa)),
        "heldout_n_observed": float(detected.sum()),
        "heldout_n_patients": float(by_aa["observed"].sum()),
    }
    if 0 < detected.sum() < len(detected):
        metrics["heldout_auc"] = float(roc_auc_score(detected, by_aa["predicted"]))
    ranked = by_aa.sort_values("predicted", ascending=False)
    for k in (10, 25, 50):
        metrics[f"heldout_recall_at_{k}"] = float(
            (ranked["observed"].head(k) > 0).sum() / max(1, detected.sum())
        )
    if detected.sum() > 2:
        seen = by_aa["observed"] > 0
        metrics["heldout_spearman_observed"] = float(
            stats.spearmanr(
                by_aa.loc[seen, "predicted"], by_aa.loc[seen, "observed"]
            ).statistic
        )
    return metrics


def test_mutation_supply_exponent(
    frame: pd.DataFrame,
    outcome: str = PRIMARY_OUTCOME,
    n_at_risk: Optional[int] = None,
    link: str = "logit",
) -> Dict[str, float]:
    """Fit mutation supply on its natural scale and test the exponent against 1.

    Under a logit link, for the small probabilities seen here
    logit(p) ~= log(p) and a coefficient b on ln(mu) means p ~ mu**b. If the
    probability of generating a base change acted multiplicatively on the number
    of patients presenting the allele, b would be 1. The predictor is therefore
    the NATURAL log of mu; using log10 would move the multiplicative null to
    ln(10) = 2.303 and invite a sign-of-the-conclusion error.

    Under a cloglog link the same coefficient is the exponent exactly, with no
    small-probability approximation, so the two links together separate a real
    sub-multiplicative exponent from an artefact of the link.
    """
    frame = frame.copy()
    frame["ln_mu"] = np.log(10.0) * frame["log_mu"].astype(float)
    terms = ["ln_mu", "q_function", "q_enz_resid"]
    fit = fit_binomial(
        frame, outcome, terms, "natural-scale mutation supply", n_at_risk=n_at_risk,
        link=link,
    )
    beta = fit.params["ln_mu"]
    low, high = fit.conf_int["ln_mu"]
    standard_error = (high - low) / (2 * 1.959964)
    z = (beta - 1.0) / standard_error if standard_error > 0 else np.nan
    return {
        "beta_ln_mu": beta,
        "ci_lo": low,
        "ci_hi": high,
        "standard_error": standard_error,
        "p_vs_zero": fit.pvalues["ln_mu"],
        "z_vs_one": float(z),
        "p_vs_one": float(2 * stats.norm.sf(abs(z))) if np.isfinite(z) else np.nan,
        "multiplicative_null": 1.0,
    }


def robust_wald_test(
    frame: pd.DataFrame,
    outcome: str,
    full_terms: Sequence[str],
    reduced_terms: Sequence[str],
) -> Dict[str, float]:
    """Test the terms a reduced model drops, using the robust covariance.

    Likelihood-ratio tests are not used for these comparisons. Every variant row
    shares the same patients at risk and one patient can be a success in several
    rows, so the rows are not independent binomials and the naive likelihood is
    badly over-concentrated. The Wald test built on the HC0 covariance is the
    same inference already used for every reported coefficient.
    """
    dropped = [t for t in full_terms if t not in set(reduced_terms)]
    total = at_risk_for(outcome)
    successes = np.minimum(frame[outcome].astype(float).to_numpy(), total)
    endog = np.column_stack([successes, total - successes])
    design = sm.add_constant(frame[list(full_terms)].astype(float), has_constant="add")
    robust = sm.GLM(endog, design, family=sm.families.Binomial()).fit(cov_type="HC0")
    names = list(design.columns)
    restriction = np.zeros((len(dropped), len(names)))
    for row, term in enumerate(dropped):
        restriction[row, names.index(term)] = 1.0
    test = robust.wald_test(restriction, scalar=True)
    return {
        "dropped_terms": ",".join(dropped),
        "df": float(len(dropped)),
        "wald_chi2": float(np.asarray(test.statistic).ravel()[0]),
        "p_value": float(np.asarray(test.pvalue).ravel()[0]),
    }


def describe_fit(fit: FitResult) -> str:
    """One-line coefficient summary with 95% confidence intervals."""
    parts = []
    for term in fit.terms:
        low, high = fit.conf_int[term]
        parts.append(
            f"{term}={fit.params[term]:+.3f} [{low:+.3f},{high:+.3f}] "
            f"p={fit.pvalues[term]:.2g}"
        )
    return "; ".join(parts) if parts else "intercept only"


def load_modelled(
    path: Optional[Path] = None, missense_only: bool = True
) -> pd.DataFrame:
    """Load the analysis table restricted to modellable AR LBD SNVs.

    Only protein-altering substitutions are modelled. A synonymous change cannot
    alter ligand binding, so its in vitro function and resistance scores carry
    assay noise rather than signal, and including them lets the function term
    rank silent changes above missense ones. Synonymous and nonsense variants are
    instead reported as observational controls (see module1_descriptive_controls.py).
    """
    data = pd.read_csv(path or COUNTS)
    data = data[data["modelled"]]
    if missense_only:
        data = data[data["consequence"] == "missense"]
    return standardise(data.reset_index(drop=True))


def channel(context: str, ref: str, alt: str) -> Optional[str]:
    """Pyrimidine-normalised 96-channel key, or None if the row is unusable."""
    if len(context) != 3 or ref not in COMPLEMENT or alt not in COMPLEMENT:
        return None
    if context[1] != ref:
        return None
    if ref not in ("C", "T"):
        context = "".join(COMPLEMENT[b] for b in reversed(context))
        ref, alt = COMPLEMENT[ref], COMPLEMENT[alt]
    return f"{context[0]}[{ref}>{alt}]{context[2]}"


def demo() -> None:
    """Self-check for transforms, fitting, boundedness and channel logic."""
    rng = np.random.default_rng(SEED)
    n = 2500
    total = 450
    frame = pd.DataFrame(
        {
            "log_mu": rng.normal(size=n),
            "function_score": rng.normal(size=n),
        }
    )
    # Resistance strongly collinear with function, plus an independent component
    # that alone drives the counts, and a heavy tail to stress the transform.
    independent = rng.normal(size=n)
    frame["enz_score"] = (
        -0.9 * frame["function_score"] + 0.45 * independent + rng.pareto(3, size=n)
    )
    frame = standardise(frame)
    assert abs(np.corrcoef(frame["enz_resid"], frame["function_score"])[0, 1]) < 1e-8
    assert abs(float(np.mean(frame["q_log_mu"]))) < 0.05

    linear = -6.0 + 0.9 * frame["q_log_mu"] + 0.8 * frame["q_enz_resid"]
    probability = special.expit(linear)
    frame["y"] = rng.binomial(total, probability)
    fit = fit_binomial(frame, "y", TERMS_JOINT, "demo", n_at_risk=total)
    assert abs(fit.params["q_log_mu"] - 0.9) < 0.25, fit.params
    assert abs(fit.params["q_enz_resid"] - 0.8) < 0.25, fit.params
    assert fit.pvalues["q_function"] > 0.05, fit.pvalues
    assert fit.loglik > fit_binomial(frame, "y", [], "null", n_at_risk=total).loglik

    # Predictions must stay inside the cohort, which is the point of the change.
    predicted = predict_count(frame, fit, TERMS_JOINT, n_at_risk=total)
    assert predicted.max() <= total, predicted.max()
    assert (predicted >= 0).all()

    assert channel("ACG", "C", "T") == "A[C>T]G"
    assert channel("CGT", "G", "A") == "A[C>T]G"
    assert channel("ACG", "G", "T") is None

    # Mutation supply acting exactly multiplicatively must recover an exponent
    # of 1. This is the check that pins the null value of the exponent test.
    rate = rng.uniform(0.002, 0.05, size=n)
    linear_mult = np.log(rate) - 4.0
    mult = pd.DataFrame(
        {
            "log_mu": np.log10(rate),
            "function_score": rng.normal(size=n),
            "enz_score": rng.normal(size=n),
        }
    )
    mult = standardise(mult)
    mult["y"] = rng.binomial(total, special.expit(linear_mult))
    exponent = test_mutation_supply_exponent(mult, outcome="y", n_at_risk=total)
    assert abs(exponent["beta_ln_mu"] - 1.0) < 0.25, exponent
    assert exponent["p_vs_one"] > 0.05, exponent

    # The same data generated by an exact Poisson arrival process, read back
    # through the cloglog link, must also return an exponent of 1. Without this
    # the cloglog path could silently carry a scale error.
    arrival = rate * np.exp(-4.0)
    mult["y_cloglog"] = rng.binomial(total, -np.expm1(-arrival))
    for link, outcome in (("logit", "y"), ("cloglog", "y_cloglog")):
        checked = test_mutation_supply_exponent(
            mult, outcome=outcome, n_at_risk=total, link=link
        )
        assert abs(checked["beta_ln_mu"] - 1.0) < 0.25, (link, checked)

    print("model_utils demo ok")


if __name__ == "__main__":
    demo()
