"""Is the concentration gap biology, or compression by the rank-normal transform?

The primary model enters the in vitro scores as van der Waerden rank-normal
scores. That transform deliberately pulls in the right tail, so a variant whose
in vitro resistance is an extreme outlier is squeezed into a standard-normal
tail before it reaches the model. If the clinical concentration of recurrence is
produced by exactly those extreme variants, the transform could manufacture the
shortfall we attribute to a second, tumour-level process.

This module refits the joint model under specifications that preserve the tail
to different degrees and asks whether any of them reproduces the observed
concentration:

    rank_normal   van der Waerden scores (primary specification)
    raw           untransformed scores, standardised only
    winsor_99     raw, clipped at the 1st and 99th percentiles
    winsor_95     raw, clipped at the 5th and 95th percentiles
    spline        natural cubic spline on the raw scale, 4 df

The raw specification is also the population-genetics form: with a log-like link,
count proportional to exp(beta * s) is exponential growth under a selection
coefficient s, so it is the clonal-expansion link rather than a mere alternative
scaling.

Output: results/tail_specification.csv, results/tail_specification_report.md
"""

from __future__ import annotations

import logging
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
import patsy
from scipy import stats
from sklearn.metrics import roc_auc_score

from model_utils import (
    HOTSPOTS,
    PRIMARY_OUTCOME,
    RESULTS,
    at_risk_for,
    cross_validate,
    fit_binomial,
    load_modelled,
    predict_count,
)

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger(__name__)

TOP_K = (1, 3, 5, 10, 25)


def standardise_columns(frame: pd.DataFrame, columns: Sequence[str]) -> pd.DataFrame:
    """Centre and scale the named columns in place on a copy."""
    frame = frame.copy()
    for column in columns:
        values = frame[column].astype(float)
        spread = values.std(ddof=0)
        frame[column] = (values - values.mean()) / spread if spread > 0 else 0.0
    return frame


def build_specification(
    frame: pd.DataFrame, name: str
) -> Tuple[pd.DataFrame, List[str]]:
    """Return a frame carrying the predictors for one specification."""
    frame = frame.copy()
    if name == "rank_normal":
        return frame, ["q_log_mu", "q_function", "q_enz_resid"]

    if name == "raw":
        frame["s_function"] = frame["function_score"]
        frame["s_enz"] = frame["enz_resid"]
        frame = standardise_columns(frame, ["s_function", "s_enz"])
        return frame, ["q_log_mu", "s_function", "s_enz"]

    if name.startswith("winsor"):
        pct = float(name.split("_")[1])
        low, high = (100 - pct) / 2, 100 - (100 - pct) / 2
        for source, target in [
            ("function_score", "s_function"),
            ("enz_resid", "s_enz"),
        ]:
            values = frame[source].astype(float)
            frame[target] = values.clip(
                np.percentile(values, low), np.percentile(values, high)
            )
        frame = standardise_columns(frame, ["s_function", "s_enz"])
        return frame, ["q_log_mu", "s_function", "s_enz"]

    if name == "spline":
        terms: List[str] = ["q_log_mu"]
        for source, prefix in [("function_score", "fn"), ("enz_resid", "enz")]:
            basis = patsy.dmatrix(
                "cr(x, df=4) - 1",
                {"x": frame[source].astype(float).to_numpy()},
                return_type="dataframe",
            )
            for index in range(basis.shape[1]):
                column = f"{prefix}_s{index}"
                frame[column] = basis.iloc[:, index].to_numpy()
                terms.append(column)
        return frame, terms

    raise ValueError(f"unknown specification {name}")


def concentration(values: np.ndarray, k: int) -> float:
    """Share of the total carried by the k largest entries."""
    return float(np.sort(values)[::-1][:k].sum() / values.sum())


def snvs_for_90_percent(values: np.ndarray) -> float:
    """How many distinct SNVs carry 90% of the total."""
    ordered = np.sort(values)[::-1]
    return float(np.searchsorted(np.cumsum(ordered) / ordered.sum(), 0.9) + 1)


def evaluate(frame: pd.DataFrame, name: str) -> Dict[str, object]:
    """Fit one specification and measure what it reproduces."""
    data, terms = build_specification(frame, name)
    fit = fit_binomial(data, PRIMARY_OUTCOME, terms, name)
    predicted = predict_count(data, fit, terms)
    observed = data[PRIMARY_OUTCOME].to_numpy(float)
    # Compare shape only: rescale predictions to the observed total.
    scaled = predicted * observed.sum() / predicted.sum()

    row: Dict[str, object] = {
        "specification": name,
        "n_terms": len(terms),
        "loglik": fit.loglik,
        "deviance_dispersion": fit.dispersion,
        "max_predicted_count": float(predicted.max()),
        "auc": float(roc_auc_score((observed > 0).astype(int), predicted)),
        "observed_snvs_for_90pct": snvs_for_90_percent(observed),
        "predicted_snvs_for_90pct": snvs_for_90_percent(scaled),
    }
    for k in TOP_K:
        row[f"observed_top{k}"] = concentration(observed, k)
        row[f"predicted_top{k}"] = concentration(scaled, k)
    for hotspot in HOTSPOTS:
        mask = data["aa_change"] == hotspot
        if mask.any():
            row[f"predicted_{hotspot}"] = float(scaled[mask.to_numpy()].sum())
            row[f"observed_{hotspot}"] = float(observed[mask.to_numpy()].sum())
    seen = observed > 0
    row["spearman_observed"] = float(
        stats.spearmanr(predicted[seen], observed[seen]).statistic
    )
    row.update(cross_validate(data, PRIMARY_OUTCOME, terms))
    return row


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    frame = load_modelled()
    total = at_risk_for(PRIMARY_OUTCOME)
    logger.info(
        "testing tail specifications on %d SNVs, %d patient-variant observations, "
        "%d patients at risk",
        len(frame),
        int(frame[PRIMARY_OUTCOME].sum()),
        total,
    )
    logger.info(
        "raw drug-advantage scale: min %.2f, median %.2f, 99th pct %.2f, max %.2f",
        frame["enz_resid"].min(),
        frame["enz_resid"].median(),
        frame["enz_resid"].quantile(0.99),
        frame["enz_resid"].max(),
    )

    rows = [
        evaluate(frame, name)
        for name in ("rank_normal", "raw", "winsor_99", "winsor_95", "spline")
    ]
    table = pd.DataFrame(rows)
    table.to_csv(RESULTS / "tail_specification.csv", index=False)

    observed_top3 = table["observed_top3"].iloc[0]
    logger.info("\n=== concentration reproduced, by specification ===")
    for _, row in table.iterrows():
        logger.info(
            "%-11s top3 pred %.3f (obs %.3f)  90%% in %3.0f SNVs (obs %.0f)  "
            "L702H %5.1f (obs %.0f)  H875Y %5.1f (obs %.0f)  AUC %.3f  cvAUC %.3f",
            row["specification"],
            row["predicted_top3"],
            row["observed_top3"],
            row["predicted_snvs_for_90pct"],
            row["observed_snvs_for_90pct"],
            row.get("predicted_L702H", np.nan),
            row.get("observed_L702H", np.nan),
            row.get("predicted_H875Y", np.nan),
            row.get("observed_H875Y", np.nan),
            row["auc"],
            row.get("cv_auc", np.nan),
        )

    best = table.loc[(table["predicted_top3"] - observed_top3).abs().idxmin()]
    closed = best["predicted_top3"] >= 0.8 * observed_top3
    logger.info(
        "closest specification: %s, reproducing %.0f%% of the observed top-3 share; "
        "gap %s",
        best["specification"],
        100 * best["predicted_top3"] / observed_top3,
        "CLOSED" if closed else "PERSISTS",
    )

    lines = [
        "# Tail-specification test",
        "",
        f"Observed top-3 share {observed_top3:.3f}; "
        f"observed 90% of patients carried by "
        f"{table['observed_snvs_for_90pct'].iloc[0]:.0f} SNVs.",
        "",
        "## Concentration reproduced under each specification",
        table[
            [
                "specification",
                "n_terms",
                "predicted_top1",
                "predicted_top3",
                "predicted_top10",
                "predicted_snvs_for_90pct",
                "auc",
                "cv_auc",
            ]
        ].to_markdown(index=False),
        "",
        "## Per-hotspot predicted counts",
        table[
            [c for c in table.columns if c.startswith(("specification", "predicted_L", "predicted_H", "predicted_T", "observed_L", "observed_H", "observed_T"))]
        ].to_markdown(index=False),
        "",
        "## Fit and discrimination",
        table[
            [
                "specification",
                "loglik",
                "deviance_dispersion",
                "max_predicted_count",
                "auc",
                "cv_auc",
                "spearman_observed",
            ]
        ].to_markdown(index=False),
        "",
    ]
    (RESULTS / "tail_specification_report.md").write_text("\n".join(lines))
    logger.info("wrote %s", RESULTS / "tail_specification.csv")


if __name__ == "__main__":
    main()
