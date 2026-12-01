"""Core models of AR variant recurrence in enzalutamide-treated patients.

Predicts how many independent patients carry each AR ligand-binding-domain SNV
from three quantities: the sequence-context probability that the substitution
arises, the in vitro AR function retained without drug, and the function-adjusted
selective advantage conferred under enzalutamide.

Compares mutation supply alone, in vitro phenotype alone, and the joint model;
locks the joint model and evaluates it on a held-out trial; then repeats the whole
comparison after deleting the three dominant hotspots.

Outputs: results/model_comparison.csv, likelihood_ratio_tests.csv,
heldout_trial.csv, hotspot_removed.csv, heldout_no_hotspot.csv,
per_variant_predictions.csv
"""

from __future__ import annotations

import logging
from typing import Dict, List

import pandas as pd
from scipy import stats

from model_utils import (
    at_risk_for,
    robust_wald_test,
    test_mutation_supply_exponent,
    HOTSPOTS,
    MODEL_SPECS,
    PRIMARY_OUTCOME,
    RESULTS,
    TERMS_JOINT,
    FitResult,
    cross_validate,
    describe_fit,
    evaluate_heldout,
    fit_binomial,
    load_modelled,
    predict_count,
    rank_metrics,
)

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def compare_models(frame: pd.DataFrame, outcome: str, label: str) -> tuple:
    """Fit every specification on one dataset and tabulate the comparison."""
    rows: List[Dict[str, object]] = []
    fits: Dict[str, FitResult] = {}
    for name, terms in MODEL_SPECS.items():
        fit = fit_binomial(frame, outcome, terms, name)
        fits[name] = fit
        row: Dict[str, object] = {
            "model": name,
            "terms": ",".join(terms) or "-",
            "loglik": fit.loglik,
            "aic": fit.aic,
            "bic": fit.bic,
            "pearson_dispersion": fit.dispersion,
            "patients_at_risk": fit.n_at_risk,
            "coefficients": describe_fit(fit),
        }
        row.update(cross_validate(frame, outcome, terms))
        row.update(rank_metrics(frame, fit, terms, outcome))
        rows.append(row)
        logger.info("[%s] %-13s %s", label, name, describe_fit(fit))
    return pd.DataFrame(rows), fits


def nested_model_tests(frame: pd.DataFrame, outcome: str) -> pd.DataFrame:
    """Test the joint model against each nested reduced model.

    Wald tests on the robust covariance, not likelihood-ratio tests: all variant
    rows share the same patients at risk, so the rows are not independent
    binomials and the naive likelihood is far too concentrated.
    """
    rows = []
    for reduced in ("intercept", "mutation_only", "invitro_only"):
        result = robust_wald_test(
            frame, outcome, MODEL_SPECS["joint"], MODEL_SPECS[reduced]
        )
        result["reduced_model"] = reduced
        rows.append(result)
    columns = ["reduced_model", "dropped_terms", "df", "wald_chi2", "p_value"]
    return pd.DataFrame(rows)[columns]


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    modelled = load_modelled()
    logger.info(
        "modelling %d AR LBD SNVs; outcome %s: %d patient-variant observations "
        "across %d distinct SNVs",
        len(modelled),
        PRIMARY_OUTCOME,
        int(modelled[PRIMARY_OUTCOME].sum()),
        int((modelled[PRIMARY_OUTCOME] > 0).sum()),
    )

    comparison, fits = compare_models(modelled, PRIMARY_OUTCOME, "discovery")
    lrt = nested_model_tests(modelled, PRIMARY_OUTCOME)

    exponent = test_mutation_supply_exponent(modelled)
    logger.info(
        "mutation-supply exponent on ln(mu): beta=%.3f [%.3f,%.3f]; "
        "vs 0 p=%.3g; vs multiplicative null of 1 p=%.3g",
        exponent["beta_ln_mu"],
        exponent["ci_lo"],
        exponent["ci_hi"],
        exponent["p_vs_zero"],
        exponent["p_vs_one"],
    )

    heldout_rows = []
    for name, terms in MODEL_SPECS.items():
        if not terms:
            continue
        metrics = evaluate_heldout(modelled, fits[name], terms)
        metrics["model"] = name
        heldout_rows.append(metrics)
    heldout = pd.DataFrame(heldout_rows)
    heldout = heldout[["model"] + [c for c in heldout.columns if c != "model"]]

    # ---- hotspot deletion -------------------------------------------------
    without = modelled[~modelled["aa_change"].isin(HOTSPOTS)].reset_index(drop=True)
    logger.info(
        "after deleting %s: %d SNVs, %d patient-variant observations across "
        "%d distinct SNVs",
        ", ".join(HOTSPOTS),
        len(without),
        int(without[PRIMARY_OUTCOME].sum()),
        int((without[PRIMARY_OUTCOME] > 0).sum()),
    )
    hotspot_removed, hotspot_fits = compare_models(
        without, PRIMARY_OUTCOME, "hotspot-free"
    )

    locked = hotspot_fits["joint"]
    heldout_no_hotspot = evaluate_heldout(without, locked, TERMS_JOINT)
    heldout_no_hotspot["model"] = "joint_locked_no_hotspot"
    logger.info("held-out, hotspot-free: %s", heldout_no_hotspot)

    # ---- per-variant predictions -----------------------------------------
    predictions = modelled.copy()
    for name, terms in MODEL_SPECS.items():
        if not terms:
            continue
        predictions[f"predicted_{name}"] = predict_count(predictions, fits[name], terms)
    predictions["rank_joint"] = predictions["predicted_joint"].rank(ascending=False)
    predictions["predicted_joint_hotspot_free_fit"] = predict_count(
        predictions, locked, TERMS_JOINT
    )

    for frame, path in [
        (comparison, "model_comparison.csv"),
        (lrt, "nested_model_tests.csv"),
        (heldout, "heldout_trial.csv"),
        (hotspot_removed, "hotspot_removed.csv"),
        (pd.DataFrame([heldout_no_hotspot]), "heldout_no_hotspot.csv"),
        (pd.DataFrame([exponent]), "mutation_supply_exponent.csv"),
        (predictions, "per_variant_predictions.csv"),
    ]:
        frame.to_csv(RESULTS / path, index=False)
    logger.info("wrote 6 tables to %s", RESULTS)

    top = predictions.sort_values("predicted_joint", ascending=False).head(25)
    logger.info(
        "\n=== 25 highest-ranked SNVs under the joint model ===\n%s",
        top[
            [
                "aa_change",
                "snv_id",
                "consequence",
                "log_mu",
                "function_score",
                "enz_resid",
                "predicted_joint",
                PRIMARY_OUTCOME,
                "n_patients_heldout",
            ]
        ].to_string(index=False),
    )

    report = [
        "# Core model report",
        "",
        f"Primary outcome `{PRIMARY_OUTCOME}`: "
        f"{int(modelled[PRIMARY_OUTCOME].sum())} patient-variant observations "
        f"across {int((modelled[PRIMARY_OUTCOME] > 0).sum())} distinct SNVs, "
        f"of {len(modelled)} AR LBD SNVs modelled.",
        "",
        "## Model comparison (discovery cohort)",
        comparison.drop(columns=["coefficients"]).to_markdown(index=False),
        "",
        comparison[["model", "coefficients"]].to_markdown(index=False),
        "",
        "## Robust Wald tests against the joint model",
        lrt.to_markdown(index=False),
        "",
        "## Mutation supply on its natural scale",
        pd.DataFrame([exponent]).to_markdown(index=False),
        "",
        "## Held-out trial (Alliance A031201)",
        heldout.to_markdown(index=False),
        "",
        "## After deleting the three dominant hotspots",
        hotspot_removed.drop(columns=["coefficients"]).to_markdown(index=False),
        "",
        hotspot_removed[["model", "coefficients"]].to_markdown(index=False),
        "",
        "## Held-out trial, hotspots deleted from both cohorts",
        pd.DataFrame([heldout_no_hotspot]).to_markdown(index=False),
        "",
    ]
    (RESULTS / "model_report.md").write_text("\n".join(report))
    logger.info("wrote %s", RESULTS / "model_report.md")


if __name__ == "__main__":
    main()
