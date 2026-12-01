"""Three checks on how the coefficients were obtained, not on what they say.

1. Link function. The sub-multiplicative exponent on mutation supply was read
   off a logit fit, where logit(p) ~= log(p) only because the probabilities are
   small. A complementary log-log link is the exact link for a Poisson arrival
   process, p = 1 - exp(-Lambda), so under cloglog the coefficient on ln(mu) IS
   the exponent, with no approximation and no cohort-level saturation folded
   into it. If the exponent survives the change of link it is a property of the
   data rather than of the link.

2. Patient-level dependence. HC0 standard errors correct heteroskedasticity.
   They do not correct the fact that all 1,940 rows are built from the same
   452 patients, and that 75 of those patients contribute 104 observations, so
   a patient carrying two alleles appears in two rows. A cluster bootstrap that
   resamples PATIENTS, then rebuilds every count from the resampled cohort, is
   the only resampling scheme that respects that structure.

3. Where the supply signal lives. SBS1 is 89% CpG C>T, so a signature fit that
   over-weights SBS1 inflates mutation supply at CpG sites specifically. If the
   supply term is real somatic CpG deamination rather than an artefact of
   signature weighting, CpG sites should be enriched among observed alleles by
   a margin that does not depend on the fitted weights at all.

Output: results/link_sensitivity.csv, results/cluster_bootstrap.csv,
        results/cpg_decomposition.csv
"""

from __future__ import annotations

import logging
from typing import Dict, List

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

from model_utils import (
    PRIMARY_OUTCOME,
    RESULTS,
    ROOT,
    SEED,
    TERMS_JOINT,
    at_risk_for,
    fit_binomial,
    load_modelled,
    test_mutation_supply_exponent,
)

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger(__name__)

CALLS = ROOT / "data/processed/ar_discovery_calls.csv"
N_BOOTSTRAP = 2000
CPG_PATTERN = r"\[C>T\]G"


def link_sensitivity(frame: pd.DataFrame) -> pd.DataFrame:
    """The joint model and the exponent under both links."""
    rows: List[Dict[str, object]] = []
    for link in ("logit", "cloglog"):
        fit = fit_binomial(frame, PRIMARY_OUTCOME, TERMS_JOINT, link, link=link)
        exponent = test_mutation_supply_exponent(frame, link=link)
        row: Dict[str, object] = {"link": link, "loglik": fit.loglik, "aic": fit.aic}
        for term in TERMS_JOINT:
            row[f"{term}_beta"] = fit.params[term]
            row[f"{term}_p"] = fit.pvalues[term]
        row.update(
            {
                "exponent": exponent["beta_ln_mu"],
                "exponent_lo": exponent["ci_lo"],
                "exponent_hi": exponent["ci_hi"],
                "exponent_p_vs_zero": exponent["p_vs_zero"],
                "exponent_p_vs_one": exponent["p_vs_one"],
            }
        )
        rows.append(row)
    return pd.DataFrame(rows)


def cluster_bootstrap(frame: pd.DataFrame) -> pd.DataFrame:
    """Resample patients, rebuild the counts, refit.

    Patients who carry no AR LBD call are exchangeable with one another and
    contribute only to the denominator, so they enter the pool as unnamed
    slots. A patient drawn twice counts twice, which is what a bootstrap
    replicate of the cohort means.
    """
    calls = pd.read_csv(CALLS)
    calls = calls[calls["passes_uniform"] & calls["prior_enz_class"]]
    at_risk = at_risk_for(PRIMARY_OUTCOME)
    carriers = {
        patient: group["snv_id"].unique()
        for patient, group in calls.groupby("patient")
    }
    names = list(carriers)
    pool = np.array(names + [None] * (at_risk - len(names)), dtype=object)
    if len(pool) != at_risk:
        raise ValueError(f"{len(names)} carriers exceed {at_risk} at risk")
    logger.info(
        "bootstrap pool: %d patients at risk, %d of them carrying a call",
        at_risk,
        len(names),
    )

    index = pd.Index(frame["snv_id"])
    design = sm.add_constant(frame[TERMS_JOINT].astype(float), has_constant="add")
    family = sm.families.Binomial()
    rng = np.random.default_rng(SEED)
    draws: List[np.ndarray] = []
    failures = 0
    for _ in range(N_BOOTSTRAP):
        sample = rng.choice(pool, size=at_risk, replace=True)
        tally: Dict[str, int] = {}
        for patient in sample:
            if patient is None:
                continue
            for snv in carriers[patient]:
                tally[snv] = tally.get(snv, 0) + 1
        successes = index.map(lambda s: tally.get(s, 0)).to_numpy(float)
        successes = np.minimum(successes, at_risk)
        endog = np.column_stack([successes, at_risk - successes])
        try:
            fitted = sm.GLM(endog, design, family=family).fit()
        except Exception:  # separation in a degenerate replicate
            failures += 1
            continue
        draws.append(np.asarray(fitted.params)[1:])
    estimates = np.vstack(draws)
    logger.info(
        "%d bootstrap replicates fitted, %d dropped", len(estimates), failures
    )

    pd.DataFrame(estimates, columns=list(TERMS_JOINT)).to_csv(
        RESULTS / "cluster_bootstrap_draws.csv", index=False
    )
    observed = fit_binomial(frame, PRIMARY_OUTCOME, TERMS_JOINT, "joint")
    rows: List[Dict[str, object]] = []
    for position, term in enumerate(TERMS_JOINT):
        column = estimates[:, position]
        # Two-sided bootstrap P: how often the replicate distribution reaches
        # the opposite side of zero from the point estimate.
        tail = float(np.mean(column <= 0) if column.mean() > 0 else np.mean(column >= 0))
        rows.append(
            {
                "term": term,
                "beta": observed.params[term],
                "hc0_lo": observed.conf_int[term][0],
                "hc0_hi": observed.conf_int[term][1],
                "hc0_p": observed.pvalues[term],
                "boot_median": float(np.median(column)),
                "boot_lo": float(np.percentile(column, 2.5)),
                "boot_hi": float(np.percentile(column, 97.5)),
                "boot_se": float(column.std(ddof=1)),
                "boot_p": float(min(1.0, 2 * max(tail, 1.0 / len(column)))),
                "n_replicates": len(estimates),
            }
        )
    return pd.DataFrame(rows)


def cpg_decomposition(frame: pd.DataFrame) -> pd.DataFrame:
    """Is the supply signal carried by CpG sites, and does it need the weights?"""
    frame = frame.copy()
    frame["cpg"] = frame["channel"].str.contains(CPG_PATTERN, regex=True, na=False)
    observed = frame[PRIMARY_OUTCOME] > 0
    at_risk = at_risk_for(PRIMARY_OUTCOME)

    rows: List[Dict[str, object]] = []
    table = [
        [int((frame["cpg"] & observed).sum()), int((frame["cpg"] & ~observed).sum())],
        [int((~frame["cpg"] & observed).sum()), int((~frame["cpg"] & ~observed).sum())],
    ]
    odds, p_fisher = stats.fisher_exact(table, alternative="greater")
    rows.append(
        {
            "analysis": "CpG C>T enrichment among observed alleles",
            "cpg_observed": table[0][0],
            "cpg_total": table[0][0] + table[0][1],
            "other_observed": table[1][0],
            "other_total": table[1][0] + table[1][1],
            "odds_ratio": float(odds),
            "p_value": float(p_fisher),
            "patients_cpg": int(frame.loc[frame["cpg"], PRIMARY_OUTCOME].sum()),
            "patients_total": int(frame[PRIMARY_OUTCOME].sum()),
        }
    )

    # The enrichment above uses no fitted signature weight at all: it is a
    # property of the trinucleotide context. The fit below asks whether the
    # supply term survives once CpG status is given its own parameter.
    with_flag = frame.assign(cpg_flag=frame["cpg"].astype(float))
    fit = fit_binomial(
        with_flag, PRIMARY_OUTCOME, TERMS_JOINT + ["cpg_flag"], "joint + CpG flag"
    )
    for term in TERMS_JOINT + ["cpg_flag"]:
        rows.append(
            {
                "analysis": "joint model with an explicit CpG indicator",
                "term": term,
                "beta": fit.params[term],
                "ci_lo": fit.conf_int[term][0],
                "ci_hi": fit.conf_int[term][1],
                "p_value": fit.pvalues[term],
            }
        )

    # Supply fitted within each stratum, so neither can borrow from the other.
    for label, subset in (("C>T at CpG", frame[frame["cpg"]]),
                          ("all other substitutions", frame[~frame["cpg"]])):
        if int((subset[PRIMARY_OUTCOME] > 0).sum()) < 3:
            rows.append({"analysis": f"stratum: {label}", "note": "too few observed"})
            continue
        stratum = fit_binomial(
            subset, PRIMARY_OUTCOME, TERMS_JOINT, label, n_at_risk=at_risk
        )
        rows.append(
            {
                "analysis": f"stratum: {label}",
                "term": "q_log_mu",
                "beta": stratum.params["q_log_mu"],
                "ci_lo": stratum.conf_int["q_log_mu"][0],
                "ci_hi": stratum.conf_int["q_log_mu"][1],
                "p_value": stratum.pvalues["q_log_mu"],
                "cpg_total": len(subset),
                "cpg_observed": int((subset[PRIMARY_OUTCOME] > 0).sum()),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    frame = load_modelled()

    links = link_sensitivity(frame)
    links.to_csv(RESULTS / "link_sensitivity.csv", index=False)
    logger.info("\n%s", links.round(4).to_string(index=False))

    cpg = cpg_decomposition(frame)
    cpg.to_csv(RESULTS / "cpg_decomposition.csv", index=False)
    logger.info("\n%s", cpg.round(4).to_string(index=False))

    boot = cluster_bootstrap(frame)
    boot.to_csv(RESULTS / "cluster_bootstrap.csv", index=False)
    logger.info("\n%s", boot.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
