"""Core statistical routines for SCALAR (scalar-mave)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import optimize, special, stats
from sklearn.metrics import roc_auc_score


@dataclass(frozen=True)
class CalibrationOutput:
    """Calibrated SCALAR model parameters, damping exponent, and variant rankings."""

    params: Dict[str, float]
    pvalues: Dict[str, float]
    conf_int: Dict[str, Tuple[float, float]]
    supply_exponent: float
    supply_exponent_ci: Tuple[float, float]
    auc: float
    vif_raw_drug: float
    vif_orthogonal_drug: float
    variant_predictions: pd.DataFrame
    aa_predictions: pd.DataFrame


def rank_normal(values: Sequence[float] | pd.Series | np.ndarray) -> np.ndarray:
    """Rank-based inverse-normal (van der Waerden) transform, averaging ties."""
    raw = np.asarray(values, dtype=float)
    out = np.full(raw.shape, np.nan)
    ok = np.isfinite(raw)
    if ok.sum() == 0:
        return out
    ranks = stats.rankdata(raw[ok], method="average")
    out[ok] = stats.norm.ppf(ranks / (ok.sum() + 1.0))
    return out


def orthogonalise_axis(
    drug_score: Sequence[float] | pd.Series | np.ndarray,
    function_score: Sequence[float] | pd.Series | np.ndarray,
) -> np.ndarray:
    """Remove survival-coupled proliferation confounding from a drug-selection readout."""
    x = np.asarray(function_score, dtype=float)
    y = np.asarray(drug_score, dtype=float)
    out = np.full(y.shape, np.nan)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 3:
        return out
    design = np.column_stack([np.ones(ok.sum()), x[ok]])
    coef, *_ = np.linalg.lstsq(design, y[ok], rcond=None)
    out[ok] = y[ok] - design @ coef
    return out


def correct_panel_opportunity(
    cosmic_signatures: pd.DataFrame,
    panel_channel_counts: pd.Series,
    genome_channel_counts: pd.Series,
) -> pd.DataFrame:
    """Re-express genome-normalised 96-channel signatures in capture-panel opportunity space."""
    p_share = panel_channel_counts / panel_channel_counts.sum()
    g_share = genome_channel_counts / genome_channel_counts.sum()
    ratio = (p_share / g_share).reindex(cosmic_signatures.index).fillna(1.0)
    adjusted = cosmic_signatures.mul(ratio, axis=0)
    return adjusted.div(adjusted.sum(axis=0), axis=1)


def _compute_vif(mat: np.ndarray, col_idx: int) -> float:
    y = mat[:, col_idx]
    others = np.delete(mat, col_idx, axis=1)
    design = np.column_stack([np.ones(len(y)), others])
    coef, *_ = np.linalg.lstsq(design, y, rcond=None)
    ss_res = float(np.sum((y - design @ coef) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - ss_res / max(ss_tot, 1e-12)
    return float(1.0 / max(1.0 - r2, 1e-12))


def calibrate(
    mave_table: pd.DataFrame,
    outcome_col: str,
    n_at_risk: int,
    mu_col: str = "mu",
    function_col: str = "function_score",
    drug_col: str = "drug_score",
    aa_col: str = "aa_change",
    link: str = "logit",
) -> CalibrationOutput:
    """Calibrate a saturation variant map against cohort-bounded clinical allele counts."""
    df = mave_table.copy().reset_index(drop=True)
    df["drug_orthogonal"] = orthogonalise_axis(df[drug_col], df[function_col])
    df["ln_mu"] = np.log(np.clip(df[mu_col].astype(float), 1e-15, None))
    df["q_supply"] = rank_normal(df["ln_mu"])
    df["q_function"] = rank_normal(df[function_col])
    df["q_drug_raw"] = rank_normal(df[drug_col])
    df["q_drug"] = rank_normal(df["drug_orthogonal"])

    valid = df.dropna(subset=["q_supply", "q_function", "q_drug", outcome_col]).copy()
    vif_raw = _compute_vif(valid[["q_supply", "q_function", "q_drug_raw"]].to_numpy(float), 2)
    vif_orth = _compute_vif(valid[["q_supply", "q_function", "q_drug"]].to_numpy(float), 2)

    links = {"logit": sm.families.links.Logit(), "cloglog": sm.families.links.CLogLog()}
    y = np.minimum(valid[outcome_col].astype(float).to_numpy(), float(n_at_risk))
    endog = np.column_stack([y, float(n_at_risk) - y])
    terms = ["q_supply", "q_function", "q_drug"]
    X = sm.add_constant(valid[terms].astype(float), has_constant="add")
    res = sm.GLM(endog, X, family=sm.families.Binomial(link=links[link])).fit(cov_type="HC0")
    ci = np.asarray(res.conf_int())
    names = list(X.columns)

    # Natural-scale supply damping exponent
    X_exp = sm.add_constant(valid[["ln_mu", "q_function", "q_drug"]].astype(float), has_constant="add")
    res_exp = sm.GLM(endog, X_exp, family=sm.families.Binomial(link=links[link])).fit(cov_type="HC0")
    exp_ci = np.asarray(res_exp.conf_int())[1]

    lin = np.asarray(X @ res.params, dtype=float)
    pred = float(n_at_risk) * (special.expit(lin) if link == "logit" else -np.expm1(-np.exp(lin)))
    valid["predicted_patients"] = pred
    valid["residual_patients"] = y - pred

    detected = (y > 0).astype(int)
    auc = float(roc_auc_score(detected, pred)) if 0 < detected.sum() < len(detected) else np.nan

    if aa_col in valid.columns:
        aa_df = (
            valid.groupby(aa_col, as_index=False)
            .agg(
                predicted_patients=("predicted_patients", "sum"),
                observed_patients=(outcome_col, "max"),
                q_supply=("q_supply", "max"),
                q_function=("q_function", "mean"),
                q_drug=("q_drug", "mean"),
            )
            .sort_values("predicted_patients", ascending=False)
            .reset_index(drop=True)
        )
    else:
        aa_df = valid[["predicted_patients", outcome_col]].copy()

    return CalibrationOutput(
        params={k: float(v) for k, v in zip(names, np.asarray(res.params))},
        pvalues={k: float(v) for k, v in zip(names, np.asarray(res.pvalues))},
        conf_int={k: (float(ci[i, 0]), float(ci[i, 1])) for i, k in enumerate(names)},
        supply_exponent=float(res_exp.params.iloc[1]),
        supply_exponent_ci=(float(exp_ci[0]), float(exp_ci[1])),
        auc=auc,
        vif_raw_drug=vif_raw,
        vif_orthogonal_drug=vif_orth,
        variant_predictions=valid,
        aa_predictions=aa_df,
    )


def analytical_spearman_ceiling(positive_fraction: float) -> float:
    """Exact maximum Spearman correlation attainable by any tie-free score on binary sparsity p."""
    p = float(np.clip(positive_fraction, 0.0, 1.0))
    return float(np.sqrt(3.0 * p * (1.0 - p)))


def benchmark_unseen(
    predictions: pd.Series,
    external_counts: pd.Series,
    discovery_counts: Optional[pd.Series] = None,
    top_k: int = 50,
    n_boot: int = 2000,
    seed: int = 42,
) -> Dict[str, float]:
    """Benchmark variant predictions against an external cohort with zero-inflation ceiling."""
    common = predictions.index.intersection(external_counts.index)
    pred = predictions.loc[common].astype(float)
    ext = external_counts.loc[common].astype(float)
    if discovery_counts is not None:
        disc = discovery_counts.reindex(common).fillna(0.0).astype(float)
        mask = disc == 0
        pred, ext = pred[mask], ext[mask]

    y_bin = (ext > 0).astype(int).to_numpy()
    s = pred.to_numpy()
    p_pos = float(y_bin.mean())
    ceiling = analytical_spearman_ceiling(p_pos)
    auc = float(roc_auc_score(y_bin, s)) if 0 < y_bin.sum() < len(y_bin) else np.nan
    order = np.argsort(-s)
    recall_k = float(y_bin[order][:top_k].sum() / max(1, y_bin.sum()))

    rng = np.random.default_rng(seed)
    boot_aucs = []
    n = len(y_bin)
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        if 0 < y_bin[idx].sum() < n:
            boot_aucs.append(float(roc_auc_score(y_bin[idx], s[idx])))
    lo, hi = (np.percentile(boot_aucs, [2.5, 97.5]) if boot_aucs else (np.nan, np.nan))
    return {
        "n_candidates": float(n),
        "n_positive": float(y_bin.sum()),
        "positive_fraction": p_pos,
        "spearman_ceiling": ceiling,
        "auc": auc,
        "auc_ci_low": float(lo),
        "auc_ci_high": float(hi),
        f"recall_top{top_k}": recall_k,
    }


def fit_persistence(
    arrival_scores: np.ndarray,
    draw_counts_per_patient: np.ndarray,
    p_retain_dominant: float,
    p_retain_other: float,
    dominant_mask: np.ndarray,
    observed_top_share: float,
    target_total_carriers: float,
) -> Dict[str, float]:
    """Two-state irregular-schedule Markov persistence attribution."""
    w = np.asarray(arrival_scores, dtype=float)
    w = w / w.sum()
    draws = np.asarray(draw_counts_per_patient, dtype=int)
    dom = np.asarray(dominant_mask, dtype=bool)

    def expected_ever_detected(scale: float, p_vec: np.ndarray) -> np.ndarray:
        a = np.clip(scale * w, 0.0, 0.999999)
        pi_stat = a / np.maximum(a + (1.0 - p_vec) * (1.0 - a), 1e-12)
        # Probability detected in >=1 draw across each patient's draw count k:
        # 1 - (1 - pi_stat) * (1 - a)**(k - 1)
        not_first = 1.0 - pi_stat[:, None]
        not_later = (1.0 - a[:, None]) ** (draws[None, :] - 1)
        p_ever = 1.0 - not_first * not_later
        return p_ever.sum(axis=1)

    def calibrate_scale(p_vec: np.ndarray) -> np.ndarray:
        fn = lambda sc: expected_ever_detected(sc, p_vec).sum() - target_total_carriers
        sol = optimize.brentq(fn, 1e-6, 500.0)
        return expected_ever_detected(sol, p_vec)

    p_unif = np.full(len(w), 0.5 * (p_retain_dominant + p_retain_other))
    p_diff = np.where(dom, p_retain_dominant, p_retain_other)
    c_unif = calibrate_scale(p_unif)
    c_diff = calibrate_scale(p_diff)
    s_unif = float(c_unif[dom].sum() / c_unif.sum())
    s_diff = float(c_diff[dom].sum() / c_diff.sum())
    gap_closed = float((s_diff - s_unif) / max(observed_top_share - s_unif, 1e-12))
    return {
        "baseline_top_share": s_unif,
        "persistence_top_share": s_diff,
        "observed_top_share": float(observed_top_share),
        "fraction_gap_closed": gap_closed,
    }


def self_check() -> Dict[str, float]:
    """Executable synthetic self-check verifying parameter recovery under r = -0.875 collinearity."""
    rng = np.random.default_rng(42)
    n_var, n_pts = 2000, 450
    mu = 10.0 ** rng.uniform(-3.2, -1.1, size=n_var)
    func = rng.normal(0.0, 1.0, size=n_var)
    pure_drug = rng.normal(0.0, 1.0, size=n_var)
    raw_drug = -0.875 * func + np.sqrt(1.0 - 0.875 ** 2) * pure_drug

    df = pd.DataFrame({
        "aa_change": [f"V{i}" for i in range(n_var)],
        "mu": mu,
        "function_score": func,
        "drug_score": raw_drug,
    })
    q_sup = rank_normal(np.log(mu))
    q_fun = rank_normal(func)
    q_drg = rank_normal(orthogonalise_axis(raw_drug, func))
    prob = special.expit(-5.6 + 0.55 * q_sup + 1.10 * q_fun + 2.20 * q_drg)
    df["y"] = rng.binomial(n_pts, prob)

    cal = calibrate(df, outcome_col="y", n_at_risk=n_pts)
    assert cal.vif_raw_drug > 3.0 and cal.vif_orthogonal_drug < 1.02
    assert abs(cal.params["q_supply"] - 0.55) < 0.25
    assert abs(cal.params["q_function"] - 1.10) < 0.25
    assert abs(cal.params["q_drug"] - 2.20) < 0.30
    return {
        "vif_raw": cal.vif_raw_drug,
        "vif_orthogonal": cal.vif_orthogonal_drug,
        "recovered_supply": cal.params["q_supply"],
        "recovered_function": cal.params["q_function"],
        "recovered_drug": cal.params["q_drug"],
    }
