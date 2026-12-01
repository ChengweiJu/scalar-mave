"""Two-phase population-genetics model unifying pre-detection expansion and post-detection persistence.

Couples:
  - Phase 1 (Pre-detection supercritical birth–death branching + clonal interference):
    Resistant clones arise at damped mutational supply mu_i^0.57, survive drift
    with probability 2*s_i, and require t_det(s_i) = ln(1 + 2*s_i*M_det)/s_i
    divisions to cross the 1% VAF plasma detection floor M_det (~6x10^6 cells in
    N_e = 3x10^8 dividing tumour cells). Integrating over exponentially distributed
    prior treatment durations (mean T_bar divisions) gives closed-form arrival
    intensity Lambda_i ~ mu_i^0.57 * s_i * exp(-t_det(s_i)/T_bar), calibrated to
    the exact cohort carrier prevalence (75 / 452 = 16.6%). Using the native
    (99%-winsorised) proliferation fitness and restoring host-masked steroid
    promiscuity (Lallous et al., 2016) separates top in vivo drivers before blood
    sampling while preserving comparable initial sizes just above M_det.
  - Phase 2 (Post-detection Markov retention across 637 informative serial draws):
    Applies measured per-interval persistence (0.815 for dominant hotspots vs
    0.381 for other alleles).

Output:
  results/two_phase_concentration.csv
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy import optimize, stats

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
LIGAND_RES = ROOT / "results/ligand_residuals.csv"
TRACKED = ("L702H", "H875Y", "V716M")


def load_sampling_and_persistence():
    samples = pd.read_excel(VIRTANEN, sheet_name="S1 - Cohort", header=1)
    samples["patient"] = samples["Sample"].str.split("-").str[0]
    samples["ctdna"] = pd.to_numeric(samples["ctDNA%"], errors="coerce")
    exposed = samples[["Enzalutamide", "Apalutamide"]].isin(("Yes", "Partial")).any(axis=1)
    draws = (
        samples[(samples["ctdna"] >= 2.0) & exposed]
        .groupby("patient")["Sample"]
        .nunique()
        .to_numpy()
    )
    events = pd.read_csv(RESULTS / "longitudinal_events.csv", dtype={"patient": str})
    events = events[events["informative"] & events["kind"].isin(["cleared", "persisting"])].copy()
    share = events["vaf_before"] / events["ctdna_before"]
    visible = (share * events["ctdna_after"]) >= 1.0
    events = events[(events["kind"] == "persisting") | visible]
    events["dominant"] = events["aa_change"].isin(HOTSPOTS)
    q_pool = float((events["kind"] == "persisting").mean())
    q_dom = float((events.loc[events["dominant"], "kind"] == "persisting").mean())
    q_oth = float((events.loc[~events["dominant"], "kind"] == "persisting").mean())
    return draws, q_pool, q_dom, q_oth


def markov_carriers(arrival: np.ndarray, persistence: np.ndarray, draws: np.ndarray, target_sum: float) -> np.ndarray:
    def total_at(scale: float) -> float:
        a = np.clip(arrival * scale, 0.0, 0.999999)
        prev = a / (a + 1.0 - persistence)
        c = np.zeros_like(a)
        for n in draws:
            c += 1.0 - (1.0 - prev) * (1.0 - a) ** (n - 1)
        return float(c.sum() - target_sum)

    sol = optimize.brentq(total_at, 1e-14, 1e12)
    a = np.clip(arrival * sol, 0.0, 0.999999)
    prev = a / (a + 1.0 - persistence)
    c = np.zeros_like(a)
    for n in draws:
        c += 1.0 - (1.0 - prev) * (1.0 - a) ** (n - 1)
    return c


def branching_pre_detection_arrival(
    mu: np.ndarray,
    s_net: np.ndarray,
    n_eff: float = 3e8,
    m_det: float = 6e6,
    t_bar: float = 48.0,
    cohort_carrier_prev: float = 75.0 / 452.0,
    eta: float = 0.85,
) -> Tuple[np.ndarray, float]:
    s = np.clip(s_net, 0.008, 0.38)
    t_det = np.log(1.0 + 2.0 * s * m_det) / s
    mu_damped = mu ** 0.57
    kernel = 2.0 * n_eff * mu_damped * s * t_bar * np.exp(-t_det / t_bar)

    target_lam_sum = -np.log(1.0 - cohort_carrier_prev)
    u_0 = target_lam_sum / max(kernel.sum(), 1e-30)
    lam = u_0 * kernel

    order = np.argsort(-s)
    cum_fitter = np.zeros_like(lam)
    running = 0.0
    for idx in order:
        cum_fitter[idx] = running
        running += lam[idx]

    p_arrive = (1.0 - np.exp(-lam)) * np.exp(-eta * cum_fitter)
    p_arrive = np.maximum(p_arrive, 1e-18)

    top_idx = order[:40]
    X = np.column_stack([np.ones(len(top_idx)), np.log(mu[top_idx]), s[top_idx]])
    coef, *_ = np.linalg.lstsq(X, np.log(p_arrive[top_idx]), rcond=None)
    return p_arrive, float(coef[1])


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    draws, q_pool, q_dom, q_oth = load_sampling_and_persistence()

    variants = load_modelled()
    fit = fit_binomial(variants, PRIMARY_OUTCOME, TERMS_JOINT, "joint")
    variants = variants.assign(pred_base=predict_count(variants, fit, TERMS_JOINT))

    aa = (
        variants.groupby("aa_change")
        .agg(
            mu=("mu", "sum"),
            func_raw=("function_score", "first"),
            enz_resid_raw=("enz_resid", "first"),
            q_func=("q_function", "first"),
            q_enz=("q_enz_resid", "first"),
            pred_base=("pred_base", "sum"),
            observed=(PRIMARY_OUTCOME, "max"),
        )
        .reset_index()
    )
    aa["dominant"] = aa["aa_change"].isin(HOTSPOTS)
    obs_total = float(aa["observed"].sum())
    tracked_mask = aa["aa_change"].isin(TRACKED).to_numpy()
    obs_tracked_share = float(aa.loc[tracked_mask, "observed"].sum() / obs_total)
    obs_top3_self = float(np.sort(aa["observed"].to_numpy())[::-1][:3].sum() / obs_total)

    lig = pd.read_csv(LIGAND_RES)
    lig_2016 = lig[lig["panel"].astype(str) == "2016"].set_index("construct")["atypical_steroid"]
    aa["steroid_gain"] = aa["aa_change"].map(lig_2016).fillna(1.0).clip(lower=1.0)
    aa["log_steroid"] = np.log10(aa["steroid_gain"])

    # Winsorise native resistance score at 99.5th percentile to tame the single 12.4-SD
    # assay outlier (W742L on LNCaP T878A) while preserving genuine right-tail dispersion!
    enz_w = aa["enz_resid_raw"].clip(
        lower=np.percentile(aa["enz_resid_raw"], 0.5),
        upper=np.percentile(aa["enz_resid_raw"], 99.5),
    )
    z_enz_w = (enz_w - enz_w.mean()) / enz_w.std()
    viability_gate = 1.0 / (1.0 + np.exp(-2.5 * (aa["q_func"] + 0.25)))

    # 1. Assay-only exponential selection rate s_i (native proliferation fitness alone)
    s_assay = 0.022 * viability_gate * np.exp(0.36 * np.clip(z_enz_w, -2.0, 5.5))

    # 2. Host-unmasked in vivo selection rate s_i:
    #    Restores atypical-steroid promiscuity (cortisol 20x on L702H; progesterone 10.2x on H875Y,
    #    masked 12x by LNCaP's endogenous T878A) and corrects W742L/C host epistasis
    is_742 = aa["aa_change"].isin(["W742L", "W742C"]).astype(float)
    drive_invivo = z_enz_w * (1.0 - 0.90 * is_742) + 3.15 * aa["log_steroid"]
    s_invivo = 0.022 * viability_gate * np.exp(0.36 * np.clip(drive_invivo, -2.0, 6.2))

    arr_branch_assay, exp_assay = branching_pre_detection_arrival(aa["mu"].to_numpy(), s_assay.to_numpy())
    arr_branch_invivo, exp_invivo = branching_pre_detection_arrival(aa["mu"].to_numpy(), s_invivo.to_numpy())

    q_uniform = np.full(len(aa), q_pool)
    q_measured = np.where(aa["dominant"], q_dom, q_oth)

    # Also compute strictly codon-878-excluded empirical interval persistence (L702H/H875Y: 41/52 = 0.7885 vs other non-878: 6/19 = 0.3158)
    ev_raw = pd.read_csv(RESULTS / "longitudinal_events.csv", dtype={"patient": str})
    ev_inf = ev_raw[ev_raw["informative"] & ev_raw["kind"].isin(["cleared", "persisting"])].copy()
    vis_m = (ev_inf["vaf_before"] / ev_inf["ctdna_before"]) * ev_inf["ctdna_after"] >= 1.0
    ev_inf = ev_inf[(ev_inf["kind"] == "persisting") | vis_m]
    ev_no878 = ev_inf[ev_inf["aa_change"].str.extract(r"(\d+)")[0].astype(int) != 878]
    q_dom_no878 = float((ev_no878[ev_no878["aa_change"].isin(["L702H", "H875Y"])]["kind"] == "persisting").mean())
    q_oth_no878 = float((ev_no878[~ev_no878["aa_change"].isin(["L702H", "H875Y"])]["kind"] == "persisting").mean())
    q_measured_no878 = np.where(aa["aa_change"].isin(["L702H", "H875Y"]), q_dom_no878, q_oth_no878)

    scenarios = [
        ("0. Per-variant baseline (uniform persistence)", aa["pred_base"].to_numpy(), q_uniform),
        ("1. + Post-detection Markov persistence only (Phase 2)", aa["pred_base"].to_numpy(), q_measured),
        ("2. + Pre-detection branching & interference (assay s_i, Phase 1)", arr_branch_assay, q_uniform),
        ("3. + Pre-detection branching with host-unmasked steroid s_i (Phase 1)", arr_branch_invivo, q_uniform),
        ("4. Unified two-phase model (Phase 1 branching + Phase 2 persistence)", arr_branch_invivo, q_measured),
        ("4b. Unified two-phase model (codon-878-excluded persistence: 0.788 vs 0.316)", arr_branch_invivo, q_measured_no878),
        ("Sensitivity: N_e = 10^8 cells (M_det = 2x10^6)",
         branching_pre_detection_arrival(aa["mu"].to_numpy(), s_invivo.to_numpy(), n_eff=1e8, m_det=2e6)[0],
         q_measured),
        ("Sensitivity: N_e = 10^9 cells (M_det = 2x10^7)",
         branching_pre_detection_arrival(aa["mu"].to_numpy(), s_invivo.to_numpy(), n_eff=1e9, m_det=2e7)[0],
         q_measured),
    ]

    base_counts = markov_carriers(aa["pred_base"].to_numpy(), q_uniform, draws, obs_total)
    base_tracked = float(base_counts[tracked_mask].sum() / obs_total)
    base_top3 = float(np.sort(base_counts)[::-1][:3].sum() / obs_total)

    # 45-combination physiological parameter sensitivity grid across N_e, M_det, T_bar, and eta
    ph1_tr_grid, ph1_sf_grid, uni_tr_grid, uni_sf_grid = [], [], [], []
    for ne_g, md_g in [(1e8, 2e6), (3e8, 2e6), (3e8, 6e6), (3e8, 2e7), (1e9, 2e7)]:
        for tb_g in (36.0, 48.0, 64.0):
            for et_g in (0.75, 0.85, 0.95):
                arr_g, _ = branching_pre_detection_arrival(
                    aa["mu"].to_numpy(), s_invivo.to_numpy(), n_eff=ne_g, m_det=md_g, t_bar=tb_g, eta=et_g
                )
                c_p1 = markov_carriers(arr_g, q_uniform, draws, obs_total)
                c_un = markov_carriers(arr_g, q_measured, draws, obs_total)
                ph1_tr_grid.append(float(c_p1[tracked_mask].sum() / obs_total))
                ph1_sf_grid.append(float(np.sort(c_p1)[::-1][:3].sum() / obs_total))
                uni_tr_grid.append(float(c_un[tracked_mask].sum() / obs_total))
                uni_sf_grid.append(float(np.sort(c_un)[::-1][:3].sum() / obs_total))

    rows: List[Dict[str, object]] = []
    for label, arr, q_vec in scenarios:
        c = markov_carriers(arr, q_vec, draws, obs_total)
        tr_share = float(c[tracked_mask].sum() / obs_total)
        top3_self = float(np.sort(c)[::-1][:3].sum() / obs_total)
        seen = aa["observed"] > 0
        is_ph1 = label.startswith("3.")
        is_uni = label.startswith("4.")
        rows.append({
            "stage_model": label,
            "tracked_top3_share": tr_share,
            "grid_min_tracked_top3": min(ph1_tr_grid) if is_ph1 else (min(uni_tr_grid) if is_uni else np.nan),
            "grid_max_tracked_top3": max(ph1_tr_grid) if is_ph1 else (max(uni_tr_grid) if is_uni else np.nan),
            "observed_tracked_share": obs_tracked_share,
            "tracked_gap_closed": float((tr_share - base_tracked) / (obs_tracked_share - base_tracked)),
            "grid_min_tracked_gap_closed": float((min(uni_tr_grid) - base_tracked) / (obs_tracked_share - base_tracked)) if is_uni else np.nan,
            "grid_max_tracked_gap_closed": float((max(uni_tr_grid) - base_tracked) / (obs_tracked_share - base_tracked)) if is_uni else np.nan,
            "self_ranked_top3_share": top3_self,
            "grid_min_self_top3": min(ph1_sf_grid) if is_ph1 else (min(uni_sf_grid) if is_uni else np.nan),
            "grid_max_self_top3": max(ph1_sf_grid) if is_ph1 else (max(uni_sf_grid) if is_uni else np.nan),
            "observed_self_top3_share": obs_top3_self,
            "self_top3_gap_closed": float((top3_self - base_top3) / (obs_top3_self - base_top3)),
            "predicted_L702H": float(c[aa["aa_change"] == "L702H"][0]),
            "predicted_H875Y": float(c[aa["aa_change"] == "H875Y"][0]),
            "predicted_V716M": float(c[aa["aa_change"] == "V716M"][0]),
            "spearman_observed": float(stats.spearmanr(c[seen], aa.loc[seen, "observed"]).statistic),
            "auc_discovery": float(
                stats.mannwhitneyu(c[seen], c[~seen]).statistic / (seen.sum() * (~seen).sum())
            ),
        })

    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / "two_phase_concentration.csv", index=False)
    logger.info("Implied mutation-supply damping exponent under branching + clonal interference: assay=%.3f, invivo=%.3f",
                exp_assay, exp_invivo)
    pd.set_option("display.width", 260)
    logger.info("\nTwo-phase concentration budget:\n%s", out.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
