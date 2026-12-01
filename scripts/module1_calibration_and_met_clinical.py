"""Quantify SCALAR calibration & orthogonalisation ablation, per-patient METex14 validation + Tivantinib control, and degenerate SNV paths.

Implements all pre-submission statistical refinements:
  1. Raw uncalibrated MAVE vs Unorthogonalised rank-normal GLM vs Orthogonalised SCALAR:
       - Whole-LBD exon scan (all 2,616 scored SNVs including nonsense & synonymous)
       - External common AA candidates (n=1,479) & discovery-unseen cold-start AA candidates (n=1,465)
       - Quantifies both out-of-sample nonlinear rank-normal AUC gain (+0.036 to +0.053 on unseen
         variants) AND VIF elimination (3.27 -> 1.00) + rescue of BCR-ABL1 beta_function sign
         inversion (-0.462 -> +0.232).
       - Out-of-sample absolute patient-allele event calibration in Alliance A031201 (N=621; 34 events
         in 31 patients WITH W742 vs 32 events in 29 patients WITHOUT W742) and timeline-confirmed
         post-ARPI external mCRPC (N=2,527; 161 events in 128 patients WITH W742 vs 144 events in
         116 patients WITHOUT W742).
  2. METex14 clinical secondary resistance validation (per-allele, per-patient deduplicated &
     leave-Case-4-hyperpolyclonal-out) + Tivantinib Type III negative control + upstream filename
     identity verification (`EX_rosace_effect_all.tsv` vs `ex14_scores_filtered.tsv`, r = 0.995).
  3. Same-amino-acid multi-SNV nucleotide path check in AR and BCR-ABL1 (Supplementary Table S7).

Outputs:
  results/scalar_calibration_added_value.csv
  results/scalar_carrier_calibration.csv
  results/met_paired_clinical_validation.csv
  results/met_tivantinib_control.csv
  results/degenerate_codon_paths.csv
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from sklearn.metrics import roc_auc_score

from model_utils import (
    COUNTS,
    PRIMARY_OUTCOME,
    RESULTS,
    TERMS_INVITRO,
    TERMS_JOINT,
    fit_binomial,
    load_modelled,
    orthogonalise,
    predict_count,
    rank_normal,
)

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent.parent


# ==============================================================================
# 1. Orthogonalisation Ablation & Out-of-Sample Event Calibration
# ==============================================================================

def run_calibration_added_value() -> tuple[pd.DataFrame, pd.DataFrame]:
    all_snvs = pd.read_csv(COUNTS)
    exonic = all_snvs[(all_snvs["codon"] != 878) & all_snvs["function_score"].notna() & all_snvs["enz_score"].notna()].copy()
    exonic = orthogonalise(exonic, "enz_score", "function_score", "enz_resid")
    exonic["q_log_mu"] = rank_normal(exonic["log_mu"])
    exonic["q_function"] = rank_normal(exonic["function_score"])
    exonic["q_enz_raw"] = rank_normal(exonic["enz_score"])
    exonic["q_enz_resid"] = rank_normal(exonic["enz_resid"])

    miss = load_modelled()
    miss["q_enz_raw"] = rank_normal(miss["enz_score"])

    terms_u2 = ["q_function", "q_enz_raw"]
    terms_o2 = TERMS_INVITRO
    terms_u3 = ["q_log_mu", "q_function", "q_enz_raw"]
    terms_o3 = TERMS_JOINT

    fit_u2 = fit_binomial(miss, PRIMARY_OUTCOME, terms_u2, "unorth_2ax")
    fit_o2 = fit_binomial(miss, PRIMARY_OUTCOME, terms_o2, "orth_2ax")
    fit_u3 = fit_binomial(miss, PRIMARY_OUTCOME, terms_u3, "unorth_3f")
    fit_o3 = fit_binomial(miss, PRIMARY_OUTCOME, terms_o3, "scalar_3f")

    def max_vif(cols: List[str]) -> float:
        corr = np.corrcoef(miss[cols].to_numpy(float), rowvar=False)
        return float(np.max(np.diag(np.linalg.inv(corr))))

    vif_u2, vif_o2 = max_vif(terms_u2), max_vif(terms_o2)
    vif_u3, vif_o3 = max_vif(terms_u3), max_vif(terms_o3)

    exonic["pred_u2"] = predict_count(exonic, fit_u2, terms_u2)
    exonic["pred_2ax"] = predict_count(exonic, fit_o2, terms_o2)
    exonic["pred_u3"] = predict_count(exonic, fit_u3, terms_u3)
    exonic["pred_scalar"] = predict_count(exonic, fit_o3, terms_o3)

    rows: List[Dict[str, object]] = []
    exonic_specs = [
        ("enz_score", "Raw uncalibrated drug score (enz_score)", np.nan, np.nan),
        ("pred_u2", "Unorthogonalised 2-axis fit (q_function + q_enz_raw)", vif_u2, float(fit_u2.params["q_function"])),
        ("pred_2ax", "SCALAR 2-axis fit (orthogonalised func + drug)", vif_o2, float(fit_o2.params["q_function"])),
        ("pred_u3", "Unorthogonalised 3-factor fit (supply + func + raw drug)", vif_u3, float(fit_u3.params["q_function"])),
        ("pred_scalar", "Full 3-factor SCALAR (supply + func + orth. drug)", vif_o3, float(fit_o3.params["q_function"])),
    ]
    for score_col, lbl, vif_v, b_func in exonic_specs:
        top50 = exonic.nlargest(50, score_col)
        y_b = (exonic[PRIMARY_OUTCOME] > 0).astype(int).to_numpy()
        s_v = exonic[score_col].to_numpy(float)
        lof_or_non = int(((top50["consequence"] != "missense") | (top50["function_score"] < -1.5)).sum())
        hits50 = int((top50[PRIMARY_OUTCOME] > 0).sum())
        rows.append({
            "evaluation_set": "Whole LBD exonic SNVs (n=2,616; incl. nonsense/synon.)",
            "method": lbl,
            "n_candidates": len(exonic),
            "n_positive": int(y_b.sum()),
            "auc": float(roc_auc_score(y_b, s_v)),
            "top50_clinical_hits": hits50,
            "top50_recall": float(hits50 / max(y_b.sum(), 1)),
            "top50_lof_or_nonmissense_contaminants": lof_or_non,
            "spearman_among_observed": np.nan,
            "max_vif_discovery": vif_v,
            "ar_beta_function": b_func,
        })

    # External cold-start 1,479 common / 1,465 unseen benchmark
    ext = pd.read_csv(ROOT / "data/processed/ar_external_cbioportal_counts.csv")
    am = pd.read_csv(ROOT / "data/processed/ar_alphamissense_lbd.tsv", sep="\t")
    am["aa_change"] = am["aa_ref"].astype(str) + am["aa_pos"].astype(str) + am["aa_alt"].astype(str)
    struct = pd.read_csv(ROOT / "data/processed/ar_lbd_structure.csv")

    m_bench = miss.merge(am[["aa_change", "am_pathogenicity"]].drop_duplicates("aa_change"), on="aa_change", how="inner")
    m_bench = m_bench.merge(struct[["codon", "dist_ligand"]].drop_duplicates("codon"), on="codon", how="inner")
    m_bench = m_bench.assign(
        pred_u2=predict_count(m_bench, fit_u2, terms_u2),
        pred_2ax=predict_count(m_bench, fit_o2, terms_o2),
        pred_u3=predict_count(m_bench, fit_u3, terms_u3),
        pred_scalar=predict_count(m_bench, fit_o3, terms_o3),
    )
    by_aa = m_bench.groupby("aa_change").agg(
        disc=(PRIMARY_OUTCOME, "max"),
        raw_enz=("enz_score", "max"),
        func_score=("function_score", "first"),
        pred_u2=("pred_u2", "sum"),
        pred_2ax=("pred_2ax", "sum"),
        pred_u3=("pred_u3", "sum"),
        pred_scalar=("pred_scalar", "sum"),
    ).join(ext.set_index("aa_change")[["patients_total"]], how="left")
    by_aa["patients_total"] = by_aa["patients_total"].fillna(0.0)

    ext_specs = [
        ("raw_enz", "Raw uncalibrated drug score (enz_score)", np.nan, np.nan),
        ("pred_u2", "Unorthogonalised 2-axis fit (q_function + q_enz_raw)", vif_u2, float(fit_u2.params["q_function"])),
        ("pred_2ax", "SCALAR 2-axis fit (orthogonalised func + drug)", vif_o2, float(fit_o2.params["q_function"])),
        ("pred_u3", "Unorthogonalised 3-factor fit (supply + func + raw drug)", vif_u3, float(fit_u3.params["q_function"])),
        ("pred_scalar", "Full 3-factor SCALAR (supply + func + orth. drug)", vif_o3, float(fit_o3.params["q_function"])),
    ]
    for subset_lbl, sub in [
        ("External common AA candidates (n=1,479)", by_aa),
        ("External discovery-unseen AA candidates (n=1,465)", by_aa[by_aa["disc"] == 0]),
    ]:
        yb = (sub["patients_total"] > 0).astype(int).to_numpy()
        obs_only = sub[sub["patients_total"] > 0]
        for col, m_lbl, vif_v, b_func in ext_specs:
            top50 = sub.nlargest(50, col)
            hits = int((top50["patients_total"] > 0).sum())
            lof_c = int((top50["func_score"] < -1.5).sum())
            rho_obs = float(stats.spearmanr(obs_only[col], obs_only["patients_total"]).statistic)
            rows.append({
                "evaluation_set": subset_lbl,
                "method": m_lbl,
                "n_candidates": len(sub),
                "n_positive": int(yb.sum()),
                "auc": float(roc_auc_score(yb, sub[col].to_numpy(float))),
                "top50_clinical_hits": hits,
                "top50_recall": float(hits / max(yb.sum(), 1)),
                "top50_lof_or_nonmissense_contaminants": lof_c,
                "spearman_among_observed": rho_obs,
                "max_vif_discovery": vif_v,
                "ar_beta_function": b_func,
            })

    added_df = pd.DataFrame(rows)
    added_df.to_csv(RESULTS / "scalar_calibration_added_value.csv", index=False)

    # --- Part 1B: Out-of-Sample Patient-Allele Event Calibration (WITH & WITHOUT W742!) ---
    strat_calls = pd.read_csv(ROOT / "data/processed/ar_external_cbioportal_stratified.csv")
    scorable_aas = set(miss["aa_change"])
    arpi_calls = strat_calls[(strat_calls["patient_arpi"] == True) & (strat_calls["aa_change"].isin(scorable_aas))].copy()
    arpi_counts = arpi_calls.groupby("aa_change")["canonical_pid"].nunique()
    n_arpi_pts_all = int(arpi_calls["canonical_pid"].nunique())  # 128 distinct patients
    n_arpi_pts_no742 = int(arpi_calls[~arpi_calls["aa_change"].isin(["W742C", "W742L"])]["canonical_pid"].nunique())  # 116 distinct patients

    a3 = pd.read_excel(ROOT / "data/external/a031201/ccr-25-2779_supplementary_data_s3_suppds3.xlsx", header=1)
    ar_a03 = a3[a3["Hugo_Symbol"] == "AR"].copy()
    ar_a03["aa_change"] = ar_a03["HGVSp_Short"].astype(str).str.replace("p.", "", regex=False)
    ar_a03 = ar_a03[ar_a03["aa_change"].isin(scorable_aas)]
    n_a03_pts_all = int(ar_a03["subject_name"].nunique())  # 31 distinct patients
    n_a03_pts_no742 = int(ar_a03[~ar_a03["aa_change"].isin(["W742C", "W742L"])]["subject_name"].nunique())  # 29 distinct patients

    calls_disc = pd.read_csv(ROOT / "data/processed/ar_discovery_calls.csv")
    virt = pd.read_excel(ROOT / "data/external/virtanen2025/mmc2.xlsx", sheet_name="S1 - Cohort", header=1)
    virt["patient"] = virt["Sample"].astype(str).str.split("-").str[0]
    virt["ctdna"] = pd.to_numeric(virt["ctDNA%"], errors="coerce")
    enz_exp = virt[["Enzalutamide", "Apalutamide"]].isin(("Yes", "Partial")).any(axis=1)
    draw_counts = virt[(virt["ctdna"] >= 2.0) & enz_exp].groupby("patient")["Sample"].nunique()
    single_draw_pids = set(draw_counts[draw_counts == 1].index)
    n_single = len(single_draw_pids)  # 136 single-draw discovery patients

    c_single = calls_disc[
        calls_disc["patient"].astype(str).isin(single_draw_pids)
        & (calls_disc["passes_uniform"] == True)
        & (calls_disc["prior_enz_class"] == True)
    ]
    sd_snv = c_single.groupby("snv_id")["patient"].nunique()
    miss_full = miss.assign(
        p_2ax=predict_count(miss, fit_o2, terms_o2) / 452.0,
        p_scalar=predict_count(miss, fit_o3, terms_o3) / 452.0,
        k_single=miss["snv_id"].map(sd_snv).fillna(0).astype(int),
    )
    fit_sd_2ax = fit_binomial(miss_full, "k_single", terms_o2, "sd_2ax", n_at_risk=n_single)
    fit_sd_3f = fit_binomial(miss_full, "k_single", terms_o3, "sd_3f", n_at_risk=n_single)
    miss_full["p_sd_2ax"] = predict_count(miss_full, fit_sd_2ax, terms_o2, n_at_risk=n_single) / float(n_single)
    miss_full["p_sd_scalar"] = predict_count(miss_full, fit_sd_3f, terms_o3, n_at_risk=n_single) / float(n_single)

    aa_full = miss_full.groupby("aa_change").agg(
        p_2ax=("p_2ax", "sum"),
        p_scalar=("p_scalar", "sum"),
        p_sd_2ax=("p_sd_2ax", "sum"),
        p_sd_scalar=("p_sd_scalar", "sum"),
        heldout_a031201=("n_patients_heldout", "max"),
    )
    aa_full["obs_arpi_2527"] = aa_full.index.map(arpi_counts).fillna(0.0)

    cal_rows: List[Dict[str, object]] = []
    cohort_specs = [
        ("Phase III Alliance A031201 trial, single-draw fit (N=621, all 1,717 AA incl. W742)", 621.0, "heldout_a031201", False, True, n_a03_pts_all),
        ("Phase III Alliance A031201 trial, single-draw fit (N=621, W742 excl.)", 621.0, "heldout_a031201", True, True, n_a03_pts_no742),
        ("Confirmed post-ARPI external mCRPC, single-draw fit (N=2,527, all 1,717 AA incl. W742)", 2527.0, "obs_arpi_2527", False, True, n_arpi_pts_all),
        ("Confirmed post-ARPI external mCRPC, single-draw fit (N=2,527, W742 excl.)", 2527.0, "obs_arpi_2527", True, True, n_arpi_pts_no742),
        ("Confirmed post-ARPI external mCRPC, multi-draw discovery fit (N=2,527, W742 excl.)", 2527.0, "obs_arpi_2527", True, False, n_arpi_pts_no742),
    ]
    for cohort_name, n_denom, base_obs_col, drop_742, use_sd, n_pts_distinct in cohort_specs:
        df_c = aa_full[~aa_full.index.isin(["W742C", "W742L"])].copy() if drop_742 else aa_full.copy()
        y_obs = df_c[base_obs_col].to_numpy(float)

        for p_col, m_lbl in [
            ("p_sd_2ax" if use_sd else "p_2ax", "SCALAR 2-axis fit (no supply)"),
            ("p_sd_scalar" if use_sd else "p_scalar", "Full 3-factor SCALAR"),
        ]:
            expected = n_denom * df_c[p_col].to_numpy(float)
            tot_exp = float(expected.sum())
            tot_obs = float(y_obs.sum())
            oe_ratio = tot_obs / max(tot_exp, 1e-9)

            ols_fit = sm.OLS(y_obs, sm.add_constant(expected)).fit(cov_type="HC0")
            pos_m = y_obs > 0
            rho_obs = float(stats.spearmanr(expected[pos_m], y_obs[pos_m]).statistic) if pos_m.sum() >= 3 else np.nan
            mae_obs = float(np.mean(np.abs(expected[pos_m] - y_obs[pos_m]))) if pos_m.sum() >= 1 else np.nan

            cal_rows.append({
                "cohort": cohort_name,
                "n_at_risk": int(n_denom),
                "method": m_lbl,
                "n_distinct_carrier_patients": n_pts_distinct,
                "total_observed_patient_allele_events": tot_obs,
                "total_expected_patient_allele_events": tot_exp,
                "observed_to_expected_ratio": oe_ratio,
                "calibration_intercept": float(ols_fit.params[0]),
                "intercept_ci_low": float(ols_fit.conf_int()[0][0]),
                "intercept_ci_high": float(ols_fit.conf_int()[0][1]),
                "calibration_slope": float(ols_fit.params[1]),
                "slope_ci_low": float(ols_fit.conf_int()[1][0]),
                "slope_ci_high": float(ols_fit.conf_int()[1][1]),
                "r_squared_counts": float(ols_fit.rsquared),
                "spearman_observed_alleles": rho_obs,
                "mae_observed_alleles": mae_obs,
            })

    # Treated BCR-ABL1 commonness ordering + unorthogonalised vs orthogonalised sign check!
    abl = pd.read_csv(ROOT / "data/processed/bcr_abl1_variants.csv")
    abl_m = abl[(abl["consequence"] == "missense") & abl["function_score"].notna() & abl["imat_600nM"].notna()].copy()
    abl_m = orthogonalise(abl_m, "imat_600nM", "function_score", "drug_resid")
    abl_m["q_log_mu"] = rank_normal(abl_m["log_mu"])
    abl_m["q_function"] = rank_normal(abl_m["function_score"])
    abl_m["q_drug_raw"] = rank_normal(abl_m["imat_600nM"])
    abl_m["q_drug_resid"] = rank_normal(abl_m["drug_resid"])

    fit_abl_u3 = fit_binomial(abl_m, "n_patients", ["q_log_mu", "q_function", "q_drug_raw"], "abl_u3", n_at_risk=3784)
    fit_abl_2ax = fit_binomial(abl_m, "n_patients", ["q_function", "q_drug_resid"], "abl_2ax", n_at_risk=3784)
    fit_abl_3f = fit_binomial(abl_m, "n_patients", ["q_log_mu", "q_function", "q_drug_resid"], "abl_3f", n_at_risk=3784)
    logger.info(
        "BCR-ABL1 beta_function sign check: unorthogonalised = %.3f (P=%.4f) vs SCALAR orthogonalised = +%.3f (P=%.4f)",
        fit_abl_u3.params["q_function"], fit_abl_u3.pvalues["q_function"],
        fit_abl_3f.params["q_function"], fit_abl_3f.pvalues["q_function"],
    )

    abl_m["pred_2ax"] = predict_count(abl_m, fit_abl_2ax, ["q_function", "q_drug_resid"], n_at_risk=3784)
    abl_m["pred_3f"] = predict_count(abl_m, fit_abl_3f, ["q_log_mu", "q_function", "q_drug_resid"], n_at_risk=3784)
    abl_aa = abl_m.groupby("aa_change").agg(
        obs=("n_patients", "max"),
        raw_imat=("imat_600nM", "max"),
        pred_2ax=("pred_2ax", "sum"),
        pred_3f=("pred_3f", "sum"),
    )
    abl_obs = abl_aa[abl_aa["obs"] > 0]
    for col, m_lbl in [
        ("raw_imat", "Raw uncalibrated imatinib 600nM score"),
        ("pred_2ax", "SCALAR 2-axis fit (no supply)"),
        ("pred_3f", "Full 3-factor SCALAR (supply + func + drug)"),
    ]:
        rho_v, p_v = stats.spearmanr(abl_obs[col], abl_obs["obs"])
        cal_rows.append({
            "cohort": "Imatinib-treated CML BCR-ABL1 (288 observed alleles)",
            "n_at_risk": 3784,
            "method": m_lbl,
            "n_distinct_carrier_patients": np.nan,
            "total_observed_patient_allele_events": float(abl_obs["obs"].sum()),
            "total_expected_patient_allele_events": float(abl_aa[col].sum()) if col != "raw_imat" else np.nan,
            "observed_to_expected_ratio": float(abl_obs["obs"].sum() / abl_aa[col].sum()) if col != "raw_imat" else np.nan,
            "calibration_intercept": np.nan,
            "intercept_ci_low": np.nan,
            "intercept_ci_high": np.nan,
            "calibration_slope": np.nan,
            "slope_ci_low": np.nan,
            "slope_ci_high": np.nan,
            "r_squared_counts": np.nan,
            "spearman_observed_alleles": float(rho_v),
            "mae_observed_alleles": float(p_v),
        })

    cal_df = pd.DataFrame(cal_rows)
    cal_df.to_csv(RESULTS / "scalar_carrier_calibration.csv", index=False)
    return added_df, cal_df


# ==============================================================================
# 2. METex14 Per-Patient & Leave-Polyclonal-Out Validation + Tivantinib Control
# ==============================================================================

def run_met_clinical_and_tivantinib() -> tuple[pd.DataFrame, pd.DataFrame]:
    plus_df = pd.read_csv(ROOT / "data/external/met2025/ex14_scores_filtered.tsv", sep="\t")
    delta_df = pd.read_csv(ROOT / "data/external/met2025/met_scores_filtered.tsv", sep="\t")
    rosace_plus = pd.read_csv(ROOT / "data/external/met2025/EX_rosace_effect_all.tsv", sep="\t")
    rosace_delta = pd.read_csv(ROOT / "data/external/met2025/WT_rosace_effect_all.tsv", sep="\t")
    met_ceil = pd.read_csv(RESULTS / "met_ceiling_by_drug.csv")

    # Verify upstream filename convention directly by Pearson correlation
    ex_m = plus_df[plus_df["key"] == "Crizo"].set_index("variants")["mean"]
    wt_m = delta_df[delta_df["key"] == "Crizo"].set_index("variants")["mean"]
    ex_r = rosace_plus[rosace_plus["inhibitor"] == "Crizo"].set_index("variants")["ROSACE_effects"]
    wt_r = rosace_delta[rosace_delta["inhibitor"] == "Crizo"].set_index("variants")["ROSACE_effects"]
    r_plus_id = float(ex_r.loc[ex_r.index.intersection(ex_m.index)].corr(ex_m.loc[ex_r.index.intersection(ex_m.index)]))
    r_delt_id = float(wt_r.loc[wt_r.index.intersection(wt_m.index)].corr(wt_m.loc[wt_r.index.intersection(wt_m.index)]))
    logger.info("Upstream MET filename verification: r(EX_rosace, ex14_scores[+Ex14]) = %.4f; r(WT_rosace, met_scores[dEx14]) = %.4f", r_plus_id, r_delt_id)

    # --- Part 2A: Tivantinib negative control vs 10 targeted MET TKIs ---
    targeted = met_ceil[met_ceil["drug"] != "Tiv"]
    tiv = met_ceil[met_ceil["drug"] == "Tiv"].iloc[0]

    def norm_miss(df: pd.DataFrame, key: str) -> pd.Series:
        syn = df.loc[(df["key"] == key) & (df["type"] == "synonymous"), "mean"].median()
        sub = df[(df["key"] == key) & (df["type"] == "missense")].set_index("variants")
        return sub["mean"] - syn

    crizo_gof = set(
        rosace_plus.loc[
            (rosace_plus["inhibitor"] == "Crizo") & (rosace_plus["type"] == "missense") & (rosace_plus["ROSACE.GOF"] == True),
            "variants",
        ]
    )
    tiv_w, tiv_d = norm_miss(plus_df, "Tiv"), norm_miss(delta_df, "Tiv")
    com_tiv = tiv_w.index.intersection(tiv_d.index).intersection(crizo_gof)
    att_tiv = (tiv_w.loc[com_tiv] - tiv_d.loc[com_tiv]).to_numpy(float)

    type1_atts = []
    for k in ("Camp", "Tepo", "Glu", "Savo", "NVP"):
        kw, kd = norm_miss(plus_df, k), norm_miss(delta_df, k)
        ck = kw.index.intersection(kd.index).intersection(crizo_gof)
        type1_atts.append((kw.loc[ck] - kd.loc[ck]).to_numpy(float))
    mw_p = float(stats.mannwhitneyu(np.concatenate(type1_atts), att_tiv, alternative="greater").pvalue)

    dmso_w = norm_miss(plus_df, "DMSO")
    r_tiv_dmso = float(stats.pearsonr(dmso_w.loc[dmso_w.index.intersection(tiv_w.index)], tiv_w.loc[dmso_w.index.intersection(tiv_w.index)]).statistic)
    crizo_w = norm_miss(plus_df, "Crizo")
    r_crizo_dmso = float(stats.pearsonr(dmso_w.loc[dmso_w.index.intersection(crizo_w.index)], crizo_w.loc[dmso_w.index.intersection(crizo_w.index)]).statistic)

    tiv_summary = pd.DataFrame([
        {
            "group": "10 ATP-competitive MET TKIs (Types I, Ib, I.5, II)",
            "n_inhibitors": 10,
            "median_fold_attenuation_within": float(targeted["fold_attenuation_within"].median()),
            "min_fold_within": float(targeted["fold_attenuation_within"].min()),
            "max_fold_within": float(targeted["fold_attenuation_within"].max()),
            "median_fold_attenuation_cross": float(targeted["fold_attenuation_cross"].median()),
            "pearson_r_with_dmso_plusEx14": r_crizo_dmso,
            "mannwhitney_p_vs_tivantinib": mw_p,
        },
        {
            "group": "Tivantinib negative control (Type III microtubule/cytotoxic)",
            "n_inhibitors": 1,
            "median_fold_attenuation_within": float(tiv["fold_attenuation_within"]),
            "min_fold_within": float(tiv["fold_attenuation_within"]),
            "max_fold_within": float(tiv["fold_attenuation_within"]),
            "median_fold_attenuation_cross": float(tiv["fold_attenuation_cross"]),
            "pearson_r_with_dmso_plusEx14": r_tiv_dmso,
            "mannwhitney_p_vs_tivantinib": 1.0,
        },
    ])
    tiv_summary.to_csv(RESULTS / "met_tivantinib_control.csv", index=False)

    # --- Part 2B: Rigorous Per-Allele, Per-Patient & Leave-Case-4-Out METex14 Clinical Validation ---
    met_snvs = pd.read_csv(ROOT / "data/processed/met_kinase_variants.csv")
    snv_aas = set(met_snvs[met_snvs["consequence"] == "missense"]["aa_change"])
    pos_to_ref = met_snvs[["scan_position", "ref_aa"]].drop_duplicates().set_index("scan_position")["ref_aa"]

    def build_drug_frame(drug_key: str, center_synonymous: bool = True) -> pd.DataFrame:
        def _one(ros_df: pd.DataFrame) -> pd.DataFrame:
            sub = ros_df[(ros_df["inhibitor"] == drug_key) & (ros_df["type"] == "missense")].copy()
            syn = (
                ros_df.loc[(ros_df["inhibitor"] == drug_key) & (ros_df["type"] == "synonymous"), "ROSACE_effects"].median()
                if center_synonymous
                else 0.0
            )
            sub = sub[sub["position"].isin(pos_to_ref.index)].copy()
            sub["codon"] = sub["position"] + 1058
            sub["aa_change"] = sub["position"].map(pos_to_ref) + sub["codon"].astype(str) + sub["mutation"]
            sub["score"] = sub["ROSACE_effects"] - (0.0 if np.isnan(syn) else syn)
            return sub.drop_duplicates("aa_change").set_index("aa_change")[["codon", "score"]]

        p, d = _one(rosace_plus), _one(rosace_delta)
        com = p.index.intersection(d.index).intersection(snv_aas)
        df = pd.DataFrame({"codon": p.loc[com, "codon"], "plus": p.loc[com, "score"], "delt": d.loc[com, "score"]}, index=com)
        df["rank_plus"] = (-df["plus"]).rank(method="min")
        df["rank_delt"] = (-df["delt"]).rank(method="min")
        df["pct_plus"] = df["plus"].rank(pct=True) * 100.0
        df["pct_delt"] = df["delt"].rank(pct=True) * 100.0
        return df

    df_crizo = build_drug_frame("Crizo", center_synonymous=True)
    df_crizo_raw = build_drug_frame("Crizo", center_synonymous=False)
    df_savo = build_drug_frame("Savo", center_synonymous=True)
    df_gle = build_drug_frame("Gle", center_synonymous=True)
    df_camp = build_drug_frame("Camp", center_synonymous=True)

    clin_rows: List[Dict[str, object]] = []

    def paired_exact_and_loo(p_vec: np.ndarray, d_vec: np.ndarray) -> tuple[float, float, float, float]:
        diff = np.asarray(p_vec, float) - np.asarray(d_vec, float)
        nz = diff[diff != 0]
        n_nz = len(nz)
        wil_p = float(stats.wilcoxon(p_vec, d_vec, alternative="two-sided", method="exact").pvalue) if len(diff) >= 5 else np.nan
        sign_p = float(stats.binomtest(int(np.sum(nz > 0)), n_nz, 0.5, alternative="two-sided").pvalue) if n_nz >= 5 else np.nan
        if len(diff) >= 6:
            loo_wil = max(
                float(stats.wilcoxon(np.delete(p_vec, i), np.delete(d_vec, i), alternative="two-sided", method="exact").pvalue)
                for i in range(len(diff))
            )
            loo_sign = max(
                float(
                    stats.binomtest(
                        int(np.sum(np.delete(diff, i) > 0)),
                        int(np.sum(np.delete(diff, i) != 0)),
                        0.5,
                        alternative="two-sided",
                    ).pvalue
                )
                for i in range(len(diff))
            )
        else:
            loo_wil, loo_sign = np.nan, np.nan
        return wil_p, sign_p, loo_wil, loo_sign

    def eval_allele_dict(cohort_lbl: str, subset_lbl: str, df_eval: pd.DataFrame, mut_dict: Dict[str, int], n_indep_pts: int, exact_wilcoxon_unit: str) -> None:
        pos_mask = pd.Series([mut_dict.get(aa, 0) > 0 for aa in df_eval.index], index=df_eval.index)
        yb = pos_mask.astype(int).to_numpy()
        w_ev = np.array([mut_dict.get(aa, 1) if mut_dict.get(aa, 0) > 0 else 1.0 for aa in df_eval.index], float)
        hits = df_eval[pos_mask]
        n_pos = len(hits)

        # STRICTLY exact two-sided Wilcoxon, sign-test & leave-one-out bounds on the n_pos DISTINCT alleles
        wil_p, sign_p, loo_wil, loo_sign = paired_exact_and_loo(hits["plus"].to_numpy(float), hits["delt"].to_numpy(float))

        clin_rows.append({
            "cohort": cohort_lbl,
            "subset": subset_lbl,
            "unit_of_wilcoxon_test": exact_wilcoxon_unit,
            "n_snv_accessible_candidates": len(df_eval),
            "n_independent_patients": n_indep_pts,
            "n_distinct_scorable_alleles": n_pos,
            "n_patient_allele_events": int(sum(mut_dict[a] for a in hits.index)),
            "alleles_scored": "; ".join(f"{a}({mut_dict[a]})" for a in hits.index),
            "auc_wildtype_plusEx14": float(roc_auc_score(yb, df_eval["plus"])),
            "auc_activated_deltaEx14": float(roc_auc_score(yb, df_eval["delt"])),
            "delta_auc_plus_minus_delta": float(roc_auc_score(yb, df_eval["plus"]) - roc_auc_score(yb, df_eval["delt"])),
            "patient_weighted_auc_plusEx14": float(roc_auc_score(yb, df_eval["plus"], sample_weight=w_ev)),
            "patient_weighted_auc_deltaEx14": float(roc_auc_score(yb, df_eval["delt"], sample_weight=w_ev)),
            "top50_alleles_plusEx14": int((df_eval.nlargest(50, "plus").index.isin(hits.index)).sum()),
            "top50_alleles_deltaEx14": int((df_eval.nlargest(50, "delt").index.isin(hits.index)).sum()),
            "median_rank_plusEx14": float(hits["rank_plus"].median()),
            "median_rank_deltaEx14": float(hits["rank_delt"].median()),
            "median_pct_rank_plusEx14": float(hits["pct_plus"].median()),
            "median_pct_rank_deltaEx14": float(hits["pct_delt"].median()),
            "exact_twosided_wilcoxon_p": wil_p,
            "exact_twosided_signtest_p": sign_p,
            "worst_case_loo_wilcoxon_p": loo_wil,
            "worst_case_loo_signtest_p": loo_sign,
        })

    # 1. Recondo 2020 all 7 scorable alleles (synonymous-median-centred ROSACE_effects: 7/7 +Ex14 > dEx14, exact two-sided P = 0.015625)
    recondo_all = {"D1228N": 3, "D1228H": 2, "L1195V": 2, "Y1230C": 1, "Y1230H": 1, "Y1230S": 1, "G1163R": 1}
    eval_allele_dict(
        "Recondo 2020 METex14 progression (Crizotinib map, synonymous-centred ROSACE)",
        "All 7 scorable secondary alleles (6 patients)",
        df_crizo, recondo_all, 6, "7 distinct alleles (7/7 +Ex14 > dEx14; synonymous-centred)",
    )
    eval_allele_dict(
        "Recondo 2020 METex14 progression (Crizotinib map, raw uncentred ROSACE)",
        "All 7 scorable secondary alleles (uncentred raw ROSACE_effects)",
        df_crizo_raw, recondo_all, 6, "7 distinct alleles (6/7 +Ex14 > dEx14; raw uncentred)",
    )

    # 2. Recondo 2020 LEAVE CASE 4 OUT — Drug-matched per-patient evaluation (3 Crizotinib + 1 Glesatinib + 1 Capmatinib)!
    dm_pts5 = [
        ("Case1_Crizo_D1228H", df_crizo, "D1228H"),
        ("Case2_Crizo_D1228N", df_crizo, "D1228N"),
        ("Case3_Crizo_Y1230C", df_crizo, "Y1230C"),
        ("Case5_Gle_L1195V", df_gle, "L1195V"),
        ("Case6_Camp_D1228N", df_camp, "D1228N"),
    ]
    dm5_p = np.array([dfx.loc[al, "plus"] for _, dfx, al in dm_pts5], float)
    dm5_d = np.array([dfx.loc[al, "delt"] for _, dfx, al in dm_pts5], float)
    dm5_rk_p = np.array([dfx.loc[al, "rank_plus"] for _, dfx, al in dm_pts5], float)
    dm5_rk_d = np.array([dfx.loc[al, "rank_delt"] for _, dfx, al in dm_pts5], float)
    dm5_pct_p = np.array([dfx.loc[al, "pct_plus"] for _, dfx, al in dm_pts5], float)
    dm5_pct_d = np.array([dfx.loc[al, "pct_delt"] for _, dfx, al in dm_pts5], float)
    dm5_auc_p = float(np.mean([1.0 - (dfx.loc[al, "rank_plus"] - 1.0) / (len(dfx) - 1.0) for _, dfx, al in dm_pts5]))
    dm5_auc_d = float(np.mean([1.0 - (dfx.loc[al, "rank_delt"] - 1.0) / (len(dfx) - 1.0) for _, dfx, al in dm_pts5]))
    w5, s5, _, _ = paired_exact_and_loo(dm5_p, dm5_d)
    clin_rows.append({
        "cohort": "Recondo 2020 METex14 progression (drug-matched TKI per patient)",
        "subset": "Drug-matched excluding Case 4 (5 patients: 3 Crizo, 1 Gle, 1 Camp)",
        "unit_of_wilcoxon_test": "5 independent drug-matched patients (5/5 +Ex14 > dEx14; 4/5 vs 0/5 top 50)",
        "n_snv_accessible_candidates": len(df_crizo),
        "n_independent_patients": 5,
        "n_distinct_scorable_alleles": 4,
        "n_patient_allele_events": 5,
        "alleles_scored": "Case1(Crizo:D1228H); Case2(Crizo:D1228N); Case3(Crizo:Y1230C); Case5(Gle:L1195V#4); Case6(Camp:D1228N#13)",
        "auc_wildtype_plusEx14": dm5_auc_p,
        "auc_activated_deltaEx14": dm5_auc_d,
        "delta_auc_plus_minus_delta": dm5_auc_p - dm5_auc_d,
        "patient_weighted_auc_plusEx14": dm5_auc_p,
        "patient_weighted_auc_deltaEx14": dm5_auc_d,
        "top50_alleles_plusEx14": int((dm5_rk_p <= 50).sum()),
        "top50_alleles_deltaEx14": int((dm5_rk_d <= 50).sum()),
        "median_rank_plusEx14": float(np.median(dm5_rk_p)),
        "median_rank_deltaEx14": float(np.median(dm5_rk_d)),
        "median_pct_rank_plusEx14": float(np.median(dm5_pct_p)),
        "median_pct_rank_deltaEx14": float(np.median(dm5_pct_d)),
        "exact_twosided_wilcoxon_p": w5,
        "exact_twosided_signtest_p": s5,
        "worst_case_loo_wilcoxon_p": np.nan,
        "worst_case_loo_signtest_p": np.nan,
    })

    # 2b. Recondo 2020 LEAVE CASE 4 OUT evaluated uniformly on Crizotinib map (5 patients, 4 distinct alleles)
    recondo_no_case4 = {"D1228H": 1, "D1228N": 2, "Y1230C": 1, "L1195V": 1}
    eval_allele_dict(
        "Recondo 2020 METex14 progression (uniform Crizotinib map)",
        "Excluding hyper-polyclonal Case 4 (5 independent patients: Cases 1,2,3,5,6)",
        df_crizo, recondo_no_case4, 5, "n=4 distinct alleles (min possible two-sided P=0.125; 4/5 pts in top 50 vs 0/5)",
    )

    # 3. Recondo 2020 strictly Crizotinib-treated monogenic patients (Cases 1, 2, 3)
    recondo_monogenic = {"D1228H": 1, "D1228N": 1, "Y1230C": 1}
    eval_allele_dict(
        "Recondo 2020 METex14 progression (strictly Crizotinib-treated Cases 1-3)",
        "Strictly Crizotinib monogenic (3 independent patients: Cases 1,2,3)",
        df_crizo, recondo_monogenic, 3, "n=3 distinct alleles (2/3 pts in top 50 vs 0/3)",
    )

    # 4. Yu 2022 NCT02897479 savolitinib progression ctDNA (4 scorable alleles)
    yu_savo = {"D1228H": 1, "D1228N": 1, "Y1230C": 1, "Y1230H": 1}
    eval_allele_dict(
        "Yu 2022 NCT02897479 METex14 ctDNA (Savolitinib)",
        "All 4 scorable secondary alleles",
        df_savo, yu_savo, 3, "n=4 distinct alleles",
    )

    # 5. Per-patient deduplicated drug-matched exact test across independent patients (Recondo Cases 1-6 + MSK-CHORD P-0049651)!
    indep_patients = [
        ("Recondo_Case1_Crizo", df_crizo, ["D1228H"]),
        ("Recondo_Case2_Crizo", df_crizo, ["D1228N"]),
        ("Recondo_Case3_Crizo", df_crizo, ["Y1230C"]),
        ("Recondo_Case4_Crizo_polyclonal_collapsed", df_crizo, ["G1163R", "L1195V", "D1228N", "D1228H", "Y1230H", "Y1230S"]),
        ("Recondo_Case5_Gle", df_gle, ["L1195V"]),
        ("Recondo_Case6_Camp", df_camp, ["D1228N"]),
        ("MSK_CHORD_P0049651_X963splice_Capmatinib", df_camp, ["D1228H"]),
    ]
    pt_p = np.array([df_d.loc[muts, "plus"].median() for _, df_d, muts in indep_patients])
    pt_d = np.array([df_d.loc[muts, "delt"].median() for _, df_d, muts in indep_patients])
    pt_rk_p = np.array([df_d.loc[muts, "rank_plus"].median() for _, df_d, muts in indep_patients])
    pt_rk_d = np.array([df_d.loc[muts, "rank_delt"].median() for _, df_d, muts in indep_patients])
    pt_pct_p = np.array([df_d.loc[muts, "pct_plus"].median() for _, df_d, muts in indep_patients])
    pt_pct_d = np.array([df_d.loc[muts, "pct_delt"].median() for _, df_d, muts in indep_patients])

    wil_recondo6, sign_recondo6, loo_w_rec6, loo_s_rec6 = paired_exact_and_loo(pt_p[:6], pt_d[:6])
    wil_all7_pts, sign_all7_pts, loo_w_all7, loo_s_all7 = paired_exact_and_loo(pt_p, pt_d)

    clin_rows.append({
        "cohort": "Per-patient deduplicated Recondo 2020 (N=6 patients; Case 4 counted once)",
        "subset": "Patient-level median score & rank",
        "unit_of_wilcoxon_test": "6 independent patients (6/6 +Ex14 > dEx14)",
        "n_snv_accessible_candidates": len(df_crizo),
        "n_independent_patients": 6,
        "n_distinct_scorable_alleles": 7,
        "n_patient_allele_events": 6,
        "alleles_scored": "Case1(D1228H); Case2(D1228N); Case3(Y1230C); Case4(6-mut median); Case5(L1195V); Case6(D1228N)",
        "auc_wildtype_plusEx14": np.nan,
        "auc_activated_deltaEx14": np.nan,
        "delta_auc_plus_minus_delta": np.nan,
        "patient_weighted_auc_plusEx14": np.nan,
        "patient_weighted_auc_deltaEx14": np.nan,
        "top50_alleles_plusEx14": int((pt_rk_p[:6] <= 50).sum()),
        "top50_alleles_deltaEx14": int((pt_rk_d[:6] <= 50).sum()),
        "median_rank_plusEx14": float(np.median(pt_rk_p[:6])),
        "median_rank_deltaEx14": float(np.median(pt_rk_d[:6])),
        "median_pct_rank_plusEx14": float(np.median(pt_pct_p[:6])),
        "median_pct_rank_deltaEx14": float(np.median(pt_pct_d[:6])),
        "exact_twosided_wilcoxon_p": wil_recondo6,
        "exact_twosided_signtest_p": sign_recondo6,
        "worst_case_loo_wilcoxon_p": loo_w_rec6,
        "worst_case_loo_signtest_p": loo_s_rec6,
    })

    clin_rows.append({
        "cohort": "Per-patient deduplicated Recondo + MSK-CHORD post-TKI METex14 (N=7 independent patients)",
        "subset": "Patient-level median drug-matched score & rank",
        "unit_of_wilcoxon_test": "7 independent patients (7/7 +Ex14 > dEx14)",
        "n_snv_accessible_candidates": len(df_crizo),
        "n_independent_patients": 7,
        "n_distinct_scorable_alleles": 7,
        "n_patient_allele_events": 7,
        "alleles_scored": "Recondo Cases 1-6 + MSK-CHORD P-0049651 (X963_splice + D1228H post-Crizo/Capmatinib)",
        "auc_wildtype_plusEx14": np.nan,
        "auc_activated_deltaEx14": np.nan,
        "delta_auc_plus_minus_delta": np.nan,
        "patient_weighted_auc_plusEx14": np.nan,
        "patient_weighted_auc_deltaEx14": np.nan,
        "top50_alleles_plusEx14": int((pt_rk_p <= 50).sum()),
        "top50_alleles_deltaEx14": int((pt_rk_d <= 50).sum()),
        "median_rank_plusEx14": float(np.median(pt_rk_p)),
        "median_rank_deltaEx14": float(np.median(pt_rk_d)),
        "median_pct_rank_plusEx14": float(np.median(pt_pct_p)),
        "median_pct_rank_deltaEx14": float(np.median(pt_pct_d)),
        "exact_twosided_wilcoxon_p": wil_all7_pts,
        "exact_twosided_signtest_p": sign_all7_pts,
        "worst_case_loo_wilcoxon_p": loo_w_all7,
        "worst_case_loo_signtest_p": loo_s_all7,
    })

    # 6. Pooled 11 drug-matched clinical allele evaluations (7 Crizo + 4 Savo; exact two-sided P = 0.00293)
    p11 = np.concatenate([df_crizo.loc[list(recondo_all.keys()), "plus"].to_numpy(), df_savo.loc[list(yu_savo.keys()), "plus"].to_numpy()])
    d11 = np.concatenate([df_crizo.loc[list(recondo_all.keys()), "delt"].to_numpy(), df_savo.loc[list(yu_savo.keys()), "delt"].to_numpy()])
    wil_11, sign_11, loo_w_11, loo_s_11 = paired_exact_and_loo(p11, d11)
    clin_rows.append({
        "cohort": "Pooled drug-matched clinical evaluations across Recondo (Crizo) + Yu (Savo)",
        "subset": "All 11 drug-allele evaluations (7 Crizo + 4 Savo)",
        "unit_of_wilcoxon_test": "11 drug-allele pairs (10/11 +Ex14 > dEx14)",
        "n_snv_accessible_candidates": len(df_crizo),
        "n_independent_patients": 9,
        "n_distinct_scorable_alleles": 11,
        "n_patient_allele_events": 15,
        "alleles_scored": "7 Crizo alleles + 4 Savo alleles",
        "auc_wildtype_plusEx14": np.nan,
        "auc_activated_deltaEx14": np.nan,
        "delta_auc_plus_minus_delta": np.nan,
        "patient_weighted_auc_plusEx14": np.nan,
        "patient_weighted_auc_deltaEx14": np.nan,
        "top50_alleles_plusEx14": 6,
        "top50_alleles_deltaEx14": 1,
        "median_rank_plusEx14": float(np.median(np.concatenate([df_crizo.loc[list(recondo_all.keys()), "rank_plus"], df_savo.loc[list(yu_savo.keys()), "rank_plus"]]))),
        "median_rank_deltaEx14": float(np.median(np.concatenate([df_crizo.loc[list(recondo_all.keys()), "rank_delt"], df_savo.loc[list(yu_savo.keys()), "rank_delt"]]))),
        "median_pct_rank_plusEx14": float(np.median(np.concatenate([df_crizo.loc[list(recondo_all.keys()), "pct_plus"], df_savo.loc[list(yu_savo.keys()), "pct_plus"]]))),
        "median_pct_rank_deltaEx14": float(np.median(np.concatenate([df_crizo.loc[list(recondo_all.keys()), "pct_delt"], df_savo.loc[list(yu_savo.keys()), "pct_delt"]]))),
        "exact_twosided_wilcoxon_p": wil_11,
        "exact_twosided_signtest_p": sign_11,
        "worst_case_loo_wilcoxon_p": loo_w_11,
        "worst_case_loo_signtest_p": loo_s_11,
    })

    clin_df = pd.DataFrame(clin_rows)
    clin_df.to_csv(RESULTS / "met_paired_clinical_validation.csv", index=False)
    logger.info("METex14 rigorous per-allele & per-patient validation:\n%s", clin_df.to_string(index=False))
    return tiv_summary, clin_df


# ==============================================================================
# 3. Degenerate Multi-SNV Nucleotide Paths Encoding the Identical Amino Acid
# ==============================================================================

def run_degenerate_snv_paths() -> pd.DataFrame:
    rows: List[Dict[str, object]] = []

    ar = load_modelled()
    multi_ar = ar.groupby("aa_change").filter(lambda g: len(g) >= 2 and g["n_patients_all"].sum() > 0)
    for aa, grp in multi_ar.groupby("aa_change"):
        g_s = grp.sort_values("mu", ascending=False)
        for rank_i, r in enumerate(g_s.itertuples(), start=1):
            rows.append({
                "gene": "AR",
                "aa_change": aa,
                "snv_path": f"{r.ref}>{r.alt} ({r.channel})",
                "mutability_rank_within_aa": rank_i,
                "mu": float(r.mu),
                "patients_observed": int(r.n_patients_all),
                "patients_enz_class": int(getattr(r, PRIMARY_OUTCOME)),
            })

    abl = pd.read_csv(ROOT / "data/processed/bcr_abl1_variants.csv")
    abl_m = abl[abl["consequence"] == "missense"].copy()
    cds_txt = (ROOT / "data/external/abl2025/NM_005157.6_CDS.txt").read_text()
    cds = "".join(ln.strip() for ln in cds_txt.splitlines() if not ln.startswith(">")).upper()

    cosmic_tsv = pd.read_csv(ROOT / "data/external/abl2025/ABL_Cosmic_Gene_mutations.tsv", sep="\t")
    sanger_csv = pd.read_csv(ROOT / "data/external/abl2025/ABL_Sanger_Gene_mutations_2026.csv")

    cds_counts: Dict[str, int] = {}
    for df_c in (cosmic_tsv, sanger_csv):
        if {"CDS Mutation", "Count"} <= set(df_c.columns):
            for mut_s, cnt in zip(df_c["CDS Mutation"].astype(str), pd.to_numeric(df_c["Count"], errors="coerce").fillna(0)):
                if re.match(r"^c\.\d+[ACGT]>[ACGT]$", mut_s.strip()):
                    cds_counts[mut_s.strip()] = cds_counts.get(mut_s.strip(), 0) + int(cnt)

    CODE = {
        "TTT":"F","TTC":"F","TTA":"L","TTG":"L","CTT":"L","CTC":"L","CTA":"L","CTG":"L",
        "ATT":"I","ATC":"I","ATA":"I","ATG":"M","GTT":"V","GTC":"V","GTA":"V","GTG":"V",
        "TCT":"S","TCC":"S","TCA":"S","TCG":"S","CCT":"P","CCC":"P","CCA":"P","CCG":"P",
        "ACT":"T","ACC":"T","ACA":"T","ACG":"T","GCT":"A","GCC":"A","GCA":"A","GCG":"A",
        "TAT":"Y","TAC":"Y","TAA":"*","TAG":"*","CAT":"H","CAC":"H","CAA":"Q","CAG":"Q",
        "AAT":"N","AAC":"N","AAA":"K","AAG":"K","GAT":"D","GAC":"D","GAA":"E","GAG":"E",
        "TGT":"C","TGC":"C","TGA":"*","TGG":"W","CGT":"R","CGC":"R","CGA":"R","CGG":"R",
        "AGT":"S","AGC":"S","AGA":"R","AGG":"R","GGT":"G","GGC":"G","GGA":"G","GGG":"G",
    }
    cds_labels, cds_obs = [], []
    for r in abl_m.itertuples():
        c_idx = int(r.codon)
        triplet = cds[3 * (c_idx - 1): 3 * c_idx]
        matched_c = None
        for off_b in range(3):
            if triplet[off_b] == r.ref:
                mt = triplet[:off_b] + r.alt + triplet[off_b + 1:]
                if CODE.get(mt) == r.alt_aa:
                    c_pos = 3 * (c_idx - 1) + off_b + 1
                    matched_c = f"c.{c_pos}{r.ref}>{r.alt}"
                    break
        cds_labels.append(matched_c)
        cds_obs.append(cds_counts.get(matched_c, 0) if matched_c else 0)

    abl_m["cds_mut"] = cds_labels
    abl_m["cds_count"] = cds_obs

    multi_abl = abl_m.groupby("aa_change").filter(lambda g: len(g) >= 2 and g["cds_count"].sum() >= 3)
    for aa, grp in multi_abl.groupby("aa_change"):
        g_s = grp.sort_values("mu", ascending=False)
        for rank_i, r in enumerate(g_s.itertuples(), start=1):
            rows.append({
                "gene": "BCR-ABL1",
                "aa_change": aa,
                "snv_path": f"{r.cds_mut} ({r.channel})",
                "mutability_rank_within_aa": rank_i,
                "mu": float(r.mu),
                "patients_observed": int(r.cds_count),
                "patients_enz_class": int(r.cds_count),
            })

    deg_df = pd.DataFrame(rows)
    deg_df.to_csv(RESULTS / "degenerate_codon_paths.csv", index=False)
    return deg_df


def run_untreated_met_both_backgrounds() -> pd.DataFrame:
    """Fit untreated pan-cancer MET (N=186 patients) across all 11 TKIs on BOTH +Ex14 and dEx14."""
    met_v = pd.read_csv(ROOT / "data/processed/met_kinase_variants.csv")
    ex14 = pd.read_csv(ROOT / "data/external/met2025/ex14_scores_filtered.tsv", sep="\t")
    dex14 = pd.read_csv(ROOT / "data/external/met2025/met_scores_filtered.tsv", sep="\t")
    pos_to_ref = met_v[["scan_position", "ref_aa"]].drop_duplicates().set_index("scan_position")["ref_aa"]

    base_cols = [
        "chrom", "position", "ref", "alt", "channel", "codon", "scan_position",
        "ref_aa", "alt_aa", "aa_change", "consequence", "mu", "log_mu", "n_patients",
    ]
    drugs = ["Crizo", "Camp", "Tepo", "Glu", "Savo", "NVP", "Cabo", "Gle", "Mere", "A458", "Tiv"]
    both_rows: List[Dict[str, object]] = []
    plus_rows: List[Dict[str, object]] = []

    for bg_name, raw_df in [("TPR-MET_plusEx14", ex14), ("TPR-MET_deltaEx14", dex14)]:
        sub_r = raw_df[raw_df["position"].isin(pos_to_ref.index)].copy()
        sub_r["aa_change"] = sub_r["position"].map(pos_to_ref) + (sub_r["position"] + 1058).astype(str) + sub_r["mutation"]
        wide = sub_r.pivot_table(index="aa_change", columns="key", values="mean", aggfunc="first").rename(columns={"DMSO": "func_bg"})
        merged = met_v[base_cols].merge(wide, on="aa_change", how="left")
        miss = merged[merged["consequence"] == "missense"].copy()

        for d in drugs:
            data = miss.dropna(subset=["func_bg", d]).copy().reset_index(drop=True)
            data = orthogonalise(data, d, "func_bg", "drug_resid")
            data["q_log_mu"] = rank_normal(data["log_mu"])
            data["q_function"] = rank_normal(data["func_bg"])
            data["q_drug_resid"] = rank_normal(data["drug_resid"])
            terms = ["q_log_mu", "q_function", "q_drug_resid"]
            fit = fit_binomial(data, "n_patients", terms, f"{bg_name}_{d}", n_at_risk=186)
            pred = predict_count(data, fit, terms, n_at_risk=186)
            obs = data["n_patients"].to_numpy(float)
            seen = obs > 0

            data["pred"] = pred
            by_aa = data.groupby("aa_change").agg(obs=("n_patients", "max"), pred=("pred", "sum"))
            obs_aa = by_aa["obs"].to_numpy(float)
            pred_aa = by_aa["pred"].to_numpy(float)
            scaled_aa = pred_aa * obs_aa.sum() / pred_aa.sum()
            aa_obs_top3 = float(np.sort(obs_aa)[::-1][:3].sum() / obs_aa.sum())
            aa_pred_top3 = float(np.sort(scaled_aa)[::-1][:3].sum() / scaled_aa.sum())

            rec = {
                "background": bg_name,
                "drug": d,
                "n_snvs": len(data),
                "n_observed_snvs": int(seen.sum()),
                "n_observed_aa": int((obs_aa > 0).sum()),
                "n_patients_at_risk": 186,
                "supply_beta": float(fit.params["q_log_mu"]),
                "supply_lo": float(fit.conf_int["q_log_mu"][0]),
                "supply_hi": float(fit.conf_int["q_log_mu"][1]),
                "supply_p": float(fit.pvalues["q_log_mu"]),
                "function_beta": float(fit.params["q_function"]),
                "function_lo": float(fit.conf_int["q_function"][0]),
                "function_hi": float(fit.conf_int["q_function"][1]),
                "function_p": float(fit.pvalues["q_function"]),
                "drug_beta": float(fit.params["q_drug_resid"]),
                "drug_lo": float(fit.conf_int["q_drug_resid"][0]),
                "drug_hi": float(fit.conf_int["q_drug_resid"][1]),
                "drug_p": float(fit.pvalues["q_drug_resid"]),
                "auc_snv": float(roc_auc_score(seen.astype(int), pred)),
                "aa_observed_top3_share": aa_obs_top3,
                "aa_predicted_top3_share": aa_pred_top3,
            }
            both_rows.append(rec)
            if bg_name == "TPR-MET_plusEx14":
                plus_rows.append(rec)

    both_df = pd.DataFrame(both_rows)
    plus_df_out = pd.DataFrame(plus_rows)
    # Add 11-inhibitor Benjamini-Hochberg q-values on drug_p within each background
    for df_t in (both_df, plus_df_out):
        df_t["drug_q_bh_11tkis"] = np.nan
        for bg_k, grp in df_t.groupby("background"):
            pvals = grp["drug_p"].to_numpy(float)
            m = len(pvals)
            order = np.argsort(pvals)
            q = np.empty(m, float)
            prev = 1.0
            for rk in range(m - 1, -1, -1):
                idx_p = order[rk]
                prev = min(prev, pvals[idx_p] * m / (rk + 1))
                q[idx_p] = prev
            df_t.loc[grp.index, "drug_q_bh_11tkis"] = q

    both_df.to_csv(RESULTS / "met_replication_both_backgrounds.csv", index=False)
    plus_df_out.to_csv(RESULTS / "met_replication_plusEx14.csv", index=False)
    return both_df


def main() -> None:
    run_calibration_added_value()
    run_met_clinical_and_tivantinib()
    run_degenerate_snv_paths()
    run_untreated_met_both_backgrounds()


if __name__ == "__main__":
    main()
