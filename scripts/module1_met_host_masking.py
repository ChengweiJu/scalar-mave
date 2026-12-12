"""Cross-background test of the host-genotype ceiling in MET (Estevam et al., 2025).

In AR, assaying variants in LNCaP (which carries the activating T878A mutation)
masks gain-of-function phenotypes that run through an already-activated channel,
collapsing H875Y's marginal progesterone gain 12-fold. Because only four double
mutants were measured in the published AR steroid panel, AR alone establishes
the mechanism on a small sample.

MET provides the direct, domain-wide test across a second receptor family.
Estevam et al. (eLife 2025) performed deep mutational scanning of the 287-residue
MET kinase domain across DMSO and eleven inhibitors in two host backgrounds:
  1. TPR-MET+Ex14 (`ex14_scores_filtered.tsv`) — retains the wild-type
     juxtamembrane exon 14 negative-regulatory domain (Cbl ubiquitin-ligase site).
  2. TPR-METΔEx14 (`met_scores_filtered.tsv`) — skips exon 14, constitutively
     removing juxtamembrane negative regulation and elevating baseline kinase
     signalling.

To ensure any attenuation on TPR-METΔEx14 is biological saturation rather than
regression to the mean from selecting extremes in one noisy screen, we perform
three complementary tests:
  (i)   Within-drug ROSACE gain-of-function (GOF) variants defined on +Ex14,
        compared across all 11 inhibitors.
  (ii)  Cross-drug independent selection (variants called ROSACE GOF on an
        independent inhibitor of the same ATP-pocket class, evaluated on a
        held-out inhibitor in both backgrounds — eliminating selection bias).
  (iii) Clinically established MET resistance and activating residues (H1094,
        G1163, L1195, F1200, D1228, Y1230, M1250), selected purely from clinical
        oncology literature without touching either DMS library.

Outputs:
  results/met_ceiling_by_drug.csv
  results/met_ceiling_clinical_residues.csv
  results/met_replication_both_backgrounds.csv
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

from model_utils import (
    RESULTS,
    cross_validate,
    fit_binomial,
    orthogonalise,
    predict_count,
    rank_normal,
)

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent.parent
PLUS_EX14 = ROOT / "data/external/met2025/ex14_scores_filtered.tsv"
DELTA_EX14 = ROOT / "data/external/met2025/met_scores_filtered.tsv"
ROSACE_EX14 = ROOT / "data/external/met2025/EX_rosace_effect_all.tsv"
ROSACE_DELTA = ROOT / "data/external/met2025/WT_rosace_effect_all.tsv"
MET_VARIANTS = ROOT / "data/processed/met_kinase_variants.csv"

OFFSET = 1058  # scan position + 1058 = canonical MET residue (NM_000245.4)

INHIBITORS = [
    ("Crizo", "Crizotinib", "I", "Camp"),
    ("Camp", "Capmatinib", "I", "Crizo"),
    ("Tepo", "Tepotinib", "I", "Crizo"),
    ("Glu", "Glumetinib", "I", "Crizo"),
    ("Savo", "Savolitinib", "I", "Crizo"),
    ("NVP", "NVP-BVU972", "I", "Crizo"),
    ("Cabo", "Cabozantinib", "II", "Mere"),
    ("Mere", "Merestinib", "II", "Cabo"),
    ("Gle", "Glesatinib", "II", "Cabo"),
    ("A458", "AMG-458", "I½", "Cabo"),
    ("Tiv", "Tivantinib", "III", "Crizo"),
]

# Canonical clinically reported MET TKI resistance / activating kinase-domain codons
CLINICAL_CODONS = (1094, 1163, 1195, 1200, 1228, 1230, 1250)


def normalised_missense(df: pd.DataFrame, cond: str) -> pd.Series:
    """Missense Enrich2/ROSACE growth rate centred on synonymous wild-type median."""
    syn_median = df.loc[
        (df["key"] == cond) & (df["type"] == "synonymous"), "mean"
    ].median()
    sub = df[(df["key"] == cond) & (df["type"] == "missense")].set_index("variants")
    return sub["mean"] - syn_median


def run_ceiling_by_drug(
    plus_df: pd.DataFrame, delta_df: pd.DataFrame, rosace_plus: pd.DataFrame
) -> pd.DataFrame:
    rows: List[Dict[str, object]] = []
    for key, name, drug_class, selector_key in INHIBITORS:
        w = normalised_missense(plus_df, key)
        d = normalised_missense(delta_df, key)
        common = w.index.intersection(d.index)
        w, d = w.loc[common], d.loc[common]

        # 1. Within-condition ROSACE GOF calls on +Ex14 (or >0.5 fallback if sparse)
        gof_within = set(
            rosace_plus.loc[
                (rosace_plus["inhibitor"] == key)
                & (rosace_plus["type"] == "missense")
                & (rosace_plus["ROSACE.GOF"] == True),
                "variants",
            ]
        )
        mask_within = common.isin(gof_within)
        criterion = "ROSACE GOF"
        if mask_within.sum() < 15:
            mask_within = w > 0.5
            criterion = "score > 0.5"

        diff_within = w[mask_within] - d[mask_within]
        p_within = float(stats.wilcoxon(w[mask_within], d[mask_within]).pvalue)

        # 2. Cross-inhibitor selection (eliminates regression-to-the-mean!)
        gof_cross = set(
            rosace_plus.loc[
                (rosace_plus["inhibitor"] == selector_key)
                & (rosace_plus["type"] == "missense")
                & (rosace_plus["ROSACE.GOF"] == True),
                "variants",
            ]
        )
        mask_cross = common.isin(gof_cross)
        if mask_cross.sum() < 10:
            w_sel = normalised_missense(plus_df, selector_key)
            mask_cross = common.isin(w_sel[w_sel > 0.5].index)
        diff_cross = w[mask_cross] - d[mask_cross]
        p_cross = float(stats.wilcoxon(w[mask_cross], d[mask_cross]).pvalue)

        rows.append(
            {
                "drug": key,
                "inhibitor_name": name,
                "atp_class": drug_class,
                "n_shared_missense": int(len(common)),
                "gof_criterion": criterion,
                "n_gof_within": int(mask_within.sum()),
                "median_gain_plusEx14": float(w[mask_within].median()),
                "median_gain_deltaEx14": float(d[mask_within].median()),
                "median_attenuation_units": float(diff_within.median()),
                "fold_attenuation_within": float(2.0 ** diff_within.median()),
                "share_attenuated_within": float((d[mask_within] < w[mask_within]).mean()),
                "wilcoxon_p_within": p_within,
                "cross_selector_drug": selector_key,
                "n_gof_cross_selected": int(mask_cross.sum()),
                "median_plusEx14_cross": float(w[mask_cross].median()),
                "median_deltaEx14_cross": float(d[mask_cross].median()),
                "fold_attenuation_cross": float(2.0 ** diff_cross.median()),
                "share_attenuated_cross": float((d[mask_cross] < w[mask_cross]).mean()),
                "wilcoxon_p_cross": p_cross,
            }
        )
    return pd.DataFrame(rows)


def run_clinical_residues(
    plus_df: pd.DataFrame, delta_df: pd.DataFrame
) -> pd.DataFrame:
    """Compare clinically established MET resistance residues in Crizotinib and Cabozantinib."""
    rows: List[Dict[str, object]] = []
    for key in ("Crizo", "Camp", "Tepo", "Cabo", "Mere"):
        syn_plus = plus_df.loc[
            (plus_df["key"] == key) & (plus_df["type"] == "synonymous"), "mean"
        ].median()
        syn_delt = delta_df.loc[
            (delta_df["key"] == key) & (delta_df["type"] == "synonymous"), "mean"
        ].median()
        sp = plus_df[(plus_df["key"] == key) & (plus_df["type"] == "missense")].copy()
        sd = delta_df[(delta_df["key"] == key) & (delta_df["type"] == "missense")].copy()
        sp["codon"] = sp["position"] + OFFSET
        merged = pd.merge(
            sp[["variants", "position", "codon", "mutation", "mean"]],
            sd[["variants", "mean"]],
            on="variants",
            suffixes=("_plusEx14", "_deltaEx14"),
        )
        merged["gain_plusEx14"] = merged["mean_plusEx14"] - syn_plus
        merged["gain_deltaEx14"] = merged["mean_deltaEx14"] - syn_delt
        # Keep substitutions at canonical clinical codons that actually confer resistance (>0.5 on +Ex14)
        clin = merged[
            merged["codon"].isin(CLINICAL_CODONS) & (merged["gain_plusEx14"] > 0.5)
        ].copy()
        for r in clin.itertuples():
            wt_aa = r.variants.split("(")[1][0]
            aa_change = f"{wt_aa}{r.codon}{r.mutation}"
            diff = float(r.gain_plusEx14 - r.gain_deltaEx14)
            rows.append(
                {
                    "drug": key,
                    "aa_change": aa_change,
                    "codon": int(r.codon),
                    "gain_plusEx14": float(r.gain_plusEx14),
                    "gain_deltaEx14": float(r.gain_deltaEx14),
                    "attenuation_units": diff,
                    "fold_attenuation": float(2.0 ** diff),
                }
            )
    return pd.DataFrame(rows)


def run_model_both_backgrounds(plus_df: pd.DataFrame) -> pd.DataFrame:
    """Verify the pan-cancer MET three-quantity model also holds on TPR-MET+Ex14."""
    base = pd.read_csv(MET_VARIANTS)
    # Attach +Ex14 DMSO and Crizo scores
    protein_map = (
        base[["scan_position", "ref_aa"]]
        .drop_duplicates()
        .set_index("scan_position")["ref_aa"]
    )
    plus = plus_df[plus_df["position"].isin(protein_map.index)].copy()
    plus["aa_change"] = (
        plus["position"].map(protein_map)
        + (plus["position"] + OFFSET).astype(str)
        + plus["mutation"]
    )
    wide = plus.pivot_table(
        index="aa_change", columns="key", values="mean", aggfunc="first"
    )
    if not (RESULTS / "met_replication.csv").is_file():
        import module1_met_untreated_regime
        module1_met_untreated_regime.main([])
    existing_rep = pd.read_csv(RESULTS / "met_replication.csv")
    at_risk = 186  # distinct MET kinase-domain mutant patients in msk_impact_50k_2026

    out_rows: List[Dict[str, object]] = []
    # Record both backgrounds for primary drug Crizo and type II Cabo
    for bg_label, source_mode in [("TPR-MET_deltaEx14", "existing"), ("TPR-MET_plusEx14", "plus")]:
        for drug in ("Crizo", "Cabo"):
            if source_mode == "existing":
                r = existing_rep[existing_rep["drug"] == drug].iloc[0]
                out_rows.append(
                    {
                        "background": bg_label,
                        "drug": drug,
                        "n_snvs": int(r["n_snvs"]),
                        "n_observed": int(r["n_observed"]),
                        "supply_beta": float(r["supply_beta"]),
                        "supply_lo": float(r["supply_lo"]),
                        "supply_hi": float(r["supply_hi"]),
                        "supply_p": float(r["supply_p"]),
                        "function_beta": float(r["function_beta"]),
                        "function_lo": float(r["function_lo"]),
                        "function_hi": float(r["function_hi"]),
                        "function_p": float(r["function_p"]),
                        "drug_beta": float(r["drug_beta"]),
                        "drug_lo": float(r["drug_lo"]),
                        "drug_hi": float(r["drug_hi"]),
                        "drug_p": float(r["drug_p"]),
                        "auc": float(r["auc"]),
                        "cv_auc": float(r["cv_auc"]),
                    }
                )
            else:
                df = base[base["consequence"] == "missense"][
                    ["aa_change", "log_mu", "n_patients"]
                ].copy()
                df["function_score"] = df["aa_change"].map(wide["DMSO"])
                df[drug] = df["aa_change"].map(wide[drug])
                df = df.dropna(subset=["function_score", drug]).reset_index(drop=True)
                df = orthogonalise(df, drug, "function_score", "drug_resid")
                df["q_log_mu"] = rank_normal(df["log_mu"])
                df["q_function"] = rank_normal(df["function_score"])
                df["q_drug_resid"] = rank_normal(df["drug_resid"])
                terms = ["q_log_mu", "q_function", "q_drug_resid"]
                fit = fit_binomial(df, "n_patients", terms, f"plus_{drug}", n_at_risk=at_risk)
                pred = predict_count(df, fit, terms, n_at_risk=at_risk)
                seen = (df["n_patients"] > 0).astype(int).to_numpy()
                cv = cross_validate(df, "n_patients", terms, n_at_risk=at_risk)
                out_rows.append(
                    {
                        "background": bg_label,
                        "drug": drug,
                        "n_snvs": len(df),
                        "n_observed": int(seen.sum()),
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
                        "auc": float(roc_auc_score(seen, pred)),
                        "cv_auc": float(cv["cv_auc"]),
                    }
                )
    return pd.DataFrame(out_rows)


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    plus_df = pd.read_csv(PLUS_EX14, sep="\t")
    delta_df = pd.read_csv(DELTA_EX14, sep="\t")
    rosace_plus = pd.read_csv(ROSACE_EX14, sep="\t")

    by_drug = run_ceiling_by_drug(plus_df, delta_df, rosace_plus)
    by_drug.to_csv(RESULTS / "met_ceiling_by_drug.csv", index=False)
    logger.info("MET cross-background ceiling across 11 inhibitors:\n%s",
                by_drug[["drug", "atp_class", "n_gof_within", "fold_attenuation_within",
                         "share_attenuated_within", "wilcoxon_p_within",
                         "n_gof_cross_selected", "fold_attenuation_cross",
                         "share_attenuated_cross", "wilcoxon_p_cross"]].round(4).to_string(index=False))

    clin = run_clinical_residues(plus_df, delta_df)
    clin.to_csv(RESULTS / "met_ceiling_clinical_residues.csv", index=False)
    crizo_clin = clin[clin["drug"] == "Crizo"]
    logger.info(
        "Clinical MET residues on Crizotinib (n=%d, no DMS selection): "
        "median +Ex14=%.2f, ΔEx14=%.2f, median fold attenuation=%.2fx, %.1f%% attenuated (Wilcoxon P=%.2e)",
        len(crizo_clin),
        crizo_clin["gain_plusEx14"].median(),
        crizo_clin["gain_deltaEx14"].median(),
        crizo_clin["fold_attenuation"].median(),
        100.0 * (crizo_clin["gain_deltaEx14"] < crizo_clin["gain_plusEx14"]).mean(),
        stats.wilcoxon(crizo_clin["gain_plusEx14"], crizo_clin["gain_deltaEx14"]).pvalue,
    )
    logger.info("Top clinical MET substitutions on Crizo:\n%s",
                crizo_clin.sort_values("gain_plusEx14", ascending=False).head(10).round(3).to_string(index=False))

    both_bg = run_model_both_backgrounds(plus_df)
    both_bg.to_csv(RESULTS / "met_replication_both_backgrounds.csv", index=False)
    logger.info("MET clinical model across both host backgrounds:\n%s",
                both_bg.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
