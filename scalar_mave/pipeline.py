"""SCALAR screen quality checks, calibration, paired maps and Atlas lookup."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata


def blom_rank_normal(values: np.ndarray) -> np.ndarray:
    """Blom inverse-normal rank transformation with average ranks for ties."""
    arr = np.asarray(values, dtype=float)
    out = np.full_like(arr, np.nan)
    ok = np.isfinite(arr)
    n = int(ok.sum())
    if n:
        r = rankdata(arr[ok])
        out[ok] = norm.ppf((r - 0.375) / (n + 0.25))
    return out


def module1_qualification_gate(
    df: pd.DataFrame,
    drug_col: str,
    consequence_col: Optional[str] = None,
    syn_label: str = "synonymous",
    miss_label: str = "missense",
    platform: str = "prime_editing",
) -> dict[str, Any]:
    """Module 1: Pre-clinical Qualification & Scope Gate (synonymous-normalized SNR_99)."""
    scores = pd.to_numeric(df[drug_col], errors="coerce").replace([np.inf, -np.inf], np.nan)
    if consequence_col:
        cs = df[consequence_col].astype(str).str.lower()
        syn = scores[cs.str.fullmatch(syn_label.lower() + r"(_variant)?", na=False)].dropna()
        miss = scores[cs.str.contains(miss_label.lower(), na=False)].dropna()
    else:
        syn = pd.Series(dtype=float)
        miss = scores.dropna()

    n_miss = len(miss)
    n_syn = len(syn)
    p99 = float(np.percentile(miss, 99)) if n_miss > 0 else np.nan

    if n_syn >= 10:
        med_syn = float(np.median(syn))
        sd_syn = float(np.std(syn, ddof=1))
        snr99 = float((p99 - med_syn) / sd_syn) if sd_syn > 0 else np.nan
    else:
        med_syn, sd_syn, snr99 = np.nan, np.nan, np.nan

    is_pe = platform.lower() in ("prime_editing", "pe", "peer-seq", "peer_seq", "sge")
    if np.isnan(snr99):
        status = "Caution (insufficient controls or undefined SNR99)"
        action = "Verify known clinical resistance positive controls before deployment."
    elif is_pe and snr99 >= 5.0:
        status = "Pass (Endogenous editing SNR99 >= 5.0)"
        action = "Proceed to Module 2 architecture-aware calibration."
    elif is_pe and snr99 < 5.0:
        status = "FAIL (Low SNR99 < 5.0; suspect bypassed host signalling)"
        action = "Review screen quality before interpreting any rankings."
    elif snr99 >= 2.0:
        status = "Caution (cDNA DMS dispersion baseline)"
        action = "Check positive controls and review the dispersion of neutral scores."
    else:
        status = "FAIL (Insufficient signal-to-noise ratio)"
        action = "Review screen quality before interpreting any rankings."

    return {
        "module": "Module 1: Qualification & Scope Gate",
        "platform": platform,
        "n_missense": n_miss,
        "n_synonymous": n_syn,
        "med_syn": None if np.isnan(med_syn) else round(med_syn, 4),
        "sd_syn": None if np.isnan(sd_syn) else round(sd_syn, 4),
        "missense_p99": None if np.isnan(p99) else round(p99, 4),
        "snr99": None if np.isnan(snr99) else round(snr99, 3),
        "gate1_status": status,
        "recommended_action": action,
    }


def module2_architecture_calibration(
    df: pd.DataFrame,
    drug_col: str,
    func_col: Optional[str] = None,
    supply_col: Optional[str] = None,
    two_cell_architecture: bool = False,
    w_drug: float = 1.0,
    w_func_prior: float = 0.40,
    w_sup_prior: float = 0.25,
) -> dict[str, Any]:
    """Calibrate scores using the assay design and measured correlation."""
    d = df.copy()
    drug_raw = pd.to_numeric(d[drug_col], errors="coerce").to_numpy(dtype=float, na_value=np.nan)
    has_func = func_col is not None
    if two_cell_architecture and not has_func:
        raise ValueError("The two-cell model requires a function column.")
    func_raw = (
        pd.to_numeric(d[func_col], errors="coerce").to_numpy(dtype=float, na_value=np.nan)
        if has_func
        else None
    )

    r_map = np.nan
    vif = None
    if has_func:
        ok = np.isfinite(drug_raw) & np.isfinite(func_raw)
        if ok.sum() > 10 and np.ptp(func_raw[ok]) > 0 and np.ptp(drug_raw[ok]) > 0:
            r_map = float(np.corrcoef(func_raw[ok], drug_raw[ok])[0, 1])
            vif = float(1.0 / max(1e-4, 1.0 - r_map**2))

    # Use assay information alone to select the calibration.
    if two_cell_architecture and has_func:
        regime = "Regime 2: Separate two-cell viability/activation + drug"
        z_drug = blom_rank_normal(drug_raw)
        z_func = blom_rank_normal(func_raw)
        w_f = w_func_prior
        rationale = "Independent activation/viability screen removes low-activation escape traps."
    elif has_func and np.isfinite(r_map) and r_map <= -0.30:
        regime = "Regime 1: Same-line negative confounding (r_map <= -0.30 -> orthogonalize)"
        slope, intercept = np.polyfit(func_raw[ok], drug_raw[ok], 1)
        resid = drug_raw - (intercept + slope * func_raw)
        z_drug = blom_rank_normal(resid)
        z_func = blom_rank_normal(func_raw)
        w_f = w_func_prior
        rationale = (
            f"Strong negative correlation (r_map={r_map:.3f}, VIF={vif:.2f}) indicates dropout "
            "confounding. The residual accounts for untreated function."
        )
    else:
        regime = "Regime 3: Coupled same-line / non-negative (zero-shot w_func = 0 prior)"
        z_drug = blom_rank_normal(drug_raw)
        z_func = np.zeros_like(z_drug)
        w_f = 0.0
        rationale = (
            "Use the drug score without a function prior when the correlation "
            "is weak, positive or unavailable."
        )

    score = w_drug * z_drug + w_f * z_func
    if supply_col:
        sup_vals = pd.to_numeric(d[supply_col], errors="coerce").to_numpy(
            dtype=float, na_value=np.nan
        )
        z_sup = blom_rank_normal(np.log10(np.maximum(sup_vals, 1e-12)))
        score = score + w_sup_prior * np.where(np.isfinite(z_sup), z_sup, 0.0)
        supply_used = True
    else:
        supply_used = False

    d["scalar_score"] = score
    d["scalar_rank"] = d["scalar_score"].rank(ascending=False, method="min")
    d["scalar_percentile"] = np.round(100.0 * d["scalar_score"].rank(pct=True), 2)

    return {
        "module": "Module 2: Architecture-Aware Calibration",
        "r_map": None if np.isnan(r_map) else round(r_map, 4),
        "vif": round(vif, 3) if vif is not None else None,
        "regime": regime,
        "w_func_applied": w_f,
        "supply_integrated": supply_used,
        "rationale": rationale,
        "calibrated_table": d,
    }


def module3_multihost_integration(
    df_a: pd.DataFrame,
    df_b: pd.DataFrame,
    variant_col: str,
    score_col_a: str,
    score_col_b: Optional[str] = None,
    consequence_col: Optional[str] = None,
    syn_label: str = "synonymous",
) -> dict[str, Any]:
    """Pool shared candidates on their native scales.

    With consequence labels, center each map on synonymous controls and rank
    missense candidates. Unlabelled inputs use the full map as a reference.
    """
    sc_b = score_col_b or score_col_a

    def prepare(frame, col):
        out = frame[[variant_col, col]].copy()
        out[col] = pd.to_numeric(out[col], errors="coerce").replace([np.inf, -np.inf], np.nan)
        if consequence_col:
            cs = frame[consequence_col].astype(str).str.lower()
            neutral = out.loc[cs.str.fullmatch(syn_label.lower() + r"(_variant)?"), col].dropna()
            if len(neutral) < 2:
                raise ValueError(f"{col} requires at least two finite synonymous scores.")
            out = out.loc[cs.str.contains("missense", na=False)]
        else:
            # Retain the original API's whole-map fallback for unlabelled tables.
            neutral = out[col].dropna()
            if len(neutral) < 2:
                raise ValueError(f"{col} requires at least two finite scores.")
        if out[variant_col].isna().any() or out[variant_col].duplicated().any():
            raise ValueError("CompMax requires a unique, nonmissing key for each candidate.")
        return out.dropna(subset=[col]), float(neutral.median()), float(neutral.std())

    a, med_a, sd_a = prepare(df_a, score_col_a)
    b, med_b, sd_b = prepare(df_b, sc_b)
    sd_ratio = max(sd_a, sd_b) / max(1e-6, min(sd_a, sd_b))

    m = (
        a[[variant_col, score_col_a]]
        .rename(columns={score_col_a: "raw_a"})
        .merge(
            b[[variant_col, sc_b]].rename(columns={sc_b: "raw_b"}),
            on=variant_col,
            how="inner",
            validate="one_to_one",
        )
    )
    if m.empty:
        raise ValueError("No shared variants with two finite scores.")
    m["centered_a"] = m["raw_a"] - med_a
    m["centered_b"] = m["raw_b"] - med_b
    m["compmax"] = np.fmax(m["centered_a"], m["centered_b"])
    m["host_delta"] = m["centered_b"] - m["centered_a"]
    m["compmax_rank"] = m["compmax"].rank(ascending=False, method="min")
    n_masked = int((np.abs(m["host_delta"]) >= 1.5).sum())

    return {
        "module": "Module 3: Multi-Host Integration (CompMax)",
        "n_shared_variants": len(m),
        "centering": "synonymous median" if consequence_col else "whole-map median",
        "center_a": round(med_a, 4),
        "center_b": round(med_b, 4),
        "med_syn_a": round(med_a, 4) if consequence_col else None,
        "med_syn_b": round(med_b, 4) if consequence_col else None,
        "sd_syn_a": round(sd_a, 4) if consequence_col else None,
        "sd_syn_b": round(sd_b, 4) if consequence_col else None,
        "neutral_sd_ratio": round(sd_ratio, 3),
        "synz_warning": sd_ratio > 1.25,
        "n_strong_epistatic_shifts": n_masked,
        "recommendation": (
            "The reference dispersions differ by more than 1.25-fold."
            if sd_ratio > 1.25
            else "The reference dispersions are within 1.25-fold."
        ),
        "integrated_table": m,
    }


DEFAULT_ATLAS_PATH = Path(__file__).with_name("scalar_atlas_v1.tsv")


def module4_query_atlas(
    gene: str,
    variant: Optional[str] = None,
    atlas_path: Path = DEFAULT_ATLAS_PATH,
    top_n: int = 10,
) -> pd.DataFrame:
    """Module 4: Query the unified 8-oncogene SCALAR Reference Atlas."""
    if not variant and top_n < 1:
        raise ValueError("top_n must be positive.")
    df = pd.read_csv(atlas_path, sep="\t", encoding="utf-8")
    sub = df[df["Gene"].str.upper() == gene.strip().upper()]
    if variant:
        v_clean = variant.strip().upper().replace("P.", "")
        sub = sub[
            (sub["Variant"].str.upper() == v_clean)
            | (sub["HGVS_p"].str.upper().str.replace("P.", "", regex=False) == v_clean)
        ]
        return sub
    return sub.sort_values("SCALAR_Rank", na_position="last", kind="stable").head(top_n)


def run_full_audit(
    df: pd.DataFrame,
    drug_col: str,
    func_col: Optional[str] = None,
    supply_col: Optional[str] = None,
    consequence_col: Optional[str] = None,
    platform: str = "prime_editing",
    two_cell_architecture: bool = False,
) -> dict[str, Any]:
    """Execute Modules 1 and 2 end-to-end on a saturation mutagenesis table."""
    m1 = module1_qualification_gate(
        df, drug_col=drug_col, consequence_col=consequence_col, platform=platform
    )
    # Synonymous controls set the reference distribution, outside candidate ranks.
    candidates = df
    if consequence_col:
        candidates = df[
            df[consequence_col].astype(str).str.contains("missense", case=False, na=False)
        ]
    if not np.isfinite(pd.to_numeric(candidates[drug_col], errors="coerce")).any():
        raise ValueError("No candidate variants with a finite drug score.")
    m2 = module2_architecture_calibration(
        candidates,
        drug_col=drug_col,
        func_col=func_col,
        supply_col=supply_col,
        two_cell_architecture=two_cell_architecture,
    )
    table = m2.pop("calibrated_table")
    return {"module1": m1, "module2": m2, "calibrated_table": table}
