"""Compute continuous discovery-score Cox models (cutoff-free validation) and 3-tier KM stats.

Eliminates any concern over choosing a top-50 rank boundary by testing the
locked discovery model's continuous log10 predicted count (standardised per SD)
directly against overall survival (OS) and next-line ARPI progression-free
survival (rwPFS) among AR LBD missense carriers.

Output: results/outcome_continuous_score.csv
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from statsmodels.duration.hazard_regression import PHReg
from statsmodels.duration.survfunc import SurvfuncRight

from model_utils import (
    PRIMARY_OUTCOME,
    RESULTS,
    ROOT,
    TERMS_JOINT,
    fit_binomial,
    load_modelled,
    predict_count,
)

BASELINE = ["age", "gleason", "stage4"]


def main() -> None:
    frame = load_modelled()
    fit = fit_binomial(frame, PRIMARY_OUTCOME, TERMS_JOINT, "joint")
    frame = frame.assign(predicted=predict_count(frame, fit, TERMS_JOINT))
    by_aa = frame[frame["consequence"] == "missense"].groupby("aa_change")["predicted"].sum()

    pts = pd.read_csv(ROOT / "data/processed/ar_survival_patients.csv", low_memory=False)

    def max_pred(aa_str: object) -> float:
        if not isinstance(aa_str, str) or not aa_str:
            return np.nan
        vals = [float(by_aa[a]) for a in aa_str.split(";") if a in by_aa.index]
        return max(vals) if vals else np.nan

    pts["pred_score"] = pts["aa_changes"].map(max_pred)
    pts["log10_pred"] = np.log10(pts["pred_score"])

    rows = []
    specs = [
        ("Pooled 6 clinical cohorts, OS (all scorable carriers)", pts[pts["ar_group"].ne("D")], "os_months", "os_event"),
        ("Pooled 6 clinical cohorts, OS (excluding W742)", pts[pts["ar_group"].ne("D") & pts["w742"].ne(1)], "os_months", "os_event"),
        ("Pooled 6 clinical cohorts, OS (rare scorable B+C only)", pts[pts["ar_group"].isin(["B", "C"])], "os_months", "os_event"),
        ("MSK-CHORD, OS (all scorable carriers)", pts[pts["cohort"].eq("msk_chord_2024") & pts["ar_group"].ne("D")], "os_months", "os_event"),
        ("MSK-CHORD, next-ARPI rwPFS (scorable carriers)", pts[pts["cohort"].eq("msk_chord_2024") & pts["ar_group"].ne("D") & pts["next_arsi"].notna()], "rwpfs_months", "rwpfs_event"),
    ]
    for label, sub, tcol, ecol in specs:
        d = sub.dropna(subset=["log10_pred", tcol, ecol]).copy()
        d = d[d[tcol] > 0]
        z = (d["log10_pred"] - d["log10_pred"].mean()) / d["log10_pred"].std()
        for adj_lbl, covs in [("unadjusted", []), ("adjusted, baseline", BASELINE)]:
            design = pd.DataFrame({"z_log10_pred": z}, index=d.index)
            for c in covs:
                v = pd.to_numeric(d.get(c), errors="coerce")
                if v is not None and v.notna().sum() >= 0.5 * len(d) and v.nunique() >= 2:
                    design[c] = v.fillna(v.median())
            res = PHReg(d[tcol].to_numpy(float), design.to_numpy(float), status=d[ecol].to_numpy(float)).fit()
            rows.append({
                "analysis": label,
                "model": adj_lbl,
                "metric": "HR per SD",
                "n": len(d),
                "events": int(d[ecol].sum()),
                "estimate": float(np.exp(res.params[0])),
                "ci_low": float(np.exp(res.params[0] - 1.96 * res.bse[0])),
                "ci_high": float(np.exp(res.params[0] + 1.96 * res.bse[0])),
                "p": float(res.pvalues[0]),
            })

    # Non-W742 rare SCALAR top-50 (Group B excl. host-epistatic W742) vs AR wild-type (Group D), overall and metastatic-restricted
    for sub_lbl, extra_mask in [
        ("MSK-CHORD, OS: non-W742 rare SCALAR top-50 (B excl. W742) vs wild-type (D)", pd.Series(True, index=pts.index)),
        ("MSK-CHORD metastatic-only, OS: non-W742 rare SCALAR top-50 vs metastatic wild-type (D)", pts["metastatic"].eq(1)),
    ]:
        chord_bd_no742 = pts[
            pts["cohort"].eq("msk_chord_2024")
            & extra_mask
            & (((pts["ar_group"] == "B") & (pts["w742"] != 1)) | (pts["ar_group"] == "D"))
        ].dropna(subset=["os_months", "os_event"]).copy()
        chord_bd_no742 = chord_bd_no742[chord_bd_no742["os_months"] > 0]
        for adj_lbl, covs in [("unadjusted", []), ("adjusted, baseline", BASELINE)]:
            design = pd.DataFrame({"is_rare_top50_no742": (chord_bd_no742["ar_group"] == "B").astype(float)}, index=chord_bd_no742.index)
            for c in covs:
                v = pd.to_numeric(chord_bd_no742.get(c), errors="coerce")
                if v is not None and v.nunique() >= 2:
                    design[c] = v.fillna(v.median())
            res_b = PHReg(chord_bd_no742["os_months"].to_numpy(float), design.to_numpy(float), status=chord_bd_no742["os_event"].to_numpy(float)).fit()
            rows.append({
                "analysis": sub_lbl,
                "model": adj_lbl,
                "metric": "Binary HR",
                "n": len(chord_bd_no742),
                "events": int(chord_bd_no742["os_event"].sum()),
                "estimate": float(np.exp(res_b.params[0])),
                "ci_low": float(np.exp(res_b.params[0] - 1.96 * res_b.bse[0])),
                "ci_high": float(np.exp(res_b.params[0] + 1.96 * res_b.bse[0])),
                "p": float(res_b.pvalues[0]),
            })

    # KM median OS for Top-50 carriers (A+B), Lower-ranked carriers (C), and No LBD missense (D)
    valid = pts.dropna(subset=["os_months", "os_event"]).copy()
    valid = valid[valid["os_months"] > 0]
    for grp_lbl, mask in [
        ("KM median: Top-50 carriers (A+B)", valid["ar_group"].isin(["A", "B"])),
        ("KM median: Lower-ranked carriers (C)", valid["ar_group"].eq("C")),
        ("KM median: No AR LBD missense (D)", valid["ar_group"].eq("D")),
    ]:
        s = valid[mask]
        sf = SurvfuncRight(s["os_months"].to_numpy(float), s["os_event"].to_numpy(float))
        rows.append({
            "analysis": grp_lbl,
            "model": "Kaplan-Meier",
            "metric": "Median OS (months)",
            "n": len(s),
            "events": int(s["os_event"].sum()),
            "estimate": float(sf.quantile(0.5)),
            "ci_low": np.nan,
            "ci_high": np.nan,
            "p": np.nan,
        })

    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / "outcome_continuous_score.csv", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
