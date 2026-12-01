"""Command-line interface for scalar-mave."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from scalar.core import calibrate, self_check


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="scalar-mave",
        description="SCALAR: Saturation-map CALibration of Allelic Recurrence",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("self-check", help="Run synthetic parameter-recovery self-check under r=-0.875 collinearity")

    cal_p = sub.add_parser("calibrate", help="Calibrate a MAVE CSV table against clinical allele counts")
    cal_p.add_argument("--input", required=True, type=Path, help="Input CSV with mutability, viability, drug score and counts")
    cal_p.add_argument("--outcome", required=True, help="Clinical patient count column (e.g. n_patients_enz)")
    cal_p.add_argument("--at-risk", required=True, type=int, help="Informative cohort size at risk")
    cal_p.add_argument("--mu-col", default="mu", help="Mutational supply column (default: mu)")
    cal_p.add_argument("--function-col", default="function_score", help="Baseline viability column (default: function_score)")
    cal_p.add_argument("--drug-col", default=None, help="Raw drug score column (default: drug_score or enz_score)")
    cal_p.add_argument("--output", required=True, type=Path, help="Output CSV of calibrated amino-acid predictions")

    args = parser.parse_args()
    if args.cmd == "self-check":
        metrics = self_check()
        print("SCALAR self-check passed:", json.dumps(metrics, indent=2))
    elif args.cmd == "calibrate":
        df = pd.read_csv(args.input)
        if "consequence" in df.columns:
            df = df[df["consequence"] == "missense"].copy()
        if "modelled" in df.columns:
            df = df[df["modelled"].astype(bool)].copy()
        drug_col = args.drug_col or ("drug_score" if "drug_score" in df.columns else "enz_score")
        out = calibrate(
            df,
            outcome_col=args.outcome,
            n_at_risk=args.at_risk,
            mu_col=args.mu_col,
            function_col=args.function_col,
            drug_col=drug_col,
        )
        out.aa_predictions.to_csv(args.output, index=False)
        print(f"Wrote {len(out.aa_predictions)} calibrated amino-acid rankings to {args.output} (AUC={out.auc:.3f})")


if __name__ == "__main__":
    main()
