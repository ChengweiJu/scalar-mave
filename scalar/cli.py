"""Command-line interface for scalar-mave."""

from __future__ import annotations

import argparse
import json

import pandas as pd

from scalar.core import calibrate, self_check


def main(argv=None) -> int:
    """Keep python -m scalar.cli working with the shared parser."""
    from scalar_mave.cli import main as cli_main

    return cli_main(argv)


def run_analysis(args: argparse.Namespace) -> None:
    if args.command == "self-check":
        metrics = self_check()
        print("SCALAR self-check passed:", json.dumps(metrics, indent=2))
    elif args.command == "calibrate":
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
        print(
            f"Wrote {len(out.aa_predictions)} calibrated amino-acid rankings to {args.output} (AUC={out.auc:.3f})"
        )


if __name__ == "__main__":
    raise SystemExit(main())
