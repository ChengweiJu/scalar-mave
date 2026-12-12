"""Command line for the SCALAR Atlas, screen diagnostics and cohort analysis."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from . import __version__
from .pipeline import (
    DEFAULT_ATLAS_PATH,
    module1_qualification_gate,
    module3_multihost_integration,
    module4_query_atlas,
    run_full_audit,
)


def _audit(args):
    sep = "\t" if args.input.suffix.lower() in (".tsv", ".txt") else ","
    df = pd.read_csv(args.input, sep=sep)
    if args.out_csv and args.out_csv.resolve() == args.input.resolve():
        raise ValueError("Choose an output path different from the input table.")
    if args.second_drug_col:
        if not args.variant_col or not args.consequence_col:
            raise ValueError("Paired maps require --variant-col and --consequence-col.")
        if args.second_drug_col == args.drug_col:
            raise ValueError("Paired maps require two different score columns.")
    elif args.variant_col:
        raise ValueError("--variant-col applies to paired maps. Supply --second-drug-col.")

    result = run_full_audit(
        df,
        drug_col=args.drug_col,
        func_col=args.func_col,
        supply_col=args.supply_col,
        consequence_col=args.consequence_col,
        platform=args.platform,
        two_cell_architecture=args.two_cell,
    )
    table = result.pop("calibrated_table")
    if args.second_drug_col:
        result["second_map_qc"] = module1_qualification_gate(
            df,
            drug_col=args.second_drug_col,
            consequence_col=args.consequence_col,
            platform=args.platform,
        )
        paired = module3_multihost_integration(
            df,
            df,
            variant_col=args.variant_col,
            score_col_a=args.drug_col,
            score_col_b=args.second_drug_col,
            consequence_col=args.consequence_col,
        )
        table = paired.pop("integrated_table")
        result["module3"] = paired

    if args.out_csv:
        table.to_csv(args.out_csv, index=False)
    print(json.dumps(result, indent=2, allow_nan=False))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="scalar-mave",
        description="SCALAR — Selection-Calibrated Landscape of Acquired Resistance",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    query = sub.add_parser("query", help="Look up variants in the bundled SCALAR Reference Atlas")
    query.add_argument(
        "--gene", required=True, help="AR, FGFR2, MET, EGFR, BCR::ABL1, ALK, KRAS or ABL1"
    )
    query.add_argument("--variant", help="Protein substitution, e.g. H875Y or p.His875Tyr")
    query.add_argument("--top", type=int, default=10, help="Rows to return if --variant is omitted")
    query.add_argument(
        "--atlas", type=Path, default=DEFAULT_ATLAS_PATH, help="Use a different Atlas TSV"
    )

    audit = sub.add_parser("audit", help="Check and rank a screen or pool two matched maps")
    audit.add_argument("input", type=Path, help="CSV or TSV table")
    audit.add_argument("--drug-col", required=True, help="Drug score column")
    audit.add_argument("--func-col", help="Untreated function or activation column")
    audit.add_argument("--supply-col", help="Mutational supply column")
    audit.add_argument("--consequence-col", help="Column identifying synonymous and missense rows")
    audit.add_argument("--platform", default="prime_editing", choices=["prime_editing", "cdna_dms"])
    audit.add_argument(
        "--two-cell", action="store_true", help="Use an independent activation measurement"
    )
    audit.add_argument(
        "--second-drug-col", help="Score column for the second background of a paired map"
    )
    audit.add_argument("--variant-col", help="Unique candidate ID column for paired maps")
    audit.add_argument(
        "--out-csv", type=Path, help="Save ranked candidates or paired CompMax results"
    )

    sub.add_parser("self-check", help="Run the synthetic parameter recovery check [analysis]")
    cal = sub.add_parser("calibrate", help="Fit a clinical count model [analysis]")
    cal.add_argument("--input", required=True, type=Path, help="Input CSV with counts and scores")
    cal.add_argument("--outcome", required=True, help="Patient count column")
    cal.add_argument("--at-risk", required=True, type=int, help="Informative cohort size")
    cal.add_argument("--mu-col", default="mu", help="Mutational supply column")
    cal.add_argument("--function-col", default="function_score", help="Baseline function column")
    cal.add_argument("--drug-col", help="Drug score column (default drug_score or enz_score)")
    cal.add_argument(
        "--output", required=True, type=Path, help="Output CSV of amino acid predictions"
    )

    args = parser.parse_args(argv)
    try:
        if args.command == "audit":
            _audit(args)
        elif args.command == "query":
            hit = module4_query_atlas(
                args.gene, args.variant, atlas_path=args.atlas, top_n=args.top
            )
            if hit.empty:
                target = " ".join(filter(None, [args.gene, args.variant]))
                print(f"No entry found for {target}.")
                return 1
            print(hit.to_json(orient="records", indent=2, force_ascii=False))
        else:
            try:
                from scalar.cli import run_analysis
            except ModuleNotFoundError as exc:
                if exc.name not in {"statsmodels", "sklearn"}:
                    raise
                parser.error(
                    "Install the analysis dependencies with python -m pip install '.[analysis]'."
                )
            run_analysis(args)
    except KeyError as exc:
        parser.error(f"Missing table column {exc}")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
