"""Regression checks for the distributed Atlas and the two command-line workflows."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from scalar_mave import (
    module2_architecture_calibration,
    module3_multihost_integration,
    module4_query_atlas,
    run_full_audit,
)
from scalar_mave.cli import main
from scalar_mave.pipeline import DEFAULT_ATLAS_PATH


def test_atlas_coverage_and_capture():
    atlas = pd.read_csv(DEFAULT_ATLAS_PATH, sep="\t")
    assert atlas.shape == (16820, 17)
    assert atlas.groupby("Gene").size().to_dict() == {
        "AR": 1718,
        "FGFR2": 3752,
        "MET": 5120,
        "EGFR": 1582,
        "BCR::ABL1": 1582,
        "ALK": 381,
        "KRAS": 2668,
        "ABL1": 17,
    }
    assert not atlas.duplicated(["Gene", "Variant", "Drug"]).any()
    core = atlas[atlas.System_Role == "Core_Calibrated"]
    assert len(core) == 13754
    assert core.loc[core.SCALAR_Score.isna(), "Variant"].tolist() == ["T878A"]
    scored = core.dropna(subset=["SCALAR_Percentile"])
    assert len(scored) == 13753
    assert scored.Clinical_Events.sum() == 2633
    assert scored.loc[scored.SCALAR_Percentile >= 95, "Clinical_Events"].sum() == 2019
    assert scored.loc[scored.SCALAR_Percentile < 75, "Clinical_Events"].sum() == 316
    met = atlas[atlas.Gene == "MET"].set_index("Variant")
    changed = {"D1228H": 3, "L1195V": 2, "Y1230C": 2, "Y1230H": 2}
    assert met.loc[list(changed), "Clinical_Events"].to_dict() == changed


@pytest.mark.parametrize(
    "gene,variant,expected",
    [
        ("AR", "H875Y", 1),
        ("AR", "p.Thr878Ala", 1),
        ("fgfr2", "A567V", 2),
        ("MET", "p.Y1230C", 1),
        ("EGFR", "L792H", 1),
        ("BCR::ABL1", "T315I", 1),
        ("ALK", "G1202R", 1),
        ("KRAS", "Q61H", 1),
        ("ABL1", "T315I", 1),
    ],
)
def test_query(gene, variant, expected):
    found = module4_query_atlas(gene, variant)
    assert len(found) == expected
    assert set(found.Gene) == {gene.upper()}
    assert found.Clinical_Evidence.notna().all()


def test_cli_query_from_another_directory(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    assert main(["query", "--gene", "AR", "--variant", "T878A"]) == 0
    (row,) = json.loads(capsys.readouterr().out)
    assert row["SCALAR_Rank"] is None and row["Clinical_Events"] == 11
    assert main(["query", "--gene", "MET", "--top", "3"]) == 0
    rows = json.loads(capsys.readouterr().out)
    assert len(rows) == 3
    assert main(["query", "--gene", "AR", "--variant", "unknown"]) == 1


def test_ar_screen_audit_preserves_filtered_indices():
    source = Path(__file__).resolve().parents[1] / "data/processed/ar_lbd_variants.csv"
    data = pd.read_csv(source)
    result = run_full_audit(
        data[data.codon != 878],
        "enz_score",
        "function_score",
        consequence_col="consequence",
    )
    assert result["module1"]["n_synonymous"] == 570
    assert result["module1"]["snr99"] == pytest.approx(16.14, abs=0.005)
    assert result["module2"]["regime"].startswith("Regime 1")
    assert result["module2"]["r_map"] == pytest.approx(-0.875, abs=0.001)
    tab = result["calibrated_table"]
    assert tab.aa_change.nunique() == 1717
    assert tab.scalar_rank.notna().sum() == 1940
    assert tab.scalar_rank.equals(tab.scalar_score.rank(method="min", ascending=False))
    assert tab.scalar_percentile.equals((100 * tab.scalar_score.rank(pct=True)).round(2))


def test_independent_function_and_drug_only_paths():
    tab = pd.DataFrame({"score": [1, 3, 2], "function": [2, 1, 3]}, index=[21, 45, 79])
    paired = module2_architecture_calibration(tab, "score", "function", two_cell_architecture=True)
    assert paired["regime"].startswith("Regime 2")
    single = module2_architecture_calibration(tab, "score")
    assert single["regime"].startswith("Regime 3")
    assert single["calibrated_table"].scalar_rank.tolist() == [3, 1, 2]


def test_paired_cli_centers_each_map_and_ranks_shared_candidates(tmp_path, capsys):
    df = pd.DataFrame(
        {
            "id": list(range(14)),
            "type": ["synonymous"] * 10 + ["missense"] * 4,
            "a": [0, 2] * 5 + [2, 6, 4, np.nan],
            "b": [10, 14] * 5 + [20, 13, 14, 40],
        }
    )
    path, output = tmp_path / "pair.tsv", tmp_path / "results.csv"
    df.to_csv(path, sep="\t", index=False)
    assert (
        main(
            [
                "audit",
                str(path),
                "--drug-col",
                "a",
                "--second-drug-col",
                "b",
                "--variant-col",
                "id",
                "--consequence-col",
                "type",
                "--out-csv",
                str(output),
            ]
        )
        == 0
    )
    report = json.loads(capsys.readouterr().out)
    assert report["module3"]["n_shared_variants"] == 3
    assert report["module3"]["med_syn_a"] == 1
    assert report["module3"]["med_syn_b"] == 12
    rows = pd.read_csv(output).set_index("id")
    assert rows.compmax.to_dict() == {10: 8, 11: 5, 12: 3}
    assert rows.compmax_rank.to_dict() == {10: 1, 11: 2, 12: 3}


def test_bad_inputs_are_reported(tmp_path, capsys):
    dup = pd.DataFrame({"id": ["x", "x"], "score": [1, 3]})
    with pytest.raises(ValueError, match="unique"):
        module3_multihost_integration(dup, dup, "id", "score")
    path = tmp_path / "bad.csv"
    dup.to_csv(path, index=False)
    with pytest.raises(SystemExit) as exc:
        main(["audit", str(path), "--drug-col", "absent"])
    assert exc.value.code == 2
    assert "absent" in capsys.readouterr().err


def test_analysis_commands_if_installed(tmp_path, capsys):
    pytest.importorskip("statsmodels")
    pytest.importorskip("sklearn")
    assert main(["self-check"]) == 0
    assert "self-check passed" in capsys.readouterr().out
    data = Path(__file__).resolve().parents[1] / "data/processed/ar_discovery_counts.csv"
    output = tmp_path / "ar.csv"
    assert (
        main(
            [
                "calibrate",
                "--input",
                str(data),
                "--outcome",
                "n_patients_enz",
                "--at-risk",
                "452",
                "--drug-col",
                "enz_score",
                "--output",
                str(output),
            ]
        )
        == 0
    )
    assert pd.read_csv(output).aa_change.nunique() == 1717


def test_treatment_duration_cohort():
    """Use identical positive follow-up denominators for curves and models."""
    pytest.importorskip("statsmodels")
    from scripts.module1_clinical_survival import km_summary, logrank

    path = Path(__file__).resolve().parents[1] / "data/processed/ar_survival_patients.csv"
    columns = ["cohort", "ar_group", "next_arsi", "tot_months", "tot_event"]
    data = pd.read_csv(path, usecols=columns)
    subset = data[data.cohort.eq("msk_chord_2024") & data.next_arsi.notna()]
    with np.errstate(divide="ignore", invalid="ignore"):
        summary = km_summary(subset, "tot_months", "tot_event").set_index("group")
    assert summary.n.sum() == 1223 and summary.events.sum() == 808
    assert summary.loc[["A", "D"], "n"].tolist() == [20, 1188]
    assert summary.loc[["A", "D"], "median_months"].round(1).tolist() == [5.6, 11.0]
    assert logrank(subset, "tot_months", "tot_event", list("ABCD"))["n"] == 1223
