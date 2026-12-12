# SCALAR · Selection-Calibrated Landscape of Acquired Resistance

Companion software and reference data for **Genetic context and treatment history govern clinical cancer drug-resistance hotspots**.

[Explore the Atlas](https://chengweiju.github.io/scalar-mave/) · [Download the TSV](https://raw.githubusercontent.com/ChengweiJu/scalar-mave/main/scalar_mave/scalar_atlas_v1.tsv) · [Analysis guide](scripts/README.md)

SCALAR connects functional screens with tumor sequencing and treatment histories. Use the web portal to look up a variant, compare inhibitor profiles or inspect a screen. The Python package includes the same Atlas for offline use.

## Reference Atlas

The [reference table](scalar_mave/scalar_atlas_v1.tsv) contains **16,820 variant–drug pairs** across eight target systems.

| Coverage | Targets | Entries |
| --- | --- | ---: |
| Core calibration | *AR*, *FGFR2*, *MET*, *EGFR*, *BCR::ABL1* | 13,754 |
| Scope boundaries | *ALK*, *KRAS*, *ABL1* with asciminib | 3,066 |

Among the **13,753 scorable core pairs**, the top 5% captured **2,019 of 2,633 clinical events (76.7%)**. The counts refer to observations within each map. A patient can contribute to more than one map.

The *AR* screen measured cells with and without enzalutamide. The portal separates **1,717 scored substitutions** from **T878A**, which the LNCaP cells already carry. T878A has clinical observations but no functional score or rank. The *AR* `Drug` field records clinical context.

## Quick start

Install from the repository with Python 3.9 or later. The base package uses NumPy, pandas and SciPy.

```bash
git clone https://github.com/ChengweiJu/scalar-mave.git
cd scalar-mave
python -m pip install .
scalar-mave query --gene MET --variant Y1230C
```

`query` returns JSON with scores, clinical observations and context flags. For example, Y1230C has two recorded events, one from Recondo and one from Yu. Use `--top 5` in place of `--variant Y1230C` to retrieve the first five ranked entries.

```bash
scalar-mave audit screen.csv --drug-col drug_score --func-col function_score \
  --consequence-col consequence --out-csv rankings.csv
```

`audit` checks screen quality and ranks candidates. The [analysis guide](scripts/README.md) includes a runnable example, paired-map pooling with CompMax, and the optional `analysis` installation for `calibrate` and `self-check`.

## Research use

Atlas scores and switching hypotheses alone cannot establish a treatment choice for an individual patient. The [MIT License](LICENSE) covers the software. Source datasets retain their respective terms.
