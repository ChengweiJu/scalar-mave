# SCALAR analysis guide

Run the examples from the [repository root](../README.md). The [web portal](https://chengweiju.github.io/scalar-mave/) and the [packaged table](../scalar_mave/scalar_atlas_v1.tsv) share the same records. The [portal source](https://github.com/ChengweiJu/scalar-mave/tree/gh-pages) is on the `gh-pages` branch.

## Offline lookup

```python
from scalar_mave import module4_query_atlas

hit = module4_query_atlas("MET", "p.Tyr1230Cys")
print(hit[["Gene", "Variant", "Clinical_Events", "Clinical_Evidence"]])
```

A query returns every map that matches the substitution. For example, `scalar-mave query --gene FGFR2 --variant A567V` returns both inhibitor maps. Use `--atlas path/to/table.tsv` for another table with the same schema.

## Audit the AR screen

The screen comparison excludes codon 878 because LNCaP cells carry T878A. This example uses the [bundled variant table](../data/processed/ar_lbd_variants.csv).

```bash
python - <<'PYTHON'
import pandas as pd

data = pd.read_csv("data/processed/ar_lbd_variants.csv")
data.loc[data.codon != 878].to_csv("ar_screen.csv", index=False)
PYTHON

scalar-mave audit ar_screen.csv \
  --drug-col enz_score --func-col function_score \
  --consequence-col consequence --platform prime_editing \
  --out-csv ar_screen_rankings.csv
```

The audit uses 1,940 missense nucleotide variants and 570 synonymous controls. The raw screen has SNR₉₉ of 16.14 and a drug–function correlation of −0.875. The output ranks individual missense rows. For clinically fitted ranks aggregated by amino acid substitution, use `query`.

## Compare two backgrounds

Supply scores from two matched backgrounds on a common scale, a unique ID for each missense candidate and a consequence column identifying synonymous and missense rows. CompMax subtracts each map’s synonymous median and takes the larger centered value for candidates with both measurements.

```bash
scalar-mave audit paired.tsv --drug-col score_a --second-drug-col score_b \
  --variant-col variant_id --consequence-col consequence --out-csv paired_ranks.csv
```

The paired *MET* comparison uses 1,491 shared substitutions accessible through single-nucleotide changes. The *MET* Atlas covers 5,120 substitutions across the union of the two maps. These different candidate sets can give different ranks.

## Cohort analysis and tests

The `analysis` extra adds statsmodels and scikit-learn for the `scalar` API and cohort commands. Some scripts also read Excel workbooks or write Markdown tables.

```bash
python -m pip install -e '.[analysis,test]' openpyxl tabulate
python -m pytest -q tests
scalar-mave self-check
scalar-mave calibrate --input data/processed/ar_discovery_counts.csv \
  --outcome n_patients_enz --at-risk 452 --drug-col enz_score \
  --output ar_calibrated_predictions.csv
```

## Study analyses

The scripts use the [processed inputs](../data/processed/) and [source tables](../data/external/). The `module1_` and `module2_` filename prefixes distinguish cohort analyses from longitudinal analyses. The four functions in the [package API](../scalar_mave/__init__.py) describe the screen and lookup workflow.

Run each group in order. These commands regenerate local tables under `results/`, `outcome_analysis/tables/` and `holdout_calibration/tables/`.

### Calibration and external validation

```bash
python scripts/module1_discovery_models.py
python scripts/module1_coldstart_benchmark.py
python scripts/module1_external_validation.py
python scripts/module1_ar_host_masking.py
python scripts/module1_met_host_masking.py
python scripts/module1_calibration_and_met_clinical.py
python scripts/module1_bcr_abl1_replication.py
```

### Longitudinal observations and holdout analyses

```bash
python scripts/module2_serial_ctdna_events.py
python scripts/module2_serial_ctdna_tests.py
python scripts/module2_serial_emergence_holdout.py
python scripts/module2_clonal_dominance.py
python scripts/module2_detection_floor.py
python scripts/module2_markov_persistence.py
python scripts/module2_branching_concentration.py
python scripts/module1_ar_steroid_holdout.py
```

The serial analysis separates 136 patients with a single draw from the longitudinal test set of 555 intervals. Seven of the 12 newly detected substitutions were absent from training.

### Outcomes and cohort checks

```bash
python scripts/module1_clinical_survival.py
python scripts/module1_continuous_survival.py
python scripts/module1_ar_regimen_and_w742.py
python scripts/module1_categorical_filter_benchmark.py
```

All time-to-event analyses require positive follow-up and a recorded event indicator for that endpoint. The treatment-duration model uses 1,223 eligible MSK-CHORD patients and 808 discontinuations. The overall survival model spans six cohorts, 3,641 patients and 1,227 deaths. In `outcome_cox.csv`, select `group_A` to compare hotspot carriers with patients without a detected *AR* ligand-binding-domain missense mutation.

## Optional source reconstruction

The *MET* and *BCR::ABL1* regressions use the included variant tables by default. Their `--rebuild` options require external resources. Genome-based scripts read `SCALAR_HG38_FASTA` and, for *MET*, `SCALAR_HG38_GTF`. They require an indexed GRCh38 reference and `samtools`. The *BCR::ABL1* rebuild also requires the upstream dose table `TileSeq_full_kinase_alldoses_with_lfc_corrected_netgrowths.csv` in `data/external/abl2025/`.

Some scripts in [data_prep](data_prep/) use study-specific cBioPortal downloads. Rebuilding the treatment-stage data from live sources can change the cohort. Use the included study inputs for comparisons to the manuscript.

## Selected data sources

| Resource | Role in study | Accession / Source |
| :--- | :--- | :--- |
| *AR* LBD endogenous prime-editing maps (Oh et al., *Nat. Biomed. Eng.* 2026) | 2,765 engineered variants in LNCaP (viability & enzalutamide resistance) | NCBI BioProject `PRJNA1242881`, [doi:10.1038/s41551-026-01647-1](https://doi.org/10.1038/s41551-026-01647-1) |
| mCRPC plasma cfDNA discovery meta-cohort (Virtanen et al., *Ann. Oncol.* 2026) | 1,995 patients (3,399 draws), uniform ≥1.0% VAF / ≥2.0% ctDNA floor | Published Supplementary Tables 1, 3 & 6, [doi:10.1016/j.annonc.2025.10.1236](https://doi.org/10.1016/j.annonc.2025.10.1236) |
| Phase III Alliance A031201 trial ctDNA (Valentín López et al., *Clin. Cancer Res.* 2026) | 621 ctDNA-positive patients, zero-refit event calibration & paired draws | Published Supplementary Data 2 & 3, [doi:10.1158/1078-0432.CCR-25-2779](https://doi.org/10.1158/1078-0432.CCR-25-2779) |
| External prostate cohorts & MSK-CHORD timelines | 6,202 deduplicated external patients and six survival cohorts | [https://www.cbioportal.org](https://www.cbioportal.org) & [cBioPortal DataHub](https://github.com/cBioPortal/datahub) |
| COSMIC v3.4 mutational signatures & PCAWG / Hartwig exposures | GRCh38 SBS/DBS trinucleotide mutability & whole-genome signature checks | [https://cancer.sanger.ac.uk/signatures/](https://cancer.sanger.ac.uk/signatures/) |
| AlphaMissense proteome-wide predictions | Parameter-free evolutionary pathogenicity baseline | [doi:10.5281/zenodo.8208688](https://doi.org/10.5281/zenodo.8208688) |
| Human wild-type DHT-bound AR LBD crystal structure | 1.55 Å heavy-atom ligand & residue distances | RCSB PDB `3L3X` |
| Biochemical four-steroid AR EC50 panels (Lallous et al., 2016, 2021) | Single and T878A-double mutant steroid sensitivity | [doi:10.1186/s13059-015-0864-1](https://doi.org/10.1186/s13059-015-0864-1), [doi:10.3390/cancers13122939](https://doi.org/10.3390/cancers13122939) |
| Paired *MET* kinase DMS (+Ex14 vs ΔEx14 across 11 inhibitors; Estevam et al., *eLife* 2024, 2025) | Host-background masking & clinical *MET*ex14 NSCLC validation | [github.com/fraser-lab/MET_kinase_Inhibitor_DMS](https://github.com/fraser-lab/MET_kinase_Inhibitor_DMS) |
| *BCR-ABL1* kinase saturation mutagenesis & clinical CML compilations (Inam et al.; Sokirniy et al., 2025) | Cross-gene TKI selection & multi-dose imatinib calibration | [github.com/pritchardlabatpsu/abl_dms](https://github.com/pritchardlabatpsu/abl_dms) |
