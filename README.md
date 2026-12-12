# SCALAR · Selection-Calibrated Landscape of Acquired Resistance

Companion software and reference data for **Genetic context and treatment history govern clinical cancer drug-resistance hotspots** by Cheng-Wei Ju.

[Explore the SCALAR Atlas](https://chengweiju.github.io/scalar-mave/) · [Download the Atlas TSV](https://raw.githubusercontent.com/ChengweiJu/scalar-mave/main/scalar_mave/scalar_atlas_v1.tsv) · [Install the Python package](#installation)

SCALAR connects functional screens with tumor sequencing and treatment histories. Use the [web portal](https://chengweiju.github.io/scalar-mave/) to look up a substitution, compare drug sensitivity across maps, or review a screen. The `scalar-mave` package supports offline Atlas queries and analysis of CSV or TSV files.

## Reference Atlas

The [17-column table](scalar_mave/scalar_atlas_v1.tsv) contains **16,820 variant–drug pairs** across eight target systems. Each row records the assay context, available scores and ranks, clinical evidence, and flags for effects that a particular genetic background may obscure.

| Coverage | Targets | Entries |
| --- | --- | ---: |
| Core calibration | *AR*, *FGFR2*, *MET*, *EGFR*, *BCR::ABL1* | 13,754 |
| Additional systems used to examine scope limits | *ALK*, *KRAS*, *ABL1* with asciminib | 3,066 |

Among the **13,753 scorable core pairs**, the top 5% captured **2,019 of 2,633 clinical events (76.7%)**. These are map-level events. Both *FGFR2* inhibitor maps use the same clinical observations, so the total can count a patient more than once.

The *AR* screen measured cells with and without enzalutamide. The portal separates **1,717 functionally scored substitutions** from **one endogenous host variant**, T878A. LNCaP cells already carry T878A, so that entry lists clinical observations and has no score or rank. The *AR* `Drug` field records clinical context, including apalutamide or abiraterone exposure.

The Atlas is a research resource. Its scores and candidate switching hypotheses cannot establish a treatment choice for an individual patient.

## Installation

Python 3.9 or later is required. The base package uses NumPy, pandas and SciPy. Install from this repository to get the matching Atlas and command-line tools.

```bash
git clone https://github.com/ChengweiJu/scalar-mave.git
cd scalar-mave
python -m pip install .
scalar-mave --version
```

## Query a variant

`query` reads the Atlas included in the package. It works offline from any directory and returns JSON. An exact variant lookup returns every matching map, including both inhibitors for *FGFR2*. Without a variant, `--top` limits the output to the first rows in rank order.

```bash
scalar-mave query --gene AR --variant T878A
scalar-mave query --gene MET --variant Y1230C
scalar-mave query --gene FGFR2 --variant A567V
scalar-mave query --gene EGFR --top 5
```

The Python API accepts single-letter substitutions and protein HGVS names.

```python
from scalar_mave import module4_query_atlas

hit = module4_query_atlas("MET", "p.Tyr1230Cys")
print(hit[["Gene", "Variant", "Clinical_Events", "Clinical_Evidence"]])
```

For Y1230C, the two clinical observations come from Recondo (1) and Yu (1). Use `--atlas path/to/table.tsv` to query another table with the same schema.

## Audit a screen

`audit` reports the separation of missense scores from synonymous controls (SNR₉₉) and the relationship between drug response and untreated function. It prints a JSON summary. With a consequence column, the output table ranks missense rows and uses synonymous rows as controls.

To match the *AR* screen comparison, exclude the host codon before the audit. Run this example from the repository root.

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

This example uses 1,940 missense nucleotide variants and 570 synonymous controls. The raw screen has SNR₉₉ of 16.14 and a drug–function correlation of −0.875. These screen-level ranks precede clinical fitting and aggregation into amino acid substitutions. Use `query` for the reference Atlas ranks.

For two backgrounds measured on the same scale, put the two score columns in one table and supply a unique ID for each missense candidate. CompMax subtracts each background's synonymous median, then takes the larger centered value for each candidate with both measurements.

```bash
scalar-mave audit paired.tsv --drug-col score_a --second-drug-col score_b \
  --variant-col variant_id --consequence-col consequence --out-csv paired_ranks.csv
```

Use `scalar-mave audit --help` for additional options. The [Python API](scalar_mave/__init__.py) exposes the individual stages for quality checks, calibration, paired maps and Atlas queries.

## Cohort analysis and compatibility

The original `scalar` Python API and the `calibrate` and `self-check` commands remain available with the `analysis` extra. Install `openpyxl` and `tabulate` for scripts that read Excel files or write Markdown tables.

```bash
python -m pip install -e '.[analysis]' openpyxl tabulate
scalar-mave self-check
```

### Calibrate a clinical count model

```bash
scalar-mave calibrate \
  --input data/processed/ar_discovery_counts.csv \
  --outcome n_patients_enz \
  --at-risk 452 \
  --drug-col enz_score \
  --output ar_calibrated_predictions.csv
```

### Run the tests

```bash
python -m pip install -e '.[analysis,test]'
python -m pytest -q tests
```

The tests check Atlas counts and lookups, paired-map calculations, the *AR* example, and compatibility with the original analysis commands.

### Cohort analysis in Python

```python
import pandas as pd
import scalar

df = pd.read_csv("data/processed/ar_discovery_counts.csv")
df = df[(df["consequence"] == "missense") & df["modelled"]].copy()

# 1. Calibrate saturation scores against clinical carrier counts
cal = scalar.calibrate(
    df,
    outcome_col="n_patients_enz",
    n_at_risk=452,
    mu_col="mu",
    function_col="function_score",
    drug_col="enz_score",
)
print(f"Discovery AUC = {cal.auc:.3f}")
print("Coefficients (log-odds / SD):", cal.params)

# 2. Benchmark predictions against 6,202 external cBioPortal patients
ext = pd.read_csv("data/processed/ar_external_cbioportal_counts.csv")
pred_s = cal.aa_predictions.set_index("aa_change")["predicted_patients"]
ext_s = ext.set_index("aa_change")["patients_total"].reindex(pred_s.index, fill_value=0)
disc_s = cal.aa_predictions.set_index("aa_change")["observed_patients"]
bench = scalar.benchmark_unseen(pred_s, ext_s, discovery_counts=disc_s)
print("External benchmark:", bench)
```

---

## Repository guide

The [web portal source](https://github.com/ChengweiJu/scalar-mave/tree/gh-pages) lives on the `gh-pages` branch. The analysis scripts retain their original `module1_` and `module2_` filenames. Their numbering predates the four stages of the current Python package.

```text
scalar_mave/                                   Command-line tools and four-stage Python API
  scalar_atlas_v1.tsv                          Bundled reference data for eight target systems
scalar/                                        Original cohort calibration and persistence API
tests/                                         Atlas, command-line and numerical checks
scripts/
  model_utils.py                               Shared binomial GLM, HC0 covariance, orthogonalisation & CV utilities
  module1_*.py                                 Module 1 statistical calibration, benchmarks, host masking & survival
  module2_*.py                                 Module 2 branching expansion, detection floor & serial ctDNA persistence
  data_prep/                                   Optional upstream GRCh38 / cohort table builders
data/processed/
  ar_lbd_variants.csv                          Enumerated AR LBD SNVs, prime-editing scores & mutational supply
  ar_discovery_counts.csv                      Uniform-floor AR discovery cfDNA carrier counts per SNV
  ar_discovery_calls.csv                       Sample-level AR discovery & trial plasma cfDNA mutation calls
  ar_cohort_summary.csv                        Sequenced and ctDNA-informative patient denominators
  ar_lbd_structure.csv                         PDB 3L3X (1.55 Å) heavy-atom ligand/residue distances & solvent exposure
  ar_alphamissense_lbd.tsv                     AlphaMissense pathogenicity scores across AR LBD codons 670–920
  ar_alphamissense_full.tsv                    Full-length human AR (P10275) AlphaMissense substitution scores
  ar_external_cbioportal_counts.csv            Deduplicated AR LBD allele counts across 21 public cohorts (n = 6,202)
  ar_external_cbioportal_stratified.csv        Stage-, TMB- and hypermutator-annotated external AR calls
  ar_survival_patients.csv                     Harmonised overall survival & baseline covariates across 6 biopsy cohorts
  ar_survival_arpi_lines.csv                   Post-sequencing next-line ARPI progression-free survival intervals
  bcr_abl1_variants.csv                        BCR-ABL1 kinase saturation mutagenesis & clinical CML carrier counts
  met_kinase_variants.csv                      Paired MET kinase (+Ex14 / ΔEx14) DMS & pan-cancer carrier counts
  panel_trinucleotide_opportunity.csv          Targeted 69-gene capture-panel trinucleotide context counts
  grch38_trinucleotide_counts.tsv              GRCh38 whole-genome trinucleotide context counts
data/external/                                 Public upstream reference tables (COSMIC v3.4, DMS & trial supplements)
results/                                       Reproducible CSV model outputs, bootstrap draws & benchmark tables
holdout_calibration/                           Pre-specified hold-out steroid EC50 portability tables
outcome_analysis/                              Multivariable Cox survival & Kaplan–Meier summary tables
```

---

## Running the original cohort analyses

```bash
# Module 1: Core statistical calibration, synthetic 1,000-cohort benchmark, and robustness checks
python scripts/model_utils.py
python scripts/module1_simulation_benchmark.py
python scripts/module1_discovery_models.py
python scripts/module1_descriptive_controls.py
python scripts/module1_tail_specification.py
python scripts/module1_structure_analysis.py
python scripts/module1_external_validation.py
python scripts/module1_external_stage_and_tmb.py
python scripts/module1_inference_robustness.py
python scripts/module1_coldstart_benchmark.py
python scripts/module1_categorical_filter_benchmark.py

# Module 1: Host-background masking (AR T878A & paired MET +Ex14 / ΔEx14), clinical METex14 validation & hold-out EC50 tests
python scripts/module1_ar_host_masking.py
python scripts/module1_met_host_masking.py
python scripts/module1_calibration_and_met_clinical.py
python scripts/module1_ar_steroid_holdout.py

# Module 1: Clinical survival & cross-gene evolutionary regimes (AR, BCR-ABL1, and MET)
python scripts/module1_clinical_survival.py
python scripts/module1_continuous_survival.py
python scripts/module1_met_post_tki_enrichment.py

# Module 2: Clonal dominance, serial ctDNA persistence & two-phase branching concentration
python scripts/module2_clonal_dominance.py
python scripts/module2_detection_floor.py
python scripts/module2_serial_ctdna_events.py
python scripts/module2_serial_ctdna_tests.py
python scripts/module2_serial_emergence_holdout.py
python scripts/module2_markov_persistence.py
python scripts/module2_branching_concentration.py
```

### Optional: Rebuilding `ar_lbd_variants.csv` from GRCh38 FASTA

Scripts that query trinucleotide contexts directly via `samtools faidx` (`scripts/data_prep/build_ar_variant_table.py`, `scripts/module1_specificity_checks.py`, `scripts/module1_opportunity_correction.py`, `scripts/module1_bcr_abl1_replication.py`, and `scripts/module1_met_untreated_regime.py`) read `SCALAR_HG38_FASTA` (and `SCALAR_HG38_GTF` for *MET* exon coordinates):

```bash
export SCALAR_HG38_FASTA=/path/to/hg38.fa
export SCALAR_HG38_GTF=/path/to/hg38.gtf
python scripts/data_prep/build_ar_variant_table.py
python scripts/data_prep/build_ar_discovery_counts.py
```

---

## Public Data Provenance

| Resource | Role in study | Accession / Source |
| :--- | :--- | :--- |
| *AR* LBD endogenous prime-editing maps (Oh et al., *Nat. Biomed. Eng.* 2026) | 2,765 engineered variants in LNCaP (viability & enzalutamide resistance) | NCBI BioProject `PRJNA1242881`, [doi:10.1038/s41551-026-01647-1](https://doi.org/10.1038/s41551-026-01647-1) |
| mCRPC plasma cfDNA discovery meta-cohort (Virtanen et al., *Ann. Oncol.* 2026) | 1,995 patients (3,399 draws), uniform ≥1.0% VAF / ≥2.0% ctDNA floor | Published Supplementary Tables 1, 3 & 6, [doi:10.1016/j.annonc.2025.10.1236](https://doi.org/10.1016/j.annonc.2025.10.1236) |
| Phase III Alliance A031201 trial ctDNA (Valentín López et al., *Clin. Cancer Res.* 2026) | 621 ctDNA-positive patients, zero-refit event calibration & paired draws | Published Supplementary Data 2 & 3, [doi:10.1158/1078-0432.CCR-25-2779](https://doi.org/10.1158/1078-0432.CCR-25-2779) |
| External prostate cohorts & MSK-CHORD timelines | 21 non-overlapping cBioPortal studies (6,202 patients) & clinical survival | [https://www.cbioportal.org](https://www.cbioportal.org) & [cBioPortal DataHub](https://github.com/cBioPortal/datahub) |
| COSMIC v3.4 mutational signatures & PCAWG / Hartwig exposures | GRCh38 SBS/DBS trinucleotide mutability & whole-genome signature checks | [https://cancer.sanger.ac.uk/signatures/](https://cancer.sanger.ac.uk/signatures/) |
| AlphaMissense proteome-wide predictions | Parameter-free evolutionary pathogenicity baseline | [doi:10.5281/zenodo.8208688](https://doi.org/10.5281/zenodo.8208688) |
| Human wild-type DHT-bound AR LBD crystal structure | 1.55 Å heavy-atom ligand & residue distances | RCSB PDB `3L3X` |
| Biochemical four-steroid AR EC50 panels (Lallous et al., 2016, 2021) | Single and T878A-double mutant steroid sensitivity | [doi:10.1186/s13059-015-0864-1](https://doi.org/10.1186/s13059-015-0864-1), [doi:10.3390/cancers13122939](https://doi.org/10.3390/cancers13122939) |
| Paired *MET* kinase DMS (+Ex14 vs ΔEx14 across 11 inhibitors; Estevam et al., *eLife* 2024, 2025) | Host-background masking & clinical *MET*ex14 NSCLC validation | [github.com/fraser-lab/MET_kinase_Inhibitor_DMS](https://github.com/fraser-lab/MET_kinase_Inhibitor_DMS) |
| *BCR-ABL1* kinase saturation mutagenesis & clinical CML compilations (Inam et al.; Sokirniy et al., 2025) | Cross-gene TKI selection & multi-dose imatinib calibration | [github.com/pritchardlabatpsu/abl_dms](https://github.com/pritchardlabatpsu/abl_dms) |

---

## License & Contact

The software is released under the [MIT License](LICENSE). Original data sources retain their respective terms.

Contact Cheng-Wei Ju (`cwju@caltech.edu`), Division of Biology and Biological Engineering, California Institute of Technology.
