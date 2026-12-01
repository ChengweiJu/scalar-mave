# SCALAR (`scalar-mave`)

**Calibrating saturation variant maps reveals host-genotype blind spots in drug resistance**

**SCALAR** (**S**aturation-map **CAL**ibration of **A**llelic **R**ecurrence) is an open-source statistical and evolutionary framework for calibrating multiplexed assays of variant effect (MAVEs — saturation mutagenesis, base editing, and prime editing) against cross-sectional and longitudinal clinical sequencing cohorts.

- **Module 1 (`module1_*` — Per-variant clinical arrival)**: Removes non-functional dropout collinearity between untreated viability and raw drug enrichment via ordinary-least-squares orthogonalisation (`r = 0.00, VIF = 1.00`), corrects targeted capture-panel trinucleotide/CpG opportunity bias, maps predictors to rank-normal standard-deviation units, and fits cohort-bounded binomial generalised linear models with Huber–White HC0 robust covariance alongside patient-cluster bootstraps.
- **Module 2 (`module2_*` — Clonal expansion & persistence)**: Couples supercritical birth–death branching expansion across the plasma circulating tumour DNA (ctDNA) detection floor (`1% VAF`) with a multi-draw Markov persistence chain across sequential clinical therapies.

All primary datasets analysed in this study are publicly available without controlled-access restrictions. Harmonised variant tables, clinical counts, and reference annotations are included under `data/processed/` and `data/external/` so every analysis script runs standalone out of the box.

---

## Installation

Requires Python ≥ 3.10.

```bash
git clone https://github.com/chengweiju/scalar-mave.git
cd scalar-mave
pip install -e .
```

Optional dependencies for reading upstream Excel workbooks and running extended survival models:

```bash
pip install openpyxl tabulate patsy
```

---

## Quickstart (`scalar-mave` CLI & Python API)

### 1. Synthetic parameter-recovery & Type I error self-check

```bash
scalar-mave self-check
```

### 2. Command-line calibration on processed *AR* discovery data

```bash
scalar-mave calibrate \
  --input data/processed/ar_discovery_counts.csv \
  --outcome n_patients_enz \
  --at-risk 452 \
  --drug-col enz_score \
  --output /tmp/ar_calibrated_predictions.csv
```

### 3. Python API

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
bench = scalar.benchmark_unseen(pred_s, ext_s)
print("External benchmark:", bench)
```

---

## Repository Structure

```text
scalar/                                        Installable Python package (`scalar-mave` CLI and core API)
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

## Reproducing All Statistical Analyses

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
| *AR* LBD endogenous prime-editing maps (Oh et al., *Nat. Biomed. Eng.* 2026) | 2,765 engineered variants in LNCaP (viability & enzalutamide resistance) | NCBI BioProject `PRJNA1242881`; [doi:10.1038/s41551-026-01647-1](https://doi.org/10.1038/s41551-026-01647-1) |
| mCRPC plasma cfDNA discovery meta-cohort (Virtanen et al., *Ann. Oncol.* 2026) | 1,995 patients (3,399 draws), uniform ≥1.0% VAF / ≥2.0% ctDNA floor | Published Supplementary Tables 1, 3 & 6; [doi:10.1016/j.annonc.2025.10.1236](https://doi.org/10.1016/j.annonc.2025.10.1236) |
| Phase III Alliance A031201 trial ctDNA (Valentín López et al., *Clin. Cancer Res.* 2026) | 621 ctDNA-positive patients, zero-refit event calibration & paired draws | Published Supplementary Data 2 & 3; [doi:10.1158/1078-0432.CCR-25-2779](https://doi.org/10.1158/1078-0432.CCR-25-2779) |
| External prostate cohorts & MSK-CHORD timelines | 21 non-overlapping cBioPortal studies (6,202 patients) & clinical survival | [https://www.cbioportal.org](https://www.cbioportal.org) & [cBioPortal DataHub](https://github.com/cBioPortal/datahub) |
| COSMIC v3.4 mutational signatures & PCAWG / Hartwig exposures | GRCh38 SBS/DBS trinucleotide mutability & whole-genome signature checks | [https://cancer.sanger.ac.uk/signatures/](https://cancer.sanger.ac.uk/signatures/) |
| AlphaMissense proteome-wide predictions | Parameter-free evolutionary pathogenicity baseline | [doi:10.5281/zenodo.8208688](https://doi.org/10.5281/zenodo.8208688) |
| Human wild-type DHT-bound AR LBD crystal structure | 1.55 Å heavy-atom ligand & residue distances | RCSB PDB `3L3X` |
| Biochemical four-steroid AR EC50 panels (Lallous et al., 2016, 2021) | Single and T878A-double mutant steroid sensitivity | [doi:10.1186/s13059-015-0864-1](https://doi.org/10.1186/s13059-015-0864-1); [doi:10.3390/cancers13122939](https://doi.org/10.3390/cancers13122939) |
| Paired *MET* kinase DMS (+Ex14 vs ΔEx14 across 11 inhibitors; Estevam et al., *eLife* 2024, 2025) | Host-background masking & clinical *MET*ex14 NSCLC validation | [github.com/fraser-lab/MET_kinase_Inhibitor_DMS](https://github.com/fraser-lab/MET_kinase_Inhibitor_DMS) |
| *BCR-ABL1* kinase saturation mutagenesis & clinical CML compilations (Inam et al.; Sokirniy et al., 2025) | Cross-gene TKI selection & multi-dose imatinib calibration | [github.com/pritchardlabatpsu/abl_dms](https://github.com/pritchardlabatpsu/abl_dms) |

---

## License & Contact

Released under the [MIT License](LICENSE).  
Correspondence: Cheng-Wei Ju (`cwju@caltech.edu`), Division of Biology and Biological Engineering, California Institute of Technology.
