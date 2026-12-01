# cBioPortal AR ligand-binding-domain missense validation cohort

**Date assembled:** 2026-11-23
**Source:** cBioPortal public REST API, `https://www.cbioportal.org/api` (no key required)
**Gene:** AR, Entrez 367
**Domain window:** codons 629-920 inclusive (modern/current AR numbering)
**Outputs:** `data/processed/cbioportal_ar_lbd_counts.csv` (this cohort),
`results/cbioportal_provenance.md` (this file)

## Headline numbers

| Quantity | Value |
|---|---|
| Prostate-cancer studies queried | 30 |
| Studies contributing >=1 AR LBD missense patient | 21 |
| Distinct prostate-cancer patients profiled (union, deduplicated) | 6202 |
| Distinct patients carrying an AR LBD missense substitution | 261 |
| Distinct AR LBD amino-acid substitutions observed | 40 |
| AR LBD missense (patient x allele) observations after dedup | 952 |

## AACR GENIE

AACR GENIE is **not** served by the public cBioPortal instance. The GENIE instance
(`https://genie.cbioportal.org/api/studies`) returns **HTTP 401** without credentials, and a
keyword search of the public portal (`GET /studies?keyword=genie`) returns only an unrelated
sarcoma study. GENIE therefore contributes nothing here; obtaining it needs AACR/Synapse
credentials and would have to be added separately.

## Studies

`patients profiled` = distinct patients in the study's mutation sample list
(`<studyId>_sequenced`, else `<studyId>_all`), restricted to prostate cancer and to real
patient material (see exclusions). For the five pan-cancer MSK cohorts only samples with
`CANCER_TYPE == "Prostate Cancer"` are counted.

| studyId | cohort | patients profiled | LBD-missense patients | LBD-missense records | numbering convention | material | sample types |
|---|---|---|---|---|---|---|---|
| `msk_chord_2024` | MSK-CHORD (MSK, Nature 2024) - prostate subset | 3211 | 84 | 98 | modern (coordinate-verified) | tumour tissue | Primary 2130, Metastasis 1070, Local Recurrence 7, Unknown 4 |
| `msk_impact_50k_2026` | MSK-IMPACT 50K (MSK, Cancer Cell 2026) - prostate subset | 2893 | 112 | 145 | modern (coordinate-verified) | tumour tissue | Primary 1956, Metastasis 1363, Local Recurrence 3, Unknown 2 |
| `prostate_msk_2024` | Prostate Cancer (MSK, Clin Cancer Res 2024) | 2257 | 83 | 102 | modern (coordinate-verified) | tumour tissue | Primary 1441, Metastasis 816, Local Recurrence 2, Unknown 1 |
| `msk_met_2021` | MSK MetTropism (MSK, Cell 2021) - prostate subset | 2172 | 83 | 100 | modern (coordinate-verified) | tumour tissue | Primary 1312, Metastasis 860 |
| `prad_msk_stopsack_2021` | Race Differences in Prostate Cancer (MSK, 2021) | 2069 | 71 | 86 | modern (coordinate-verified) | tumour tissue | Primary 1062, Metastatic 990, not recorded 17 |
| `prad_cdk12_mskcc_2020` | Prostate Adenocarcinoma (MSK, Eur Urol 2020) | 1465 | 52 | 61 | modern (coordinate-verified) | tumour tissue | Primary 857, Metastasis 608 |
| `prad_pik3r1_msk_2021` | Prostate Adenocarcinoma (MSK, Clin Cancer Res 2022) | 1417 | 45 | 53 | modern (coordinate-verified) | tumour tissue | Primary 825, Metastasis 592 |
| `prad_p1000` | Prostate Adenocarcinoma (MSK/DFCI, Nat Genet 2018) | 1013 | 42 | 47 | modern (coordinate-verified) | tumour tissue | Primary 680, Metastasis 333 |
| `msk_impact_2017` | MSK-IMPACT (MSK, Nat Med 2017) - prostate subset | 624 | 27 | 40 | modern (coordinate-verified) | tumour tissue | Primary 394, Metastasis 323 |
| `prad_tcga_pan_can_atlas_2018` | Prostate Adenocarcinoma (TCGA, PanCancer Atlas) | 494 | 0 | 0 | n/a (no LBD missense) | tumour tissue | Primary 494 |
| `prad_cpcg_2017` | Prostate Adenocarcinoma (CPC-GENE, Nature 2017) | 477 | 0 | 0 | n/a (no LBD missense) | tumour tissue | not recorded 272, Primary 205 |
| `prad_mskcc_2017` | Prostate Cancer (MSK, JCO Precis Oncol 2017) | 451 | 21 | 32 | modern (coordinate-verified) | tumour tissue | Primary 276, Metastasis 228 |
| `prad_su2c_2019` | Metastatic Prostate Adenocarcinoma (SU2C/PCF, PNAS 2019) | 429 | 52 | 66 | modern (coordinate-verified) | tumour tissue | not recorded 444 |
| `prad_mcspc_mskcc_2020` | Metastatic castration-sensitive PCa (MSK, Clin Cancer Res 2020) | 424 | 8 | 8 | modern (coordinate-verified) | tumour tissue | not recorded 424 |
| `msk_ctdna_vte_2024` | MSK ctDNA cohort (MSK, Nat Med 2024) - prostate subset | 318 | 41 | 67 | modern (coordinate-verified) | plasma cfDNA | not recorded 318 |
| `prostate_dkfz_2018` | Prostate Cancer (DKFZ, Cancer Cell 2018) | 282 | 0 | 0 | n/a (no LBD missense) | tumour tissue | not recorded 313 |
| `prad_mskcc` | Prostate Adenocarcinoma (MSK, Cancer Cell 2010) | 163 | 3 | 4 | modern (coordinate-verified) | tumour tissue | Primary 132, Metastasis 31 |
| `prad_su2c_2015` | Metastatic Prostate Cancer (SU2C/PCF, Cell 2015) | 150 | 21 | 23 | modern (coordinate-verified) | tumour tissue | Metastasis 150 |
| `prad_msk_2025` | Prostate Adenocarcinoma (MSK, 2025) | 120 | 7 | 9 | modern (coordinate-verified) | tumour tissue | Metastasis 80, Primary 40 |
| `prad_broad` | Prostate Adenocarcinoma (Broad/Cornell, Nat Genet 2012) | 112 | 0 | 0 | n/a (no LBD missense) | tumour tissue | not recorded 112 |
| `prad_idhmut_msk_2025` | Prostate Cancer IDH-mutant cohort (MSK, 2024) | 95 | 0 | 0 | n/a (no LBD missense) | tumour tissue | not recorded 55, Primary 29, Metastasis 11, cfDNA 2, ctDNA 2 |
| `nepc_wcm_2016` | Neuroendocrine Prostate Cancer (Multi-Institute, Nat Med 2016) | 81 | 6 | 8 | modern (coordinate-verified) | tumour tissue | not recorded 114 |
| `mpcproject_broad_2021` | Metastatic Prostate Cancer Project (Broad, 2021) | 79 | 1 | 1 | modern (coordinate-verified) | tumour tissue | not recorded 82 |
| `prad_eururol_2017` | Prostate Adenocarcinoma (SMMU, Eur Urol 2017) | 65 | 0 | 0 | n/a (no LBD missense) | tumour tissue | not recorded 65 |
| `prad_mich` | Metastatic Prostate Adenocarcinoma (MCTP, Nature 2012) | 59 | 5 | 6 | modern (coordinate-verified) | tumour tissue | Metastasis 50, Primary 11 |
| `prad_broad_2013` | Prostate Adenocarcinoma (Broad/Cornell, Cell 2013) | 57 | 0 | 0 | n/a (no LBD missense) | tumour tissue | Primary 55, Metastasis 2 |
| `prad_fhcrc` | Prostate Adenocarcinoma (Fred Hutchinson CRC, Nat Med 2016) | 56 | 6 | 8 | modern (coordinate-verified) | tumour tissue | Metastasis 123, Primary 18 |
| `prostate_pcbm_swiss_2019` | Prostate Cancer Brain Metastases (Bern, Nat Commun 2022) | 51 | 7 | 15 | modern (coordinate-verified) | tumour tissue | Metastasis 105, Primary Tumour 63 |
| `prad_msk_2019` | Prostate Cancer (MSK, Cell Metab 2020) | 10 | 0 | 0 | n/a (no LBD missense) | tumour tissue | Primary 18 |
| `prad_msk_mdanderson_2023` | MDA PCa PDX (MD Anderson, Clin Cancer Res 2024) | 0 | 0 | 0 | n/a (no LBD missense) | tumour tissue | - |

Queried and retained with **zero** AR LBD missense calls:
`prad_broad`, `prad_broad_2013`, `prad_cpcg_2017`, `prad_eururol_2017`, `prad_idhmut_msk_2025`, `prad_msk_2019`, `prad_msk_mdanderson_2023`, `prad_tcga_pan_can_atlas_2018`, `prostate_dkfz_2018`.

Excluded entirely:
- `prad_mskcc_2014` (Prostate Adenocarcinoma, MSK PNAS 2014) - no mutation molecular profile
  in cBioPortal (copy-number only).
- `prad_organoids_msk_2022`, `prad_mskcc_cheny1_organoids_2014` - organoid/cell-line panels,
  not independent patients.
- `prad_msk_mdanderson_2023` - every sample is `SAMPLE_CLASS == "Xenograph"` (PDX); it drops
  to 0 patients after the sample-class filter. Its two AR LBD calls (H875Y in
  MDA-PCa-Pat-133, T878A in MDA-PCa-Pat-316) are therefore **not** in the table.
- Within retained studies, any sample whose `SAMPLE_CLASS` matches cell line or xenograft
  (e.g. LNCaP, CWR22Rv1, LuCAP35, LNM971 in `prad_mskcc`) plus a name-pattern fallback for
  studies that do not record `SAMPLE_CLASS`.

## Numbering convention

AR has two conventions offset by one: modern (L702H, W742C, H875Y, F877L, T878A) and older
(L701H, W741C, H874Y, F876L, T877A). Two independent checks were run per study:

1. **Hotspot label set.** Which of the two anchor sets appears in `proteinChange`.
2. **Genomic coordinate check (decisive).** Every record is returned on GRCh37 with
   `refseqMrnaId NM_000044.3`. hg19 positions were lifted to hg38 with a single constant
   offset of **+780,158 bp**, derived empirically by intersecting, over many records, the set
   of offsets consistent with the reference base in this project's own hg38 AR LBD table
   (`data/processed/ar_lbd_variants.csv`); exactly one offset survived. Each SNV was then
   looked up by `(hg38 position, ref, alt)` in that table and its project-derived modern
   amino-acid label compared with the portal's `proteinChange`.

**Result: every study uses MODERN numbering, and no record required shifting.** Across all
studies the coordinate check gave 100% agreement and **zero** disagreements - e.g. L702H sits
at hg19 chrX:66,931,463 T>A -> hg38 67,711,621 T>A, and H875Y at hg19 chrX:66,943,543 C>T ->
hg38 67,723,701 C>T, both matching this project's modern labels exactly. No study was
ambiguous: there is not a single `L701H`/`W741C`/`H874Y`/`F876L`/`T877A` label in the pull.
Studies with no AR LBD missense call are marked `n/a` - their convention is untested but
irrelevant, since they contribute no rows.

## Patient-level deduplication

Counts are distinct **patients**, never samples. Because the selected cohorts overlap heavily
(the MSK studies are nested subsets of one institutional pool, and `prad_p1000` is an
aggregate of the published exome cohorts), patient identifiers were canonicalised before
counting:

- MSK studies all expose the same `P-XXXXXXX` identifier, so plain string equality unifies
  them across the 13 MSK cohorts that use it. TCGA (`TCGA-XX-XXXX`), Broad and the SU2C-2015
  `SC_`/`MO_`/`TP_` identifiers are likewise shared verbatim with `prad_p1000`.
- `prad_su2c_2019` exposes numeric patient ids but names its samples after the cohort alias
  (`MO_1040-Tumor` -> patient `5115026`); an alias map built from its sample ids links the
  SU2C-2015 and `prad_p1000` alias-style ids to those numeric ids.
- `prad_p1000` composite ids embed the source cohort id and were resolved to it:
  `PROS11496-6115321-SM-6CNQ5` -> SU2C `6115321`, `05-011G4_LUNG` -> FHCRC `05-011`,
  `11040` -> WCM `WCMC11040`.

Canonicalisation collapsed 284 raw-identifier carriers to **261**
distinct patients. `patients_total` in the CSV is the canonicalised distinct-patient count,
so it is generally **smaller** than the sum of the per-study columns; `studies_detected`
counts how many studies reported the allele at all.

**Residual risk:** `prad_mich` (MCTP) and `prostate_pcbm_swiss_2019` share no identifier
scheme with `prad_p1000`, so a patient appearing in both would still be counted twice. Both
are small (59 and 51 profiled patients) and together contribute 21 LBD-missense records, so
the effect on the ranking is marginal but non-zero.

## Variant-class handling

- Kept: records with `mutationType` containing `Missense` whose `proteinChange` is a single
  amino-acid substitution (`^[A-Z]\d+[A-Z]$`) with codon in 629-920.
- The codon is taken from the `proteinChange` label, **not** from `proteinPosStart`: for a
  di/tri-nucleotide variant `proteinPosStart` can sit on the preceding codon (one DNP H875Y
  carrier is reported with `proteinPosStart` 874).
- 23 of the 952 retained observations are **multi-nucleotide** variants (DNP), not
  SNVs - mostly L702H (`66931463 TC>AT`, T>A plus a synonymous third-base change) and H875Y.
  If the model scores single-base mutational supply only, these should be re-examined; they
  are included here because they are genuine missense substitutions.
- Dropped as not single-residue substitutions: `H875_T878delinsLIKS` (1 patient,
  `msk_impact_50k_2026`/`msk_chord_2024`) and `F877_T878delinsLA` (1 patient,
  `msk_chord_2024`).
- In-frame indels, frameshifts, nonsense and splice variants in the LBD were not counted.

## Known data quirks

- `GET /studies/prad_cpcg_2017/molecular-profiles` plus a mutation fetch on
  `prad_cpcg_2017_sequenced` returns two **TCGA** samples (`TCGA-FC-A8O0`, `TCGA-VP-A875`)
  that are not members of that sample list (which contains `EOPC-*` ids). Both calls are
  outside the LBD (A597T, R608Q), so nothing propagates to the table, but the study's
  mutation data in cBioPortal should not be relied on.
- `prad_msk_mdanderson_2023` spells `SAMPLE_CLASS` as `Xenograph`.
- `prad_su2c_2019`, `prad_mcspc_mskcc_2020`, `msk_ctdna_vte_2024`, `nepc_wcm_2016`,
  `mpcproject_broad_2021`, `prostate_dkfz_2018`, `prad_broad`, `prad_eururol_2017` do not
  record `SAMPLE_TYPE`, so primary/metastasis breakdown is unavailable for them.

## Specimen type

All retained studies are **tumour tissue** except `msk_ctdna_vte_2024`, which is
**plasma cell-free DNA** (MSK-ACCESS); it contributes 41
LBD-missense patients out of 318 profiled - a
far higher rate than the tissue cohorts, as expected for ctDNA sampling of treated mCRPC.
`prad_idhmut_msk_2025` records 4 cfDNA/ctDNA samples among its 95 patients but contributes no
AR LBD missense call.

## Queried alleles

Found (14/31, with distinct-patient counts): W742C (25), W742L (14), L702H (81), H875Y (65), T878A (72), F877L (8), V716M (14), S889G (4), R630Q (8), T878S (8), M896L (2), F827L (1), H790R (1), D891Y (1).

Absent (17/31): C687Y, K778M, M750L, M750V, W742S, I899M, C687F, G751C, M746L, D891H, I883M, M895I, V714I, A700G, A699V, R727C, I883N.

## API calls

All calls unauthenticated against `https://www.cbioportal.org/api`:

1. `GET /studies?projection=SUMMARY&pageSize=10000` - 553 studies; filtered on
   `cancerTypeId in (prad, prostate)` or `prostate` in the study name -> 31 candidates.
2. `GET /studies?keyword=genie` - confirmed no GENIE study on the public portal.
3. `GET https://genie.cbioportal.org/api/studies?projection=SUMMARY` - **HTTP 401**.
4. Per study (`{studyId}` over the 33 candidates):
   - `GET /studies/{studyId}/molecular-profiles` - pick the `MUTATION_EXTENDED` profile
     (always `{studyId}_mutations`).
   - `GET /studies/{studyId}/sample-lists` - pick `{studyId}_sequenced`, else
     `{studyId}_all`.
   - `POST /molecular-profiles/{studyId}_mutations/mutations/fetch?projection=DETAILED`
     with body `{"entrezGeneIds": [367], "sampleListId": "{studyId}_sequenced"}`.
   - `GET /sample-lists/{studyId}_sequenced` - denominator sample ids.
   - `GET /studies/{studyId}/samples?projection=DETAILED` - sample -> patient mapping.
   - `GET /studies/{studyId}/clinical-data?clinicalDataType=SAMPLE&projection=SUMMARY&pageSize=10000000`
     - `CANCER_TYPE`, `CANCER_TYPE_DETAILED`, `SAMPLE_TYPE`, `SAMPLE_CLASS`,
     `SPECIMEN_TYPE`, `SPECIMEN_PRESERVATION_TYPE`.

Raw JSON responses were cached per call during assembly; re-running the two scripts against a
fresh pull reproduces the CSV. Note that cBioPortal studies are versioned by release, so
counts can drift on a later pull - this snapshot is 2026-11-23.
