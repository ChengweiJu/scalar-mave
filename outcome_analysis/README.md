# Does the allele-recurrence model also predict patient outcome?

A standalone analysis. Nothing here has been written into the manuscript and no
manuscript artefact was rebuilt.

The paper explains **which** AR ligand-binding-domain allele recurs under
enzalutamide, from mutation supply, retained function and drug advantage. The
question asked here is different and was never tested: does the same ranking
separate **how patients do**? If a rare, non-hotspot allele that the model ranks
highly carries the same prognosis as L702H, the model stops being an
evolutionary explanation of mutation frequency and becomes a way to read a
variant of unknown significance on a clinical sequencing report.

**Short answer.** Among men who carry an AR LBD missense variant, carrying one
the model ranks in its top 50 roughly triples the hazard of death relative to
carrying one it ranks lower: HR 3.16 (95% CI 1.38–7.26, P = 0.0066) across seven
cohorts, 3.06 (1.28–7.33, P = 0.012) in MSK-CHORD alone, and 3.25 (1.02–10.40,
P = 0.047) for progression-free survival on the next antiandrogen. The result
survives deleting every W742 carrier. Restricted to the rare alleles on their
own, with the three hotspots removed, the point estimate holds at 2.19 but 40
patients cannot settle it (P = 0.11).

![Outcome analysis](figures/outcome_analysis.png)

---

## 1. Data

Everything came from the public cBioPortal REST API. No registration, no key,
no data-use agreement; the pulls are reproducible from the scripts listed at the
bottom.

| Cohort | Patients contributed | What it carries |
|---|---|---|
| `msk_chord_2024` (prostate arm) | 3,211 | OS, PRISSMM treatment timeline with agent names and start/stop days, NLP-derived radiographic progression |
| `prad_su2c_2019` (SU2C/PCF) | 429 | OS, curated abiraterone/enzalutamide exposure |
| `prostate_msk_2024` | 307 | OS, PFS |
| `msk_met_2021` (prostate) | 101 | OS, age at sequencing |
| `prad_organoids_msk_2022` | 35 | OS |
| `prad_pik3r1_msk_2021` | 5 | OS |
| `prad_msk_2025` | 2 | OS |
| **Pooled, de-duplicated** | **4,090** | 154 LBD-missense carriers, 3,718 with usable survival |

MSK studies share `P-xxxxxxx` patient identifiers, so the overlap de-duplicates
exactly rather than approximately — 67 of CHORD's AR carriers also appear in
`msk_met_2021`, 75 in `prostate_msk_2024`, 40 in `prad_pik3r1_msk_2021`. Each
patient is kept once, from the richest study that holds them. The SU2C series
is independent of all of them.

Localised-disease cohorts (TCGA, CPCG, `prad_mskcc`, `prad_mich`) were excluded
by design: they contribute three AR carriers between them and no antiandrogen
exposure. The survey behind that decision is `results/outcome_cohort_survey.csv`.

### Time origin

Every MSK study measures overall survival from the date of sequencing, and the
MSK-CHORD timeline is indexed to that same day — every `Sequencing` event sits
at day 0 and diagnoses at negative days. This was verified rather than assumed:
survival correlates at r = 0.94 with the last event day measured from
sequencing, against r = 0.32 with the last event day measured from diagnosis.

That matters more than it sounds. AR LBD mutations are late, subclonal events.
Clocking survival from diagnosis while detecting the allele years later would
hand every carrier the years they had to survive in order to be sequenced at
all, and the mutant groups would look artificially good. Here the genotype is
observed at time zero, so no left-truncation correction is needed.

## 2. Groups

Fixed from the discovery-cohort model before any outcome was read. The ranking
is the joint model's predicted recurrence per amino-acid change, fitted on
`n_patients_enz` exactly as in the manuscript pipeline — none of the cohorts
analysed here contributed a coefficient.

They are not naive patients, though, and it should be said plainly: five of
them (`msk_chord_2024`, `prostate_msk_2024`, `prad_su2c_2019`, `msk_met_2021`,
`prad_pik3r1_msk_2021`) are inside the pooled set the paper already uses to
validate the ranking against allele *frequency*. The quantity tested here,
survival, was never used in fitting or in that validation, so the ordering test
is not circular — but the top-50 boundary was drawn knowing how often these
alleles recur in roughly these men.

| Group | Definition | Pooled n | Composition |
|---|---|---|---|
| A | The three alleles patients carry most: L702H, H875Y, T878A | 107 | L702H 37, T878A 21, H875Y 20, plus 29 carrying a hotspot alongside a second LBD change |
| B | Other LBD missense inside the model's top 50 | 25 | W742C 9, W742L 7, F877L 4, V716M 3, L745I 1, S889G 1 |
| C | Other LBD missense outside the top 50 | 22 | R630Q 4, T878S 4, P893S 2, and twelve singletons |
| D | No AR LBD missense call | 3,936 | — |

Group B is mostly W742. That is a real limitation of the available patients, not
a choice, and section 4 deals with it directly.

## 3. Results

### 3.1 The dominant hotspots are severely prognostic

| End point | Group A | Group D | Adjusted HR | P |
|---|---|---|---|---|
| OS, MSK-CHORD | 25.5 months | 89.3 months | 3.48 (2.54–4.77) | 7 × 10⁻¹⁵ |
| rwPFS on next ARSI | 5.0 months | 13.6 months | 2.65 (1.66–4.21) | 4 × 10⁻⁵ |
| Pooled OS | 26.0 months | 81.2 months | 2.23 (1.68–2.98) | 4 × 10⁻⁸ |

Medians are Kaplan–Meier; hazard ratios are adjusted for age, Gleason grade and
stage. This is the expected result and it anchors the scale.

### 3.2 The model's rank separates outcome within carriers

This is the test that matters, and it is the cleanest one available: every
patient in it carries an LBD missense variant, so all of them were sequenced at
a moment when an allele was present. The mutant-versus-wild-type detection
asymmetry cancels.

| Population | n | HR, top 50 vs rest | P |
|---|---|---|---|
| Pooled, OS, all carriers | 119 | 2.72 (1.24–5.96) | 0.012 |
| Pooled, OS, excluding W742 | 101 | 2.80 (1.27–6.20) | 0.011 |
| Pooled, OS, rare alleles only (B vs C) | 40 | 2.19 (0.84–5.73) | 0.111 |
| CHORD, OS, all carriers | 84 | 2.53 (1.14–5.64) | 0.023 |
| CHORD, rwPFS, all carriers | 33 | 2.32 (0.80–6.75) | 0.124 |

Adjusted for age, Gleason and stage the pooled estimate rises to 3.16
(1.38–7.26, P = 0.0066), CHORD OS to 3.06 (1.28–7.33, P = 0.012) and CHORD
rwPFS to 3.25 (1.02–10.40, P = 0.047).

### 3.3 Each group against wild type

| Group | OS, adjusted HR | P | rwPFS, adjusted HR | P |
|---|---|---|---|---|
| A | 3.48 (2.54–4.77) | 7 × 10⁻¹⁵ | 2.65 (1.66–4.21) | 4 × 10⁻⁵ |
| B | 1.67 (0.75–3.72) | 0.21 | 1.11 (0.50–2.50) | 0.80 |
| C | 1.20 (0.57–2.53) | 0.63 | 0.86 (0.32–2.31) | 0.77 |

Group B points the right way and group C sits on the null, which is the ordering
the model predicts, but neither reaches significance against a wild-type group
of 3,127. With ten group-B patients it could not have. The within-carrier
contrast in 3.2 is where the power is.

### 3.4 Group C behaves like wild type

Worth stating on its own, because it is the half of the prediction that could
have failed loudly and did not. Men carrying an LBD missense variant the model
ranks below its top 50 are statistically indistinguishable from men with no LBD
variant at all — median OS 64.0 against 89.3 months, log-rank P = 0.91 pooled,
P = 0.75 in CHORD. A rare AR variant is not, by itself, bad news.

### 3.5 W742: the paper's own prediction does not come out clean

The manuscript argues W742C and W742L are bicalutamide-era alleles that
enzalutamide still inhibits, which predicts they should behave like wild type in
an enzalutamide-treated population. They do not. Pooled median OS is 32.1 months
for 18 W742 carriers against 81.2 for non-carriers (log-rank P = 0.006), which
puts them with the other carriers (33.6 months), not with wild type.

This is not a clean refutation either, and the reason is that the test is not
available in these data. Follow-up spans a mixed-treatment era; the W742
carriers were largely bicalutamide-exposed, and poor survival after heavy prior
therapy is not the same thing as resistance to the drug being given now. Testing
the actual claim needs rwPFS on an enzalutamide line specifically, in W742
carriers, and there are six such patients in MSK-CHORD. **Treat this as
unresolved, not as evidence against the manuscript, and expect a reviewer to
raise it if the clinical claim about W742 is stated strongly.**

### 3.6 MET: the drug-exposure test works, the model refit does not

The proposal was to refit the three-term MET model in patients who actually
received a MET inhibitor. That cannot be done in MSK-CHORD, for a structural
reason rather than a sample-size one: MSK sequences one tumour near diagnosis
and targeted therapy follows it. Of 103 MET-mutant lung patients with a recorded
MET inhibitor, 95 started the drug *after* the sample was taken. Eight patients
were sequenced after exposure, carrying four kinase-domain missense calls
between them. A three-term refit needs an order of magnitude more.

The weaker test that those eight patients *can* support is positive. Three of
the eight carry a variant at an established MET resistance codon (H1094, G1163,
L1195, F1200, D1228, Y1230, M1250) against 11 of 364 sequenced without prior MET
inhibitor — Fisher odds ratio 19.3, P = 0.0021. Two of the three are D1228H, the
canonical crizotinib-resistance residue. Exposure to the drug enriches for
exactly the positions the deep mutational scan flags, in a second receptor
family. With eight patients this is an observation, not a result.

## 4. What to be careful about

**The adjusted models depend on which covariates you believe.** Adding
treatment burden to the adjustment set collapses group A's hazard ratio from
3.48 to 0.87. That is not a bias correction; it is over-adjustment. Hotspot
carriers sit at 4.4 prior agents against 2.4, 96% metastatic samples against
62%, and three times the tumour mutational burden — the prior-therapy course is
what *produces* the allele, so conditioning on it adjusts away the state that
carries the mutation. Both adjustment sets are reported in
`tables/outcome_cox.csv` under `adjusted, baseline` and
`adjusted, incl. treatment burden`; the baseline set (age, Gleason, stage) is
the defensible one and the figure uses it. Covariate distributions by group are
in `tables/outcome_baseline_characteristics.csv`.

**Time on treatment is not usable at these group sizes.** Group B has three
discontinuation events in eight patients, which produces a Kaplan–Meier median
of 84.7 months with a confidence interval from 0.03 to 84.7, and a hazard ratio
of 0.34 pointing the opposite way to its own rwPFS. Discontinuation also happens
for toxicity and for reasons unrelated to progression. The numbers are in the
tables for completeness; rwPFS is the end point to quote.

**Group B is 16/25 W742 carriers.** The headline result does not depend on them
— deleting every W742 carrier leaves HR 2.80 (1.27–6.20, P = 0.011) — but the
four-group comparison in 3.3 largely is a W742 comparison, and should be
described that way.

**One sequenced sample per patient.** Alleles arising after the sample are
invisible, in AR as in MET. Everything here concerns the allele a patient was
known to carry at sequencing.

**Multiplicity.** Five analyses × four groups were run, plus sensitivity
analyses. No correction was applied. The within-carrier ordering test is the
one to treat as primary; the rest are descriptive.

## 5. What could not be done

| Proposed | Status |
|---|---|
| GENIE BPC Prostate v1.0-public (PRISSMM-curated PFS-I, PFS-M, OS) | Needs Synapse authorization. The Synapse MCP server is configured in this session but unauthorized — run `/mcp` to connect it, and I can pull `syn27056172` and de-duplicate against MSK by patient ID. It is not the zero-barrier download the review described: it needs an account and accepted terms. |
| Alliance A031201 patient-level PFS/OS | Not public. All six supplementary tables are already on disk and carry cfDNA yield, variants, AR genomic structural rearrangements and copy-number ratios — no outcomes. The full survival table requires an NCTN Data Archive application. |
| Annala 2018 individual PFS/OS | Not on cBioPortal; would need the journal supplement parsed directly. |
| MET model refit in treated patients | Structurally impossible in MSK-CHORD, see 3.6. |

## 6. Already in the paper

One item from the review is already done and in the manuscript: the MET
two-background comparison. `data/external/met2025/` holds both score tables —
TPR-MET+Ex14 and TPR-METΔEx14 — across all eleven inhibitors, and
`scripts/module1_met_host_masking.py` runs three tests on them (within-drug ROSACE
gain-of-function, cross-drug independent selection, and clinically established
resistance residues). Median attenuation on the activated background runs 1.3-
to 2.6-fold across the eleven drugs, all with Wilcoxon P < 10⁻⁴. It appears as
the panel "Marginal gain on two backgrounds".

## 7. Files

```
outcome_analysis/
├── README.md                              this document
├── figures/outcome_analysis.{pdf,png}     six-panel figure
└── tables/
    ├── outcome_km.csv                     medians, 24-month survival, at-risk
    ├── outcome_logrank.csv                omnibus and pairwise log-rank
    ├── outcome_cox.csv                    all Cox fits, three adjustment sets
    ├── outcome_carrier_trend.csv          the within-carrier ordering test
    ├── outcome_sensitivity.csv            excluding W742, rare alleles only
    ├── outcome_w742.csv                   W742 against wild type
    ├── outcome_baseline_characteristics.csv   covariates by group
    ├── outcome_alleles_by_group.csv       which allele sits in which group
    ├── outcome_composition.csv            group counts per cohort
    └── met_treated_feasibility.csv        the MET exposure test
```

Reproduce in order, from the project root:

```bash
python3 scripts/44_fetch_chord_clinical.py   # MSK-CHORD prostate + timelines (~45 min)
python3 scripts/45_survey_outcome_cohorts.py # which public cohorts qualify
python3 scripts/46_fetch_outcome_cohorts.py  # the other six cohorts
python3 scripts/data_prep/build_ar_survival_cohort.py         # group assignment, rwPFS, ToT
python3 scripts/module1_clinical_survival.py          # KM, log-rank, Cox, sensitivity
python3 scripts/49_fetch_met_treated.py      # MET-mutant lung subset
python3 scripts/module1_met_post_tki_enrichment.py      # MET exposure test
python3 scripts/51_outcome_figure.py         # the figure
```

Raw pulls live in `data/external/{msk_chord_2024,prad_su2c_2019,...}/` and the
analysis-ready patient table in `data/processed/ar_survival_patients.csv`.
