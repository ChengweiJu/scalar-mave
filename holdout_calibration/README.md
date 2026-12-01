# Pre-specified hold-out tests, and an EGFR feasibility scout

Three pieces of work, delivered here and nowhere else. **The manuscript was not
edited and nothing was rebuilt.** Everything below lives in this folder; the
scripts that produced it are `scripts/module1_ar_steroid_holdout.py`,
`scripts/56_rigour_audit.py`, `scripts/57_holdout_figure.py` and
`scripts/58_egfr_two_background.py`.

| Proposal | What was asked | Outcome |
|---|---|---|
| 1. AR ligand blind-spot hold-out calibration | Turn Fig. 4d's correlation into a leak-free prospective prediction | **Done. It fails.** The in-sample effect is strong and does not replicate out of cohort |
| 2. EGFR two-background scout | Half a day of data triage, then a go/no-go | **Done. No-go**, for a sharper reason than anticipated |
| 3. Baseline scores predicting abiraterone vs enzalutamide response | Both reviewers advised against it | Not attempted; agreed |
| Rigour items | MET per-patient de-duplication + leave-one-out, unorthogonalised drug control, A031201 counting unit | All three were already corrected in `results/`; the missing leave-one-out is added here |

---

## Headline

The ligand blind-spot correction does not survive being pre-specified.

Frozen on in vitro data alone, calibrated on one anchor, and unblinded on two
cohorts that never entered the fit, the prediction that S889G and D891H are
under-counted by the assay-only model is **not supported**. The ordering test
that gives P = 0.0095 inside the discovery cohort gives P = 0.26 and P = 0.76
in the held-out cohorts, and the correction as calibrated makes the expected
carrier count roughly ten times worse rather than better. A third steroid-gain
variant from an independent panel, D891N, points the other way.

This was the proposal billed as 最稳赚不赔 — the sure thing. It is not. Finding
that out here is worth considerably more than finding it out from a referee,
because the claim in the manuscript is a correlation, not a prediction, and a
referee with these two public cohorts can run exactly this test in an afternoon.

---

## Part 1 — The AR hold-out calibration

### The design

The test was frozen before any cohort count was looked at, using only the
Lallous 2016 four-steroid pharmacology panel.

The quantity used to freeze it is the **dual-background collapse**: a variant's
steroid sensitivity gain on wild-type AR divided by its marginal gain on the
already-saturated T878A host. This reproduces the manuscript's published
figures exactly — H875Y 11.8-fold, S889G 3.8-fold, D891H 2.9-fold — which
confirms the pre-specification is built on the same quantity the paper argues
from, not a reconstruction of it.

| Group | Members | Basis |
|---|---|---|
| **Anchor** | L702H (20.0× cortisol), H875Y (10.2× progesterone) | Non-canonical steroid gain, and an established clinical hotspot |
| **Test** | **S889G** (6.0×), **D891H** (3.4×) | Non-canonical steroid gain, not a hotspot |
| **Control** | 13 panel singles, all gain = 1.0 | No non-canonical steroid gain |

The correction is `logit(p_corrected) = logit(p) + γ·log10(steroid gain)`. The
pre-specified γ comes from **H875Y alone**, in the discovery cohort: γ = 3.99.
Nothing from the test variants or from either held-out cohort enters it.

Two points of honesty about the control group. First, a correction in
log10(gain) leaves every no-gain variant *exactly* unchanged, so "the controls
are not broken" is true by construction and is not evidence of anything. The
controls do real work only as the comparison group in the ordering test below.
Second, the expected counts for the external cohorts come from a single-draw
arrival refit (310 discovery patients contributing one plasma draw each),
because the external cohorts sequence each patient once; this is the same
correction `module1_calibration_and_met_clinical.py` already applies.

### The result

**Carrier counts for the test group** (`tables/holdout_carrier_counts.csv`,
Fig. panel b):

| Cohort | Observed | Expected, uncorrected | Expected, corrected | Mean abs. error |
|---|---|---|---|---|
| Discovery (in sample) | 6 | 1.09 | 18.24 | 2.46 → **6.85** |
| External post-ARPI mCRPC (N = 2,527) | 2 | 1.31 | 22.95 | 0.80 → **10.47** |
| Alliance A031201 (N = 621) | 0 | 0.32 | 5.64 | 0.16 → **2.82** |

The correction makes the prediction worse in all three, including in sample.
In the two held-out cohorts the **uncorrected** model is already close to right
— 2 observed against 1.3 expected, 0 observed against 0.3 expected. There is no
under-counting left to repair.

**The pre-specified ordering test** — are steroid-gain non-hotspots
under-predicted relative to no-gain ones? Exact permutation over the 15
non-anchor variants, 105 assignments, one-sided, so the smallest attainable P
is 0.0095 (`tables/directional_test.csv`, panel c):

| Cohort | Test − control, mean log2(obs/exp) | P |
|---|---|---|
| Discovery (in sample) | +2.49 | **0.0095** (the floor) |
| External post-ARPI mCRPC | +0.41 | 0.257 |
| Alliance A031201 | +0.03 | 0.762 |

The effect in the discovery cohort is as strong as the test can register. Out
of cohort it falls to about a sixth of that and is indistinguishable from
noise. Both held-out differences are positive, so the *sign* is at least not
reversed — but a positive sign on two cohorts at P = 0.26 and P = 0.76 is not
a finding. Results are identical whether expectations are used raw or rescaled
to each cohort's observed total, so this is not an artefact of the thin
single-draw intercept.

**The independent 2021 panel** (`tables/secondary_panel_2021.csv`) supplies one
further non-hotspot variant with a clear gain, D891N at 3.7-fold on estradiol.
It is observed **zero** times in all three cohorts against an expectation of
0.3–0.5, so it points against the correction: P = 0.97 in discovery and 0.95 in
the external cohort.

### The correction's magnitude is not identified

Each steroid-gain variant implies its own γ if you solve the correction for it
(`tables/anchor_calibration.csv`, panel f):

| Variant | Steroid gain | γ implied alone |
|---|---|---|
| D891H | 3.4× | 4.37 |
| H875Y (pre-specified anchor) | 10.2× | **3.99** |
| S889G | 6.0× | 1.38 |
| L702H | 20.0× | 1.07 |

The two anchors disagree by 3.7-fold, and γ does not increase with steroid
gain, which it would if a single log-linear law governed all four. Had L702H
been pre-specified instead of H875Y, γ = 1.07 would have made the external test
group's error *slightly smaller* (MAE 0.41 against 0.80 uncorrected). That is
not a rescue — it is the problem. A correction whose sign survives only at one
of two equally defensible calibrations, and whose magnitude spans fourfold
between them, is not identified by these data.

### The mechanism does not test positive either

The correction's premise is that abiraterone plus prednisone supplies the
progesterone and cortisol these variants have gained sensitivity to. Splitting
the discovery cohort into abiraterone-exposed (n = 358) and steroid-naive
(n = 346) arms (`tables/steroid_stratification.csv`, panel e):

| Group | Exposed | Naive | OR | P |
|---|---|---|---|---|
| Anchors (L702H, H875Y) | 50/358 | 47/346 | 1.03 | 0.91 |
| **Test (S889G, D891H)** | **2/358** | **5/346** | **0.38** | 0.28 |
| Control (13 alleles) | 9/358 | 8/346 | 1.09 | 1.00 |

The test group is, if anything, *less* common under steroid exposure. The
anchors show no enrichment at all. In the existing `results/steroid_axis.csv`
the only allele with real steroid-exposure enrichment is T878A (OR 10.5,
P = 1.5 × 10⁻⁸) — and codon 878 is outside the prime-edited library, so it is
excluded from the model and cannot carry the correction.

### Serial plasma has no power here

Across the 555 informative intervals (136 with a steroid-raising agent, 419
without), the test group contributes **three** emergence events, none of them
under abiraterone (`tables/longitudinal_steroid_alleles.csv`). The anchors
contribute 23 events, 6 under a steroid-raising agent, OR 1.09, P = 0.81. The
test group's clones were retained at both opportunities (2/2), against 0.76 for
the anchors and 0.25 for the controls, but two intervals cannot distinguish
anything. This analysis was run because it was asked for; it should not be
reported as support in either direction.

---

## Part 2 — The EGFR two-background scout

### The dataset exists and is genuinely open

**Lee et al. 2026, *npj Precision Oncology*, doi:10.1038/s41698-026-01726-1.**
Prime-editing resistance maps of the EGFR tyrosine kinase domain in two
activating contexts, against afatinib, dacomitinib and osimertinib.
Supplementary Data downloads without a login (20.4 MB XLSX, verified).
Supplementary Data 4 is the **11-18** line (L858R), Data 5 the **PC-9** line
(exon-19 deletion). 1,588 and 1,624 amino-acid changes respectively, exons
18–24, with AA-level resistance scores and sensitive/resistant calls.

So the reviewer was right that the comparison can be attempted. One structural
caveat: the paper states the exon-19-deletion data are integrated from an
earlier published screen, so unlike the AR (WT vs T878A) and MET (+Ex14 vs
ΔEx14) pairs, the two hosts are not contemporaneous arms of one experiment.
They are reported through a shared scoring pipeline against shared drugs, which
helps, but it is not the same design.

### Why it still fails

**The osimertinib arm covers exon 20 only** (`tables/egfr_coverage.csv`):

| Drug | Exons screened, L858R | Exons screened, exon-19 del | Jointly scored |
|---|---|---|---|
| Afatinib | E18–E24 | **E20 only** | 368 |
| Dacomitinib | E18–E24 | E18–E24 | 1,554 |
| Osimertinib | E18–E24 | **E20 only** | 368 |

G724 and L718 both sit in exon 18. They therefore have **no matched osimertinib
comparison at all** — and they are the two sites the entire dichotomy claim
rests on. The clinical sites with a matched osimertinib comparison are exactly
the exon-20 ones: S768, T790, L792, G796, C797. Removing C797 leaves four, so
the reviewer's numeric threshold ("at least 3 sites") is technically met — but
it is met by a set that excludes both allele-specific sites.

**Under dacomitinib, the only drug screened over every exon in both hosts, the
published allele-specific pattern does not reproduce** — 0 of 4 canonical
variants lean the reported way (`tables/egfr_allele_specificity.csv`):

| Variant | Reported to need | L858R | Exon-19 del | Leans | Matches? |
|---|---|---|---|---|---|
| G724S | exon-19 del | −1.13 | −1.58 | — sensitive in both | **No** |
| G724A | exon-19 del | −0.70 | −1.40 | — sensitive in both | **No** |
| L718Q | L858R | 4.12 | 18.48 | exon-19 del (z = 5.4) | **No** |
| L718V | L858R | 1.88 | 9.00 | exon-19 del (z = 2.6) | **No** |

L718Q and L718V are not merely non-specific; they lean strongly toward the
*wrong* host. G724S, which is supposed to be the exon-19-deletion-specific
resistance allele, is classified sensitive in both.

**Baseline agreement between hosts is low**: Spearman 0.30 (afatinib), 0.37
(dacomitinib), 0.54 (osimertinib), with a median absolute difference of 1.1–2.5
score units (`tables/egfr_host_agreement.csv`). At that level of concordance
for the same variant under the same drug, a host-specific difference cannot be
separated from between-experiment variation. This is the deeper problem and it
would be the first thing a referee said.

### Verdict: do not add EGFR

This is the reviewer's own 判据 B, reached for a sharper reason than they
anticipated. The risk they warned about — "去热点后无效", nothing left after the
hotspots are removed — is not quite what happens. What happens is worse: the
allele-specific sites that motivate the law have no matched data under the drug
that matters, and where they do have matched data they contradict the law.

Adding this would hand a referee a fourth gene whose own dataset argues against
the generalisation being drawn from it. The MET and AR pairs are the stronger
case precisely because both backgrounds were measured together.

---

## Part 3 — The rigour items

All three were already corrected in `results/` before this work began
(`tables/rigour_audit.csv`). The genuinely missing piece, leave-one-out, is
added here.

**(i) MET per-patient de-duplication and leave-one-out.** The per-patient
comparisons are unanimous, so the exact sign-test P depends only on the number
of patients and leave-one-out is exact rather than simulated:

| Unit | P | Leave-one-out worst case | Survives at 0.05 |
|---|---|---|---|
| Recondo 2020, 6 patients (6/6 concordant) | 0.031 | 0.0625 | **No** |
| Recondo + MSK-CHORD, 7 patients (7/7) | 0.016 | 0.031 | Yes |
| Pooled, 11 drug-allele evaluations (10/11) | 0.0029 Wilcoxon | 0.021 sign test | Yes |

The six-patient version does not survive dropping a single patient. The
seven-patient and pooled versions do. If one figure is quoted, it should be one
of the latter two. (The sign test discards magnitudes and so is the
conservative bound; the 0.0029 is Wilcoxon signed-rank, which uses them.)

**(ii) Function + unorthogonalised drug score.** Already present. It favours the
paper, in the place that counts:

| Evaluation set | Unorthogonalised AUC | Orthogonalised AUC |
|---|---|---|
| Whole-LBD exonic scan (in sample) | 0.880 | 0.870 |
| External common AA candidates | 0.826 | **0.850** |
| External discovery-unseen candidates | 0.748 | **0.784** |

Orthogonalisation costs a little in sample and gains in both external sets,
which is the right way round.

**(iii) A031201 counting unit.** Re-derived independently from the trial
supplementary table: **31 distinct patients**, 34 modelled patient-allele events
(36 including T878A). The reviewer's correction is exact and `results/` now
carries it.

---

## What to be careful about

- **Two test variants is two test variants.** The permutation floor is
  P = 0.0095, so the design *can* reach significance, and in the discovery
  cohort it does. But a null result on n = 2 is weak evidence of absence. The
  honest statement is that the effect does not replicate, not that it is absent.
- **The external cohorts are not naive to the frequency work.** They were never
  used to fit the model or to set the steroid correction, so this test is not
  circular. But they are the same cohorts the paper validates allele frequency
  against.
- **D891H is observed 4 times in discovery and 0 times externally.** With counts
  this small, cohort-to-cohort variation is large and the contrast between the
  in-sample and held-out results could in principle be chance. The point is that
  nothing in the held-out data *supports* the correction, not that the held-out
  data refute it.
- **The single-draw arrival fit rests on 23 calls in 13 patients.** Its intercept
  is thin. The scale-free version of the ordering test was added for exactly
  this reason and gives the same answer.
- **The EGFR exon-19-deletion scores may be re-processed from the earlier
  screen**, so the low between-host agreement is partly a between-experiment
  artefact — which is itself the reason not to build a law on it.
- **No multiplicity correction** is applied anywhere here. Several tests were
  run; the only one that clears 0.05 is the in-sample one.

---

## What this does *not* say

It does not say the host-masking mechanism is wrong. The in vitro collapse is
real and measured — H875Y's progesterone gain genuinely goes from 10.2-fold on
wild-type AR to 0.86-fold on the T878A host. What fails is the step from that
measurement to a quantitative correction that predicts carrier counts in
patients. The mechanism may well operate and still be too small, too
variable, or too entangled with treatment history to recover at these cohort
sizes.

Nor does it bear on the main model. The three-quantity model's own out-of-sample
performance is untouched by any of this; the steroid correction is an auxiliary
term in the branching-model section.

---

## Files

```
holdout_calibration/
├── README.md                       this file
├── figures/
│   └── holdout_calibration.{pdf,png}
└── tables/
    ├── prespecification.csv        the frozen group assignment and in vitro values
    ├── variant_expectations.csv    per-variant expected and observed, every cohort
    ├── anchor_calibration.csv      γ implied by each steroid-gain variant
    ├── holdout_carrier_counts.csv  per-variant, before and after correction
    ├── holdout_summary.csv         group totals and the verdict per cohort
    ├── directional_test.csv        the pre-specified ordering test
    ├── secondary_panel_2021.csv    the independent panel, D891N
    ├── anchor_sensitivity.csv      every defensible choice of γ
    ├── steroid_stratification.csv  abiraterone-exposed against steroid-naive
    ├── longitudinal_steroid_alleles.csv   serial plasma
    ├── rigour_audit.csv            the three rigour items
    ├── egfr_coverage.csv           what the EGFR pair actually scores
    ├── egfr_host_agreement.csv     concordance between the two hosts
    ├── egfr_allele_specificity.csv G724 and L718, both hosts, three drugs
    └── egfr_verdict.csv            the go/no-go
```

Figure panels: **a** the frozen in vitro masking, **b** correction against
observed carriers, **c** the pre-specified ordering test, **d** every panel
variant, **e** steroid exposure, **f** the anchors' disagreement.

## Reproduction

```bash
cd scripts
python3 module1_ar_steroid_holdout.py        # the hold-out test
python3 56_rigour_audit.py          # the three rigour items
python3 57_holdout_figure.py        # the figure
python3 -P 58_egfr_two_background.py   # the EGFR scout
```

`58` needs `data/external/egfr2026/lee2026_supplementary_data.xlsx`, downloaded from
`https://static-content.springer.com/esm/art%3A10.1038%2Fs41698-026-01726-1/MediaObjects/41698_2026_1726_MOESM2_ESM.xlsx`.
No new dependency was added; everything runs on the environment already in use.

## One thing you should know

While this analysis was running, the project was being edited and rebuilt by
something outside this session: `results/scalar_carrier_calibration.csv` and
`results/met_paired_clinical_validation.csv` at 16:43, `manuscript/manuscript.md`
at 16:51, and then `manuscript.pdf`, `epmc.json` and the main `figures/`
directory. The edits are the rigour corrections in Part 3, applied correctly —
the superseded `P = 4.9 × 10⁻⁴` is gone from the text and the A031201 count now
reads "34 events in 31 patients".

Nothing here wrote to `manuscript/`, `results/` or `figures/`, and no build was
run from this session; the four scripts read those locations and write only into
this folder. So the two efforts have not collided. But if another agent or
session is working the same review, know that before merging any of this, and
note that Part 3's audit is a snapshot of a moving target.
