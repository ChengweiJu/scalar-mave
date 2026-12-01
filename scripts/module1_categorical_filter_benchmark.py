"""Benchmark SCALAR rankings against published categorical MAVE classifications and audit phase III denominators."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

import model_utils as mu

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent.parent
TABLES = ROOT / "results/categorical_benchmark"
TRIAL_SAMPLES = ROOT / "data/external/a031201/ccr-25-2779_supplementary_data_s2_suppds2.xlsx"
TRIAL_CALLS = ROOT / "data/external/a031201/ccr-25-2779_supplementary_data_s3_suppds3.xlsx"

HOST_CODON = 878
# The four scorable substitutions the trial reports outside the host codon.
TRIAL_SCORABLE = ("L702H", "H875Y", "W742L", "F877L")


# --------------------------------------------------------------------------- #
# (A) Which patients, and which draws, the trial's 34 events come from
# --------------------------------------------------------------------------- #

def trial_populations() -> pd.DataFrame:
    """Resolve every denominator the trial comparison could be read against."""
    samples = pd.read_excel(TRIAL_SAMPLES, header=1)
    positive = samples[samples["ctDNA_status"].astype(str).str.lower().eq("pos")]

    baseline = set(samples.loc[samples["sample_set"].eq("baseline"), "subject_name"])
    progression = set(
        samples.loc[samples["sample_set"].eq("progression"), "subject_name"]
    )
    positive_baseline = set(
        positive.loc[positive["sample_set"].eq("baseline"), "subject_name"]
    )
    positive_progression = set(
        positive.loc[positive["sample_set"].eq("progression"), "subject_name"]
    )

    rows = [
        ("randomised patients with a cfDNA sample", samples["subject_name"].nunique(),
         "every subject in Supplementary Data 2"),
        ("cfDNA samples", len(samples), "1,207 draws across both timepoints"),
        ("ctDNA-positive samples", len(positive),
         "draws, not patients: the detection opportunities"),
        ("ctDNA-positive patients (any timepoint)", positive["subject_name"].nunique(),
         "the manuscript's 621 denominator"),
        ("baseline samples", int(samples["sample_set"].eq("baseline").sum()), ""),
        ("progression samples", int(samples["sample_set"].eq("progression").sum()), ""),
        ("patients with paired baseline and progression draws",
         len(baseline & progression),
         "trial text reports 327; the sample table carries this many"),
        ("patients ctDNA-positive at baseline", len(positive_baseline), ""),
        ("patients ctDNA-positive at progression", len(positive_progression), ""),
        ("patients ctDNA-positive at BOTH timepoints",
         len(positive_baseline & positive_progression),
         "trial text reports 167; the sample table carries this many"),
    ]
    frame = pd.DataFrame(rows, columns=["population", "n", "note"])
    frame.to_csv(TABLES / "a031201_populations.csv", index=False)
    logger.info("A031201 populations:\n%s", frame.to_string(index=False))
    return frame


def trial_events() -> pd.DataFrame:
    """Count the AR events by every unit the manuscript might mean."""
    calls = pd.read_excel(TRIAL_CALLS, header=1)
    samples = pd.read_excel(TRIAL_SAMPLES, header=1)
    timepoint = samples.set_index("sample_name")["sample_set"].to_dict()

    ar = calls[calls["Hugo_Symbol"].eq("AR")].copy()
    ar["aa_change"] = ar["HGVSp_Short"].str.replace("p.", "", regex=False)
    ar["timepoint"] = ar["sample_name"].map(timepoint)
    ar["is_host_codon"] = ar["aa_change"].str.contains(str(HOST_CODON))

    pairs = ar.drop_duplicates(["subject_name", "aa_change"])
    scorable = pairs[~pairs["is_host_codon"]]

    # A patient positive at both draws has two chances to show an allele, so the
    # observed total is not a single-draw quantity.
    per_patient_draws = (
        ar.groupby("subject_name")["sample_name"].nunique().value_counts().sort_index()
    )

    rows = [
        ("AR call rows in the published table", len(ar),
         "one row per sample-allele, so a patient seen twice counts twice"),
        ("distinct patient-allele pairs", len(pairs),
         "the manuscript's 36 total events"),
        ("distinct patients with any AR call", ar["subject_name"].nunique(),
         "the manuscript says 33 patients for the 36 events"),
        ("distinct patient-allele pairs outside the host codon", len(scorable),
         "the manuscript's 34 scorable events"),
        ("distinct patients with a scorable allele",
         scorable["subject_name"].nunique(), "the manuscript's 31 patients"),
        ("distinct alleles reported", pairs["aa_change"].nunique(),
         "every AR change the trial reports, host codon included"),
        ("patients contributing one AR-positive draw",
         int(per_patient_draws.get(1, 0)), ""),
        ("patients contributing two AR-positive draws",
         int(per_patient_draws.get(2, 0)),
         "two detection opportunities, not one"),
    ]
    frame = pd.DataFrame(rows, columns=["quantity", "n", "note"])
    frame.to_csv(TABLES / "a031201_event_units.csv", index=False)
    logger.info("A031201 event units:\n%s", frame.to_string(index=False))

    detail = pairs.groupby("aa_change").agg(
        n_patients=("subject_name", "nunique"),
        n_rows=("sample_name", "size"),
        timepoints=("timepoint", lambda s: ",".join(sorted(set(s.dropna())))),
    ).reset_index().sort_values("n_patients", ascending=False)
    detail.to_csv(TABLES / "a031201_alleles.csv", index=False)
    logger.info("A031201 alleles:\n%s", detail.to_string(index=False))
    return detail


def trial_timepoint_specificity() -> pd.DataFrame:
    """Which trial alleles appear before treatment, and which only at progression.

    Every patient in this trial receives enzalutamide, with or without
    abiraterone. If codon 742 is a first-generation allele that clears under
    second-generation therapy, it should appear at baseline and not at
    progression, while alleles selected by the trial's own drugs should appear at
    progression. This is a held-out test of the drug-generation argument that
    costs nothing extra, because the timepoint labels sit in the same table.
    """
    calls = pd.read_excel(TRIAL_CALLS, header=1)
    samples = pd.read_excel(TRIAL_SAMPLES, header=1)
    timepoint = samples.set_index("sample_name")["sample_set"].to_dict()
    ar = calls[calls["Hugo_Symbol"].eq("AR")].copy()
    ar["aa_change"] = ar["HGVSp_Short"].str.replace("p.", "", regex=False)
    ar["timepoint"] = ar["sample_name"].map(timepoint)
    pairs = ar.drop_duplicates(["subject_name", "aa_change", "timepoint"])

    table = pd.crosstab(pairs["aa_change"], pairs["timepoint"])
    for column in ("baseline", "progression"):
        if column not in table:
            table[column] = 0
    table = table[["baseline", "progression"]]

    first_generation = [a for a in table.index if a.startswith("W742")]
    trial_selected = [a for a in table.index if a in ("F877L", "T878A")]
    contingency = np.array([
        [int(table.loc[first_generation, "baseline"].sum()),
         int(table.loc[first_generation, "progression"].sum())],
        [int(table.loc[trial_selected, "baseline"].sum()),
         int(table.loc[trial_selected, "progression"].sum())],
    ])
    odds, p_value = stats.fisher_exact(contingency, alternative="two-sided")

    table = table.assign(
        pattern=np.where(
            table["progression"].eq(0), "baseline only",
            np.where(table["baseline"].eq(0), "progression only", "both timepoints"),
        )
    )
    table.to_csv(TABLES / "a031201_timepoint_specificity.csv")
    logger.info("trial allele detections by timepoint:\n%s", table.to_string())
    logger.info(
        "codon 742 (first-generation) versus F877L/T878A (trial-drug selected): "
        "%s, Fisher's exact two-sided P = %.4g",
        contingency.tolist(), p_value,
    )

    summary = pd.DataFrame([{
        "comparison": "codon 742 versus F877L/T878A, baseline against progression",
        "codon742_baseline": contingency[0][0],
        "codon742_progression": contingency[0][1],
        "f877l_t878a_baseline": contingency[1][0],
        "f877l_t878a_progression": contingency[1][1],
        "odds_ratio": float(odds) if np.isfinite(odds) else np.inf,
        "fisher_p_two_sided": float(p_value),
        "note": "held-out trial corroboration of the drug-generation argument",
    }])
    summary.to_csv(TABLES / "a031201_generation_test.csv", index=False)
    return table


# --------------------------------------------------------------------------- #
# (B) What the trial AUC can carry once the negatives are questioned
# --------------------------------------------------------------------------- #

def credible_negatives(modelled: pd.DataFrame, observed_alleles: set) -> pd.DataFrame:
    """Re-score the trial against candidate sets that do not assume reporting.

    The published trial tables list curated actionable calls. Treating all 1,717
    amino acid substitutions as scorable negatives therefore credits the model
    for alleles the trial would not have reported even if present. Three
    progressively harsher candidate sets are evaluated, alongside a historical
    frequency baseline that needs no model at all.
    """
    fit = mu.fit_binomial(modelled, mu.PRIMARY_OUTCOME, mu.TERMS_JOINT, "joint")
    total = mu.at_risk_for("n_patients_heldout")
    frame = modelled.copy()
    frame["predicted"] = mu.predict_count(
        frame, fit, mu.TERMS_JOINT, n_at_risk=total
    )
    by_aa = frame.groupby("aa_change").agg(
        predicted=("predicted", "sum"),
        history=("aa_patients_enz", "max"),
        supply=("mu", "sum"),
    )
    by_aa["observed"] = by_aa.index.isin(TRIAL_SCORABLE).astype(int)

    # Alleles ever reported in any prostate ctDNA or tissue series: a defensible
    # floor on what a curated clinical panel demonstrably reports.
    reported_anywhere = {a for a in observed_alleles if a in by_aa.index}
    candidate_sets = {
        "all 1,717 scorable amino acid substitutions": by_aa.index,
        "alleles reported in any prostate cohort (discovery or external)":
            pd.Index(sorted(reported_anywhere)),
        "alleles reported in >=2 patients in any prostate cohort":
            pd.Index(sorted(
                a for a in reported_anywhere
                if by_aa.loc[a, "history"] >= 2 or a in TRIAL_SCORABLE
            )),
    }

    rows: List[Dict[str, object]] = []
    for label, index in candidate_sets.items():
        part = by_aa.loc[index]
        positive = int(part["observed"].sum())
        if positive == 0 or positive == len(part):
            continue
        for score_name, column in [
            ("locked SCALAR", "predicted"),
            ("historical discovery frequency", "history"),
            ("mutational supply alone", "supply"),
        ]:
            ranked = part.sort_values(column, ascending=False)
            rows.append({
                "candidate_set": label,
                "n_candidates": len(part),
                "n_trial_alleles": positive,
                "ranker": score_name,
                "auc": float(roc_auc_score(part["observed"], part[column])),
                "recall_at_10": float(ranked["observed"].head(10).sum() / positive),
                "recall_at_50": float(ranked["observed"].head(50).sum() / positive),
                "median_rank_of_trial_alleles": float(
                    np.median([
                        ranked.index.get_loc(a) + 1
                        for a in TRIAL_SCORABLE if a in ranked.index
                    ])
                ),
            })
    out = pd.DataFrame(rows)
    out.to_csv(TABLES / "a031201_credible_negatives.csv", index=False)
    with pd.option_context("display.width", 250):
        logger.info("trial scoring under harsher candidate sets:\n%s",
                    out.to_string(index=False))
    return out


# --------------------------------------------------------------------------- #
# (C) The ladder the reviewer asks for, on identical candidates
# --------------------------------------------------------------------------- #

def classification_ladder(modelled: pd.DataFrame) -> pd.DataFrame:
    """Published classification, then the simplest filter, then SCALAR.

    The published map labels each variant's untreated function and its
    enzalutamide response. A researcher holding only that map would read off the
    resistant class, and a careful one would first drop the variants the same
    map calls non-functional. Both are evaluated against SCALAR on exactly the
    candidates each approach can rank.
    """
    fit = mu.fit_binomial(modelled, mu.PRIMARY_OUTCOME, mu.TERMS_JOINT, "joint")
    frame = modelled.copy()
    frame["predicted"] = mu.predict_count(frame, fit, mu.TERMS_JOINT)

    by_aa = frame.groupby("aa_change").agg(
        predicted=("predicted", "sum"),
        enz_score=("enz_score", "max"),
        function_score=("function_score", "max"),
        resistant_label=("enz_class", lambda s: (s == "Resistance").any()),
        functional_label=("function_class", lambda s: (s == "Functional").any()),
        nonfunctional_label=("function_class", lambda s: (s == "Non-functional").all()),
        discovery=("aa_patients_enz", "max"),
    )
    external = pd.read_csv(ROOT / "results/benchmark_scores_full.csv")
    by_aa["external"] = by_aa.index.map(
        external.set_index("aa_change")["external"]
    ).fillna(0)
    by_aa["clinical"] = (
        (by_aa["discovery"] > 0) | (by_aa["external"] > 0)
        | by_aa.index.isin(TRIAL_SCORABLE)
    )
    unseen = by_aa[by_aa["discovery"] == 0]

    rows: List[Dict[str, object]] = []

    def record(label: str, selected: pd.DataFrame, scope: pd.DataFrame,
               note: str) -> None:
        rows.append({
            "approach": label,
            "candidate_scope": f"{len(scope)} amino acid substitutions",
            "n_selected": len(selected),
            "n_clinical_in_selection": int(selected["clinical"].sum()),
            "precision": float(selected["clinical"].mean()) if len(selected) else np.nan,
            "n_clinical_in_scope": int(scope["clinical"].sum()),
            "recall_of_clinical": float(
                selected["clinical"].sum() / max(1, scope["clinical"].sum())
            ),
            "fraction_selection_nonfunctional": float(
                selected["nonfunctional_label"].mean()
            ) if len(selected) else np.nan,
            "note": note,
        })

    # Scope 1: the whole modelled domain.
    published = by_aa[by_aa["resistant_label"]]
    record("published map: enzalutamide-resistant class", published, by_aa,
           "the classification a reader takes straight off the map")
    not_nf = by_aa[by_aa["resistant_label"] & (~by_aa["nonfunctional_label"])]
    record("published class, drop map-labelled non-functional (retains intermediate)",
           not_nf, by_aa,
           "retains both Functional (7) and Intermediate (7) resistant substitutions")
    filtered = by_aa[by_aa["resistant_label"] & by_aa["functional_label"]]
    record("published class + map-labelled functional only",
           filtered, by_aa,
           "strict Functional + Resistance intersection")
    record("SCALAR top 50", by_aa.nlargest(50, "predicted"), by_aa,
           "matched to the manuscript's reporting cutoff")
    record("SCALAR, matched to non-NF size (top 14)",
           by_aa.nlargest(len(not_nf), "predicted"), by_aa,
           "equal budget to dropping Non-functional")
    record("SCALAR, matched to strict functional size (top 7)",
           by_aa.nlargest(max(1, len(filtered)), "predicted"), by_aa,
           "equal budget to strict Functional + Resistance filter")

    # Scope 2: the cold-start question, where the filter is not told the answer.
    published_unseen = unseen[unseen["resistant_label"]]
    record("published class, discovery-unseen only", published_unseen, unseen,
           "cold start: alleles absent from the discovery cohort")
    not_nf_unseen = unseen[unseen["resistant_label"] & (~unseen["nonfunctional_label"])]
    record("published class drop non-functional, discovery-unseen only",
           not_nf_unseen, unseen, "cold start, retains Intermediate")
    filtered_unseen = unseen[unseen["resistant_label"] & unseen["functional_label"]]
    record("published class + strict functional, discovery-unseen only",
           filtered_unseen, unseen, "cold start, strict Functional")
    record("SCALAR top 50, discovery-unseen only",
           unseen.nlargest(50, "predicted"), unseen, "cold start")
    record("SCALAR matched to strict functional size (top 6), discovery-unseen only",
           unseen.nlargest(max(1, len(filtered_unseen)), "predicted"), unseen,
           "cold start, equal selection budget")

    out = pd.DataFrame(rows)
    out.to_csv(TABLES / "classification_ladder.csv", index=False)
    with pd.option_context("display.width", 260, "display.max_colwidth", 46):
        logger.info("classification ladder:\n%s", out.to_string(index=False))

    # Name the variants each approach recovers, so the gain is inspectable.
    recovered = filtered_unseen.join(
        unseen.nlargest(50, "predicted")[[]].assign(scalar_top50=True), how="outer"
    )
    recovered["scalar_top50"] = recovered["scalar_top50"].fillna(False)
    recovered["passes_simple_filter"] = recovered.index.isin(filtered_unseen.index)
    inspect = by_aa.loc[recovered.index, [
        "predicted", "enz_score", "function_score", "resistant_label",
        "functional_label", "discovery", "external", "clinical",
    ]].join(recovered[["scalar_top50", "passes_simple_filter"]])
    inspect = inspect.sort_values("predicted", ascending=False)
    inspect.to_csv(TABLES / "ladder_variant_detail.csv")
    logger.info(
        "clinically confirmed unseen alleles by route:\n%s",
        inspect[inspect["clinical"]].to_string(),
    )
    return out


# --------------------------------------------------------------------------- #
# (D) C687Y: what the two reports state, and the competing reading
# --------------------------------------------------------------------------- #

def c687y_context(modelled: pd.DataFrame) -> pd.DataFrame:
    """Record the host background of both C687Y reports and score the rival read.

    The dural-metastasis report measured C687Y, T878A and the double mutant in a
    transactivation assay, so the host dependence of C687Y is published rather
    than inferred. That report also states which drugs C687Y converts into
    agonists, which is the basis of the competing first-generation reading: if
    C687Y behaves like codon 742, its absence from modern cohorts is a drug-era
    effect and not only an anatomical one.
    """
    rows = [
        {
            "source": "Lawrence et al. 2018, Eur Urol (PDX 201.1, dural metastasis)",
            "doi": "10.1016/j.eururo.2018.06.020",
            "c687y_present": "yes",
            "t878a_present": "yes",
            "stated_allele_fractions": "both mutations at >=94% frequency",
            "authors_interpretation":
                "tumour predominantly expresses a double mutant AR",
            "phasing_established": "supported: both near-clonal in the same sample",
            "functional_measurement":
                "C687Y alone confers agonism to hydroxyflutamide, nilutamide and "
                "bicalutamide; the C687Y/T878A double exceeds either single mutant "
                "for flutamide, hydroxyflutamide and dexamethasone, and confers "
                "partial enzalutamide resistance above wild type and single mutants",
        },
        {
            "source": "Hasan et al. 2023, Nat Commun (patient CA36, rapid autopsy)",
            "doi": "10.1038/s41467-023-40315-9",
            "c687y_present": "yes, brain metastases only",
            "t878a_present": "yes, detected in every metastasis",
            "stated_allele_fractions": "not reported per allele in the text",
            "authors_interpretation":
                "all plasma-detectable AR mutations were the extracranial ones; "
                "C687Y was detected solely in the brain metastases",
            "phasing_established":
                "not established: co-occurrence in a sample does not place both "
                "mutations on one allele",
            "functional_measurement": "none in this report",
        },
    ]
    frame = pd.DataFrame(rows)
    frame.to_csv(TABLES / "c687y_case_reports.csv", index=False)
    logger.info("C687Y case reports:\n%s", frame.to_string(index=False))

    # Does C687Y look like the codon-742 generational flip in the map's own scores?
    by_aa = modelled.groupby("aa_change").agg(
        enz_score=("enz_score", "max"),
        enz_resid=("enz_resid", "max"),
        function_score=("function_score", "max"),
        q_enz_resid=("q_enz_resid", "max"),
        discovery=("aa_patients_enz", "max"),
    )
    marks = ["C687Y", "C687F", "W742L", "W742C", "H875Y", "L702H", "F877L", "M750L"]
    profile = by_aa.loc[[m for m in marks if m in by_aa.index]].copy()
    profile["enz_percentile"] = (
        by_aa["enz_resid"].rank(pct=True).loc[profile.index] * 100
    )
    profile["function_percentile"] = (
        by_aa["function_score"].rank(pct=True).loc[profile.index] * 100
    )
    profile["first_generation_agonist_reported"] = [
        "yes (hydroxyflutamide, nilutamide, bicalutamide)" if a.startswith("C687")
        else "yes (bicalutamide)" if a.startswith("W742")
        else "not reported"
        for a in profile.index
    ]
    profile.to_csv(TABLES / "c687y_score_profile.csv")
    logger.info("score profile of C687Y against the codon-742 flip:\n%s",
                profile.to_string())
    return frame


def host_cooccurrence() -> pd.DataFrame:
    """Test whether top-ranked alleles co-occur with the host allele T878A.

    If the screening host inflated the rank of alleles that need a T878A
    background, those alleles should appear beside T878A in patients more often
    than chance. The discovery cohort is the only series with per-patient
    co-occurrence, and it answers this for the alleles it observes.
    """
    pairs = pd.read_csv(ROOT / "results/comutation.csv")
    with_host = pairs[
        pairs["allele_a"].eq("T878A") | pairs["allele_b"].eq("T878A")
    ].copy()
    with_host["partner"] = np.where(
        with_host["allele_a"].eq("T878A"),
        with_host["allele_b"], with_host["allele_a"],
    )
    keep = ["partner", "both", "only_a", "only_b", "neither", "odds_ratio",
            "p_value", "q_value"]
    out = with_host[keep].sort_values("odds_ratio", ascending=False)
    out.to_csv(TABLES / "t878a_cooccurrence.csv", index=False)
    logger.info("co-occurrence with the host allele T878A:\n%s",
                out.to_string(index=False))
    return out


# --------------------------------------------------------------------------- #
# (E) Survival and longitudinal claims the third item asks to separate
# --------------------------------------------------------------------------- #

def survival_claims() -> pd.DataFrame:
    """Re-read the survival comparisons as sample sizes rather than conclusions."""
    rows: List[Dict[str, object]] = []
    continuous = pd.read_csv(ROOT / "results/outcome_continuous_score.csv")
    groups = pd.read_csv(ROOT / "results/outcome_group_definition.csv")
    rows.append({
        "claim": "group definition table",
        "detail": "; ".join(
            f"{r.iloc[0]}={r.iloc[1]}" for _, r in groups.head(12).iterrows()
        )[:400],
    })
    for _, record in continuous.iterrows():
        rows.append({
            "claim": "continuous SCALAR score, Cox",
            "detail": "; ".join(
                f"{k}={record[k]}" for k in continuous.columns if pd.notna(record[k])
            )[:400],
        })
    frame = pd.DataFrame(rows)
    frame.to_csv(TABLES / "survival_claims.csv", index=False)
    logger.info("survival claims as reported in results/:\n%s",
                frame.to_string(index=False, max_colwidth=120))
    return frame


def main() -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    modelled = mu.load_modelled()
    logger.info("modelled missense SNVs: %d", len(modelled))

    trial_populations()
    trial_events()
    trial_timepoint_specificity()

    external = pd.read_csv(ROOT / "results/benchmark_scores_full.csv")
    observed_alleles = set(
        external.loc[(external["external"] > 0) | (external["discovery"] > 0),
                     "aa_change"]
    ) | set(TRIAL_SCORABLE)
    credible_negatives(modelled, observed_alleles)

    classification_ladder(modelled)
    c687y_context(modelled)
    host_cooccurrence()
    survival_claims()


if __name__ == "__main__":
    main()
