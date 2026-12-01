"""What serial plasma says that one draw per patient cannot.

Four questions, each asked of intervals between consecutive draws from the
same man, restricted to intervals informative at both ends.

1. Emergence by treatment. Does an AR allele appear more often across an
   interval in which an AR-directed drug was started than across one in which
   only a taxane was? Taxane intervals are the negative control: chemotherapy
   puts no selection on the ligand-binding pocket.

2. Which allele, under which drug. T878A is the allele the cross-sectional
   data tie to abiraterone. Longitudinally that becomes a statement about
   where it newly appears.

3. Treatment-matched prediction, with the labels shuffled. If the drug axis
   were specific to enzalutamide, alleles emerging across enzalutamide-class
   intervals would carry more of it than alleles emerging elsewhere, and that
   excess would vanish when the interval labels are permuted.

4. Growth. A single draw gives the size a clone has reached. Two draws give
   the direction it is moving.

5. Persistence. An allele present at one draw is either still there at the
   next or it is not, and a clone that would have cleared the calling floor at
   the later draw's tumour content but was not called has genuinely gone.

Output: results/longitudinal_tests.csv, results/longitudinal_alleles.csv
"""

from __future__ import annotations

import logging
from typing import Dict, List

import numpy as np
import pandas as pd
from scipy import stats

from model_utils import HOTSPOTS, RESULTS, load_modelled

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger(__name__)

N_PERMUTATIONS = 20000
SEED = 20260102
ARPI = ("enzalutamide class", "abiraterone", "both")
ENZ = ("enzalutamide class", "both")
ABI = ("abiraterone", "both")


def load() -> Dict[str, pd.DataFrame]:
    intervals = pd.read_csv(RESULTS / "longitudinal_intervals.csv", dtype={"patient": str})
    events = pd.read_csv(RESULTS / "longitudinal_events.csv", dtype={"patient": str})
    scores = (
        load_modelled()[["aa_change", "enz_resid", "function_score"]]
        .groupby("aa_change")
        .first()
    )
    events = events.join(scores, on="aa_change")
    return {
        "intervals": intervals[intervals["informative"]].copy(),
        "events": events[events["informative"]].copy(),
    }


def fisher_row(label: str, a: int, b: int, c: int, d: int,
               note: str) -> Dict[str, object]:
    """One two-by-two comparison: a of a+b against c of c+d."""
    odds, pvalue = stats.fisher_exact([[a, b], [c, d]])
    return {
        "test": label,
        "group_1_events": a, "group_1_n": a + b,
        "group_2_events": c, "group_2_n": c + d,
        "rate_1": a / (a + b) if a + b else np.nan,
        "rate_2": c / (c + d) if c + d else np.nan,
        "effect": float(odds), "effect_name": "odds ratio",
        "p_value": float(pvalue), "note": note,
    }


def emergence_rates(data: Dict[str, pd.DataFrame]) -> List[Dict[str, object]]:
    """Share of intervals in which at least one new AR allele appears."""
    intervals = data["intervals"]
    any_new = intervals["n_emergent"] > 0
    any_lost = intervals["n_cleared"] > 0
    arpi = intervals["treatment_class"].isin(ARPI)
    taxane = intervals["treatment_class"] == "taxane"
    idle = intervals["treatment_class"] == "no new agent"
    rows = []
    for name, flag in (("emergence", any_new), ("clearance", any_lost)):
        rows.append(fisher_row(
            f"{name}: AR-directed versus taxane",
            int((flag & arpi).sum()), int((~flag & arpi).sum()),
            int((flag & taxane).sum()), int((~flag & taxane).sum()),
            "intervals with at least one event",
        ))
        rows.append(fisher_row(
            f"{name}: AR-directed versus no new agent",
            int((flag & arpi).sum()), int((~flag & arpi).sum()),
            int((flag & idle).sum()), int((~flag & idle).sum()),
            "intervals with at least one event",
        ))
    return rows


def allele_by_treatment(data: Dict[str, pd.DataFrame]) -> List[Dict[str, object]]:
    """Per-interval emergence of named alleles, abiraterone against enzalutamide."""
    intervals, events = data["intervals"], data["events"]
    emergent = events[events["kind"] == "emergent"]
    n_abi = int((intervals["treatment_class"] == "abiraterone").sum())
    n_enz = int((intervals["treatment_class"] == "enzalutamide class").sum())
    rows = []
    for allele in ("T878A", "L702H", "H875Y"):
        hit = emergent[emergent["aa_change"] == allele]
        abi = hit.loc[hit["treatment_class"] == "abiraterone", "interval"].nunique()
        enz = hit.loc[hit["treatment_class"] == "enzalutamide class", "interval"].nunique()
        rows.append(fisher_row(
            f"{allele} emerges: abiraterone versus enzalutamide class",
            abi, n_abi - abi, enz, n_enz - enz, "intervals in which it newly appears",
        ))
    return rows


def permutation_gap(values: np.ndarray, labels: np.ndarray, groups: np.ndarray,
                    rng: np.random.Generator) -> float:
    """Two-sided P for a difference in medians, shuffling labels across groups.

    A group is one interval. Its alleles keep the label they share, so several
    alleles appearing together are never split across arms by the shuffle.
    """
    unique, inverse = np.unique(groups, return_inverse=True)
    group_label = np.array([labels[groups == g][0] for g in unique])

    def gap(assignment: np.ndarray) -> float:
        flag = assignment[inverse]
        if flag.all() or not flag.any():
            return np.nan
        return float(np.median(values[flag]) - np.median(values[~flag]))

    observed = gap(group_label)
    draws = np.array([
        gap(rng.permutation(group_label)) for _ in range(N_PERMUTATIONS)
    ])
    draws = draws[~np.isnan(draws)]
    return float((np.abs(draws) >= abs(observed) - 1e-12).mean())


def matched_contrast(data: Dict[str, pd.DataFrame]) -> List[Dict[str, object]]:
    """Drug advantage of emergent alleles, by what was started in the interval."""
    rng = np.random.default_rng(SEED)
    events = data["events"]
    scored = events[(events["kind"] == "emergent") & events["enz_resid"].notna()]
    rows = []
    contrasts = {
        "enzalutamide class versus every other interval": scored["treatment_class"].isin(ENZ),
        "abiraterone versus every other interval": scored["treatment_class"].isin(ABI),
        "taxane versus every other interval (negative control)":
            scored["treatment_class"] == "taxane",
        "AR-directed versus taxane or no new agent":
            scored["treatment_class"].isin(ARPI),
    }
    for label, flag in contrasts.items():
        inside = scored.loc[flag, "enz_resid"].to_numpy()
        outside = scored.loc[~flag, "enz_resid"].to_numpy()
        if len(inside) < 3 or len(outside) < 3:
            continue
        rows.append({
            "test": f"drug advantage of emergent alleles: {label}",
            "group_1_events": len(inside), "group_1_n": scored.loc[flag, "interval"].nunique(),
            "group_2_events": len(outside), "group_2_n": scored.loc[~flag, "interval"].nunique(),
            "rate_1": float(np.median(inside)), "rate_2": float(np.median(outside)),
            "effect": float(np.median(inside) - np.median(outside)),
            "effect_name": "difference in medians",
            "p_value": permutation_gap(
                scored["enz_resid"].to_numpy(), flag.to_numpy(),
                scored["interval"].to_numpy(), rng,
            ),
            "note": f"interval labels permuted {N_PERMUTATIONS} times; "
                    "events, then intervals, in each arm",
        })
    return rows


def emergent_versus_present(data: Dict[str, pd.DataFrame]) -> List[Dict[str, object]]:
    """Do alleles that newly appear carry more drug advantage than those already there?

    One value per patient and arm, so a man sampled five times with L702H in
    every draw counts once.
    """
    events = data["events"]
    scored = events[events["enz_resid"].notna()].copy()
    scored["arm"] = np.where(scored["kind"] == "emergent", "emergent", "present")
    rows = []
    scopes = {
        "all intervals": scored,
        "AR-directed intervals": scored[scored["treatment_class"].isin(ARPI)],
        "hotspots set aside": scored[~scored["aa_change"].isin(HOTSPOTS)],
    }
    for label, frame in scopes.items():
        per_patient = frame.groupby(["patient", "arm"])["enz_resid"].median().unstack()
        new = per_patient["emergent"].dropna() if "emergent" in per_patient else pd.Series(dtype=float)
        old = per_patient["present"].dropna() if "present" in per_patient else pd.Series(dtype=float)
        if len(new) < 3 or len(old) < 3:
            continue
        statistic = stats.mannwhitneyu(new, old, alternative="two-sided")
        rows.append({
            "test": f"emergent versus already present, {label}",
            "group_1_events": int((frame["arm"] == "emergent").sum()), "group_1_n": len(new),
            "group_2_events": int((frame["arm"] == "present").sum()), "group_2_n": len(old),
            "rate_1": float(new.median()), "rate_2": float(old.median()),
            "effect": float(new.median() - old.median()),
            "effect_name": "difference in medians",
            "p_value": float(statistic.pvalue),
            "note": "Mann-Whitney two-sided on per-patient medians; events, then patients",
        })
    return rows


def growth(data: Dict[str, pd.DataFrame]) -> List[Dict[str, object]]:
    """Change in the share of tumour an allele occupies between two draws."""
    events = data["events"]
    kept = events[(events["kind"] == "persisting")].dropna(
        subset=["vaf_before", "vaf_after"]
    ).copy()
    kept["log2_change"] = np.log2(
        (kept["vaf_after"] / kept["ctdna_after"])
        / (kept["vaf_before"] / kept["ctdna_before"])
    )
    kept["dominant"] = kept["aa_change"].isin(HOTSPOTS)
    per_patient = kept.groupby(["patient", "dominant"])["log2_change"].median().unstack()
    rows = []
    for flag, label in ((True, "dominant alleles"), (False, "other alleles")):
        if flag not in per_patient:
            continue
        values = per_patient[flag].dropna()
        if len(values) < 5:
            continue
        test = stats.wilcoxon(values)
        rows.append({
            "test": f"growth between draws, {label}",
            "group_1_events": int((kept["dominant"] == flag).sum()),
            "group_1_n": len(values), "group_2_events": np.nan, "group_2_n": np.nan,
            "rate_1": float(values.median()), "rate_2": float((values > 0).mean()),
            "effect": float(2 ** values.median()), "effect_name": "median fold change",
            "p_value": float(test.pvalue),
            "note": "Wilcoxon signed-rank against no change, per-patient medians; "
                    "rate_2 is the share of patients in whom the clone grew",
        })
    if True in per_patient and False in per_patient:
        hot, rest = per_patient[True].dropna(), per_patient[False].dropna()
        if len(hot) >= 5 and len(rest) >= 5:
            test = stats.mannwhitneyu(hot, rest, alternative="two-sided")
            rows.append({
                "test": "growth between draws, dominant versus other",
                "group_1_events": int(kept["dominant"].sum()), "group_1_n": len(hot),
                "group_2_events": int((~kept["dominant"]).sum()), "group_2_n": len(rest),
                "rate_1": float(hot.median()), "rate_2": float(rest.median()),
                "effect": float(2 ** (hot.median() - rest.median())),
                "effect_name": "ratio of median fold changes",
                "p_value": float(test.pvalue),
                "note": "Mann-Whitney two-sided on per-patient median log2 change",
            })
    return rows


def ever_cleared(frame: pd.DataFrame, by: str) -> pd.DataFrame:
    """One row per patient and group: lost at any interval, or kept throughout."""
    fate = frame.groupby(["patient", by])["kind"].agg(
        lambda kinds: "cleared" if (kinds == "cleared").any() else "persisting"
    )
    return fate.reset_index()


def persistence(data: Dict[str, pd.DataFrame]) -> List[Dict[str, object]]:
    """Of alleles present at the start of an interval, which are still there?

    Clearance is counted only where a clone of its earlier size would have
    cleared the calling floor at the later draw, so a fall in tumour content
    is not read as the loss of an allele.
    """
    events = data["events"]
    present = events[events["kind"].isin(["cleared", "persisting"])].copy()
    share = present["vaf_before"] / present["ctdna_before"]
    visible = share * present["ctdna_after"] >= 1.0
    present = present[(present["kind"] == "persisting") | visible]
    present["dominant"] = present["aa_change"].isin(HOTSPOTS)
    present["codon742"] = present["aa_change"].str.extract(r"(\d+)")[0].astype(int) == 742
    rows = []

    def compare(label: str, frame: pd.DataFrame, by: str, note: str) -> None:
        fate = ever_cleared(frame, by)
        table = pd.crosstab(fate[by], fate["kind"]).reindex(
            index=[True, False], columns=["cleared", "persisting"], fill_value=0
        )
        rows.append(fisher_row(
            label,
            int(table.loc[True, "cleared"]), int(table.loc[True, "persisting"]),
            int(table.loc[False, "cleared"]), int(table.loc[False, "persisting"]),
            note,
        ))

    arpi = present[present["treatment_class"].isin(ARPI)]
    compare("codon 742 lost across AR-directed intervals, versus other alleles",
            arpi, "codon742", "patients losing the allele, of patients carrying it")
    compare("dominant alleles lost, versus other alleles", present, "dominant",
            "patients losing the allele, of patients carrying it")
    compare("dominant alleles lost, versus other alleles, codon 742 set aside",
            present[~present["codon742"]], "dominant",
            "patients losing the allele, of patients carrying it")
    # Modelled-only persistence (excluding unmodelled host codon 878 T878A/S) to align directly with Fig. 5f!
    mod_only = present[present["aa_change"].str.extract(r"(\d+)")[0].astype(int) != 878].copy()
    mod_only["mod_hot"] = mod_only["aa_change"].isin(["L702H", "H875Y"])
    mod_only["mod_top3"] = mod_only["aa_change"].isin(["L702H", "H875Y", "V716M"])
    compare("modelled dominant hotspots (L702H/H875Y) lost, versus other modelled alleles (codon 878 excluded)",
            mod_only, "mod_hot", "patients losing the allele among modelled non-878 alleles")
    compare("tracked clinical top-3 modelled alleles (L702H/H875Y/V716M) lost, versus other modelled alleles",
            mod_only, "mod_top3", "patients losing the allele aligned with Fig. 5f tracked top-3")
    for allele in ("L702H", "T878A", "H875Y"):
        kept = present[present["aa_change"] == allele]
        lost = int((kept["kind"] == "cleared").sum())
        rows.append({
            "test": f"{allele} retained to the next draw",
            "group_1_events": len(kept) - lost, "group_1_n": len(kept),
            "group_2_events": np.nan, "group_2_n": np.nan,
            "rate_1": (len(kept) - lost) / len(kept) if len(kept) else np.nan,
            "rate_2": np.nan, "effect": np.nan, "effect_name": "share of intervals",
            "p_value": np.nan, "note": "intervals in which the allele was present at the start",
        })
    return rows


def size_at_arrival(data: Dict[str, pd.DataFrame]) -> List[Dict[str, object]]:
    """Share of the tumour an allele occupies in the draw where it first appears."""
    events = data["events"]
    new = events[events["kind"] == "emergent"].copy()
    new["share"] = new["vaf_after"] / new["ctdna_after"]
    new["dominant"] = new["aa_change"].isin(HOTSPOTS)
    per_patient = new.groupby(["patient", "dominant"])["share"].median().unstack()
    hot, rest = per_patient[True].dropna(), per_patient[False].dropna()
    test = stats.mannwhitneyu(hot, rest, alternative="two-sided")
    return [{
        "test": "share of tumour at first detection, dominant versus other",
        "group_1_events": int(new["dominant"].sum()), "group_1_n": len(hot),
        "group_2_events": int((~new["dominant"]).sum()), "group_2_n": len(rest),
        "rate_1": float(hot.median()), "rate_2": float(rest.median()),
        "effect": float(hot.median() / rest.median()),
        "effect_name": "ratio of medians",
        "p_value": float(test.pvalue),
        "note": "Mann-Whitney two-sided on per-patient medians; events, then patients",
    }]


def allele_table(data: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Events per allele, kind and treatment class, as distinct intervals."""
    events = data["events"]
    table = (
        events.groupby(["aa_change", "kind", "treatment_class"])["interval"]
        .nunique()
        .unstack(["kind", "treatment_class"], fill_value=0)
    )
    table.columns = [f"{kind} | {label}" for kind, label in table.columns]
    emergent = [c for c in table.columns if c.startswith("emergent")]
    table["emergent total"] = table[emergent].sum(axis=1)
    return table.sort_values("emergent total", ascending=False)


def main() -> None:
    data = load()
    rows: List[Dict[str, object]] = []
    for function in (emergence_rates, allele_by_treatment, matched_contrast,
                     emergent_versus_present, growth, size_at_arrival,
                     persistence):
        rows.extend(function(data))
    table = pd.DataFrame(rows)
    table.to_csv(RESULTS / "longitudinal_tests.csv", index=False)
    alleles = allele_table(data)
    alleles.to_csv(RESULTS / "longitudinal_alleles.csv")
    pd.set_option("display.width", 260)
    pd.set_option("display.max_colwidth", 70)
    logger.info("\n%s", table.drop(columns=["note"]).round(4).to_string())
    logger.info("\n%s", alleles.head(16).to_string())


if __name__ == "__main__":
    main()
