"""Does the model beat simply counting what the clinic has already seen?

The cheapest possible predictor of which alleles the next cohort will carry is
the tally of which alleles this cohort carried. If a three-term model cannot
beat that tally, the saturation screen behind one of its terms is not earning
its cost. The comparison has to be made on one fixed candidate set, with every
score locked on the discovery cohort before the external counts are opened.

Four scores enter, all locked on the same 452 enzalutamide-exposed patients:

  history   the discovery-cohort count itself, the free baseline
  free      mutation supply + AlphaMissense + distance to the ligand, none of
            which requires an experiment
  invitro   retained function + drug advantage from the screen, no supply
  joint     the three-term model

The decisive comparison is the subset of external alleles the discovery cohort
never saw. There the tally is identically zero and carries no ordering at all,
which is the situation a prospective user is always in for a new allele. No
protein language model is included: none was run here, and the free baseline is
therefore the strongest zero-cost model we actually fitted rather than the
strongest one imaginable.

Output: results/benchmark_coldstart.csv, results/benchmark_bootstrap.csv,
        results/generational_flip.csv
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score
from statsmodels.stats.contingency_tables import StratifiedTable

from model_utils import (
    PRIMARY_OUTCOME,
    RESULTS,
    TERMS_INVITRO,
    TERMS_JOINT,
    fit_binomial,
    load_modelled,
    predict_count,
    rank_normal,
)

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent.parent
EXTERNAL = ROOT / "data/processed/ar_external_cbioportal_counts.csv"
ALPHAMISSENSE = ROOT / "data/processed/ar_alphamissense_lbd.tsv"
STRUCTURE = ROOT / "data/processed/ar_lbd_structure.csv"
VIRTANEN = ROOT / "data/external/virtanen2025/mmc2.xlsx"
CALLS = ROOT / "data/processed/ar_discovery_calls.csv"

N_BOOTSTRAP = 2000
SEED = 20260101
TOP_K = (5, 10, 20, 50)

TERMS_FREE = ["q_log_mu", "q_alphamissense", "q_dist_ligand"]

SPECS: Dict[str, Optional[Sequence[str]]] = {
    "history": None,
    "free": TERMS_FREE,
    "invitro": TERMS_INVITRO,
    "joint": TERMS_JOINT,
}

# First-generation antiandrogen versus second: the generational flip is a claim
# about which drug was given, so partial courses are read separately.
CODON742 = (742,)


def assemble() -> pd.DataFrame:
    """Modelled variants carrying a score from every source used here."""
    frame = load_modelled()
    scores = pd.read_csv(ALPHAMISSENSE, sep="\t")
    scores["aa_change"] = (
        scores["aa_ref"].astype(str)
        + scores["aa_pos"].astype(str)
        + scores["aa_alt"].astype(str)
    )
    frame = frame.merge(
        scores[["aa_change", "am_pathogenicity"]].drop_duplicates("aa_change"),
        on="aa_change",
        how="left",
    )
    structure = pd.read_csv(STRUCTURE)
    frame = frame.merge(
        structure[["codon", "dist_ligand"]].drop_duplicates("codon"),
        on="codon",
        how="left",
    )
    frame = frame.dropna(subset=["am_pathogenicity", "dist_ligand"]).copy()
    frame["q_alphamissense"] = rank_normal(frame["am_pathogenicity"])
    frame["q_dist_ligand"] = rank_normal(-frame["dist_ligand"])
    logger.info("%d variants carry every input", len(frame))
    return frame


def score_table(frame: pd.DataFrame, names: Sequence[str]) -> pd.DataFrame:
    """One row per amino-acid change, carrying every locked score requested."""
    frame = frame.copy()
    fitted = [name for name in names if SPECS[name] is not None]
    for name in fitted:
        terms = SPECS[name]
        fit = fit_binomial(frame, PRIMARY_OUTCOME, terms, name)
        frame[f"score_{name}"] = predict_count(frame, fit, terms)
        logger.info("%s: %s", name, {k: round(v, 3) for k, v in fit.params.items()})
    aggregation = {
        "codon": ("codon", "first"),
        "discovery": (PRIMARY_OUTCOME, "max"),
    }
    # Summed over nucleotide routes: the external data report amino-acid
    # changes, and an allele reachable two ways is expected twice as often.
    aggregation.update({f"score_{n}": (f"score_{n}", "sum") for n in fitted})
    table = frame.groupby("aa_change").agg(**aggregation)
    # The tally is the score: an allele seen twice outranks one seen once, and
    # every unseen allele ties with every other unseen allele at zero.
    table["score_history"] = table["discovery"].astype(float)
    return table.reset_index()


def present(table: pd.DataFrame) -> List[str]:
    """The scores a table actually carries, in the canonical order."""
    return [name for name in SPECS if f"score_{name}" in table.columns]


def recall_at_k(ranked: pd.Series, observed: pd.Series, k: int) -> float:
    """Share of the observed alleles that fall in the top k of the full ranking.

    A score with no variance cannot rank, and a sort would then return whatever
    order the rows happened to be stored in. Its recall is reported as the
    expectation under random tie-breaking, k over the number of candidates.
    """
    if ranked.nunique() < 2:
        return float(min(1.0, k / max(len(ranked), 1)))
    order = np.argsort(-ranked.to_numpy(), kind="stable")
    top = set(np.asarray(ranked.index)[order[:k]])
    hits = [index for index in observed.index[observed > 0] if index in top]
    total = int((observed > 0).sum())
    return float(len(hits) / total) if total else float("nan")


def evaluate(table: pd.DataFrame, observed_column: str, label: str,
             scorable: pd.Index) -> List[Dict[str, object]]:
    """Spearman and top-k recall for each score, on one candidate set."""
    rows = []
    subset = table.loc[scorable]
    for name in present(table):
        score = subset[f"score_{name}"]
        counts = subset[observed_column]
        ties = float(score.nunique()) / max(len(score), 1)
        if score.nunique() < 2:
            rho, pvalue = float("nan"), float("nan")
        else:
            rho, pvalue = stats.spearmanr(score, counts)
        row: Dict[str, object] = {
            "candidate_set": label,
            "score": name,
            "n_candidates": len(subset),
            "n_observed": int((counts > 0).sum()),
            "distinct_score_fraction": ties,
            "spearman_rho": float(rho),
            "spearman_p": float(pvalue),
        }
        # Recall is always measured inside the candidate set being evaluated,
        # so the whole-domain row and the cold-start row are not comparable
        # to a top-k taken over different numbers of candidates.
        indexed = table.set_index("aa_change")
        keep = table.loc[scorable, "aa_change"]
        full = indexed[f"score_{name}"].loc[keep]
        hits = indexed[observed_column].loc[keep]
        for k in TOP_K:
            row[f"recall_top{k}"] = recall_at_k(full, hits, k)
        if hits.gt(0).any() and not hits.gt(0).all():
            row["auc"] = float(roc_auc_score(hits.gt(0).astype(int), full))
        else:
            row["auc"] = float("nan")
        rows.append(row)
    return rows


def rank_ceiling(table: pd.DataFrame, observed_column: str,
                 scorable: pd.Index, label: str) -> List[Dict[str, object]]:
    """How high can a tie-free score's Spearman go against a sparse outcome?

    Almost every candidate allele is carried by nobody, so the outcome is
    nearly binary. A continuous score spreads those zero-count alleles over
    distinct ranks and pays the full rank variance for them, while a tally
    that calls them all zero does not. The two are therefore not comparable on
    Spearman, and the bound is explicit: for a tie-free score against an
    outcome positive in a fraction p of candidates,

        rho = sqrt(3 p (1 - p)) (2 AUC - 1),

    so even a perfect ranking cannot exceed sqrt(3 p (1 - p)). That ceiling is
    confirmed here against an oracle that orders every carried allele above
    every other and gets the carried ones right among themselves.
    """
    subset = table.loc[scorable]
    counts = subset[observed_column].to_numpy(dtype=float)
    carried = counts > 0
    fraction = float(carried.mean())
    ceiling = float(np.sqrt(3 * fraction * (1 - fraction)))
    rng = np.random.default_rng(SEED)
    oracle = np.where(carried, 1e3 + counts, rng.random(len(counts)) * 1e-9)
    rows = [{
        "candidate_set": label,
        "score": "oracle (AUC = 1)",
        "n_candidates": len(counts),
        "positive_fraction": fraction,
        "tied_fraction": 0.0,
        "auc": 1.0,
        "spearman_rho": float(stats.spearmanr(oracle, counts).statistic),
        "spearman_ceiling": ceiling,
        "predicted_rho": ceiling,
    }]
    for name in present(table):
        score = subset[f"score_{name}"].to_numpy(dtype=float)
        if len(np.unique(score)) < 2:
            continue
        auc = float(roc_auc_score(carried.astype(int), score))
        rows.append({
            "candidate_set": label,
            "score": name,
            "n_candidates": len(counts),
            "positive_fraction": fraction,
            "tied_fraction": 1.0 - len(np.unique(score)) / len(score),
            "auc": auc,
            "spearman_rho": float(stats.spearmanr(score, counts).statistic),
            "spearman_ceiling": ceiling,
            "predicted_rho": ceiling * (2 * auc - 1),
        })
    return rows


def paired_bootstrap(table: pd.DataFrame, observed_column: str,
                     scorable: pd.Index, label: str) -> List[Dict[str, object]]:
    """Intervals on joint-minus-rival differences, resampling candidate alleles.

    The alleles are the unit of resampling because they are what the ranking is
    over; a bootstrap over patients would leave the candidate set unchanged.
    Three statistics are compared because they answer different questions:
    Spearman rewards agreement on the few non-zero counts and so favours a
    sparse score; AUC measures separation of carried from never-carried; and
    recall at 50 is what a reader who can follow up fifty alleles would get.
    """
    rng = np.random.default_rng(SEED)
    subset = table.loc[scorable]
    counts = subset[observed_column].to_numpy(dtype=float)
    carried = counts > 0
    scores = {
        name: subset[f"score_{name}"].to_numpy(dtype=float) for name in present(table)
    }

    def recall50(score: np.ndarray, hit: np.ndarray) -> float:
        if not hit.any():
            return float("nan")
        if len(np.unique(score)) < 2:
            return float(min(1.0, 50 / len(score)))
        order = np.argsort(-score, kind="stable")[:50]
        return float(hit[order].sum() / hit.sum())

    def spearman(score: np.ndarray, y: np.ndarray) -> float:
        if len(np.unique(score)) < 2 or len(np.unique(y)) < 2:
            return float("nan")
        return float(stats.spearmanr(score, y).statistic)

    def auc(score: np.ndarray, hit: np.ndarray) -> float:
        if hit.all() or not hit.any():
            return float("nan")
        return float(roc_auc_score(hit.astype(int), score))

    statistics = {
        "spearman": lambda s, pick: spearman(s[pick], counts[pick]),
        "auc": lambda s, pick: auc(s[pick], carried[pick]),
        "recall_top50": lambda s, pick: recall50(s[pick], carried[pick]),
    }
    picks = [rng.integers(0, len(counts), len(counts)) for _ in range(N_BOOTSTRAP)]
    everything = np.arange(len(counts))
    rows = []
    for rival in [name for name in present(table) if name != "joint"]:
        for statistic, function in statistics.items():
            point = function(scores["joint"], everything) - function(
                scores[rival], everything
            )
            draws = np.array([
                function(scores["joint"], pick) - function(scores[rival], pick)
                for pick in picks
            ])
            good = draws[~np.isnan(draws)]
            if good.size < N_BOOTSTRAP // 2 or np.isnan(point):
                continue
            share = float((good <= 0).mean())
            rows.append({
                "candidate_set": label,
                "comparison": f"joint minus {rival}",
                "statistic": statistic,
                "difference": float(point),
                "ci_low": float(np.quantile(good, 0.025)),
                "ci_high": float(np.quantile(good, 0.975)),
                # Twice the smaller tail mass at zero.
                "p_bootstrap": float(min(1.0, 2 * min(share, 1 - share))),
                "n_draws": int(good.size),
            })
    return rows


def generational_flip() -> pd.DataFrame:
    """Was codon 742 selected by bicalutamide and cleared by enzalutamide?

    W742L and W742C convert bicalutamide to an agonist but are inhibited by
    enzalutamide, so a cohort spanning both drug generations should carry them
    in the patients who received the older one.
    """
    cohort = pd.read_excel(VIRTANEN, sheet_name="S1 - Cohort", header=1)
    calls = pd.read_csv(CALLS)
    exposure = cohort[["Sample", "Bicalutamide", "Enzalutamide", "Abiraterone"]]
    merged = calls.merge(exposure, on="Sample", how="left")
    merged["codon"] = merged["aa_change"].str.extract(r"(\d+)").astype(float)
    merged["is742"] = merged["codon"].isin(CODON742)
    merged["draw"] = merged["Sample"].str.extract(r"-(\d+)\w\w$").astype(float)

    # One row per patient. Serial draws from one man are not independent, and
    # his exposure history lengthens between them, so each patient is read at
    # the first draw in which the allele group in question was detected.
    carriers = set(merged.loc[merged["is742"], "patient"])
    merged["group742"] = merged["patient"].isin(carriers)
    relevant = merged[merged["is742"] == merged["group742"]]
    patients = (
        relevant.sort_values("draw").groupby("patient", as_index=False).first()
    )
    logger.info("%d patients with an AR LBD call, %d of them at codon 742",
                len(patients), int(patients["group742"].sum()))

    rows = []
    for drug in ("Bicalutamide", "Enzalutamide", "Abiraterone"):
        for strict in (True, False):
            allowed = {"Yes"} if strict else {"Yes", "Partial"}
            frame = patients[patients[drug].notna()]
            flag = frame[drug].isin(allowed)
            table = pd.crosstab(frame["group742"], flag).reindex(
                index=[True, False], columns=[True, False], fill_value=0
            )
            odds, pvalue = stats.fisher_exact(table.to_numpy())
            a_c, b_c = int(table.loc[True, True]), int(table.loc[True, False])
            c_c, d_c = int(table.loc[False, True]), int(table.loc[False, False])
            se_w = np.sqrt(sum(1.0 / max(v, 0.5) for v in (a_c, b_c, c_c, d_c)))
            rows.append({
                "analysis": "patient level",
                "drug": drug,
                "exposure": "Yes" if strict else "Yes or partial",
                "patients_with_history": len(frame),
                "codon742_exposed": a_c,
                "codon742_unexposed": b_c,
                "other_exposed": c_c,
                "other_unexposed": d_c,
                "odds_ratio": float(odds),
                "ci_low": float(odds * np.exp(-1.96 * se_w)),
                "ci_high": float(odds * np.exp(1.96 * se_w)),
                "fisher_p": float(pvalue),
            })

    # The two drugs are not given independently: a man treated in the
    # enzalutamide era has usually had less bicalutamide. Each effect is
    # therefore re-estimated within strata of the other.
    both = patients.dropna(subset=["Bicalutamide", "Enzalutamide"]).copy()
    both["bica"] = both["Bicalutamide"].eq("Yes")
    both["enza"] = both["Enzalutamide"].eq("Yes")
    for target, stratifier in (("bica", "enza"), ("enza", "bica")):
        tables = []
        for _, stratum in both.groupby(stratifier):
            table = pd.crosstab(stratum["group742"], stratum[target]).reindex(
                index=[True, False], columns=[True, False], fill_value=0
            )
            tables.append(table.to_numpy())
        pooled = StratifiedTable(tables)
        test = pooled.test_null_odds(correction=False)
        ci_l, ci_h = pooled.oddsratio_pooled_confint()
        rows.append({
            "analysis": f"stratified by {stratifier}",
            "drug": "Bicalutamide" if target == "bica" else "Enzalutamide",
            "exposure": "Yes",
            "patients_with_history": len(both),
            "codon742_exposed": int(both.loc[both["group742"], target].sum()),
            "codon742_unexposed": int((~both.loc[both["group742"], target]).sum()),
            "other_exposed": int(both.loc[~both["group742"], target].sum()),
            "other_unexposed": int((~both.loc[~both["group742"], target]).sum()),
            "odds_ratio": float(pooled.oddsratio_pooled),
            "ci_low": float(ci_l),
            "ci_high": float(ci_h),
            "fisher_p": float(test.pvalue),
        })
    return pd.DataFrame(rows)


def attach_external(table: pd.DataFrame) -> pd.DataFrame:
    external = pd.read_csv(EXTERNAL)
    table = table.merge(
        external[["aa_change", "patients_total"]], on="aa_change", how="left"
    )
    table["external"] = table["patients_total"].fillna(0.0)
    return table.drop(columns=["patients_total"])


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    # Two tables. The four-way contest needs every score on every candidate,
    # which restricts it to residues the crystal resolves and the predictor
    # covers. The three-way contest drops the free score and so runs on every
    # modelled change, which shows the restriction is not doing the work.
    tables = {
        "common": attach_external(score_table(assemble(), list(SPECS))),
        "full": attach_external(
            score_table(load_modelled(), ["history", "invitro", "joint"])
        ),
    }
    rows: List[Dict[str, object]] = []
    draws: List[Dict[str, object]] = []
    for scope, table in tables.items():
        observed = table["external"] > 0
        # Three candidate sets, because "does it order them" and "does it find
        # them" are different questions and the tally answers them differently.
        sets = {
            "whole domain": table.index,
            "externally observed only": table.index[observed],
            "discovery count zero": table.index[table["discovery"] == 0],
        }
        for label, index in sets.items():
            tagged = f"{scope}: {label}"
            rows.extend(evaluate(table, "external", tagged, index))
            draws.extend(paired_bootstrap(table, "external", index, tagged))
            logger.info("%s: %d candidates, %d carried externally", tagged,
                        len(index), int((table.loc[index, "external"] > 0).sum()))
        table.to_csv(RESULTS / f"benchmark_scores_{scope}.csv", index=False)

    ceilings: List[Dict[str, object]] = []
    for scope, table in tables.items():
        ceilings.extend(
            rank_ceiling(table, "external", table.index, f"{scope}: whole domain")
        )
    pd.DataFrame(ceilings).to_csv(RESULTS / "benchmark_rank_ceiling.csv", index=False)
    logger.info("\n%s", pd.DataFrame(ceilings).round(4).to_string())

    pd.DataFrame(rows).to_csv(RESULTS / "benchmark_coldstart.csv", index=False)
    pd.DataFrame(draws).to_csv(RESULTS / "benchmark_bootstrap.csv", index=False)

    flip = generational_flip()
    flip.to_csv(RESULTS / "generational_flip.csv", index=False)
    pd.set_option("display.width", 250)
    logger.info("\n%s", pd.DataFrame(rows).round(3).to_string())
    logger.info("\n%s", pd.DataFrame(draws).round(3).to_string())
    logger.info("\n%s", flip.round(4).to_string())


if __name__ == "__main__":
    main()
