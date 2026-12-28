"""Descriptive statistics, conditional frequencies, figures and research report."""
from __future__ import annotations

import json
import io
import zipfile
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import mannwhitneyu
from sklearn.calibration import calibration_curve
from sklearn.metrics import ConfusionMatrixDisplay, RocCurveDisplay
from src.config import BINS, FEATURES, LIMITATION, SEED, TITLE
from src.modeling import bin_label
from src.uncertainty import wilson_interval


PERMUTATIONS = 10_000
INDEXED_TABLES = {"summary", "by_outcome", "pearson", "spearman"}


def chi_square(table: np.ndarray) -> float:
    """Pearson chi-square for a contingency table; empty rows and columns are dropped."""
    table = table[table.sum(axis=1) > 0][:, table.sum(axis=0) > 0]
    expected = np.outer(table.sum(axis=1), table.sum(axis=0)) / table.sum()
    return float(((table - expected) ** 2 / expected).sum())


def association_tests(frame: pd.DataFrame, y: pd.Series,
                      permutations: int = PERMUTATIONS) -> pd.DataFrame:
    """Permutation chi-square on the bins, Mann-Whitney U on the raw values (paper section 3.4)."""
    rows, labels = [], y.to_numpy()
    rng = np.random.default_rng(SEED)
    for feature, edges in BINS.items():
        values = frame[feature].to_numpy(dtype=float)
        keep = ~np.isnan(values)
        values, outcome = values[keep], labels[keep]
        bins = np.digitize(values, edges)
        totals = np.bincount(bins, minlength=4)

        def statistic(current):
            passed = np.bincount(bins[current == 1], minlength=4)
            return chi_square(np.column_stack([totals - passed, passed]))

        observed = statistic(outcome)
        extreme = sum(statistic(rng.permutation(outcome)) >= observed - 1e-9
                      for _ in range(permutations))
        passed, failed = values[outcome == 1], values[outcome == 0]
        test = mannwhitneyu(passed, failed, alternative="two-sided")
        rows.append({"feature": feature, "chi_square": observed,
                     "cramers_v": float(np.sqrt(observed / len(values))),
                     "p_permutation": (extreme + 1) / (permutations + 1),
                     "p_mann_whitney": float(test.pvalue),
                     "rank_biserial": float(2 * test.statistic / (len(passed) * len(failed)) - 1)})
    return pd.DataFrame(rows)


def grade_dependence(frame: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
    """How strongly G1 and G2 move together, overall and inside each outcome class."""
    groups = [("All students", y.notna()), ("Passed", y == 1), ("Failed", y == 0)]
    rows = [{"group": name, "students": int(mask.sum()),
             "spearman": float(frame.loc[mask, "G1"].corr(frame.loc[mask, "G2"], method="spearman"))}
            for name, mask in groups]
    table = pd.crosstab(np.digitize(frame.G1, BINS["G1"]), np.digitize(frame.G2, BINS["G2"])).to_numpy()
    v = float(np.sqrt(chi_square(table) / (table.sum() * (min(table.shape) - 1))))
    for row in rows:
        row["binned_cramers_v"] = v if row["group"] == "All students" else np.nan
    return pd.DataFrame(rows)


def statistical_analysis(frame: pd.DataFrame, y: pd.Series) -> dict:
    """Describe observed data without filling gaps or implying causal effects."""
    features = FEATURES
    observed = frame[features].copy()
    observed["pass"] = y
    summaries = frame[features].agg(["count", "mean", "std", "min", "median", "max"]).T
    summaries.index.name = "feature"
    by_outcome = observed.groupby("pass")[features].agg(["mean", "std", "count"])
    by_outcome.index = by_outcome.index.map({0: "Fail", 1: "Pass"})
    counts = []
    for feature, edges in zip(features, BINS.values()):
        values = frame[feature]
        categories = np.digitize(values.fillna(0), edges)
        for category in range(4):
            mask = values.notna() & (categories == category)
            n = int(mask.sum())
            lower, upper = wilson_interval(int(y[mask].sum()), n)
            counts.append({"feature": feature, "interval": bin_label(edges, category),
                           "students": n, "passes": int(y[mask].sum()),
                           "lower_95": lower, "upper_95": upper,
                           "observed_pass_rate": float(y[mask].mean()) if n else np.nan})
    return {"summary": summaries, "by_outcome": by_outcome,
            "pearson": observed.corr(method="pearson"),
            "spearman": observed.corr(method="spearman"),
            "conditional": pd.DataFrame(counts),
            "associations": association_tests(frame, y),
            "dependence": grade_dependence(frame, y)}


def write_reports(bundle: dict, output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    figures = output / "figures"
    figures.mkdir(exist_ok=True)
    for name, key in [("model_comparison", "comparison"), ("cv_fold_metrics", "fold_metrics"),
                      ("test_metrics", "test_metrics"), ("confidence_intervals", "intervals"),
                      ("baselines", "baselines")]:
        bundle[key].to_csv(output / f"{name}.csv", index=False)
    for name, frame in bundle["statistics"].items():
        frame.to_csv(output / f"{name}.csv", index=name in INDEXED_TABLES)
    metadata = {**bundle["metadata"], "selected_model": bundle["model_name"],
                "train_indices": bundle["train_indices"].tolist(),
                "test_indices": bundle["test_indices"].tolist(),
                "features": FEATURES,
                "selection": "Lowest training-only five-fold CV Brier score; log loss breaks ties",
                "calibration": "Nested five-fold sigmoid calibration, ensemble=False",
                "schema_version": 4}
    (output / "experiment_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    sns.set_theme(style="whitegrid", palette="deep")
    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay.from_predictions(bundle["test_y"], bundle["test_probability"] >= .5,
                                           labels=[0, 1], display_labels=["Fail", "Pass"], ax=ax, colorbar=False)
    ax.set_title("Held-out results · threshold 0.50")
    fig.tight_layout()
    fig.savefig(figures / "confusion_matrix.png", dpi=160)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(6, 5))
    RocCurveDisplay.from_predictions(bundle["test_y"], bundle["test_probability"], ax=ax, name="Selected Bayes")
    ax.plot([0, 1], [0, 1], "--", color="gray")
    fig.tight_layout()
    fig.savefig(figures / "roc_curve.png", dpi=160)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot([0, 1], [0, 1], "--", color="gray", label="Ideal")
    for label, p in [("Selected model", bundle["test_probability"]), ("Raw Bayes", bundle["raw_test_probability"])]:
        actual, predicted = calibration_curve(bundle["test_y"], p, n_bins=5, strategy="quantile")
        ax.plot(predicted, actual, marker="o", label=label)
    ax.set(xlabel="Mean predicted pass probability", ylabel="Observed pass fraction",
           xlim=(0, 1), ylim=(0, 1), title="Held-out calibration · 5 quantile bins")
    ax.legend()
    fig.tight_layout()
    fig.savefig(figures / "calibration_curve.png", dpi=160)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(bundle["statistics"]["spearman"], annot=True, fmt=".2f", vmin=-1, vmax=1,
                cmap="vlag", square=True, ax=ax)
    ax.set_title("Spearman correlation · training data")
    fig.tight_layout()
    fig.savefig(figures / "correlation.png", dpi=160)
    plt.close(fig)
    report = research_report(bundle)
    (output / "research_report.md").write_text(report, encoding="utf-8")


def research_report(bundle: dict) -> str:
    meta = bundle["metadata"]
    metrics = bundle["test_metrics"].iloc[0]
    intervals = bundle["intervals"]
    uncertainty_text = "\n".join(
        f"- {r.metric}: {r.estimate:.4f}, 95% interval [{r.lower_95:.4f}, {r.upper_95:.4f}] ({r.method})."
        for r in intervals.itertuples())
    population_note = ("The UCI dataset is small, historical and from two Portuguese secondary schools. "
                       "It does not establish validity for universities or Pakistani institutions.")
    base = bundle["baselines"].set_index("model")
    num = lambda v: "n/a" if pd.isna(v) else f"{v:.3f}"
    baseline_table = "\n".join(
        ["| Model | Inputs | CV accuracy | CV fail recall | Test accuracy | Test fail recall | Test ROC-AUC | Test Brier |",
         "|---|---|---|---|---|---|---|---|"] +
        [f"| {r.model} | {r.inputs} | {num(r.cv_accuracy)} | {num(r.cv_fail_recall)} | {num(r.test_accuracy)} | "
         f"{num(r.test_fail_recall)} | {num(r.test_roc_auc)} | {num(r.test_brier)} |"
         for r in bundle["baselines"].itertuples()])
    rule, chosen = base.loc["Rule: pass if G2 >= 10"], base.loc["Selected Naive Bayes"]
    association_table = "\n".join(
        ["| Predictor | Chi-square | Cramer's V | Permutation p | Mann-Whitney p | Rank-biserial |",
         "|---|---|---|---|---|---|"] +
        [f"| {r.feature} | {r.chi_square:.1f} | {r.cramers_v:.3f} | {r.p_permutation:.4f} | "
         f"{r.p_mann_whitney:.2g} | {r.rank_biserial:.3f} |"
         for r in bundle["statistics"]["associations"].itertuples()])
    return f"""# {TITLE}

## Abstract
This project estimates pass and fail probabilities using categorical Naive Bayes.
The target is explicitly defined as {meta['target_definition']}
The primary model is {bundle['model_name']}; it is selected by training-only cross-validation Brier score.
This version replaces the earlier dropout project. Dropout outcomes are not reused or renamed.

## Aim and objectives
Predict pass/fail probabilities, explain Bayes' theorem, analyze mean, sample standard deviation and correlation,
and let users change factors to observe prediction changes.
The single real-data workflow uses verified UCI Portuguese-language course measurements and discloses their limits.

## Research questions
1. How are observed student factors associated with passing?
2. Does sigmoid calibration improve Naive Bayes probability quality on training folds?
3. How do probabilities change when one entered factor changes?
4. How much uncertainty remains in the held-out evaluation and observed conditional pass rates?

## Dataset and target
Source: {meta['source']}.
Rows: {meta['rows']}; passes: {meta['pass_count']}; fails: {meta['fail_count']}.
Duplicates removed: {meta['duplicates_removed']}; missing predictor entries: {meta['missing_inputs']}.
SHA-256: {meta['sha256']}.
{LIMITATION}
The experiment analyzes only the {meta['course']} course cohort.
Its pass mark is a declared project convention of 10/20.
No synthetic training records are generated. Final marks are used only to construct labels, never as predictors.

## Feature selection and timing
Predictors: {', '.join(FEATURES)}.
Gender, identifiers, final marks and other columns are excluded from model input.
G1 and G2 are prior-period grades, so the app model is a late-course prediction after G2, not an enrollment forecast.
The source does not establish an absence snapshot at that point: absences may include later information.
Consequently these are retrospective research results, not proof of prospective early-warning performance.

## Probability methodology
Each input enters one of four predefined intervals. The study-time code is treated as categorical.
The model estimates a training prior P(Pass) and, for each factor, P(interval | Pass) and P(interval | Fail).
Laplace smoothing uses (class-and-interval count + 1)/(class count + 4).
Under conditional independence, J(c) = P(c) × product of P(interval_j | c).
Bayes' theorem gives P(Pass | inputs) = J(Pass)/(J(Pass) + J(Fail)).
P(Fail | inputs) = 1 - P(Pass | inputs).
Calculations use log space for numerical stability. The app reproduces every likelihood for an entered profile.
If calibrated Bayes is selected, sigmoid calibration adjusts the raw posterior; the app labels both separately.
The app model is deliberately Bayesian. Other models appear only as references.
Fixed intervals improve interpretability but lose within-interval detail, so some slider changes leave the result unchanged.
Related grades violate the conditional independence approximation and can exaggerate certainty.

## Experimental design
Seed 42; stratified 80/20 split: {len(bundle['train_indices'])} training and {len(bundle['test_indices'])} testing rows.
Both raw Bayes and sigmoid-calibrated Bayes use five outer training folds.
Calibration uses five inner folds. Missing categories use most-frequent imputation fitted inside each fold.
Selection minimizes mean CV Brier score, with log loss as tie breaker, before touching test labels.
The final models remain fitted only to the training portion; the test set is not used for refitting.
A prevalence-only baseline uses the training pass rate.
The default decision threshold is 0.50; dashboard changes do not alter the fixed report metrics.

## Results
Selected model: {bundle['model_name']}.
Held-out accuracy: {metrics['accuracy']:.3f}; pass precision: {metrics['pass_precision']:.3f};
pass recall: {metrics['pass_recall']:.3f}; fail recall: {metrics['fail_recall']:.3f};
pass F1: {metrics['pass_f1']:.3f}; ROC-AUC: {metrics['roc_auc']:.3f};
pass average precision: {metrics['pass_average_precision']:.3f};
Brier score: {metrics['brier_score']:.3f}; log loss: {metrics['log_loss']:.3f}.
See model_comparison.csv for CV means and standard deviations, cv_fold_metrics.csv for every fold,
and test_metrics.csv for selected, raw and prior-only comparisons.
Calibration is measured rather than assumed; small held-out samples make reliability curves uncertain.

## Baselines and early warning
{baseline_table}

The G2 rule scores {rule.test_accuracy:.3f} test accuracy and {rule.test_fail_recall:.3f} fail recall.
The selected Naive Bayes model scores {chosen.test_accuracy:.3f} and {chosen.test_fail_recall:.3f}.
The Bayes model adds probabilities and an explanation. Accuracy alone does not justify it over the rule.
Early warning rows exclude G1 and G2. Read their fail recall before any use.
Reference rows never change which model the app uses.

## Uncertainty of held-out results
{uncertainty_text}

Accuracy and class recall use two-sided 95% Wilson score intervals.
Brier score and the selected-minus-raw Brier difference use 2,000 paired, class-stratified
percentile bootstrap resamples (seed 42), with the same sampled students for both models.
Negative differences favor the selected model. An interval crossing zero does not establish
a clear improvement. If the selected model is raw Bayes, this comparison is identically zero.
These approximate intervals hold the fitted models and observed class counts fixed. They omit
training/selection variability, school clustering and population shift; they are not individual
prediction intervals or proof of generalization. Very small samples warrant particular caution.

## Statistical analysis
All exploratory statistics use the training subset. summary.csv reports count, mean, sample standard deviation
(ddof=1), minimum, median and maximum. by_outcome.csv separates pass/fail groups.
Pearson and Spearman correlation matrices include binary pass (1) / fail (0).
The mean/std of ordinal study-time codes describe codes, not hours; Spearman is the preferred ordinal summary.
conditional.csv gives observed P(Pass | factor interval) with its denominator.
Its 95% Wilson intervals show uncertainty in each observed proportion; empty bins stay undefined.
Intervals are exploratory and are not adjusted for multiple comparisons.
These single-factor observed frequencies differ from the smoothed model likelihood P(interval | class).
Missing observations are excluded pairwise from descriptive statistics, not filled with invented measurements.
Correlations and what-if curves show associations and model sensitivity, not causal effects.

## Association tests (training data)
{association_table}

Each p-value is compared with the Bonferroni level 0.05/4 = 0.0125. The permutation test uses
{PERMUTATIONS:,} shuffles. See dependence.csv for the G1-G2 dependence check.

## Ethics and limitations
{population_note} Gender exclusion does not remove proxy bias.
No completed subgroup fairness audit is claimed in this revision.
Predicted probabilities are uncertain estimates, not guaranteed outcomes, intelligence or potential.
A user can receive a likely-fail label and still pass. Use human review and supportive action.
The public app accepts profile values but no dataset uploads. The hosting provider still operates the network infrastructure.

## Conclusion and future work
The application demonstrates pass/fail Bayes prediction, transparent conditional probability and descriptive statistics.
Validate the same method on a future local cohort, assess subgroup performance and probability calibration,
and choose any operational decision threshold with educators.
Do not invent assignment or attendance measurements to make the UCI data appear to match the proposal.

## References
- Cortez, P. (2008). Student Performance. UCI Machine Learning Repository. https://doi.org/10.24432/C5TG7T (CC BY 4.0).
- Scikit-learn Naive Bayes: https://scikit-learn.org/stable/modules/naive_bayes.html
- Scikit-learn calibration: https://scikit-learn.org/stable/modules/calibration.html
- NIST Wilson proportion intervals: https://www.itl.nist.gov/div898/handbook/prc/section2/prc241.htm
- SciPy bootstrap methodology: https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.bootstrap.html
- UNESCO Recommendation on the Ethics of AI: https://www.unesco.org/en/articles/recommendation-ethics-artificial-intelligence
"""


def evidence_archive(bundle: dict) -> bytes:
    """Export only aggregate results and method notes from the active dataset."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, key in [("model_comparison", "comparison"), ("cv_fold_metrics", "fold_metrics"),
                          ("test_metrics", "test_metrics"), ("confidence_intervals", "intervals"),
                          ("baselines", "baselines")]:
            archive.writestr(f"{name}.csv", bundle[key].to_csv(index=False))
        for name, table in bundle["statistics"].items():
            archive.writestr(f"{name}.csv", table.to_csv(index=name in INDEXED_TABLES))
        archive.writestr("research_notes.md", research_report(bundle))
        metadata = {**bundle["metadata"], "selected_model": bundle["model_name"],
                    "features": FEATURES, "seed": 42,
                    "training_rows": len(bundle["train_indices"]),
                    "test_rows": len(bundle["test_indices"]),
                    "decision_threshold": .5, "bootstrap_resamples": 2000}
        archive.writestr("experiment.json", json.dumps(metadata, indent=2))
        archive.writestr("README.txt", "Aggregate research evidence for the active dataset.\n"
                          "No student records, model binaries or individual test predictions are included.\n"
                          ""
                          "Research notes are supporting material, not a completed conference paper.\n"
                          "Use the chart download controls in the dashboard for PNG figures.\n")
    return buffer.getvalue()
