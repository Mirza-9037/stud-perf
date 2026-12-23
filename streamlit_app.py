"""Interactive pass/fail probability dashboard."""
from __future__ import annotations

import io
import joblib
import pandas as pd
import streamlit as st
from src import charts
from src.config import (BOUNDS, DATASET_NAME, DEFAULTS, FEATURES, LABELS, LIMITATION, MODEL_PATH,
                        PAPER_EXAMPLE, REPO_URL, STUDY_BANDS)
from src.modeling import bayes_breakdown, classification, pass_probability, what_if
from src.reporting import evidence_archive
from src.ui import (
    PLOT_CONFIG,
    callout,
    inject_theme,
    metric_strip,
    page_header,
    probability_result,
    reset_scroll_when_page_changes,
    section_header,
    sidebar_brand,
    sidebar_model_card,
)

st.set_page_config(page_title="StudPerf", page_icon="🎓", layout="wide")
inject_theme()


def load_builtin():
    if not MODEL_PATH.exists():
        raise FileNotFoundError("Trained model missing. Run python train.py, then restart the app.")
    # File bytes participate in Streamlit's cache key, so a cloud redeploy cannot
    # keep serving an older bundle from the previous no-argument cached loader.
    return load_model_bytes(MODEL_PATH.read_bytes())


@st.cache_resource
def load_model_bytes(payload: bytes):
    bundle = joblib.load(io.BytesIO(payload))
    if bundle.get("schema_version") != 4:
        raise ValueError("The saved model is out of date. Run python train.py.")
    return bundle


def open_probability_explanation():
    """Move the keyed navigation widget before Streamlit renders the next run."""
    st.session_state["page"] = "Understand the probability"


def plot(fig):
    st.plotly_chart(fig, config=PLOT_CONFIG)


def load_paper_example():
    for feature, value in PAPER_EXAMPLE.items():
        st.session_state[feature] = value


def prediction(bundle):
    page_header("Will this student pass?",
                "Set four study-related values. You get a probability, and the evidence behind it.")
    for feature in FEATURES:
        # Keep the profile when the user visits another page and comes back.
        st.session_state.setdefault(feature, int(st.session_state.get("last_row", pd.DataFrame([DEFAULTS]))[feature].iloc[0]))
    left, right = st.columns([1, 1.2], gap="large")
    values = {}
    with left:
        for feature, label in zip(FEATURES, LABELS):
            if feature == "studytime":
                values[feature] = st.select_slider(label, options=[1, 2, 3, 4],
                                                   format_func=lambda x: STUDY_BANDS[x], key=feature)
            else:
                values[feature] = st.slider(label, *BOUNDS[feature], key=feature)
        st.button("Load the paper’s worked example", on_click=load_paper_example, key="paper_example")
        with st.expander("Change the decision threshold"):
            threshold = st.slider("Probability needed for “Likely pass”", .05, .95, .50, .05, key="threshold")
            st.caption("This changes only the label, not the probability.")
    row = pd.DataFrame([values])
    p = float(pass_probability(bundle["model"], row)[0])
    st.session_state["last_pass_probability"] = p
    st.session_state["last_row"] = row
    with right:
        probability_result(p, threshold)
        st.caption(f"Out of 100 students with this estimate, the model expects about {round(p * 100)} to pass.")
        plot(charts.dot_grid(p))
        if abs(p - threshold) <= .1:
            callout("Close to the threshold", "A small model difference could change the label.", "amber")
    section_header("What pushes the estimate",
                   "Raw Bayes evidence from each input, before calibration.")
    plot(charts.evidence_bars(bayes_breakdown(bundle["raw_model"], row)))
    st.button("See the full calculation", on_click=open_probability_explanation)
    section_header("What if something changed?", "Other inputs stay fixed. This is model sensitivity, not cause and effect.")
    one, two = st.tabs(["One factor", "Both grades together"])
    with one:
        feature = st.selectbox("Factor to explore", FEATURES, index=3,
                               format_func=lambda f: LABELS[FEATURES.index(f)])
        plot(charts.sensitivity(bundle["model"], row, feature, threshold))
    with two:
        plot(charts.grade_surface(bundle["model"], row))
        st.caption("The blocks come from the fixed grade intervals.")
    with st.expander("Limits and responsible use"):
        st.write(LIMITATION)
        st.write("Use this to support human review, never as a verdict on a student.")
    result = {**values, "pass_probability": p, "fail_probability": 1 - p,
              "classification": classification(p, threshold), "threshold": threshold,
              "actual_pass_mark": bundle["metadata"]["pass_mark"]}
    st.download_button("Download prediction CSV", pd.DataFrame([result]).to_csv(index=False),
                       "prediction.csv", "text/csv")


def explain_bayes(bundle):
    page_header("How this probability was calculated",
                "Starting odds, then the evidence from each input, then calibration.")
    row = st.session_state.get("last_row", pd.DataFrame([DEFAULTS]))
    st.dataframe(row.rename(columns=dict(zip(FEATURES, LABELS))), hide_index=True, width="stretch")
    details = bayes_breakdown(bundle["raw_model"], row)
    final = float(pass_probability(bundle["model"], row)[0])
    metric_strip([
        ("Prior P(Pass)", f"{details['priors'][1]:.1%}", "Training class share"),
        ("Raw Bayes", f"{details['posterior'][1]:.1%}", "After the four inputs"),
        ("Calibrated", f"{final:.1%}", "Shown on the Predict page"),
    ])
    plot(charts.evidence_bars(details))
    section_header("The calculation")
    st.latex(r"P(Pass\mid x)=\frac{P(Pass)\prod_j P(b_j\mid Pass)}{\sum_{c}P(c)\prod_jP(b_j\mid c)}")
    st.dataframe(details["terms"].style.format({"P(interval | Fail)": "{:.4f}", "P(interval | Pass)": "{:.4f}"}),
                 hide_index=True, width="stretch")
    st.latex(r"P(b_j\mid c)=\frac{N_{j,b,c}+1}{N_c+4}")
    jf, jp = details["joint"]
    st.code(f"Fail joint score = {jf:.8f}\nPass joint score = {jp:.8f}\n"
            f"P(Pass | inputs) = {jp:.8f} / ({jp:.8f} + {jf:.8f}) = {details['posterior'][1]:.4%}")
    st.caption("A sigmoid fitted inside training folds turns the raw value into the calibrated one. "
               "Naive Bayes assumes the inputs are independent given the outcome; G1 and G2 are not.")


def statistics(bundle):
    stats = bundle["statistics"]
    page_header("What the student data shows",
                f"Descriptive results from the {len(bundle['train_indices'])} training records. None of this shows causation.")
    section_header("Which factors are linked to passing?",
                   "Effect size of each input, with a permutation chi-square and a Mann-Whitney test.")
    plot(charts.effect_sizes(stats["associations"]))
    with st.expander("Test values"):
        st.dataframe(stats["associations"].style.format({
            "chi_square": "{:.1f}", "cramers_v": "{:.3f}", "p_permutation": "{:.4f}",
            "p_mann_whitney": "{:.2g}", "rank_biserial": "{:.3f}"}), hide_index=True, width="stretch")
        st.caption("Bonferroni level: 0.05 / 4 = 0.0125. 10,000 permutations, seed 42.")
    section_header("Pass rate by interval")
    feature = st.selectbox("Student factor", FEATURES, key="stats_feature", index=3,
                           format_func=lambda f: LABELS[FEATURES.index(f)])
    left, right = st.columns(2)
    with left:
        st.markdown("**How many students**")
        plot(charts.outcome_counts(stats["conditional"], feature))
    with right:
        st.markdown("**Share who passed, with 95% Wilson intervals**")
        plot(charts.pass_rates(stats["conditional"], feature))
    st.caption("Small groups have wide intervals and support no conclusion.")
    section_header("Correlation")
    method = st.radio("Correlation method", ["Spearman (rank)", "Pearson (linear)"], horizontal=True)
    plot(charts.correlation(stats["spearman" if method.startswith("Spearman") else "pearson"]))
    section_header("The two grades overlap", "This breaks the Naive Bayes independence assumption.")
    dep = stats["dependence"].set_index("group")
    metric_strip([(f"G1–G2 Spearman, {name.lower()}", f"{dep.loc[name, 'spearman']:.3f}",
                   f"{int(dep.loc[name, 'students'])} students") for name in dep.index])
    st.caption(f"Cramér’s V between the binned grades: {dep.loc['All students', 'binned_cramers_v']:.3f}.")
    section_header("Center and spread")
    st.dataframe(stats["summary"].round(3), width="stretch")
    with st.expander("Compare students who passed and failed"):
        st.dataframe(stats["by_outcome"].round(3), width="stretch")
    st.caption("Study time is an ordered code from 1 to 4, not a number of hours.")


def performance(bundle):
    page_header("How reliable is the model?",
                f"Results on {len(bundle['test_indices'])} students the model never trained on.")
    result = bundle["test_metrics"].iloc[0]
    metric_strip([
        ("Accuracy", f"{result['accuracy']:.3f}", "Overall decisions"),
        ("Fail recall", f"{result['fail_recall']:.3f}", "Failing students found"),
        ("ROC-AUC", f"{result['roc_auc']:.3f}", "Ranking quality"),
        ("Brier score", f"{result['brier_score']:.3f}", "Lower is better"),
    ])
    section_header("How uncertain are these?", "95% Wilson intervals. Fail recall rests on only 20 students.")
    plot(charts.interval_plot(bundle["intervals"]))
    st.write(calibration_finding(bundle))
    left, right = st.columns(2)
    with left:
        section_header("Calibration")
        plot(charts.reliability(bundle["test_y"], bundle["test_probability"], bundle["raw_test_probability"]))
    with right:
        section_header("ROC curve")
        plot(charts.roc(bundle["test_y"], bundle["test_probability"]))
    left, right = st.columns(2)
    with left:
        section_header("Confusion matrix")
        plot(charts.confusion(bundle["test_y"], bundle["test_probability"]))
    with right:
        section_header("Threshold trade-off")
        plot(charts.threshold_tradeoff(bundle["test_y"], bundle["test_probability"]))
    st.caption("The trade-off chart is for illustration. Choose a real threshold with educators on separate data, not this test set.")
    section_header("Model selection", "Five-fold cross-validation on training data only.")
    plot(charts.cv_folds(bundle["fold_metrics"]))
    with st.expander("All metric tables"):
        st.dataframe(bundle["comparison"].round(4), hide_index=True, width="stretch")
        st.dataframe(bundle["test_metrics"].round(4), hide_index=True, width="stretch")
        st.dataframe(bundle["intervals"].round(4), hide_index=True, width="stretch")
    section_header("Simpler baselines", "An extra check that goes beyond the paper.")
    st.dataframe(bundle["baselines"].round(3), hide_index=True, width="stretch")
    st.write(rule_finding(bundle))
    st.download_button("Download confidence intervals", bundle["intervals"].to_csv(index=False),
                       "confidence_intervals.csv", "text/csv")


def methodology(bundle):
    page_header("How the study was run",
                "See where the evidence comes from, how the test stays fair, and where the conclusions stop.")
    meta = bundle["metadata"]
    metric_strip([("Records", str(meta["rows"]), "UCI Portuguese course"), ("Passed", str(meta["pass_count"]), "G3 of 10 or more"),
                  ("Failed", str(meta["fail_count"]), "G3 below 10"), ("Split", "80 / 20", "Stratified, seed 42")])
    st.graphviz_chart(r'''digraph { rankdir=LR; node [shape=box, style="rounded,filled", fillcolor="#FFFFFF", color="#3447D4"];
      a [label="1. Inputs\nabsences, study time,\nG1, G2"]; b [label="2. Fixed intervals\n4 per input"];
      c [label="3. Categorical\nNaive Bayes\nLaplace smoothing"]; d [label="4. Bayes\nposterior"];
      e [label="5. Sigmoid\ncalibration"]; a -> b -> c -> d -> e; }''', use_container_width=True)
    section_header("Source and target")
    st.write(meta["source"])
    callout("Target definition", meta["target_definition"], "pass")
    callout("Dataset boundary", LIMITATION, "amber")
    section_header("Experimental protocol", "A leakage-resistant path from validated rows to held-out evidence.")
    st.markdown("""
1. Validate numeric inputs, remove exact duplicate source rows, and define pass/fail from final marks.
2. Reserve a stratified 20% test set; use the remaining 80% for training and exploration.
3. Convert inputs to fixed intervals and handle missing inputs inside each training fold.
4. Compare Naive Bayes with sigmoid-calibrated Naive Bayes using five-fold cross-validation.
5. Select by probability error (Brier score), fit on the training portion, then evaluate the held-out test set.
6. Display complementary pass/fail probabilities and allow interactive what-if exploration.
""")
    section_header("What the research can establish")
    st.write("The model uses Portuguese-language course records from two Portuguese secondary schools. "
             "G1 and G2 are grades from the first two periods; the final grade G3 defines the outcome. "
             "Absence timing is not established by the dataset, so results are retrospective and may include later attendance information.")
    section_header("Use and limitations")
    st.write("Predictions support learning and human review. They are not final academic judgments. "
             "Correlated factors challenge the Naive Bayes assumption; fixed intervals discard detail. "
             "A model trained on these schools needs local and future-cohort validation before institutional use. "
             "Gender is excluded as a predictor, but this does not guarantee fairness.")
    st.write("No names or student identifiers are used. The public app loads only the committed aggregate model artifact; "
             "it does not accept or store student datasets.")
    st.markdown("[UCI dataset and license](https://doi.org/10.24432/C5TG7T) · "
                "[Naive Bayes reference](https://scikit-learn.org/stable/modules/naive_bayes.html) · "
                "[Probability calibration](https://scikit-learn.org/stable/modules/calibration.html)")


def rule_finding(bundle):
    base = bundle["baselines"].set_index("model")
    rule, chosen = base.loc["Rule: pass if G2 >= 10"], base.loc["Selected Naive Bayes"]
    return (f"The G2 rule scores {rule.test_accuracy:.1%} accuracy and {rule.test_fail_recall:.1%} fail recall. "
            f"Naive Bayes scores {chosen.test_accuracy:.1%} and {chosen.test_fail_recall:.1%}. "
            "Naive Bayes adds probabilities and an explanation.")


def calibration_finding(bundle):
    """Describe the paired comparison without treating a point estimate as proof."""
    row = bundle["intervals"].set_index("metric").loc["brier_selected_minus_raw"]
    if bundle["model_name"] == "Naive Bayes":
        return "Raw Naive Bayes was selected by training cross-validation, so the selected-versus-raw comparison is identical (difference zero)."
    direction = "lower" if row.estimate < 0 else "higher" if row.estimate > 0 else "equal"
    conclusion = ("The interval includes zero, so this test sample does not establish a clear probability-error improvement."
                  if row.lower_95 <= 0 <= row.upper_95 else
                  "The interval lies below zero, supporting lower error for this fitted model on this test population."
                  if row.upper_95 < 0 else
                  "The interval lies above zero, indicating higher error on this test sample.")
    return (f"Selected Bayes has {direction} held-out Brier error than raw Bayes: difference "
            f"{row.estimate:+.4f}, 95% interval [{row.lower_95:+.4f}, {row.upper_95:+.4f}]. {conclusion}")


def research(bundle):
    page_header("Evidence for the research paper",
                "Follow the research question through the experiment, findings, uncertainty, and limitations.")
    callout("Research question",
            "How effectively can Naive Bayes estimate pass/fail probabilities from prior academic performance and study-related factors, and does calibration improve those estimates?",
            "accent")
    section_header("What is actually measured?", "The proposal factors are mapped to the variables the dataset really contains.")
    st.dataframe(pd.DataFrame({
        "Proposal factor": ["Attendance", "Study hours", "Previous marks", "Assignment performance"],
        "Available research measurement": ["Number of absences; no attendance percentage",
            "Ordered weekly study-time bands; no exact hours", "G1 and G2, each on a 0–20 scale",
            "Not recorded in the UCI dataset"],
    }), hide_index=True, width="stretch")
    st.write("This experiment evaluates only the available UCI measurements. Assignment scores, attendance percentages, "
             "and exact study hours were not studied and are not implied by these results.")
    section_header("Experiment at a glance", "The held-out test never participates in model selection.")
    st.graphviz_chart(r'''digraph {
      rankdir=LR;
      node [shape=box, style=rounded];
      data [label="Validate data\nDefine pass/fail"];
      train [label="80% training\nStatistics + nested CV"];
      select [label="Select by CV Brier\nFit on training only"];
      test [label="20% held-out test"];
      evaluate [label="Metrics + uncertainty\nCompare with baseline"];
      data -> train -> select -> evaluate;
      data -> test -> evaluate;
    }''')
    st.caption("The test set never chooses the model. Raw and calibrated Bayes use the same split; "
               "a training-prior baseline shows how a model with no student-specific inputs performs.")
    section_header("Findings from this experiment")
    assoc = bundle["statistics"]["spearman"]["pass"].drop("pass").dropna()
    if not assoc.empty:
        strongest = assoc.abs().idxmax()
        label = LABELS[FEATURES.index(strongest)]
        st.write(f"The strongest training-set rank association with pass/fail among the selected inputs "
                 f"is {label}: Spearman correlation {assoc[strongest]:+.3f}. "
                 "This is descriptive, not a causal effect or an independent significance test.")
    results = bundle["test_metrics"].set_index("model")
    selected = results.loc["Selected Bayes model"]
    baseline = results.loc["Training-prior baseline"]
    st.write(f"On {len(bundle['test_indices'])} held-out records, selected-model accuracy is "
             f"{selected.accuracy:.1%}, compared with {baseline.accuracy:.1%} for the training-prior baseline. "
             f"Brier scores are {selected.brier_score:.4f} and {baseline.brier_score:.4f}, respectively; lower is better.")
    st.write(calibration_finding(bundle))
    st.write(rule_finding(bundle))
    section_header("Association tests")
    plot(charts.effect_sizes(bundle["statistics"]["associations"]))
    section_header("Limits on the conclusion")
    st.write("These results describe one dataset and one split. They do not establish performance at another "
             "institution. Correlated inputs challenge the Bayes independence assumption; a probability "
             "estimate is not a guaranteed result. Future-cohort testing and local validation remain necessary.")
    callout("Retrospective evidence",
            "This demonstration uses the second-period grade. Absence timing is not established, so prospective early-warning accuracy is not proven.",
            "fail")
    section_header("Download evidence for your paper", "Export aggregate results, method notes, and chart-ready data.")
    st.write("Download model comparisons, fold results, descriptive statistics, correlations, conditional "
             "rates, confidence intervals and method notes for the active dataset. Use each chart's "
             "download control to save a PNG figure.")
    st.download_button("Download research evidence (ZIP)", evidence_archive(bundle),
                       "research_evidence.zip", "application/zip", key="evidence_zip")
    st.caption("The archive contains aggregate results only. It is supporting evidence, not a completed conference paper.")
    st.markdown(f"[Project code and instructions]({REPO_URL}) · "
                "[UCI source](https://doi.org/10.24432/C5TG7T) · "
                "[Wilson intervals (NIST)](https://www.itl.nist.gov/div898/handbook/prc/section2/prc241.htm) · "
                "[Bootstrap methodology (SciPy)](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.bootstrap.html)")


def main():
    sidebar_brand()
    page = st.sidebar.radio(
        "Page",
        ["Predict", "Understand the probability", "Explore the data", "Check model quality", "Read the method", "Research evidence"],
        key="page",
    )
    reset_scroll_when_page_changes(page)
    try:
        bundle = load_builtin()
    except (FileNotFoundError, ValueError) as exc:
        st.error(str(exc))
        st.stop()
    result = bundle["test_metrics"].iloc[0]
    sidebar_model_card(
        DATASET_NAME,
        bundle["metadata"]["rows"],
        result["accuracy"],
    )
    st.sidebar.caption(f"{bundle['model_name']} · Pass mark 10/20")
    {
        "Predict": prediction,
        "Understand the probability": explain_bayes,
        "Explore the data": statistics,
        "Check model quality": performance,
        "Read the method": methodology,
        "Research evidence": research,
    }[page](bundle)


if __name__ == "__main__":
    main()
