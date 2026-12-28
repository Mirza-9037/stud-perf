"""Interactive pass/fail probability dashboard aligned with the research paper."""
from __future__ import annotations

import io
import joblib
import pandas as pd
import streamlit as st
from src import charts
from src.config import (
    BOUNDS,
    DATA_PATH,
    DATASET_NAME,
    DEFAULTS,
    FEATURES,
    LABELS,
    LIMITATION,
    MODEL_PATH,
    PAPER_AFFILIATION,
    PAPER_AUTHORS,
    PAPER_EXAMPLE,
    PAPER_REFERENCES,
    PAPER_RQS,
    REPO_URL,
    STUDY_BANDS,
    TITLE,
)
from src.data import load_data
from src.modeling import bayes_breakdown, classification, pass_probability
from src.reporting import evidence_archive
from src.ui import (
    PLOT_CONFIG,
    callout,
    finding,
    flow,
    inject_predict_theme,
    inject_theme,
    metric_strip,
    page_header,
    paper_banner,
    probability_result,
    reset_scroll_when_page_changes,
    rq_cards,
    section_header,
    sidebar_brand,
    sidebar_model_card,
)

st.set_page_config(page_title="StudPerf · Probability Prediction", page_icon="🎓", layout="wide")
inject_theme()


def load_builtin():
    if not MODEL_PATH.exists():
        raise FileNotFoundError("Trained model missing. Run python train.py, then restart the app.")
    return load_model_bytes(MODEL_PATH.read_bytes())


@st.cache_resource
def load_model_bytes(payload: bytes):
    bundle = joblib.load(io.BytesIO(payload))
    if bundle.get("schema_version") != 4:
        raise ValueError("The saved model is out of date. Run python train.py.")
    return bundle


@st.cache_data
def load_training_subset(train_indices: tuple[int, ...]):
    """Load only the training slice from the verified UCI CSV for visual distributions."""
    frame, y, _ = load_data(DATA_PATH)
    ix = list(train_indices)
    return frame.iloc[ix].reset_index(drop=True), y.iloc[ix].reset_index(drop=True)


def open_probability_explanation():
    """Move the keyed navigation widget before Streamlit renders the next run."""
    st.session_state["page"] = "Understand the probability"


def plot(fig):
    st.plotly_chart(fig, config=PLOT_CONFIG)


def load_paper_example():
    for feature, value in PAPER_EXAMPLE.items():
        st.session_state[feature] = value


def prediction(bundle):
    inject_predict_theme()
    page_header("Will this student pass?", "Set four study-related values. The result updates as you go.")
    for feature in FEATURES:
        st.session_state.setdefault(
            feature,
            int(st.session_state.get("last_row", pd.DataFrame([DEFAULTS]))[feature].iloc[0]),
        )
    values = {}
    with st.container(key="predict_top"):
        left, right = st.columns([1, 1.15], gap="large")
    with left:
        for feature, label in zip(FEATURES, LABELS):
            if feature == "studytime":
                values[feature] = st.select_slider(label, options=[1, 2, 3, 4],
                                                   format_func=lambda x: STUDY_BANDS[x], key=feature)
            else:
                values[feature] = st.slider(label, *BOUNDS[feature], key=feature)
        st.button("Load the paper’s worked example", on_click=load_paper_example, key="paper_example", width="stretch")
    with right:
        result_slot = st.container()
        with st.expander("Change the decision threshold"):
            threshold = st.slider("Probability needed for “Likely pass”", 0.05, 0.95, 0.50, 0.05, key="threshold")
            st.caption("This changes only the label, not the underlying probability.")
    row = pd.DataFrame([values])
    p = float(pass_probability(bundle["model"], row)[0])
    st.session_state["last_pass_probability"] = p
    st.session_state["last_row"] = row
    details = bayes_breakdown(bundle["raw_model"], row)
    with result_slot:
        probability_result(p, threshold, float(details["priors"][1]))
        if abs(p - threshold) <= 0.1:
            callout("Close to the threshold", "A small model difference could change the predicted label.", "fail")
        st.caption("A model estimate from past UCI data, not a guaranteed outcome.")
    with left:
        with st.expander("Show as 100 students"):
            plot(charts.dot_grid(p))

    section_header("What affects this result",
                   "Evidence from each input in raw Bayes log-odds, before sigmoid calibration.")
    plot(charts.evidence_bars(details, charts.CHARCOAL, charts.RED))
    st.button("See the full calculation", on_click=open_probability_explanation)

    section_header("What if something changed?",
                   "Other inputs stay fixed. This is model sensitivity (RQ3), not cause and effect.")
    one, two = st.tabs(["One input", "Both grades"])
    with one:
        feature = st.selectbox("Input to vary", FEATURES, index=3,
                               format_func=lambda f: LABELS[FEATURES.index(f)])
        plot(charts.sensitivity(bundle["model"], row, feature, threshold))
        st.markdown(
            f"""
            <div class="chart-legend" role="group" aria-label="Chart legend">
                <span class="chart-legend__item">
                    <span class="chart-legend__dot" aria-hidden="true"></span>
                    This student
                </span>
                <span class="chart-legend__item">
                    <span class="chart-legend__line" aria-hidden="true"></span>
                    Threshold: {threshold:.0%}
                </span>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with two:
        plot(charts.grade_surface(bundle["model"], row))
        st.caption("Colour shows the pass probability. The white dot is this student. "
                   "The blocks come from the fixed grade intervals.")

    with st.expander("Limits and responsible use"):
        st.write(LIMITATION)
        st.write("Results describe a retrospective single-cohort demonstration. "
                 "Use this to support human review, never as a verdict on a student.")

    result = {**values, "pass_probability": p, "fail_probability": 1 - p,
              "classification": classification(p, threshold), "threshold": threshold,
              "actual_pass_mark": bundle["metadata"]["pass_mark"]}
    st.download_button("Download prediction CSV", pd.DataFrame([result]).to_csv(index=False),
                       "prediction.csv", "text/csv")


def explain_bayes(bundle):
    page_header("How this probability was calculated",
                "Four steps turn the student’s values into the number shown on Predict.",
                "Paper section 3.2, Table 1")
    row = st.session_state.get("last_row", pd.DataFrame([DEFAULTS]))
    details = bayes_breakdown(bundle["raw_model"], row)
    final = float(pass_probability(bundle["model"], row)[0])
    prior, raw = float(details["priors"][1]), float(details["posterior"][1])
    counts = bundle["raw_model"].named_steps["bayes"].class_count_
    finding("Follow the four steps below to see how this student’s values become a pass probability.")
    st.dataframe(row.rename(columns=dict(zip(FEATURES, LABELS))), hide_index=True, width="stretch")

    section_header("Step 1. Starting odds", "The share of training students who passed, before any input is used.")
    metric_strip([("Prior P(Pass)", f"{prior:.1%}", f"{counts[1]:.0f} of {counts.sum():.0f} training students")])

    section_header("Step 2. Evidence and Bayes calculation",
                   "How common this student’s interval is among passing and failing students.")
    chart_tab, table_tab = st.tabs(["Chart", "Likelihood table"])
    with chart_tab:
        plot(charts.evidence_bars(details))
    with table_tab:
        st.dataframe(details["terms"].style.format({"P(interval | Fail)": "{:.4f}", "P(interval | Pass)": "{:.4f}"}),
                     hide_index=True, width="stretch")
        st.latex(r"\hat{P}(b_j\mid c)=\frac{n_{c,b_j}+1}{n_c+4}")
        st.caption("Laplace smoothing adds 1 to each count, so no interval has zero probability.")
    st.latex(r"J(c) = \hat{P}(c)\prod_{j=1}^{4}\hat{P}(b_j \mid c)")
    jf, jp = details["joint"]
    st.code(f"J(Fail) = {jf:.8f}\nJ(Pass) = {jp:.8f}", language=None)

    section_header("Step 3. Raw Bayes probability", "Bayes’ theorem turns the two joint scores into a probability.")
    st.latex(r"P(\text{Pass}\mid x)=\frac{J(\text{Pass})}{J(\text{Pass})+J(\text{Fail})}")
    metric_strip([("Raw Bayes", f"{raw:.1%}", "After the four inputs, before calibration")])
    st.code(f"Raw P(Pass | x) = {details['posterior'][1]:.4%}", language=None)

    section_header("Step 4. Calibrate", "A sigmoid curve fitted inside training folds adjusts the raw value.")
    metric_strip([("Calibrated", f"{final:.1%}", "Shown on Predict")])
    st.code(f"Calibrated P(Pass | x) = {final:.4%}", language=None)
    plot(charts.probability_stages(prior, raw, final))
    callout("Conditional independence note",
            "Naive Bayes treats G1 and G2 as independent pieces of evidence even though they are strongly "
            "correlated within classes. Sigmoid calibration is fitted inside training folds to correct "
            "overconfidence from double-counted grade evidence.", "muted")


def statistics(bundle):
    stats = bundle["statistics"]
    page_header("What the student data shows",
                f"Patterns in the {len(bundle['train_indices'])} training records. None of them shows cause and effect.",
                "RQ1, paper Tables 2–3 and Figure 2")
    links = stats["associations"].set_index("feature")
    finding(f"Period grades are linked to passing far more strongly (Cramér’s V {links.loc['G2', 'cramers_v']:.2f}) "
            f"than study time ({links.loc['studytime', 'cramers_v']:.2f}) or absences "
            f"({links.loc['absences', 'cramers_v']:.2f}).")
    t_links, t_rates, t_dist, t_overlap, t_tables = st.tabs(
        ["Factor links", "Pass rates", "Distributions", "Grade overlap", "Summary tables"])

    with t_links:
        section_header("Which factors are linked to passing?",
                       "Effect sizes from 0 (no link) to 1 (complete separation). Table 3.")
        view = st.radio("Measure", ["Both effect sizes", "Cramér’s V only"], horizontal=True)
        plot(charts.dual_effect_sizes(stats["associations"]) if view.startswith("Both")
             else charts.effect_sizes(stats["associations"]))
        with st.expander("Test values and how to read them"):
            st.write("Cramér’s V comes from a permutation chi-square test on the binned values. "
                     "Rank-biserial correlation comes from a Mann–Whitney U test on the raw values.")
            table = stats["associations"].rename(columns={
                "feature": "Factor", "chi_square": "Chi-square", "cramers_v": "Cramér’s V",
                "p_permutation": "Permutation p", "p_mann_whitney": "Mann–Whitney p",
                "rank_biserial": "Rank-biserial"})
            st.dataframe(table.style.format({"Chi-square": "{:.1f}", "Cramér’s V": "{:.3f}",
                                             "Permutation p": "{:.4f}", "Mann–Whitney p": "{:.2g}",
                                             "Rank-biserial": "{:.3f}"}), hide_index=True, width="stretch")
            st.caption("Bonferroni level: 0.05 / 4 = 0.0125. 10,000 permutations, seed 42.")

    with t_rates:
        section_header("How often did students pass?", "Training-set pass rates with 95% Wilson intervals.")
        mode = st.radio("View", ["Paper Figure 2", "Any factor"], horizontal=True)
        if mode == "Paper Figure 2":
            plot(charts.paper_figure2(stats["conditional"]))
        else:
            feature = st.selectbox("Student factor", FEATURES, key="stats_feature", index=3,
                                   format_func=lambda f: LABELS[FEATURES.index(f)])
            left, right = st.columns(2, gap="large")
            with left:
                st.markdown("**Student counts by outcome**")
                plot(charts.outcome_counts(stats["conditional"], feature))
            with right:
                st.markdown("**Share who passed**")
                plot(charts.pass_rates(stats["conditional"], feature))
        st.caption("Groups with only a few students (see n) are too small for reliable inference.")

    train_x = train_y = None
    data_problem = ("The data file data/raw/student-por.csv is missing or damaged. "
                    "Restore it from the repository to see this chart.")
    if DATA_PATH.exists():
        try:
            train_x, train_y = load_training_subset(tuple(int(i) for i in bundle["train_indices"]))
        except Exception:
            pass
    with t_dist:
        section_header("How are passing and failing students spread?", "Overlaid training-set histograms. Table 2.")
        dist_feat = st.selectbox("Distribution factor", FEATURES, index=3, key="dist_feature",
                                 format_func=lambda f: LABELS[FEATURES.index(f)])
        if train_x is None:
            st.error(data_problem)
        else:
            plot(charts.feature_distribution(train_x, train_y, dist_feat))

    with t_overlap:
        section_header("The two grades move together",
                       "This breaks the conditional-independence assumption of Naive Bayes.")
        dep = stats["dependence"].set_index("group")
        metric_strip([(f"G1–G2 Spearman, {name.lower()}", f"{dep.loc[name, 'spearman']:.3f}",
                       f"{int(dep.loc[name, 'students'])} students") for name in dep.index])
        st.caption(f"Cramér’s V between the binned grades: {dep.loc['All students', 'binned_cramers_v']:.3f}.")
        left, right = st.columns(2, gap="large")
        with left:
            method = st.radio("Correlation method", ["Spearman (rank)", "Pearson (linear)"], horizontal=True)
            plot(charts.correlation(stats["spearman" if method.startswith("Spearman") else "pearson"]))
        with right:
            st.markdown("**G1 against G2, training set**")
            if train_x is None:
                st.error(data_problem)
            else:
                plot(charts.g1_g2_dependence(train_x, train_y))

    with t_tables:
        section_header("Center and spread", "Table 2.")
        st.dataframe(stats["summary"].round(3).rename(columns=str.capitalize), width="stretch")
        with st.expander("Compare students who passed and failed"):
            st.dataframe(stats["by_outcome"].round(3), width="stretch")
        st.caption("Study time is an ordered code from 1 to 4, not a number of hours.")


def performance(bundle):
    result = bundle["test_metrics"].iloc[0]
    truth = bundle["test_y"]
    predicted = (bundle["test_probability"] >= 0.5).astype(int)
    fails = int((truth == 0).sum())
    found = int(((predicted == 0) & (truth == 0)).sum())
    correct = int((predicted == truth).sum())
    page_header("How reliable is the model?", f"Tested on {len(truth)} students the model never saw.",
                "RQ2 and RQ4, paper Tables 4–5")
    finding(f"The model judged {correct} of {len(truth)} students correctly and found {found} of the "
            f"{fails} who failed. With so few failing students, that second figure is uncertain.")
    metric_strip([
        ("Accuracy", f"{result['accuracy']:.3f}", "Share of correct decisions"),
        ("Fail recall", f"{result['fail_recall']:.3f}", "Share of failing students found"),
        ("ROC-AUC", f"{result['roc_auc']:.3f}", "Ranking quality, 1 is perfect"),
        ("Brier score", f"{result['brier_score']:.3f}", "Probability error, lower is better"),
    ])
    t_test, t_prob, t_cut, t_cv, t_base = st.tabs(
        ["Test results", "Probability quality", "Ranking and threshold", "Model selection", "Baselines"])

    with t_test:
        section_header("How uncertain are these?", "95% Wilson score intervals. Table 5.")
        plot(charts.interval_plot(bundle["intervals"]))
        left, right = st.columns(2, gap="large")
        with left:
            st.markdown("**Right and wrong decisions (threshold 0.50)**")
            plot(charts.confusion(truth, bundle["test_probability"]))
        with right:
            st.markdown("**Predicted probabilities by actual outcome**")
            plot(charts.probability_histogram(truth, bundle["test_probability"]))

    with t_prob:
        section_header("Do the probabilities match reality?",
                       "Points near the dashed line mean the stated chance matched what happened. Figure 3.")
        plot(charts.reliability(truth, bundle["test_probability"], bundle["raw_test_probability"]))
        st.caption(f"Five quantile bins over {len(truth)} students, so the curve carries large sampling error.")
        callout("Paired bootstrap calibration comparison", calibration_finding(bundle), "accent")

    with t_cut:
        section_header("How well does it rank students?", "Figure 4.")
        left, right = st.columns(2, gap="large")
        with left:
            st.markdown(f"**ROC curve (AUC = {result['roc_auc']:.3f})**")
            plot(charts.roc(truth, bundle["test_probability"]))
        with right:
            st.markdown("**Precision–recall curves**")
            plot(charts.pr_curves(truth, bundle["test_probability"]))
        section_header("What changes if the threshold moves?")
        plot(charts.threshold_tradeoff(truth, bundle["test_probability"]))
        st.caption("For illustration only. Choose an operational threshold with educators on separate data, "
                   "never this test set.")

    with t_cv:
        section_header("Five-fold cross-validation", "Training data only. Lowest mean Brier score wins. Table 4.")
        left, right = st.columns(2, gap="large")
        with left:
            st.markdown("**Brier score by fold**")
            plot(charts.cv_folds(bundle["fold_metrics"]))
        with right:
            st.markdown("**Log loss by fold**")
            plot(charts.cv_logloss_folds(bundle["fold_metrics"]))
        with st.expander("All metric tables (cross-validation, test and intervals)"):
            st.dataframe(bundle["comparison"].round(4), hide_index=True, width="stretch")
            st.dataframe(bundle["test_metrics"].round(4), hide_index=True, width="stretch")
            st.dataframe(bundle["intervals"].round(4), hide_index=True, width="stretch")

    with t_base:
        section_header("Is a simpler method as good?",
                       "Simple rules, logistic regression and early-warning inputs, on the same students.")
        st.write(rule_finding(bundle))
        plot(charts.baseline_brier_chart(bundle["baselines"]))
        names = {"model": "Model", "inputs": "Inputs", "test_accuracy": "Accuracy",
                 "test_fail_recall": "Fail recall", "test_brier_score": "Brier", "test_brier": "Brier"}
        table = bundle["baselines"].round(3).rename(columns=names)
        st.dataframe(table[[c for c in dict.fromkeys(names.values()) if c in table]],
                     hide_index=True, width="stretch")
        with st.expander("All baseline columns"):
            st.dataframe(bundle["baselines"].round(3), hide_index=True, width="stretch")

    st.download_button("Download confidence intervals", bundle["intervals"].to_csv(index=False),
                       "confidence_intervals.csv", "text/csv")


def methodology(bundle):
    page_header("How the study was run", "The data, the modelling steps, the safeguards and the limits.",
                "Paper section 3")
    paper_banner(TITLE, PAPER_AUTHORS, PAPER_AFFILIATION)
    meta = bundle["metadata"]
    metric_strip([
        ("Records", str(meta["rows"]), "UCI Portuguese course"),
        ("Passed", str(meta["pass_count"]), f"G3 ≥ {meta['pass_mark']} ({meta['pass_count'] / meta['rows']:.1%})"),
        ("Failed", str(meta["fail_count"]), f"G3 < {meta['pass_mark']} ({meta['fail_count'] / meta['rows']:.1%})"),
        ("Split", split_label(bundle), "Stratified, seed 42"),
    ])
    t_pipe, t_data, t_safe, t_limit = st.tabs(["Pipeline", "Data and target", "Safeguards", "Limitations"])
    with t_pipe:
        section_header("From inputs to probability", "Paper Figure 1.")
        flow([("Inputs", "Absences, study time, G1, G2"), ("Fixed intervals", "4 bins per factor"),
              ("Categorical Naive Bayes", "P(bin | Pass) and P(bin | Fail), Laplace smoothing"),
              ("Bayes posterior", "J(Pass) / [J(Pass) + J(Fail)]"),
              ("Sigmoid calibration", "5 inner folds, selected by CV Brier score")])
    with t_data:
        section_header("Source and target definition")
        st.write(meta["source"])
        callout("Target definition", meta["target_definition"], "pass")
        callout("Dataset boundary", LIMITATION, "muted")
    with t_safe:
        section_header("Experimental protocol safeguards",
                       "Three safeguards limit optimistic bias in small tabular studies (section 3.5).")
        st.markdown("""
1. **In-fold fitting:** Every data-dependent step (imputer, calibration map, and variant selection) is fitted strictly inside the training folds.
2. **Predeclared selection rule:** Raw and sigmoid-calibrated Naive Bayes are compared by cross-validated Brier score (log loss tie-breaker) before test labels are consulted.
3. **No post-test refitting:** The saved artifact is trained on the 80% training portion alone so the reported test scores describe the deployed model.
""")
    with t_limit:
        section_header("Limitations and responsible use")
        st.write(
            "The dataset is small, historical, and drawn from two Portuguese secondary schools. "
            "It uses G1 and G2 period grades, so it gives a late-course retrospective estimate rather than a validated early-warning system. "
            "Absence timing relative to G2 is undocumented. Gender is excluded as a predictor, but proxy effects cannot be ruled out without a fairness audit. "
            "Results cannot be transferred to other institutions, including those in Pakistan, without local validation."
        )
    st.markdown(
        "[UCI dataset and license](https://doi.org/10.24432/C5TG7T) · "
        "[Naive Bayes reference](https://scikit-learn.org/stable/modules/naive_bayes.html) · "
        "[Probability calibration](https://scikit-learn.org/stable/modules/calibration.html)"
    )


def split_label(bundle):
    train, test = len(bundle["train_indices"]), len(bundle["test_indices"])
    return f"{train / (train + test):.0%} / {test / (train + test):.0%}"


def rule_finding(bundle):
    base = bundle["baselines"].set_index("model")
    rule, chosen = base.loc["Rule: pass if G2 >= 10"], base.loc["Selected Naive Bayes"]
    return (
        f"The simple rule (pass if G2 ≥ 10) scores {rule.test_accuracy:.1%} accuracy and {rule.test_fail_recall:.1%} fail recall. "
        f"Selected Naive Bayes scores {chosen.test_accuracy:.1%} and {chosen.test_fail_recall:.1%}, adding calibrated probabilities and step-by-step explanations."
    )


def calibration_finding(bundle):
    row = bundle["intervals"].set_index("metric").loc["brier_selected_minus_raw"]
    if bundle["model_name"] == "Naive Bayes":
        return "Raw Naive Bayes was selected by training cross-validation, so the selected-versus-raw comparison is identical (difference zero)."
    direction = "lower" if row.estimate < 0 else "higher" if row.estimate > 0 else "equal"
    conclusion = (
        "The 95% interval includes zero, so this test sample does not establish a statistically clear probability-error improvement over raw Bayes."
        if row.lower_95 <= 0 <= row.upper_95
        else "The interval lies below zero, supporting lower error on this test population."
        if row.upper_95 < 0
        else "The interval lies above zero, indicating higher error on this test sample."
    )
    return (
        f"Selected Bayes has {direction} held-out Brier error than raw Bayes: difference "
        f"{row.estimate:+.4f}, 95% paired bootstrap interval [{row.lower_95:+.4f}, {row.upper_95:+.4f}]. {conclusion}"
    )


def research(bundle):
    page_header(
        "Evidence for the research paper",
        "Complete alignment between the four research questions (RQ1–RQ4), empirical findings, citations, and downloadable aggregate artifacts.",
        "Paper evidence and exports",
    )
    paper_banner(TITLE, PAPER_AUTHORS, PAPER_AFFILIATION)
    callout("Retrospective evidence",
            "This demonstration uses the second-period grade G2 and undocumented absence timing. "
            "Prospective early-warning accuracy is not established.", "fail")
    t_rq, t_res, t_var, t_down, t_ref = st.tabs(
        ["Research questions", "Key results", "Variables", "Downloads", "References"])
    with t_rq:
        section_header("Research questions (RQ1–RQ4)")
        rq_cards(PAPER_RQS)

    with t_res:
        section_header("Held-out results", "Paper Table 5.")
        table = bundle["intervals"].round(4).copy()
        table["metric"] = table["metric"].str.replace("_", " ").str.capitalize()
        table.columns = [c.replace("_", " ").capitalize() for c in table.columns]
        st.dataframe(table, hide_index=True, width="stretch")
        section_header("Association effect sizes (RQ1)")
        plot(charts.dual_effect_sizes(bundle["statistics"]["associations"]))
    with t_var:
        section_header("What is actually measured?", "Proposal factors mapped transparently to the available UCI variables.")
        st.dataframe(
            pd.DataFrame({
                "Proposal factor": ["Attendance", "Study hours", "Previous marks", "Assignment performance"],
                "Available research measurement": [
                    "Number of absences; no attendance percentage",
                    "Ordered weekly study-time bands; no exact hours",
                    "G1 and G2, each on a 0–20 scale",
                    "Not recorded in the UCI dataset",
                ],
            }),
            hide_index=True,
            width="stretch",
        )
    with t_down:
        section_header("Download evidence for your paper")
        st.write(
            "Export aggregate model comparisons, fold results, descriptive statistics, correlations, conditional pass rates, "
            "confidence intervals, and method metadata. Use each chart’s hover toolbar to save high-resolution PNG figures."
        )
        st.download_button(
            "Download research evidence (ZIP)",
            evidence_archive(bundle),
            "research_evidence.zip",
            "application/zip",
            key="evidence_zip",
        )
        st.caption("Contains aggregate results only — no individual student rows.")
    with t_ref:
        section_header("Paper references ([1]–[15])")
        for num, cite in PAPER_REFERENCES:
            st.markdown(f"**{num}** {cite}")

    st.markdown(
        f"[Project code and instructions]({REPO_URL}) · "
        "[UCI source](https://doi.org/10.24432/C5TG7T) · "
        "[Wilson intervals (NIST)](https://www.itl.nist.gov/div898/handbook/prc/section2/prc241.htm) · "
        "[Bootstrap methodology (SciPy)](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.bootstrap.html)"
    )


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
    except Exception:
        st.error("The saved model could not be read. Restore models/model_bundle.joblib from the repository.")
        st.stop()
    result = bundle["test_metrics"].iloc[0]
    sidebar_model_card(
        DATASET_NAME,
        bundle["metadata"]["rows"],
        result["accuracy"],
        split_label(bundle),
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
