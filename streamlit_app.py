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
    page_header(
        "Will this student pass?",
        "Enter four study-related values to get a calibrated pass probability, its step-by-step Bayes evidence, and sensitivity analysis (RQ3).",
        eyebrow="Interactive Predictor · RQ3",
    )
    for feature in FEATURES:
        st.session_state.setdefault(
            feature,
            int(st.session_state.get("last_row", pd.DataFrame([DEFAULTS]))[feature].iloc[0]),
        )
    left, right = st.columns([1, 1.25], gap="large")
    values = {}
    with left:
        st.markdown('<div class="panel-label">Student Profile Inputs</div>', unsafe_allow_html=True)
        for feature, label in zip(FEATURES, LABELS):
            if feature == "studytime":
                values[feature] = st.select_slider(
                    label,
                    options=[1, 2, 3, 4],
                    format_func=lambda x: STUDY_BANDS[x],
                    key=feature,
                )
            else:
                values[feature] = st.slider(label, *BOUNDS[feature], key=feature)
        st.button("Load the paper’s worked example", on_click=load_paper_example, key="paper_example")
        st.caption("Table 1 example: absences=2, study time=2 (2–5h), G1=8, G2=8 → raw 11.5%, calibrated 26.6%.")
        with st.expander("Change the decision threshold"):
            threshold = st.slider("Probability needed for “Likely pass”", 0.05, 0.95, 0.50, 0.05, key="threshold")
            st.caption("This changes only the label, not the underlying probability.")
    row = pd.DataFrame([values])
    p = float(pass_probability(bundle["model"], row)[0])
    st.session_state["last_pass_probability"] = p
    st.session_state["last_row"] = row
    with right:
        probability_result(p, threshold)
        st.caption(f"Frequency reading: out of 100 students with this estimate, about {round(p * 100)} are expected to pass.")
        plot(charts.dot_grid(p))
        if abs(p - threshold) <= 0.1:
            callout("Close to the threshold", "A small model difference could change the predicted label.", "amber")

    section_header(
        "What pushes the estimate",
        "Raw Bayes log-odds evidence from each fixed interval before sigmoid calibration.",
    )
    plot(charts.evidence_bars(bayes_breakdown(bundle["raw_model"], row)))
    st.button("See the full calculation", on_click=open_probability_explanation)

    section_header(
        "What if something changed? (RQ3)",
        "Other inputs stay fixed. Shows model sensitivity to fixed intervals, not cause and effect.",
    )
    one, two = st.tabs(["Single factor sensitivity", "G1 × G2 probability surface"])
    with one:
        feature = st.selectbox(
            "Factor to explore",
            FEATURES,
            index=3,
            format_func=lambda f: LABELS[FEATURES.index(f)],
        )
        plot(charts.sensitivity(bundle["model"], row, feature, threshold))
    with two:
        plot(charts.grade_surface(bundle["model"], row))
        st.caption("The rectangular blocks come directly from the predeclared fixed grade intervals (<5, 5–10, 10–15, ≥15).")

    with st.expander("Limits and responsible use"):
        st.write(LIMITATION)
        st.write("Results describe a retrospective single-cohort demonstration. Use this to support human review, never as a verdict on a student.")

    result = {
        **values,
        "pass_probability": p,
        "fail_probability": 1 - p,
        "classification": classification(p, threshold),
        "threshold": threshold,
        "actual_pass_mark": bundle["metadata"]["pass_mark"],
    }
    st.download_button(
        "Download prediction CSV",
        pd.DataFrame([result]).to_csv(index=False),
        "prediction.csv",
        "text/csv",
    )


def explain_bayes(bundle):
    page_header(
        "How this probability was calculated",
        "Trace the exact step-by-step calculation from training-set priors to Laplace-smoothed likelihoods and sigmoid calibration (Section 3.2, Table 1).",
        eyebrow="Bayes Derivation · Table 1",
    )
    row = st.session_state.get("last_row", pd.DataFrame([DEFAULTS]))
    st.dataframe(row.rename(columns=dict(zip(FEATURES, LABELS))), hide_index=True, width="stretch")
    details = bayes_breakdown(bundle["raw_model"], row)
    final = float(pass_probability(bundle["model"], row)[0])
    metric_strip([
        ("Prior P(Pass)", f"{details['priors'][1]:.1%}", "Training class share (439/519)"),
        ("Raw Bayes", f"{details['posterior'][1]:.1%}", "After 4 interval likelihoods"),
        ("Calibrated", f"{final:.1%}", "Sigmoid-mapped (shown in Predict)"),
    ])
    left, right = st.columns([1.15, 1], gap="large")
    with left:
        section_header("Log-odds contribution", "How each factor moves odds away from or toward passing.")
        plot(charts.evidence_bars(details))
    with right:
        section_header("Prior → Raw → Calibrated", "Effect of the four inputs and post-hoc calibration.")
        plot(charts.probability_stages(float(details["priors"][1]), float(details["posterior"][1]), final))

    section_header("Exact formula & likelihood terms")
    st.latex(r"J(c) = \hat{P}(c)\prod_{j=1}^{4}\hat{P}(b_j \mid c), \qquad P(\text{Pass}\mid x)=\frac{J(\text{Pass})}{J(\text{Pass})+J(\text{Fail})}")
    st.dataframe(
        details["terms"].style.format({"P(interval | Fail)": "{:.4f}", "P(interval | Pass)": "{:.4f}"}),
        hide_index=True,
        width="stretch",
    )
    st.latex(r"\hat{P}(b_j\mid c)=\frac{n_{c,b_j}+1}{n_c+4}")
    jf, jp = details["joint"]
    st.code(
        f"Fail joint score J(Fail) = {jf:.8f}\n"
        f"Pass joint score J(Pass) = {jp:.8f}\n"
        f"Raw P(Pass | x) = {jp:.8f} / ({jp:.8f} + {jf:.8f}) = {details['posterior'][1]:.4%}\n"
        f"Calibrated P(Pass | x) = {final:.4%}"
    )
    callout(
        "Conditional independence note",
        "Naive Bayes treats G1 and G2 as independent pieces of evidence even though they are strongly correlated within classes. "
        "Sigmoid calibration is fitted inside training folds to correct overconfidence from double-counted grade evidence.",
        "amber",
    )


def statistics(bundle):
    stats = bundle["statistics"]
    page_header(
        "What the student data shows",
        f"Descriptive statistics, formal association tests, and conditional pass rates on the {len(bundle['train_indices'])} training records (RQ1, Tables 2–3, Figure 2).",
        eyebrow="Exploratory Analysis · RQ1",
    )

    section_header(
        "Which factors are linked to passing? (Table 3)",
        "Comparison of Cramér’s V (permutation chi-square on binned factors) and |rank-biserial r_rb| (Mann–Whitney U on raw values).",
    )
    tab_dual, tab_cramer, tab_table = st.tabs(["Dual effect sizes (Table 3)", "Cramér’s V only", "Full test values"])
    with tab_dual:
        plot(charts.dual_effect_sizes(stats["associations"]))
    with tab_cramer:
        plot(charts.effect_sizes(stats["associations"]))
    with tab_table:
        st.dataframe(
            stats["associations"].style.format({
                "chi_square": "{:.1f}",
                "cramers_v": "{:.3f}",
                "p_permutation": "{:.4f}",
                "p_mann_whitney": "{:.2g}",
                "rank_biserial": "{:.3f}",
            }),
            hide_index=True,
            width="stretch",
        )
        st.caption("Bonferroni level: 0.05 / 4 = 0.0125. 10,000 permutations, seed 42.")

    section_header(
        "Observed pass rates by interval (Paper Figure 2)",
        "Unadjusted training-set pass rates with 95% Wilson intervals. Small bins (n=4, n=7) have very wide intervals.",
    )
    tab_fig2, tab_any = st.tabs(["Paper Figure 2 (Absences & G2)", "Explore any factor"])
    with tab_fig2:
        plot(charts.paper_figure2(stats["conditional"]))
        st.caption("Note: The ≥20 absence bin (n=7) and G2 <5 bin (n=4) are too small for reliable inference.")
    with tab_any:
        feature = st.selectbox(
            "Student factor",
            FEATURES,
            key="stats_feature",
            index=3,
            format_func=lambda f: LABELS[FEATURES.index(f)],
        )
        left, right = st.columns(2, gap="large")
        with left:
            st.markdown("**Student counts by outcome**")
            plot(charts.outcome_counts(stats["conditional"], feature))
        with right:
            st.markdown("**Share who passed (95% Wilson intervals)**")
            plot(charts.pass_rates(stats["conditional"], feature))

    section_header(
        "Feature distributions by outcome (Table 2)",
        "Overlaid training-set histograms showing how strongly G1 and G2 separate passing and failing students.",
    )
    dist_feat = st.selectbox(
        "Distribution factor",
        FEATURES,
        index=3,
        key="dist_feature",
        format_func=lambda f: LABELS[FEATURES.index(f)],
    )
    train_x, train_y = load_training_subset(tuple(int(i) for i in bundle["train_indices"]))
    plot(charts.feature_distribution(train_x, train_y, dist_feat))

    section_header(
        "Correlation & G1–G2 dependence",
        "Strong G1–G2 correlation violates the conditional-independence assumption of Naive Bayes.",
    )
    left, right = st.columns(2, gap="large")
    with left:
        method = st.radio("Correlation method", ["Spearman (rank)", "Pearson (linear)"], horizontal=True)
        plot(charts.correlation(stats["spearman" if method.startswith("Spearman") else "pearson"]))
    with right:
        st.markdown("**G1 vs. G2 bubble scatter (training set)**")
        plot(charts.g1_g2_dependence(train_x, train_y))

    dep = stats["dependence"].set_index("group")
    metric_strip([
        (f"G1–G2 Spearman, {name.lower()}", f"{dep.loc[name, 'spearman']:.3f}", f"{int(dep.loc[name, 'students'])} students")
        for name in dep.index
    ])
    st.caption(f"Cramér’s V between the binned G1 and G2 grades: {dep.loc['All students', 'binned_cramers_v']:.3f}.")

    section_header("Center and spread (Table 2)")
    st.dataframe(stats["summary"].round(3), width="stretch")
    with st.expander("Compare students who passed and failed (by outcome)"):
        st.dataframe(stats["by_outcome"].round(3), width="stretch")
    st.caption("Study time is an ordered code from 1 to 4, not a number of hours.")


def performance(bundle):
    page_header(
        "How reliable is the model?",
        f"Cross-validated model selection (RQ2, Table 4) and held-out evaluation on {len(bundle['test_indices'])} unseen students with Wilson & bootstrap intervals (RQ4, Table 5).",
        eyebrow="Validation & Uncertainty · RQ2 & RQ4",
    )
    result = bundle["test_metrics"].iloc[0]
    metric_strip([
        ("Accuracy", f"{result['accuracy']:.3f}", "118 / 130 correct"),
        ("Fail recall", f"{result['fail_recall']:.3f}", "15 / 20 fails found"),
        ("ROC-AUC", f"{result['roc_auc']:.3f}", "Ranking quality"),
        ("Brier score", f"{result['brier_score']:.3f}", "Lower is better"),
    ])

    section_header("How uncertain are these? (Table 5)", "95% Wilson score intervals. Fail recall rests on only 20 test failures.")
    plot(charts.interval_plot(bundle["intervals"]))
    callout("Paired bootstrap calibration comparison", calibration_finding(bundle), "accent")

    tab_cal, tab_rank, tab_dist, tab_cut = st.tabs([
        "Calibration (Fig. 3)",
        "ROC (Fig. 4) & PR curves",
        "Confusion & probabilities",
        "Threshold trade-off",
    ])
    with tab_cal:
        plot(charts.reliability(bundle["test_y"], bundle["test_probability"], bundle["raw_test_probability"]))
        st.caption("Five quantile bins hold 22–31 students each, so curve deviation carries substantial sampling error.")
    with tab_rank:
        left, right = st.columns(2, gap="large")
        with left:
            st.markdown("**ROC curve (AUC = 0.951)**")
            plot(charts.roc(bundle["test_y"], bundle["test_probability"]))
        with right:
            st.markdown("**Precision–Recall curves (Pass & Fail)**")
            plot(charts.pr_curves(bundle["test_y"], bundle["test_probability"]))
    with tab_dist:
        left, right = st.columns(2, gap="large")
        with left:
            st.markdown("**Confusion matrix (threshold 0.50)**")
            plot(charts.confusion(bundle["test_y"], bundle["test_probability"]))
        with right:
            st.markdown("**Predicted probability distribution**")
            plot(charts.probability_histogram(bundle["test_y"], bundle["test_probability"]))
    with tab_cut:
        plot(charts.threshold_tradeoff(bundle["test_y"], bundle["test_probability"]))
        st.caption("For illustration only. Choose an operational threshold with educators on separate data, never this test set.")

    section_header("Model selection: five-fold cross-validation (Table 4)", "Fitted on training data only; lowest mean Brier score wins.")
    left, right = st.columns(2, gap="large")
    with left:
        st.markdown("**Brier score by fold**")
        plot(charts.cv_folds(bundle["fold_metrics"]))
    with right:
        st.markdown("**Log loss by fold**")
        plot(charts.cv_logloss_folds(bundle["fold_metrics"]))

    section_header("Baseline comparison", "Comparing the selected model against simpler rules, logistic regression, and early-warning inputs.")
    plot(charts.baseline_brier_chart(bundle["baselines"]))
    st.dataframe(bundle["baselines"].round(3), hide_index=True, width="stretch")
    st.write(rule_finding(bundle))

    with st.expander("All metric tables (CV, test, and intervals)"):
        st.dataframe(bundle["comparison"].round(4), hide_index=True, width="stretch")
        st.dataframe(bundle["test_metrics"].round(4), hide_index=True, width="stretch")
        st.dataframe(bundle["intervals"].round(4), hide_index=True, width="stretch")

    st.download_button(
        "Download confidence intervals",
        bundle["intervals"].to_csv(index=False),
        "confidence_intervals.csv",
        "text/csv",
    )


def methodology(bundle):
    page_header(
        "How the study was run",
        "Verified dataset contract, modelling pipeline (Figure 1), leakage safeguards, and limitations.",
        eyebrow="Methodology · Section 3",
    )
    paper_banner(TITLE, PAPER_AUTHORS, PAPER_AFFILIATION)
    meta = bundle["metadata"]
    metric_strip([
        ("Records", str(meta["rows"]), "UCI Portuguese course"),
        ("Passed", str(meta["pass_count"]), "G3 ≥ 10 (84.6%)"),
        ("Failed", str(meta["fail_count"]), "G3 < 10 (15.4%)"),
        ("Split", "80 / 20", "Stratified, seed 42"),
    ])
    section_header("Modelling pipeline (Paper Figure 1)")
    st.graphviz_chart(
        r'''digraph {
          rankdir=LR;
          bgcolor="transparent";
          node [shape=box, style="rounded,filled", fillcolor="#FFFFFF", color="#3447D4", fontname="Helvetica", fontsize=11, penwidth=1.4];
          edge [color="#566079", arrowsize=0.8];
          a [label="1. Inputs\nabsences, studytime,\nG1, G2"];
          b [label="2. Fixed intervals\n4 bins per factor"];
          c [label="3. Categorical NB\nP(bin | Pass), P(bin | Fail)\nLaplace smoothing"];
          d [label="4. Bayes posterior\nJ(Pass) / [J(Pass)+J(Fail)]"];
          e [label="5. Sigmoid calibration\n5 inner folds;\nselected by CV Brier"];
          a -> b -> c -> d -> e;
        }''',
        use_container_width=True,
    )
    section_header("Source and target definition")
    st.write(meta["source"])
    callout("Target definition", meta["target_definition"], "pass")
    callout("Dataset boundary", LIMITATION, "amber")

    section_header("Experimental protocol safeguards", "Three safeguards limit optimistic bias in small tabular studies (Section 3.5).")
    st.markdown("""
1. **In-fold fitting:** Every data-dependent step (imputer, calibration map, and variant selection) is fitted strictly inside the training folds.
2. **Predeclared selection rule:** Raw and sigmoid-calibrated Naive Bayes are compared by cross-validated Brier score (log loss tie-breaker) before test labels are consulted.
3. **No post-test refitting:** The saved artifact is trained on the 80% training portion alone so the reported test scores describe the deployed model.
""")
    section_header("Limitations & responsible use")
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
        eyebrow="Paper Evidence & Exports",
    )
    paper_banner(TITLE, PAPER_AUTHORS, PAPER_AFFILIATION)
    section_header("Research questions (RQ1–RQ4)")
    rq_cards(PAPER_RQS)

    section_header("Held-out summary table (Paper Table 5)")
    st.dataframe(bundle["intervals"].round(4), hide_index=True, width="stretch")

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

    section_header("Association effect sizes (RQ1)")
    plot(charts.dual_effect_sizes(bundle["statistics"]["associations"]))

    callout(
        "Retrospective evidence",
        "This demonstration uses the second-period grade G2 and undocumented absence timing. Prospective early-warning accuracy is not established.",
        "fail",
    )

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

    with st.expander("Paper references ([1]–[15])"):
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
