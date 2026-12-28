"""Behavioral tests for Bayes, data contracts, evaluation and dashboard flows."""
from __future__ import annotations

import io
import json
import zipfile
import copy
import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import brier_score_loss
from streamlit.testing.v1 import AppTest
from src.config import DATA_PATH, FEATURES, MODEL_PATH, PAPER_EXAMPLE, ROOT
from src.data import load_data, validate_data
from src.evaluation import split_indices
from src.modeling import bayes_breakdown, classification, pass_probability, what_if
from src.reporting import statistical_analysis, evidence_archive
from src.uncertainty import wilson_interval, performance_intervals


@pytest.fixture(scope="module")
def data():
    return load_data()


@pytest.fixture(scope="module")
def bundle():
    return joblib.load(MODEL_PATH)


def test_real_dataset_target_and_no_relabeling(data):
    frame, y, meta = data
    assert len(frame) == 649
    assert meta["pass_count"] == 549 and meta["fail_count"] == 100
    assert meta["course"] == "Portuguese language"
    np.testing.assert_array_equal(y, frame.G3.ge(10).astype(int))
    assert set(frame) == {"absences", "studytime", "G1", "G2", "G3"}
    assert "assignment_score" not in frame


def test_single_research_dataset_and_model_quality():
    frame, y, meta = load_data(DATA_PATH)
    bundle = joblib.load(MODEL_PATH)
    assert len(frame) == 649
    assert meta["pass_count"] == 549 and meta["fail_count"] == 100
    assert bundle["test_metrics"].iloc[0].accuracy > .90
    assert bundle["test_metrics"].iloc[0].brier_score < .08
    assert set(bundle["train_indices"]).isdisjoint(bundle["test_indices"])


def test_split_is_disjoint_stratified_reproducible(data, bundle):
    _, y, _ = data
    train, test = split_indices(y)
    assert set(train).isdisjoint(test)
    np.testing.assert_array_equal(train, bundle["train_indices"])
    np.testing.assert_array_equal(test, bundle["test_indices"])
    assert abs(y.iloc[train].mean() - y.iloc[test].mean()) < .01


def test_bayes_formula_matches_raw_model_and_smoothing(data, bundle):
    frame = data[0]
    for i in [0, 17, 150, 394]:
        explanation = bayes_breakdown(bundle["raw_model"], frame.iloc[[i]])
        expected = bundle["raw_model"].predict_proba(frame.iloc[[i]])[0]
        np.testing.assert_allclose(explanation["posterior"], expected, atol=1e-12)
        np.testing.assert_allclose(explanation["posterior"].sum(), 1)
        assert (explanation["terms"].iloc[:, 2:].to_numpy() > 0).all()
    nb = bundle["raw_model"].named_steps["bayes"]
    for counts, logp in zip(nb.category_count_, nb.feature_log_prob_):
        np.testing.assert_allclose(np.exp(logp), (counts + 1) / (nb.class_count_[:, None] + 4))


def test_model_never_uses_final_marks_or_gender(data, bundle):
    frame = data[0].iloc[:20].copy()
    before = pass_probability(bundle["model"], frame)
    frame["G3"] = 0
    frame["Gender"] = 999
    np.testing.assert_allclose(before, pass_probability(bundle["model"], frame))
    assert list(bundle["raw_model"].named_steps["bins"].feature_names_in_) == FEATURES
    nb = bundle["raw_model"].named_steps["bayes"]
    assert nb.class_count_.sum() == len(bundle["train_indices"])


def test_metrics_and_cv_selection(bundle):
    comparison = bundle["comparison"]
    assert bundle["model_name"] == comparison.sort_values(["cv_brier_mean", "cv_log_loss"]).iloc[0]["model"]
    assert len(bundle["fold_metrics"]) == 10
    actual = brier_score_loss(bundle["test_y"], bundle["test_probability"])
    assert actual == pytest.approx(bundle["test_metrics"].iloc[0]["brier_score"])
    assert np.isfinite(bundle["test_metrics"].iloc[:, 1:].to_numpy()).all()


def test_boundaries_and_what_if(data, bundle):
    assert classification(.5) == "Likely pass"
    assert classification(.49) == "Likely fail"
    assert classification(.6, .7) == "Likely fail"
    row = data[0].iloc[[0]].copy()
    curve = what_if(bundle["model"], row, "G2")
    assert curve.iloc[:, 1].nunique() > 1
    assert curve.iloc[:, 1].between(0, 1).all()
    row["G1"] = 30
    with pytest.raises(ValueError, match="between"):
        pass_probability(bundle["model"], row)


def test_statistics_use_training_records_and_correct_denominators(data, bundle):
    frame, y, _ = data
    ix = bundle["train_indices"]
    stats = statistical_analysis(frame.iloc[ix], y.iloc[ix])
    assert stats["summary"].loc["G1", "mean"] == pytest.approx(frame.iloc[ix].G1.mean())
    assert stats["summary"].loc["G1", "std"] == pytest.approx(frame.iloc[ix].G1.std(ddof=1))
    for feature, groups in stats["conditional"].groupby("feature"):
        assert groups.students.sum() == len(ix)
        occupied = groups[groups.students > 0]
        np.testing.assert_allclose(occupied.observed_pass_rate, occupied.passes / occupied.students)


def test_dashboard_pages_inputs_and_threshold():
    app = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=30).run()
    assert not app.exception
    original = app.session_state["last_pass_probability"]
    app.slider(key="G2").set_value(0).run()
    assert not app.exception
    changed = app.session_state["last_pass_probability"]
    assert original != changed
    app.slider(key="threshold").set_value(.8).run()
    assert app.session_state["last_pass_probability"] == changed
    for page in ["Understand the probability", "Explore the data", "Check model quality", "Read the method", "Research evidence", "Predict"]:
        app.sidebar.radio[0].set_value(page).run()
        assert not app.exception, page
    assert len(app.sidebar.radio) == 1


def test_research_artifacts_current(bundle):
    for name in ["summary.csv", "conditional.csv", "spearman.csv", "pearson.csv",
                 "test_metrics.csv", "model_comparison.csv", "baselines.csv", "research_report.md"]:
        assert (ROOT / "reports" / name).exists()
    text = (ROOT / "reports" / "research_report.md").read_text(encoding="utf-8")
    assert "Pass = G3 >= 10" in text
    assert bundle["schema_version"] == 4


def test_wilson_intervals_boundaries_and_known_value():
    low, high = wilson_interval(50, 100)
    assert low == pytest.approx(.40383153)
    assert high == pytest.approx(.59616847)
    assert wilson_interval(0, 10)[0] == pytest.approx(0)
    assert wilson_interval(10, 10)[1] == pytest.approx(1)
    assert wilson_interval(0, 10)[1] > 0
    assert np.isnan(wilson_interval(0, 0)).all()
    with pytest.raises(ValueError):
        wilson_interval(11, 10)


def test_paired_intervals_reproducibility_and_identical_predictions(bundle):
    y, p = bundle['test_y'], bundle['test_probability']
    one = performance_intervals(y, p, p, resamples=200)
    pd.testing.assert_frame_equal(one, performance_intervals(y, p, p, resamples=200))
    paired = one.set_index('metric').loc['brier_selected_minus_raw']
    assert paired.estimate == paired.lower_95 == paired.upper_95 == 0
    assert one.set_index('metric').loc['brier_score', 'estimate'] == pytest.approx(brier_score_loss(y, p))
    assert one.set_index('metric').loc['fail_recall', 'n'] == (y == 0).sum()
    with pytest.raises(ValueError):
        performance_intervals([0, 0], [.1, .2], [.1, .2])


def test_paired_brier_direction_and_conditional_intervals(bundle):
    y = np.array([0, 1] * 20)
    table = performance_intervals(y, y, 1-y, resamples=100).set_index('metric')
    assert table.loc['brier_selected_minus_raw', 'upper_95'] == -1
    rows = bundle['statistics']['conditional']
    occupied = rows[rows.students > 0]
    assert (occupied.lower_95 <= occupied.observed_pass_rate + 1e-14).all()
    assert (occupied.upper_95 >= occupied.observed_pass_rate - 1e-14).all()
    assert rows[rows.students == 0][['lower_95', 'upper_95']].isna().all().all()


def test_evidence_export_has_no_student_rows(bundle):
    with zipfile.ZipFile(io.BytesIO(evidence_archive(bundle))) as archive:
        assert {'confidence_intervals.csv', 'baselines.csv'} <= set(archive.namelist())
        assert not any('model_bundle' in name or 'raw' in name for name in archive.namelist())
        metadata = json.loads(archive.read('experiment.json'))
        assert 'train_indices' not in metadata and 'test_y' not in metadata


def test_invalid_data(data):
    frame = data[0].head(20).copy()
    with pytest.raises(ValueError, match="Missing required"):
        validate_data(frame.drop(columns="G2"))
    frame.loc[0, "G1"] = 30
    with pytest.raises(ValueError, match="between"):
        validate_data(frame)


def test_baselines(data, bundle):
    frame, y, _ = data
    base = bundle["baselines"].set_index("model")
    test = bundle["test_indices"]
    expected = ((frame.G2.iloc[test] >= 10).astype(int) == y.iloc[test]).mean()
    assert base.loc["Rule: pass if G2 >= 10", "test_accuracy"] == pytest.approx(expected)
    for name, row in base.iterrows():
        if name.startswith("Early"):
            assert row.inputs == "absences, studytime"
    assert base.loc["Selected Naive Bayes", "test_accuracy"] == pytest.approx(
        bundle["test_metrics"].iloc[0].accuracy)


def test_paper_worked_example(bundle):
    row = pd.DataFrame([PAPER_EXAMPLE])
    assert bayes_breakdown(bundle["raw_model"], row)["posterior"][1] == pytest.approx(.115, abs=.001)
    assert pass_probability(bundle["model"], row)[0] == pytest.approx(.266, abs=.001)


def test_paper_association_and_dependence(bundle):
    tests = bundle["statistics"]["associations"].set_index("feature")
    for name, v, rrb in [("G2", .679, .915), ("G1", .670, .910), ("studytime", .177, .262), ("absences", .108, -.123)]:
        assert tests.loc[name, "cramers_v"] == pytest.approx(v, abs=.001)
        assert tests.loc[name, "rank_biserial"] == pytest.approx(rrb, abs=.001)
    assert tests.loc["absences", "p_permutation"] == pytest.approx(.098, abs=.01)
    dep = bundle["statistics"]["dependence"].set_index("group")
    assert dep.loc["Passed", "spearman"] == pytest.approx(.859, abs=.001)
    assert dep.loc["Failed", "spearman"] == pytest.approx(.418, abs=.001)
    assert dep.loc["All students", "binned_cramers_v"] == pytest.approx(.527, abs=.001)


def test_paper_example_button():
    app = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=30).run()
    app.button(key="paper_example").click().run()
    assert not app.exception
    assert app.session_state["last_pass_probability"] == pytest.approx(.266, abs=.001)
