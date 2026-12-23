"""Plotly figures. Every number comes from the saved bundle or the fitted models."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.calibration import calibration_curve
from sklearn.metrics import average_precision_score, confusion_matrix, precision_recall_curve, roc_curve
from src.config import FEATURES, STUDY_BANDS
from src.modeling import pass_probability, what_if
from src.ui import COLORS, style_figure

SHORT = {
    "absences": "Absences",
    "studytime": "Study time",
    "G1": "First-period grade (G1)",
    "G2": "Second-period grade (G2)",
}
SHORT_COMPACT = {
    "absences": "Absences",
    "studytime": "Study time",
    "G1": "G1 grade",
    "G2": "G2 grade",
}
PASS, FAIL, ACCENT, MUTED = COLORS["pass"], COLORS["fail"], COLORS["accent"], COLORS["muted"]
DIVERGING = [[0, FAIL], [0.5, "#F4F5F9"], [1, PASS]]


def _finish(fig, height: int = 340, legend: bool = True):
    style_figure(fig)
    fig.update_layout(height=height, showlegend=legend)
    return fig


def dot_grid(probability: float):
    """One hundred dots: the estimate read as a frequency."""
    passing = int(round(probability * 100))
    fig = go.Figure()
    for name, ids, color in [("Pass", range(passing), PASS), ("Fail", range(passing, 100), FAIL)]:
        fig.add_scatter(
            x=[i % 20 for i in ids],
            y=[i // 20 for i in ids],
            mode="markers",
            name=f"{name} ({len(list(ids))})",
            marker={
                "size": 11,
                "color": color,
                "symbol": "circle" if name == "Pass" else "circle-open",
                "line": {"width": 2, "color": color},
            },
            hoverinfo="name",
        )
    _finish(fig, 185)
    fig.update_xaxes(visible=False, range=[-0.6, 19.6])
    fig.update_yaxes(visible=False, range=[4.6, -0.6])
    fig.update_layout(margin={"l": 6, "r": 6, "t": 34, "b": 4})
    return fig


def evidence_bars(details: dict):
    """Log-odds contribution of the prior and each input (raw Bayes)."""
    priors, terms = details["priors"], details["terms"]
    values = [np.log(priors[1] / priors[0])]
    values += list(np.log(terms["P(interval | Pass)"] / terms["P(interval | Fail)"]))
    names = ["Starting odds"] + [f"{SHORT_COMPACT[f]}<br>{i}" for f, i in zip(FEATURES, terms["Interval"])]
    fig = go.Figure(
        go.Bar(
            x=values,
            y=names,
            orientation="h",
            marker_color=[PASS if v >= 0 else FAIL for v in values],
            text=[f"{v:+.2f}" for v in values],
            textposition="outside",
            cliponaxis=False,
            hovertemplate="%{y}: %{x:+.3f} log-odds<extra></extra>",
        )
    )
    _finish(fig, 330, False)
    fig.update_layout(margin={"l": 140, "r": 48})
    reach = max(max(abs(v) for v in values), 0.5) * 1.32
    fig.update_xaxes(
        range=[-reach, reach],
        title="← toward fail      log-odds contribution      toward pass →",
        zeroline=True,
        zerolinecolor=MUTED,
        zerolinewidth=1.5,
    )
    fig.update_yaxes(autorange="reversed")
    return fig


def probability_stages(prior: float, raw_posterior: float, calibrated: float):
    """Visual bridge from training prior → raw Bayes posterior → calibrated estimate."""
    stages = ["Training prior<br>P(Pass)", "Raw Bayes<br>after 4 inputs", "Calibrated<br>final estimate"]
    vals = [prior, raw_posterior, calibrated]
    colors = ["#8F98B2", COLORS["ink"], ACCENT]
    fig = go.Figure(
        go.Bar(
            x=stages,
            y=vals,
            marker_color=colors,
            width=0.52,
            text=[f"{v:.1%}" for v in vals],
            textposition="outside",
            cliponaxis=False,
            hovertemplate="%{x}: %{y:.1%}<extra></extra>",
        )
    )
    fig.add_scatter(
        x=stages,
        y=vals,
        mode="lines+markers",
        line={"color": COLORS["muted"], "width": 1.5, "dash": "dot"},
        marker={"size": 7, "color": colors},
        showlegend=False,
        hoverinfo="skip",
    )
    _finish(fig, 300, False)
    fig.update_yaxes(range=[0, 1.12], tickformat=".0%", title="Estimated P(Pass)")
    return fig


def sensitivity(model, row: pd.DataFrame, feature: str, threshold: float):
    curve = what_if(model, row, feature)
    fig = go.Figure(
        go.Scatter(
            x=curve.iloc[:, 0],
            y=curve.iloc[:, 1],
            mode="lines",
            line={"shape": "hv", "width": 3, "color": ACCENT},
            fill="tozeroy",
            fillcolor="rgba(52,71,212,0.06)",
            name="Pass probability",
            hovertemplate=f"{SHORT_COMPACT[feature]}: %{{x}}<br>P(Pass): %{{y:.1%}}<extra></extra>",
        )
    )
    fig.add_scatter(
        x=[row[feature].iloc[0]],
        y=[pass_probability(model, row)[0]],
        mode="markers",
        name="This student",
        marker={"size": 13, "color": COLORS["ink"], "line": {"width": 2, "color": "white"}},
    )
    fig.add_hline(y=threshold, line_dash="dash", line_color=MUTED, annotation_text=f"Threshold {threshold:.0%}")
    _finish(fig)
    fig.update_yaxes(range=[-0.03, 1.05], tickformat=".0%", title="Predicted P(Pass)")
    fig.update_xaxes(title=SHORT[feature])
    if feature == "studytime":
        fig.update_xaxes(tickmode="array", tickvals=list(STUDY_BANDS), ticktext=["<2h", "2–5h", "5–10h", ">10h"])
    return fig


def grade_surface(model, row: pd.DataFrame):
    """Pass probability for every G1/G2 pair, other inputs held fixed."""
    g = np.arange(21)
    grid = pd.DataFrame({"G1": np.repeat(g, 21), "G2": np.tile(g, 21)})
    for f in ["absences", "studytime"]:
        grid[f] = row[f].iloc[0]
    z = pass_probability(model, grid).reshape(21, 21).T
    fig = go.Figure(
        go.Heatmap(
            x=g,
            y=g,
            z=z,
            zmin=0,
            zmax=1,
            colorscale=DIVERGING,
            colorbar={"tickformat": ".0%", "title": "P(Pass)"},
            hovertemplate="G1 %{x}, G2 %{y}: %{z:.1%}<extra></extra>",
        )
    )
    fig.add_scatter(
        x=[row.G1.iloc[0]],
        y=[row.G2.iloc[0]],
        mode="markers",
        name="This student",
        marker={"size": 14, "color": "white", "line": {"width": 3, "color": COLORS["ink"]}},
    )
    _finish(fig, 420, False)
    fig.update_xaxes(title="First-period grade (G1)")
    fig.update_yaxes(title="Second-period grade (G2)")
    return fig


def outcome_counts(conditional: pd.DataFrame, feature: str):
    part = conditional[conditional.feature == feature]
    fig = go.Figure([
        go.Bar(x=part.interval, y=part.passes, name="Passed", marker_color=PASS,
               hovertemplate="%{x}<br>Passed: %{y}<extra></extra>"),
        go.Bar(x=part.interval, y=part.students - part.passes, name="Failed", marker_color=FAIL,
               hovertemplate="%{x}<br>Failed: %{y}<extra></extra>"),
    ])
    _finish(fig)
    fig.update_layout(barmode="stack")
    fig.update_yaxes(title="Students")
    return fig


def pass_rates(conditional: pd.DataFrame, feature: str):
    part = conditional[(conditional.feature == feature) & (conditional.students > 0)]
    rate = part.observed_pass_rate
    fig = go.Figure(
        go.Scatter(
            x=part.interval,
            y=rate,
            mode="markers+text",
            marker={"size": 12, "color": ACCENT, "line": {"width": 1.5, "color": "white"}},
            text=[f"n={n}" for n in part.students],
            textposition="middle right",
            cliponaxis=False,
            error_y={
                "type": "data",
                "symmetric": False,
                "array": (part.upper_95 - rate).clip(lower=0),
                "arrayminus": (rate - part.lower_95).clip(lower=0),
                "color": MUTED,
                "thickness": 2,
            },
            hovertemplate="%{x}<br>Pass rate: %{y:.1%}<extra></extra>",
        )
    )
    _finish(fig, legend=False)
    fig.update_yaxes(range=[-0.04, 1.08], tickformat=".0%", title="Observed pass rate")
    fig.update_layout(margin={"r": 60})
    return fig


def paper_figure2(conditional: pd.DataFrame):
    """Side-by-side recreation of Paper Figure 2: Absences and G2 with 95% Wilson intervals."""
    fig = make_subplots(
        rows=1,
        cols=2,
        shared_yaxes=True,
        subplot_titles=("(a) Absences", "(b) Second-period grade G2"),
        horizontal_spacing=0.08,
    )
    for col, feature in enumerate(["absences", "G2"], start=1):
        part = conditional[(conditional.feature == feature) & (conditional.students > 0)]
        rate = part.observed_pass_rate
        fig.add_scatter(
            x=part.interval,
            y=rate,
            mode="markers+text",
            marker={"size": 11, "color": COLORS["ink"] if col == 1 else ACCENT},
            text=[f"n={n}" for n in part.students],
            textposition="bottom center",
            cliponaxis=False,
            error_y={
                "type": "data",
                "symmetric": False,
                "array": (part.upper_95 - rate).clip(lower=0),
                "arrayminus": (rate - part.lower_95).clip(lower=0),
                "color": MUTED,
                "thickness": 2,
            },
            showlegend=False,
            hovertemplate="%{x}<br>Pass rate: %{y:.1%}<extra></extra>",
            row=1,
            col=col,
        )
    _finish(fig, height=340, legend=False)
    fig.update_yaxes(range=[-0.08, 1.08], tickformat=".0%", title="Observed P(Pass | interval)", row=1, col=1)
    fig.update_yaxes(range=[-0.08, 1.08], row=1, col=2)
    return fig


def effect_sizes(associations: pd.DataFrame):
    data = associations.sort_values("cramers_v")
    fig = go.Figure(
        go.Bar(
            x=data.cramers_v,
            y=[SHORT_COMPACT[f] for f in data.feature],
            orientation="h",
            marker_color=[ACCENT if p < 0.0125 else "#B9BFCE" for p in data.p_permutation],
            text=[f"{v:.3f}" for v in data.cramers_v],
            textposition="outside",
            cliponaxis=False,
        )
    )
    _finish(fig, 260, False)
    fig.update_layout(margin={"l": 120, "r": 48})
    fig.update_xaxes(range=[0, 0.85], title="Cramér’s V (grey: p ≥ 0.0125 Bonferroni level)")
    return fig


def dual_effect_sizes(associations: pd.DataFrame):
    """Compare Cramér's V (binned χ²) and |Rank-biserial r_rb| (Mann-Whitney U), Paper Table 3."""
    data = associations.sort_values("cramers_v")
    labels = [SHORT_COMPACT[f] for f in data.feature]
    fig = go.Figure([
        go.Bar(
            y=labels,
            x=data.cramers_v,
            orientation="h",
            name="Cramér’s V (binned χ²)",
            marker_color=ACCENT,
            text=[f"{v:.3f}" for v in data.cramers_v],
            textposition="outside",
            cliponaxis=False,
        ),
        go.Bar(
            y=labels,
            x=data.rank_biserial.abs(),
            orientation="h",
            name="|Rank-biserial r_rb| (Mann–Whitney)",
            marker_color=PASS,
            text=[f"{v:+.3f}" for v in data.rank_biserial],
            textposition="outside",
            cliponaxis=False,
        ),
    ])
    _finish(fig, 320, True)
    fig.update_layout(barmode="group", margin={"l": 120, "r": 64})
    fig.update_xaxes(range=[0, 1.08], title="Effect size magnitude (0 = none, 1 = complete separation)")
    return fig


def correlation(matrix: pd.DataFrame):
    names = [SHORT_COMPACT.get(c, "Passed") for c in matrix.columns]
    fig = go.Figure(
        go.Heatmap(
            z=matrix.to_numpy(),
            x=names,
            y=names,
            zmin=-1,
            zmax=1,
            colorscale=DIVERGING,
            texttemplate="%{z:.3f}",
            hovertemplate="%{y} × %{x}: %{z:.3f}<extra></extra>",
        )
    )
    _finish(fig, 390, False)
    fig.update_yaxes(autorange="reversed")
    return fig


def g1_g2_dependence(frame: pd.DataFrame, y: pd.Series):
    """Bubble scatter of G1 vs G2 colored by outcome, illustrating NB independence violation."""
    df = pd.DataFrame({"G1": frame["G1"].values, "G2": frame["G2"].values, "pass": y.values})
    grouped = df.groupby(["G1", "G2", "pass"], as_index=False).size()
    fig = go.Figure()
    for val, name, color, sym in [(1, "Passed", PASS, "circle"), (0, "Failed", FAIL, "diamond")]:
        part = grouped[grouped["pass"] == val]
        fig.add_scatter(
            x=part["G1"],
            y=part["G2"],
            mode="markers",
            name=name,
            marker={
                "size": np.clip(part["size"] * 2.4 + 6, 7, 28),
                "color": color,
                "symbol": sym,
                "opacity": 0.72,
                "line": {"width": 1, "color": "white"},
            },
            customdata=part["size"],
            hovertemplate=f"{name}<br>G1: %{{x}}, G2: %{{y}}<br>Students: %{{customdata}}<extra></extra>",
        )
    fig.add_shape(type="line", x0=0, y0=0, x1=20, y1=20, line={"dash": "dot", "color": MUTED, "width": 1})
    _finish(fig, 390, True)
    fig.update_xaxes(range=[-0.5, 20.5], title="First-period grade (G1)")
    fig.update_yaxes(range=[-0.5, 20.5], title="Second-period grade (G2)")
    return fig


def feature_distribution(frame: pd.DataFrame, y: pd.Series, feature: str):
    """Training-set feature distribution split by Pass vs Fail (visualizes Paper Table 2)."""
    fig = go.Figure()
    for val, name, color in [(1, "Passed", PASS), (0, "Failed", FAIL)]:
        series = frame.loc[y == val, feature]
        fig.add_histogram(
            x=series,
            name=f"{name} (n={len(series)})",
            marker_color=color,
            opacity=0.68,
            nbinsx=21 if feature in ("G1", "G2") else (4 if feature == "studytime" else 16),
            hovertemplate=f"{name}<br>{SHORT_COMPACT[feature]}: %{{x}}<br>Count: %{{y}}<extra></extra>",
        )
    _finish(fig, 330, True)
    fig.update_layout(barmode="overlay")
    fig.update_xaxes(title=SHORT[feature])
    if feature == "studytime":
        fig.update_xaxes(tickmode="array", tickvals=list(STUDY_BANDS), ticktext=["1 (<2h)", "2 (2–5h)", "3 (5–10h)", "4 (>10h)"])
    fig.update_yaxes(title="Training students")
    return fig


def cv_folds(folds: pd.DataFrame):
    fig = go.Figure()
    for name, color in [("Naive Bayes", "#9AA2B8"), ("Calibrated Naive Bayes", ACCENT)]:
        part = folds[folds.model == name]
        fig.add_bar(
            x=[f"Fold {i}" for i in part.fold],
            y=part.brier_score,
            name=name.replace("Naive Bayes", "NB"),
            marker_color=color,
            text=[f"{v:.3f}" for v in part.brier_score],
            textposition="outside",
            cliponaxis=False,
        )
    _finish(fig, 330, True)
    fig.update_yaxes(title="Brier score (lower is better)")
    return fig


def cv_logloss_folds(folds: pd.DataFrame):
    """Five-fold CV log loss comparison between raw and calibrated Naive Bayes (Paper Table 4)."""
    fig = go.Figure()
    for name, color in [("Naive Bayes", "#9AA2B8"), ("Calibrated Naive Bayes", PASS)]:
        part = folds[folds.model == name]
        fig.add_bar(
            x=[f"Fold {i}" for i in part.fold],
            y=part.log_loss,
            name=name.replace("Naive Bayes", "NB"),
            marker_color=color,
            text=[f"{v:.3f}" for v in part.log_loss],
            textposition="outside",
            cliponaxis=False,
        )
    _finish(fig, 330, True)
    fig.update_yaxes(title="Log loss (lower is better)")
    return fig


def interval_plot(intervals: pd.DataFrame):
    data = intervals[intervals.metric.isin(["accuracy", "pass_recall", "fail_recall"])]
    names = {
        "accuracy": "Accuracy (n=130)",
        "pass_recall": "Pass recall (n=110)",
        "fail_recall": "Fail recall (n=20)",
    }
    fig = go.Figure(
        go.Scatter(
            x=data.estimate,
            y=[names[m] for m in data.metric],
            mode="markers+text",
            marker={"size": 13, "color": ACCENT, "line": {"width": 2, "color": "white"}},
            text=[f"{v:.3f}" for v in data.estimate],
            textposition="top center",
            error_x={
                "type": "data",
                "symmetric": False,
                "array": data.upper_95 - data.estimate,
                "arrayminus": data.estimate - data.lower_95,
                "color": MUTED,
                "thickness": 2,
            },
            hovertemplate="%{y}: %{x:.3f}<extra></extra>",
        )
    )
    _finish(fig, 265, False)
    fig.update_xaxes(range=[0.45, 1.04], tickformat=".0%", showgrid=True, title="Estimate with 95% Wilson interval")
    fig.update_yaxes(autorange="reversed")
    return fig


def reliability(y, probability, raw):
    fig = go.Figure(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            name="Ideal",
            line={"dash": "dash", "color": MUTED},
        )
    )
    for name, p, color in [("Selected model", probability, ACCENT), ("Raw Bayes", raw, FAIL)]:
        actual, predicted = calibration_curve(y, p, n_bins=5, strategy="quantile")
        fig.add_scatter(
            x=predicted,
            y=actual,
            mode="lines+markers",
            name=name,
            line={"color": color, "width": 2.5},
            marker={"size": 8},
        )
    _finish(fig)
    fig.update_xaxes(range=[0, 1.02], title="Mean predicted pass probability")
    fig.update_yaxes(range=[0, 1.02], title="Observed pass fraction")
    return fig


def roc(y, probability):
    fpr, tpr, _ = roc_curve(y, probability)
    fig = go.Figure(
        go.Scatter(
            x=fpr,
            y=tpr,
            mode="lines",
            fill="tozeroy",
            name="Selected model",
            line={"color": ACCENT, "width": 3},
            fillcolor="rgba(52,71,212,0.09)",
        )
    )
    fig.add_scatter(
        x=[0, 1],
        y=[0, 1],
        mode="lines",
        name="Chance",
        line={"dash": "dash", "color": MUTED},
    )
    _finish(fig)
    fig.update_xaxes(range=[0, 1], title="False positive rate")
    fig.update_yaxes(range=[0, 1.02], title="True positive rate")
    return fig


def pr_curves(y, probability):
    """Precision-recall curves for both Pass and Fail classes."""
    y_arr = np.asarray(y)
    p_arr = np.asarray(probability)
    p_prec, p_rec, _ = precision_recall_curve(y_arr, p_arr)
    f_prec, f_rec, _ = precision_recall_curve(1 - y_arr, 1 - p_arr)
    ap_pass = average_precision_score(y_arr, p_arr)
    ap_fail = average_precision_score(1 - y_arr, 1 - p_arr)
    fig = go.Figure([
        go.Scatter(x=p_rec, y=p_prec, mode="lines", name=f"Pass (AP={ap_pass:.3f})", line={"color": PASS, "width": 3}),
        go.Scatter(x=f_rec, y=f_prec, mode="lines", name=f"Fail (AP={ap_fail:.3f})", line={"color": FAIL, "width": 3}),
    ])
    _finish(fig)
    fig.update_xaxes(range=[0, 1.02], title="Recall")
    fig.update_yaxes(range=[0, 1.04], title="Precision")
    return fig


def probability_histogram(y, probability, raw=None):
    """Held-out predicted pass probability distribution by actual outcome."""
    y_arr = np.asarray(y)
    p_arr = np.asarray(probability)
    fig = go.Figure([
        go.Histogram(x=p_arr[y_arr == 1], name="Actual Pass (n=110)", marker_color=PASS, opacity=0.72, nbinsx=14),
        go.Histogram(x=p_arr[y_arr == 0], name="Actual Fail (n=20)", marker_color=FAIL, opacity=0.78, nbinsx=14),
    ])
    fig.add_vline(x=0.5, line_dash="dash", line_color=MUTED, annotation_text="0.50")
    _finish(fig, 330, True)
    fig.update_layout(barmode="overlay")
    fig.update_xaxes(range=[0, 1.02], tickformat=".0%", title="Predicted pass probability (calibrated)")
    fig.update_yaxes(title="Test students")
    return fig


def baseline_brier_chart(baselines: pd.DataFrame):
    """Horizontal comparison of held-out Brier score across models/baselines."""
    if "test_brier" not in baselines.columns:
        return go.Figure()
    part = baselines.dropna(subset=["test_brier"]).sort_values("test_brier", ascending=True)
    colors = [ACCENT if "Selected" in m else ("#9AA2B8" if "baseline" in m.lower() or "prior" in m.lower() else PASS) for m in part["model"]]
    fig = go.Figure(
        go.Bar(
            y=part["model"],
            x=part["test_brier"],
            orientation="h",
            marker_color=colors,
            text=[f"{v:.3f}" for v in part["test_brier"]],
            textposition="outside",
            cliponaxis=False,
        )
    )
    _finish(fig, max(250, 56 * len(part)), False)
    fig.update_layout(margin={"l": 200, "r": 52})
    fig.update_xaxes(range=[0, float(part["test_brier"].max()) * 1.25], title="Held-out Brier score (lower is better)")
    fig.update_yaxes(autorange="reversed")
    return fig


def confusion(y, probability):
    matrix = confusion_matrix(y, np.asarray(probability) >= 0.5, labels=[0, 1])
    fig = go.Figure(
        go.Heatmap(
            z=matrix,
            x=["Fail", "Pass"],
            y=["Fail", "Pass"],
            texttemplate="%{z}",
            textfont={"size": 18, "color": COLORS["ink"]},
            colorscale=[[0, "#F4F5F9"], [1, ACCENT]],
            showscale=False,
        )
    )
    _finish(fig, 340, False)
    fig.update_xaxes(title="Predicted")
    fig.update_yaxes(title="Actual", autorange="reversed")
    return fig


def threshold_tradeoff(y, probability):
    y, p = np.asarray(y), np.asarray(probability)
    cuts = np.linspace(0.05, 0.95, 91)
    fig = go.Figure()
    fig.add_scatter(
        x=cuts,
        y=[int(((p >= t) & (y == 0)).sum()) for t in cuts],
        name="Missed fails",
        line={"color": FAIL, "width": 3, "shape": "hv"},
    )
    fig.add_scatter(
        x=cuts,
        y=[int(((p < t) & (y == 1)).sum()) for t in cuts],
        name="False alarms",
        line={"color": ACCENT, "width": 3, "shape": "hv"},
    )
    fig.add_vline(x=0.5, line_dash="dash", line_color=MUTED, annotation_text="0.50")
    _finish(fig)
    fig.update_xaxes(title="Pass threshold", tickformat=".0%")
    fig.update_yaxes(title="Students (of 130)")
    return fig
