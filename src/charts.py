"""Plotly figures. Every number comes from the saved bundle or the fitted models."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from sklearn.calibration import calibration_curve
from sklearn.metrics import confusion_matrix, roc_curve
from src.config import BINS, FEATURES, STUDY_BANDS
from src.modeling import bin_label, pass_probability, what_if
from src.ui import COLORS, style_figure

SHORT = {"absences": "Absences", "studytime": "Study time", "G1": "First-period grade",
         "G2": "Second-period grade"}
PASS, FAIL, ACCENT, MUTED = COLORS["pass"], COLORS["fail"], COLORS["accent"], COLORS["muted"]
DIVERGING = [[0, FAIL], [.5, "#F4F5F9"], [1, PASS]]


def _finish(fig, height: int = 340, legend: bool = True):
    style_figure(fig)
    fig.update_layout(height=height, showlegend=legend)
    return fig


def dot_grid(probability: float):
    """One hundred dots: the estimate read as a frequency."""
    passing = int(round(probability * 100))
    fig = go.Figure()
    for name, ids, color in [("Pass", range(passing), PASS), ("Fail", range(passing, 100), FAIL)]:
        fig.add_scatter(x=[i % 20 for i in ids], y=[i // 20 for i in ids], mode="markers", name=name,
                        marker={"size": 11, "color": color,
                                "symbol": "circle" if name == "Pass" else "circle-open",
                                "line": {"width": 2, "color": color}}, hoverinfo="name")
    _finish(fig, 190)
    fig.update_xaxes(visible=False, range=[-.6, 19.6])
    fig.update_yaxes(visible=False, range=[4.6, -.6])
    fig.update_layout(margin={"l": 0, "r": 0, "t": 28, "b": 0})
    return fig


def evidence_bars(details: dict):
    """Log-odds contribution of the prior and each input (raw Bayes)."""
    priors, terms = details["priors"], details["terms"]
    values = [np.log(priors[1] / priors[0])]
    values += list(np.log(terms["P(interval | Pass)"] / terms["P(interval | Fail)"]))
    names = ["Starting odds"] + [f"{SHORT[f]}<br>{i}" for f, i in zip(FEATURES, terms["Interval"])]
    fig = go.Figure(go.Bar(x=values, y=names, orientation="h",
                           marker_color=[PASS if v >= 0 else FAIL for v in values],
                           text=[f"{v:+.2f}" for v in values], textposition="outside",
                           cliponaxis=False, hovertemplate="%{y}: %{x:+.3f}<extra></extra>"))
    _finish(fig, 330, False)
    fig.update_layout(margin={"l": 140})
    reach = max(abs(v) for v in values) * 1.3
    fig.update_xaxes(range=[-reach, reach], title="← toward fail      log-odds      toward pass →",
                     zeroline=True, zerolinecolor=MUTED)
    fig.update_yaxes(autorange="reversed")
    return fig


def sensitivity(model, row: pd.DataFrame, feature: str, threshold: float):
    curve = what_if(model, row, feature)
    fig = go.Figure(go.Scatter(x=curve.iloc[:, 0], y=curve.iloc[:, 1], mode="lines",
                               line={"shape": "hv", "width": 3, "color": ACCENT},
                               name="Pass probability"))
    fig.add_scatter(x=[row[feature].iloc[0]], y=[pass_probability(model, row)[0]], mode="markers",
                    name="This student", marker={"size": 13, "color": COLORS["ink"]})
    fig.add_hline(y=threshold, line_dash="dash", line_color=MUTED)
    _finish(fig)
    fig.update_yaxes(range=[-.03, 1.03], tickformat=".0%")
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
    fig = go.Figure(go.Heatmap(x=g, y=g, z=z, zmin=0, zmax=1, colorscale=DIVERGING,
                               colorbar={"tickformat": ".0%"},
                               hovertemplate="G1 %{x}, G2 %{y}: %{z:.1%}<extra></extra>"))
    fig.add_scatter(x=[row.G1.iloc[0]], y=[row.G2.iloc[0]], mode="markers", name="This student",
                    marker={"size": 14, "color": "white", "line": {"width": 3, "color": COLORS["ink"]}})
    _finish(fig, 420, False)
    fig.update_xaxes(title="First-period grade (G1)")
    fig.update_yaxes(title="Second-period grade (G2)")
    return fig


def outcome_counts(conditional: pd.DataFrame, feature: str):
    part = conditional[conditional.feature == feature]
    fig = go.Figure([go.Bar(x=part.interval, y=part.passes, name="Passed", marker_color=PASS),
                     go.Bar(x=part.interval, y=part.students - part.passes, name="Failed", marker_color=FAIL)])
    _finish(fig)
    fig.update_layout(barmode="stack")
    fig.update_yaxes(title="Students")
    return fig


def pass_rates(conditional: pd.DataFrame, feature: str):
    part = conditional[(conditional.feature == feature) & (conditional.students > 0)]
    rate = part.observed_pass_rate
    fig = go.Figure(go.Scatter(
        x=part.interval, y=rate, mode="markers+text", marker={"size": 12, "color": ACCENT},
        text=[f"n={n}" for n in part.students], textposition="middle right", cliponaxis=False,
        error_y={"type": "data", "symmetric": False, "array": (part.upper_95 - rate).clip(lower=0),
                 "arrayminus": (rate - part.lower_95).clip(lower=0), "color": MUTED}))
    _finish(fig, legend=False)
    fig.update_yaxes(range=[-.03, 1.05], tickformat=".0%", title="Observed pass rate")
    fig.update_layout(margin={"r": 56})
    return fig


def effect_sizes(associations: pd.DataFrame):
    data = associations.sort_values("cramers_v")
    fig = go.Figure(go.Bar(
        x=data.cramers_v, y=[SHORT[f] for f in data.feature], orientation="h",
        marker_color=[ACCENT if p < .0125 else "#B9BFCE" for p in data.p_permutation],
        text=[f"{v:.3f}" for v in data.cramers_v], textposition="outside", cliponaxis=False))
    _finish(fig, 260, False)
    fig.update_layout(margin={"l": 140})
    fig.update_xaxes(range=[0, .82], title="Cramér’s V (grey: not significant at 0.0125)")
    return fig


def correlation(matrix: pd.DataFrame):
    names = [SHORT.get(c, "Passed") for c in matrix.columns]
    fig = go.Figure(go.Heatmap(z=matrix.to_numpy(), x=names, y=names, zmin=-1, zmax=1,
                               colorscale=DIVERGING, texttemplate="%{z:.2f}"))
    _finish(fig, 400, False)
    fig.update_yaxes(autorange="reversed")
    return fig


def cv_folds(folds: pd.DataFrame):
    fig = go.Figure()
    for name, color in [("Naive Bayes", "#9AA2B8"), ("Calibrated Naive Bayes", ACCENT)]:
        part = folds[folds.model == name]
        fig.add_bar(x=[f"Fold {i}" for i in part.fold], y=part.brier_score, name=name.replace("Naive Bayes", "NB"), marker_color=color)
    _finish(fig)
    fig.update_yaxes(title="Brier score (lower is better)")
    return fig


def interval_plot(intervals: pd.DataFrame):
    data = intervals[intervals.metric.isin(["accuracy", "pass_recall", "fail_recall"])]
    names = {"accuracy": "Accuracy (n=130)", "pass_recall": "Pass recall (n=110)", "fail_recall": "Fail recall (n=20)"}
    fig = go.Figure(go.Scatter(
        x=data.estimate, y=[names[m] for m in data.metric], mode="markers",
        marker={"size": 13, "color": ACCENT},
        error_x={"type": "data", "symmetric": False, "array": data.upper_95 - data.estimate,
                 "arrayminus": data.estimate - data.lower_95, "color": MUTED, "thickness": 2}))
    _finish(fig, 260, False)
    fig.update_xaxes(range=[.45, 1.02], tickformat=".0%", showgrid=True)
    fig.update_yaxes(autorange="reversed")
    return fig


def reliability(y, probability, raw):
    fig = go.Figure(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Ideal",
                               line={"dash": "dash", "color": MUTED}))
    for name, p, color in [("Selected model", probability, ACCENT), ("Raw Bayes", raw, FAIL)]:
        actual, predicted = calibration_curve(y, p, n_bins=5, strategy="quantile")
        fig.add_scatter(x=predicted, y=actual, mode="lines+markers", name=name, line={"color": color})
    _finish(fig)
    fig.update_xaxes(range=[0, 1.02], title="Predicted pass probability")
    fig.update_yaxes(range=[0, 1.02], title="Observed pass fraction")
    return fig


def roc(y, probability):
    fpr, tpr, _ = roc_curve(y, probability)
    fig = go.Figure(go.Scatter(x=fpr, y=tpr, mode="lines", fill="tozeroy", name="Selected model",
                               line={"color": ACCENT, "width": 3}, fillcolor="rgba(52,71,212,.08)"))
    fig.add_scatter(x=[0, 1], y=[0, 1], mode="lines", name="Chance", line={"dash": "dash", "color": MUTED})
    _finish(fig)
    fig.update_xaxes(range=[0, 1], title="False positive rate")
    fig.update_yaxes(range=[0, 1.02], title="True positive rate")
    return fig


def confusion(y, probability):
    matrix = confusion_matrix(y, np.asarray(probability) >= .5, labels=[0, 1])
    fig = go.Figure(go.Heatmap(z=matrix, x=["Fail", "Pass"], y=["Fail", "Pass"], texttemplate="%{z}",
                               colorscale=[[0, "#F4F5F9"], [1, ACCENT]], showscale=False))
    _finish(fig, 340, False)
    fig.update_xaxes(title="Predicted")
    fig.update_yaxes(title="Actual", autorange="reversed")
    return fig


def threshold_tradeoff(y, probability):
    y, p = np.asarray(y), np.asarray(probability)
    cuts = np.linspace(.05, .95, 91)
    fig = go.Figure()
    fig.add_scatter(x=cuts, y=[int(((p >= t) & (y == 0)).sum()) for t in cuts],
                    name="Missed fails", line={"color": FAIL, "width": 3, "shape": "hv"})
    fig.add_scatter(x=cuts, y=[int(((p < t) & (y == 1)).sum()) for t in cuts],
                    name="False alarms", line={"color": ACCENT, "width": 3, "shape": "hv"})
    fig.add_vline(x=.5, line_dash="dash", line_color=MUTED)
    _finish(fig)
    fig.update_xaxes(title="Pass threshold", tickformat=".0%")
    fig.update_yaxes(title="Students (of 130)")
    return fig
