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
PASS, FAIL, MUTED = COLORS["pass"], COLORS["fail"], COLORS["muted"]
ACCENT, SECOND = COLORS["ink"], "#A3A3A3"
DIVERGING = [[0, FAIL], [0.5, "#F5F5F5"], [1, PASS]]
# Hatching marks "fail" so the distinction never rests on colour alone.
HATCH = {"shape": "/", "fgcolor": "#FFFFFF", "size": 7, "solidity": 0.25}
# Predict page palette: muted red marks fail, charcoal marks pass.
RED, CHARCOAL, GREY = "#9E3B3B", "#262626", "#6B6B6B"


def _finish(fig, height: int = 340, legend: bool = True):
    style_figure(fig)
    fig.update_layout(height=height, showlegend=legend)
    return fig


def dot_grid(probability: float):
    """One hundred dots: the estimate read as a frequency."""
    passing = int(round(probability * 100))
    fig = go.Figure()
    for name, ids, color, symbol in [("Pass", range(passing), CHARCOAL, "circle"),
                                     ("Fail", range(passing, 100), RED, "circle-open")]:
        fig.add_scatter(x=[i % 20 for i in ids], y=[i // 20 for i in ids], mode="markers",
                        name=f"{name} ({len(ids)})", hoverinfo="name",
                        marker={"size": 9, "color": color, "symbol": symbol, "line": {"width": 2, "color": color}})
    _finish(fig, 210)
    fig.update_xaxes(visible=False, range=[-0.6, 19.6])
    fig.update_yaxes(visible=False, range=[4.6, -0.6])
    fig.update_layout(margin={"l": 4, "r": 4, "t": 36, "b": 4})
    return fig


def evidence_bars(details: dict, positive: str = PASS, negative: str = FAIL):
    """Log-odds contribution of the prior and each input (raw Bayes)."""
    priors, terms = details["priors"], details["terms"]
    values = [np.log(priors[1] / priors[0])]
    values += list(np.log(terms["P(interval | Pass)"] / terms["P(interval | Fail)"]))
    names = ["Starting odds"] + [f"{SHORT_COMPACT[f]}<br>{i}" for f, i in zip(FEATURES, terms["Interval"])]
    fig = go.Figure(go.Bar(
        x=values, y=names, orientation="h",
        marker={"color": [positive if v >= 0 else negative for v in values],
                "pattern": {**HATCH, "shape": ["" if v >= 0 else "/" for v in values]}},
        text=[f"{v:+.2f}" for v in values], textposition="outside", cliponaxis=False,
        hovertemplate="%{y}: %{x:+.3f} log-odds<extra></extra>",
    ))
    _finish(fig, 320, False)
    fig.update_layout(margin={"l": 8, "r": 16, "t": 40, "b": 8})
    reach = max(max(abs(v) for v in values), 0.5) * 1.55
    fig.update_xaxes(range=[-reach, reach], title="Log-odds (fail ← 0 → pass)",
                     zeroline=True, zerolinecolor=MUTED, zerolinewidth=1.5, fixedrange=True)
    fig.update_yaxes(autorange="reversed", fixedrange=True, ticksuffix="  ")
    return fig


def probability_stages(prior: float, raw_posterior: float, calibrated: float):
    """Visual bridge from training prior → raw Bayes posterior → calibrated estimate."""
    stages = ["Training prior<br>P(Pass)", "Raw Bayes<br>after 4 inputs", "Calibrated<br>final estimate"]
    vals = [prior, raw_posterior, calibrated]
    colors = ["#BDBDBD", COLORS["ink"], ACCENT]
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
    """Legend-free: the page captions the dot and the dashed line."""
    curve = what_if(model, row, feature)
    fig = go.Figure(go.Scatter(
        x=curve.iloc[:, 0], y=curve.iloc[:, 1], mode="lines",
        line={"shape": "hv", "width": 3, "color": CHARCOAL},
        hovertemplate=f"{SHORT_COMPACT[feature]}: %{{x}}<br>P(Pass): %{{y:.1%}}<extra></extra>",
    ))
    fig.add_scatter(x=[row[feature].iloc[0]], y=[pass_probability(model, row)[0]], mode="markers",
                    marker={"size": 13, "color": "white", "line": {"width": 3, "color": "black"}},
                    hovertemplate="This student: %{y:.1%}<extra></extra>")
    fig.add_hline(y=threshold, line_dash="dash", line_color=GREY)
    _finish(fig, 320, False)
    fig.update_layout(margin={"l": 8, "r": 12, "t": 40, "b": 8})
    fig.update_yaxes(range=[-0.03, 1.06], tickformat=".0%", fixedrange=True)
    fig.update_xaxes(title=SHORT_COMPACT[feature], fixedrange=True)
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
    fig = go.Figure(go.Heatmap(
        x=g, y=g, z=z, zmin=0, zmax=1, colorscale=[[0, RED], [0.5, "#EDEDED"], [1, CHARCOAL]],
        colorbar={"tickformat": ".0%", "orientation": "h", "y": 1.02, "yanchor": "bottom", "thickness": 10},
        hovertemplate="G1 %{x}, G2 %{y}: %{z:.1%}<extra></extra>",
    ))
    fig.add_scatter(x=[row.G1.iloc[0]], y=[row.G2.iloc[0]], mode="markers",
                    marker={"size": 14, "color": "white", "line": {"width": 3, "color": "black"}},
                    hovertemplate="This student<extra></extra>")
    _finish(fig, 440, False)
    fig.update_layout(margin={"l": 8, "r": 8, "t": 70, "b": 8})
    fig.update_xaxes(title="First-period grade (G1)", fixedrange=True)
    fig.update_yaxes(title="Second-period grade (G2)", fixedrange=True)
    return fig


def outcome_counts(conditional: pd.DataFrame, feature: str):
    part = conditional[conditional.feature == feature]
    fig = go.Figure([
        go.Bar(x=part.interval, y=part.passes, name="Passed", marker_color=PASS,
               hovertemplate="%{x}<br>Passed: %{y}<extra></extra>"),
        go.Bar(x=part.interval, y=part.students - part.passes, name="Failed", marker={"color": FAIL, "pattern": HATCH},
               hovertemplate="%{x}<br>Failed: %{y}<extra></extra>"),
    ])
    _finish(fig)
    fig.update_layout(barmode="stack")
    fig.update_yaxes(title="Students")
    return fig


def _rate_trace(part: pd.DataFrame, color: str):
    """Pass rate with Wilson interval; group sizes sit under the axis so nothing collides."""
    rate = part.observed_pass_rate
    return go.Scatter(
        x=[f"{i}<br>n={n}" for i, n in zip(part.interval, part.students)], y=rate, mode="markers",
        marker={"size": 11, "color": color}, showlegend=False,
        error_y={"type": "data", "symmetric": False, "array": (part.upper_95 - rate).clip(lower=0),
                 "arrayminus": (rate - part.lower_95).clip(lower=0), "color": MUTED, "thickness": 2},
        hovertemplate="%{x}<br>Pass rate: %{y:.1%}<extra></extra>",
    )


def pass_rates(conditional: pd.DataFrame, feature: str):
    part = conditional[(conditional.feature == feature) & (conditional.students > 0)]
    fig = go.Figure(_rate_trace(part, ACCENT))
    _finish(fig, legend=False)
    fig.update_yaxes(range=[-0.04, 1.08], tickformat=".0%", title="Observed pass rate")
    return fig


def paper_figure2(conditional: pd.DataFrame):
    """Paper Figure 2: Absences and G2 with 95% Wilson intervals (stacked to stay readable)."""
    fig = make_subplots(rows=2, cols=1, subplot_titles=("(a) Absences", "(b) Second-period grade G2"),
                        vertical_spacing=0.22)
    for row, feature in enumerate(["absences", "G2"], start=1):
        part = conditional[(conditional.feature == feature) & (conditional.students > 0)]
        fig.add_trace(_rate_trace(part, COLORS["ink"] if row == 1 else ACCENT), row=row, col=1)
    _finish(fig, height=540, legend=False)
    fig.update_yaxes(range=[-0.08, 1.08], tickformat=".0%", title="Pass rate")
    return fig


def effect_sizes(associations: pd.DataFrame):
    data = associations.sort_values("cramers_v")
    fig = go.Figure(
        go.Bar(
            x=data.cramers_v,
            y=[SHORT_COMPACT[f] for f in data.feature],
            orientation="h",
            marker_color=[ACCENT if p < 0.0125 else "#BDBDBD" for p in data.p_permutation],
            text=[f"{v:.3f}" for v in data.cramers_v],
            textposition="outside",
            cliponaxis=False,
        )
    )
    _finish(fig, 260, False)
    fig.update_layout(margin={"l": 8, "r": 48})
    fig.update_xaxes(range=[0, 0.85], title="Cramér’s V (grey: p ≥ 0.0125)")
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
            name="Cramér’s V",
            marker_color=ACCENT,
            text=[f"{v:.3f}" for v in data.cramers_v],
            textposition="outside",
            cliponaxis=False,
        ),
        go.Bar(
            y=labels,
            x=data.rank_biserial.abs(),
            orientation="h",
            name="Rank-biserial",
            marker_color=SECOND,
            text=[f"{v:+.3f}" for v in data.rank_biserial],
            textposition="outside",
            cliponaxis=False,
        ),
    ])
    _finish(fig, 320, True)
    fig.update_layout(barmode="group", margin={"l": 8, "r": 64})
    fig.update_xaxes(range=[0, 1.08], title="Effect size (0 to 1)")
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
            texttemplate="%{z:.2f}",
            hovertemplate="%{y} × %{x}: %{z:.3f}<extra></extra>",
        )
    )
    _finish(fig, 420, False)
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(tickangle=-90)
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
            marker={"color": color, "pattern": HATCH if val == 0 else {}},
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
    for name, color in [("Naive Bayes", "#BDBDBD"), ("Calibrated Naive Bayes", ACCENT)]:
        part = folds[folds.model == name]
        fig.add_bar(
            x=[f"Fold {i}" for i in part.fold],
            y=part.brier_score,
            name=name.replace("Naive Bayes", "NB"),
            marker_color=color,
        )
    _finish(fig, 330, True)
    fig.update_yaxes(title="Brier score (lower is better)")
    return fig


def cv_logloss_folds(folds: pd.DataFrame):
    """Five-fold CV log loss comparison between raw and calibrated Naive Bayes (Paper Table 4)."""
    fig = go.Figure()
    for name, color in [("Naive Bayes", "#BDBDBD"), ("Calibrated Naive Bayes", ACCENT)]:
        part = folds[folds.model == name]
        fig.add_bar(
            x=[f"Fold {i}" for i in part.fold],
            y=part.log_loss,
            name=name.replace("Naive Bayes", "NB"),
            marker_color=color,
        )
    _finish(fig, 330, True)
    fig.update_yaxes(title="Log loss (lower is better)")
    return fig


def interval_plot(intervals: pd.DataFrame):
    data = intervals[intervals.metric.isin(["accuracy", "pass_recall", "fail_recall"])]
    names = {"accuracy": "Accuracy", "pass_recall": "Pass recall", "fail_recall": "Fail recall"}
    labels = [f"{names[r.metric]}<br>{r.estimate:.1%} (n={r.n})" for r in data.itertuples()]
    fig = go.Figure(go.Scatter(
        x=data.estimate, y=labels, mode="markers",
        marker={"size": 13, "color": ACCENT},
        error_x={"type": "data", "symmetric": False, "array": data.upper_95 - data.estimate,
                 "arrayminus": data.estimate - data.lower_95, "color": MUTED, "thickness": 2},
        hovertemplate="%{y}<extra></extra>",
    ))
    _finish(fig, 265, False)
    fig.update_xaxes(range=[0.45, 1.04], tickformat=".0%", showgrid=True, title="95% Wilson interval")
    fig.update_yaxes(autorange="reversed", ticksuffix="  ")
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
    for name, p, color in [("Selected model", probability, ACCENT), ("Raw Bayes", raw, SECOND)]:
        actual, predicted = calibration_curve(y, p, n_bins=5, strategy="quantile")
        fig.add_scatter(
            x=predicted,
            y=actual,
            mode="lines+markers",
            name=name,
            line={"color": color, "width": 2.5, "dash": "dot" if name == "Raw Bayes" else "solid"},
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
            fillcolor="rgba(0,0,0,0.09)",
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
        go.Scatter(x=f_rec, y=f_prec, mode="lines", name=f"Fail (AP={ap_fail:.3f})", line={"color": FAIL, "width": 3, "dash": "dash"}),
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
        go.Histogram(x=p_arr[y_arr == 1], name=f"Actual pass (n={(y_arr == 1).sum()})", marker_color=PASS, opacity=0.72, nbinsx=14),
        go.Histogram(x=p_arr[y_arr == 0], name=f"Actual fail (n={(y_arr == 0).sum()})", marker={"color": FAIL, "pattern": HATCH}, opacity=0.78, nbinsx=14),
    ])
    fig.add_vline(x=0.5, line_dash="dash", line_color=MUTED, annotation_text="0.50")
    _finish(fig, 330, True)
    fig.update_layout(barmode="overlay")
    fig.update_xaxes(range=[0, 1.02], tickformat=".0%", title="Predicted pass probability")
    fig.update_yaxes(title="Test students")
    return fig


def baseline_brier_chart(baselines: pd.DataFrame):
    """Horizontal comparison of held-out Brier score across models/baselines."""
    if "test_brier" not in baselines.columns:
        return go.Figure()
    part = baselines.dropna(subset=["test_brier"]).sort_values("test_brier", ascending=True)
    colors = [ACCENT if "Selected" in m else ("#BDBDBD" if "baseline" in m.lower() or "prior" in m.lower() else SECOND) for m in part["model"]]
    fig = go.Figure(
        go.Bar(
            y=[m.replace(" Naive Bayes", "<br>Naive Bayes").replace(" logistic", "<br>logistic").replace("Logistic regression", "Logistic<br>regression").replace("Training pass", "Training<br>pass") for m in part["model"]],
            x=part["test_brier"],
            orientation="h",
            marker_color=colors,
            text=[f"{v:.3f}" for v in part["test_brier"]],
            textposition="outside",
            cliponaxis=False,
        )
    )
    _finish(fig, max(250, 56 * len(part)), False)
    fig.update_layout(margin={"l": 8, "r": 52})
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
            colorscale=[[0, "#F5F5F5"], [1, "#9A9A9A"]],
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
        line={"color": ACCENT, "width": 3, "shape": "hv", "dash": "dash"},
    )
    fig.add_vline(x=0.5, line_dash="dash", line_color=MUTED, annotation_text="0.50")
    _finish(fig)
    fig.update_xaxes(title="Pass threshold", tickformat=".0%")
    fig.update_yaxes(title=f"Students (of {len(y)})")
    return fig
