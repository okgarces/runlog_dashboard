"""
Plotly figures used by the dashboard. Requires the 'dashboard' extra (plotly).
"""
from typing import Dict, Optional, Sequence

import numpy as np
import plotly.graph_objects as go

from runlog.analysis import aggregate, downsample, interpolate_runs, metric_curves
from runlog.reader import SCALAR_INDEX

# Colorblind-validated categorical palette, used in this fixed order. Every series gets a color and a line style
# (see _style), so lines stay distinguishable past the eighth color and in grayscale prints.
PALETTE = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948")
DASHES = ("solid", "dash", "dot", "dashdot", "longdash", "longdashdot")
TEXT_COLOR = "#52514e"
GRID_COLOR = "#e8e7e3"


def _color(slot: int) -> str:
    return PALETTE[slot % len(PALETTE)]


def _dash(slot: int) -> str:
    # Colors and dashes cycle together (8 and 6 long: 24 different pairs), shifted by one dash every 24 slots, so
    # the first 48 slots are all different and consecutive slots differ in color and dash.
    return DASHES[(slot + slot // 24) % len(DASHES)]


def _style(slot: int):
    return _color(slot), _dash(slot)


def _family_styles(order: Sequence[str], families: Optional[Dict[str, str]]):
    """
    (color, dash) of each label when labels are colored by family and dashed within it; None when that would not
    help: no families, a single family, a family per label, or more families than colors.
    """
    if not families or any(label not in families for label in order):
        return None
    family_order = list(dict.fromkeys(families[label] for label in order))
    if not 1 < len(family_order) <= len(PALETTE) or len(family_order) == len(order):
        return None
    styles, members = {}, {}
    for label in order:
        family = families[label]
        position = members.setdefault(family, [])
        styles[label] = (_color(family_order.index(family)), DASHES[len(position) % len(DASHES)])
        position.append(label)
    return styles


def _rgba(hex_color: str, alpha: float) -> str:
    red, green, blue = (int(hex_color[i:i + 2], 16) for i in (1, 3, 5))
    return f"rgba({red},{green},{blue},{alpha})"


def _layout(fig: go.Figure, title: str, x_title: str, y_title: Optional[str] = None, height: int = 340) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, font=dict(size=14)),
        template="plotly_white",
        height=height,
        margin=dict(l=50, r=20, t=50, b=40),
        font=dict(color=TEXT_COLOR, size=12),
        legend=dict(orientation="h", yanchor="top", y=-0.18, x=0),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    fig.update_xaxes(title_text=x_title, gridcolor=GRID_COLOR, zeroline=False)
    fig.update_yaxes(title_text=y_title, gridcolor=GRID_COLOR, zeroline=False)
    return fig


def metric_figure(metrics, metric: str, labels: Dict[str, str], label_order: Sequence[str], smoothing: float = 0.0,
                  band: str = "95% CI", num_points: int = 300, max_points: int = 2000,
                  families: Optional[Dict[str, str]] = None, legend_by_family: bool = False) -> go.Figure:
    """
    Line chart of one metric. labels maps each run to its group; label_order is the order of the group labels
    (e.g. of every selected run), so a group has the same color and line style in every chart of the selection.
    Groups with several runs show their mean and a band; vector metrics get one line per element.
    families optionally maps each group label to its top-level group (hierarchical grouping): groups of a family then
    share its color and differ by line style. legend_by_family lists the legend by family, under its name (e.g. the
    runs of each group); a click on an entry still hides only that line.
    """
    curves = metric_curves(metrics, metric, labels, smoothing)
    indices = sorted({index for index, _ in curves})
    groups = {label for _, label in curves}
    order = list(label_order) + sorted(groups - set(label_order))
    # One group with a vector metric: style by element. Several groups and a vector metric: color by group and
    # dash by element. Otherwise (scalar metric): a color per family and a dash per group in it, or a color and a
    # dash per group.
    color_by_index = len(groups) == 1 and len(indices) > 1
    dash_by_index = len(groups) > 1 and len(indices) > 1
    family_style = _family_styles(order, families) if not (color_by_index or dash_by_index) else None
    step_keys = metrics.loc[metrics["metric"] == metric, "step_key"].unique()

    fig = go.Figure()
    titled = set()
    for (index, label), run_curves in sorted(curves.items(), key=lambda item: (order.index(item[0][1]), item[0][0])):
        if color_by_index:
            color, dash = _style(indices.index(index))
        elif dash_by_index:
            color, dash = _color(order.index(label)), DASHES[indices.index(index) % len(DASHES)]
        elif family_style is not None:
            color, dash = family_style[label]
        else:
            color, dash = _style(order.index(label))
        name = label + ("" if index == SCALAR_INDEX else f"[{index}]")

        if len(run_curves) == 1:
            x, y = downsample(*run_curves[0], max_points=max_points)
        else:
            x, matrix = interpolate_runs(run_curves, num_points)
            y, lower, upper, n = aggregate(matrix, band)
            name = f"{name} (n={len(run_curves)})"
            has_band = ~np.isnan(lower)
            if band != "none" and has_band.any():
                fig.add_trace(go.Scatter(
                    x=np.concatenate([x[has_band], x[has_band][::-1]]),
                    y=np.concatenate([upper[has_band], lower[has_band][::-1]]),
                    fill="toself", fillcolor=_rgba(color, 0.15), line=dict(width=0),
                    hoverinfo="skip", showlegend=False, legendgroup=name,
                ))
        legend = {}
        if legend_by_family and families and label in families:
            family = families[label]
            legend = dict(legendgroup=family, legendgrouptitle_text=family if family not in titled else None)
            titled.add(family)
        fig.add_trace(go.Scatter(x=x, y=y, mode="lines", name=name, **({"legendgroup": name} | legend),
                                 line=dict(color=color, width=2, dash=dash)))

    fig.update_layout(hovermode="x unified", legend_groupclick="toggleitem")
    fig = _layout(fig, metric, ", ".join(map(str, step_keys)), height=460 if legend_by_family else 340)
    if legend_by_family:
        # Many runs: the legend scrolls in a column on the right instead of shrinking the plot.
        fig.update_layout(legend=dict(orientation="v", yanchor="top", y=1, xanchor="left", x=1.02),
                          margin=dict(r=20))
    return fig


def front_figure(points, reference=None, objectives=(0, 1), title: str = "Pareto front", objective_names=None) -> go.Figure:
    """
    Scatter of a set of vector returns (e.g. the current front) on two objectives, over an optional reference front.
    """
    x_objective, y_objective = objectives
    names = objective_names or [f"objective {i + 1}" for i in range(max(objectives) + 1)]
    fig = go.Figure()
    if reference is not None and len(reference):
        reference = np.asarray(reference, dtype=np.float64)
        reference = reference[np.argsort(reference[:, x_objective])]
        fig.add_trace(go.Scatter(
            x=reference[:, x_objective], y=reference[:, y_objective], mode="lines+markers", name="reference front",
            line=dict(color=_color(1), width=2, dash="dot"),
            marker=dict(size=9, symbol="circle-open", color=_color(1), line=dict(width=2)),
        ))
    if points is not None and len(points):
        points = np.asarray(points, dtype=np.float64)
        fig.add_trace(go.Scatter(
            x=points[:, x_objective], y=points[:, y_objective], mode="markers", name="found",
            marker=dict(size=10, color=_color(0), line=dict(color="#ffffff", width=2)),
        ))
    fig.update_layout(hovermode="closest")
    return _layout(fig, title, names[x_objective], names[y_objective], height=420)


def interval_figure(table, group_order: Sequence[str], title: str = "") -> go.Figure:
    """
    One panel per aggregate (Mean, Median, IQM, ...): the point estimate of each group with its confidence interval,
    as in rliable's interval plots. table: rows of group, aggregate, value, low, high (see runlog.stats).
    """
    from plotly.subplots import make_subplots

    aggregates = list(dict.fromkeys(table["aggregate"]))
    groups = [group for group in group_order if group in set(table["group"])]
    fig = make_subplots(rows=1, cols=len(aggregates), subplot_titles=aggregates, shared_yaxes=True,
                        horizontal_spacing=0.04)
    for column, name in enumerate(aggregates, start=1):
        rows = table[table["aggregate"] == name].set_index("group")
        for slot, group in enumerate(groups):
            if group not in rows.index:
                continue
            row = rows.loc[group]
            color = _color(slot)
            fig.add_trace(go.Scatter(
                x=[row["value"]], y=[group], mode="markers", name=group, legendgroup=group, showlegend=False,
                # The interval as a translucent bar, the point estimate as a tick across it.
                marker=dict(color=color, size=18, symbol="line-ns", line=dict(color=color, width=3)),
                error_x=dict(type="data", symmetric=False, array=[row["high"] - row["value"]],
                             arrayminus=[row["value"] - row["low"]], color=_rgba(color, 0.45), thickness=12, width=0),
                hovertemplate=f"{group}<br>{name}: %{{x:.4g}} [{row['low']:.4g}, {row['high']:.4g}]<extra></extra>",
            ), row=1, col=column)
    fig.update_yaxes(autorange="reversed", categoryorder="array", categoryarray=groups)
    fig.update_layout(hovermode="closest")
    return _layout(fig, title, "", height=max(220, 60 + 32 * len(groups)))
