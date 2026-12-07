"""
Curve processing shared by the dashboard and analysis notebooks: smoothing, aggregation across runs, final scores.
"""
import math
import warnings
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from runlog.groups import is_group_level
from runlog.reader import SCALAR_INDEX

# Two-sided 95% Student t critical values by degrees of freedom; seeds are usually few, so 1.96 is too narrow.
_T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
        11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131, 16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093, 20: 2.086,
        21: 2.080, 22: 2.074, 23: 2.069, 24: 2.064, 25: 2.060, 26: 2.056, 27: 2.052, 28: 2.048, 29: 2.045, 30: 2.042,
        40: 2.021, 60: 2.000, 120: 1.980}
BANDS = ("95% CI", "std", "none")


def t95(dof: int) -> float:
    """
    95% Student t critical value, using the closest tabulated degrees of freedom below dof.
    """
    if dof < 1:
        return math.nan
    return _T95[max(d for d in _T95 if d <= dof)] if dof <= 120 else 1.960


def ema(values, weight: float) -> np.ndarray:
    """
    Debiased exponential moving average, as the smoothing slider of TensorBoard and W&B. weight in [0, 1).
    """
    values = np.asarray(values, dtype=np.float64)
    if weight <= 0 or len(values) == 0:
        return values
    return pd.Series(values).ewm(alpha=1.0 - weight, adjust=True, ignore_na=True).mean().to_numpy()


def downsample(x, y, max_points: int = 2000) -> Tuple[np.ndarray, np.ndarray]:
    """
    Average consecutive points into max_points buckets, so long curves stay light in the browser.
    """
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    if len(x) <= max_points:
        return x, y
    starts = np.linspace(0, len(x), max_points, endpoint=False).astype(int)
    counts = np.diff(np.append(starts, len(x)))
    return np.add.reduceat(x, starts) / counts, np.add.reduceat(y, starts) / counts


def interpolate_runs(curves: Sequence[Tuple[np.ndarray, np.ndarray]], num_points: int = 300) -> Tuple[np.ndarray, np.ndarray]:
    """
    Resample the (x, y) curves of several runs on a shared grid over the union of their x ranges.
    Each run is NaN outside its own range, so runs of different lengths can be averaged.
    Returns the grid and a (n_runs, num_points) matrix.
    """
    low = min(float(np.min(x)) for x, _ in curves)
    high = max(float(np.max(x)) for x, _ in curves)
    grid = np.linspace(low, high, num_points)
    matrix = np.full((len(curves), num_points), np.nan)
    for i, (x, y) in enumerate(curves):
        order = np.argsort(x, kind="stable")
        x, y = np.asarray(x, dtype=np.float64)[order], np.asarray(y, dtype=np.float64)[order]
        inside = (grid >= x[0]) & (grid <= x[-1])
        matrix[i, inside] = np.interp(grid[inside], x, y)
    return grid, matrix


def aggregate(matrix: np.ndarray, band: str = "95% CI") -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Mean over runs (axis 0) with a lower and upper band, and the number of runs at each point.
    The band is NaN where fewer than two runs are available.
    """
    n = np.sum(~np.isnan(matrix), axis=0)
    with warnings.catch_warnings():
        # 'Mean of empty slice' / 'Degrees of freedom <= 0' on grid points with fewer than two runs.
        warnings.simplefilter("ignore", category=RuntimeWarning)
        mean = np.nanmean(matrix, axis=0)
        std = np.nanstd(matrix, axis=0, ddof=1)
    if band == "std":
        half_width = std
    elif band == "95% CI":
        half_width = np.array([t95(int(k) - 1) for k in n]) * std / np.sqrt(np.maximum(n, 1))
    else:
        half_width = np.full_like(mean, np.nan)
    half_width = np.where(n >= 2, half_width, np.nan)
    return mean, mean - half_width, mean + half_width, n


def group_labels(configs: pd.DataFrame, runs: Sequence[str], group_by: Sequence[str]) -> Dict[str, str]:
    """
    Label of each run's group: 'col=value, ...' of the group_by config columns, or the run name when not grouping.
    Consecutive levels of the custom groups (meta.group.1, meta.group.2, ...) read as a path: 'dqn/gp, lr=0.1'.
    """
    if not group_by:
        return {run: run for run in runs}
    rows = configs.set_index("run").loc[list(runs), list(group_by)]
    names = {column: column[len("meta."):] if column.startswith("meta.") else column for column in group_by}

    def label(row) -> str:
        parts, path = [], []
        for column in group_by:
            if is_group_level(column):
                path.append(str(row[column]))
                continue
            if path:
                parts.append("/".join(path))
                path = []
            parts.append(f"{names[column]}={row[column]}")
        if path:
            parts.append("/".join(path))
        return ", ".join(parts)

    return {run: label(row) for run, row in rows.iterrows()}


def metric_curves(metrics: pd.DataFrame, metric: str, labels: Dict[str, str], smoothing: float = 0.0) -> Dict[Tuple[int, str], List[Tuple[np.ndarray, np.ndarray]]]:
    """
    Smoothed (x, y) curves of a metric, keyed by (index, group label). Scalars have index SCALAR_INDEX.
    """
    data = metrics[(metrics["metric"] == metric) & metrics["run"].isin(list(labels))]
    curves: Dict[Tuple[int, str], List[Tuple[np.ndarray, np.ndarray]]] = {}
    for (run, index), run_data in data.groupby(["run", "index"], observed=True, sort=True):
        run_data = run_data.sort_values("step", kind="stable")
        x = run_data["step"].to_numpy(dtype=np.float64)
        y = ema(run_data["value"].to_numpy(dtype=np.float64), smoothing)
        curves.setdefault((int(index), labels[run]), []).append((x, y))
    return curves


def final_scores(metrics: pd.DataFrame, labels: Dict[str, str], last_fraction: float = 0.1, metric_names: Optional[Sequence[str]] = None) -> pd.DataFrame:
    """
    Mean of the last fraction of each run's points (by step), then mean, std and number of runs per group.
    Vector metrics get one row per element, named 'metric[i]'.
    """
    scores = run_final_scores(metrics, list(labels), last_fraction, metric_names)
    if scores.empty:
        return pd.DataFrame(columns=["group", "metric", "mean", "std", "runs"])
    scores["group"] = scores["run"].map(labels)
    return scores.groupby(["group", "metric"], sort=True)["score"].agg(mean="mean", std="std", runs="count").reset_index()


def run_final_scores(metrics: pd.DataFrame, runs: Sequence[str], last_fraction: float = 0.1,
                     metric_names: Optional[Sequence[str]] = None) -> pd.DataFrame:
    """
    Final score of each run and metric: mean of the last fraction of its points (by step). Columns run, metric, score;
    vector metrics get one row per element, named 'metric[i]'.
    """
    data = metrics[metrics["run"].isin(list(runs))]
    if metric_names is not None:
        data = data[data["metric"].isin(list(metric_names))]
    rows = []
    for (run, metric, index), run_data in data.groupby(["run", "metric", "index"], observed=True, sort=True):
        values = run_data.sort_values("step", kind="stable")["value"].to_numpy(dtype=np.float64)
        last = values[-max(1, math.ceil(len(values) * last_fraction)):]
        name = metric if index == SCALAR_INDEX else f"{metric}[{index}]"
        rows.append({"run": run, "metric": name, "score": np.nanmean(last) if np.any(~np.isnan(last)) else np.nan})
    return pd.DataFrame(rows, columns=["run", "metric", "score"])
