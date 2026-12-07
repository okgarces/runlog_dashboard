"""
Aggregate performance across runs and tasks with stratified bootstrap confidence intervals, as in
Agarwal et al. 2021, "Deep Reinforcement Learning at the Edge of the Statistical Precipice" (rliable): mean, median,
interquartile mean (IQM) and optimality gap of (optionally normalized) final scores, per group.
"""
from typing import Callable, Dict, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

NORMALIZATIONS = ("none", "min-max per task", "reference range")


def iqm(scores: np.ndarray, axis: int = -1) -> np.ndarray:
    """Interquartile mean: mean of the middle 50% of the scores (25% trimmed on each side, as scipy's trim_mean)."""
    scores = np.sort(scores, axis=axis)
    n = scores.shape[axis]
    cut = int(0.25 * n)
    return np.take(scores, np.arange(cut, n - cut), axis=axis).mean(axis=axis)


def optimality_gap(scores: np.ndarray, axis: int = -1, threshold: float = 1.0) -> np.ndarray:
    """Mean shortfall from the threshold (1 for normalized scores): lower is better."""
    return np.maximum(threshold - scores, 0.0).mean(axis=axis)


AGGREGATES: Dict[str, Callable[..., np.ndarray]] = {
    "Mean": lambda scores, axis=-1: np.mean(scores, axis=axis),
    "Median": lambda scores, axis=-1: np.median(scores, axis=axis),
    "IQM": iqm,
    "Optimality gap": optimality_gap,
}


def stratified_bootstrap(samples: Sequence[np.ndarray], aggregate: Callable[..., np.ndarray], reps: int = 2000,
                         confidence: float = 0.95, seed: int = 0) -> Tuple[float, float, float]:
    """
    Point estimate and percentile confidence interval of aggregate over the pooled scores of all tasks. Each bootstrap
    sample draws, with replacement, as many runs as each task has from that task's runs (stratified by task).
    """
    samples = [np.asarray(task, dtype=np.float64) for task in samples if len(task)]
    point = float(aggregate(np.concatenate(samples)))
    rng = np.random.default_rng(seed)
    resampled = np.concatenate([task[rng.integers(0, len(task), size=(reps, len(task)))] for task in samples], axis=1)
    values = aggregate(resampled, axis=1)
    alpha = (1.0 - confidence) / 2.0
    low, high = np.quantile(values, [alpha, 1.0 - alpha])
    return point, float(low), float(high)


def normalize_scores(scores: pd.DataFrame, mode: str = "none", low: Optional[float] = None,
                     high: Optional[float] = None) -> pd.DataFrame:
    """
    scores has a 'task' and a 'score' column. 'min-max per task' maps the lowest score of each task (over every group)
    to 0 and the highest to 1; 'reference range' maps low to 0 and high to 1 (e.g. random and expert scores).
    """
    scores = scores.copy()
    if mode == "min-max per task":
        by_task = scores.groupby("task")["score"]
        span = (by_task.transform("max") - by_task.transform("min")).replace(0.0, np.nan)
        scores["score"] = ((scores["score"] - by_task.transform("min")) / span).fillna(0.0)
    elif mode == "reference range":
        if low is None or high is None or high == low:
            raise ValueError("the reference range needs two different scores")
        scores["score"] = (scores["score"] - low) / (high - low)
    elif mode != "none":
        raise ValueError(f"unknown normalization {mode!r}")
    return scores


def aggregate_scores(scores: pd.DataFrame, aggregates: Sequence[str] = tuple(AGGREGATES), reps: int = 2000,
                     confidence: float = 0.95, seed: int = 0) -> pd.DataFrame:
    """
    scores: one row per run with 'group', 'task' and 'score'. Returns one row per group and aggregate with the point
    estimate, its stratified bootstrap confidence interval, and the number of runs and tasks of the group.
    """
    rows = []
    scores = scores.dropna(subset=["score"])
    for group, group_scores in scores.groupby("group", sort=True):
        samples = [task["score"].to_numpy() for _, task in group_scores.groupby("task", sort=True)]
        for name in aggregates:
            value, low, high = stratified_bootstrap(samples, AGGREGATES[name], reps, confidence, seed)
            rows.append({"group": group, "aggregate": name, "value": value, "low": low, "high": high,
                         "runs": len(group_scores), "tasks": len(samples)})
    return pd.DataFrame(rows, columns=["group", "aggregate", "value", "low", "high", "runs", "tasks"])
