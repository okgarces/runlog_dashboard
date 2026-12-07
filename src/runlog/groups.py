"""
Custom run groups: each run can be put in a group path such as 'dqn/gaussian-prior'. The path is the config column
meta.group, and each of its levels a column meta.group.1, meta.group.2, ..., so runs can be compared and averaged at
any level of the hierarchy, like any other config column.
"""
import re
from collections import Counter
from typing import Dict, Mapping, Sequence

import pandas as pd

GROUP_COLUMN = "meta.group"
UNGROUPED = "(none)"
_LEVEL = re.compile(r"^meta\.group\.(\d+)$")
_TEMPLATE = re.compile(r"\{([^{}]+)\}")


def is_group_level(column: str) -> bool:
    return bool(_LEVEL.match(column))


def group_level_columns(configs: pd.DataFrame):
    return sorted((column for column in configs.columns if is_group_level(column)), key=lambda c: int(_LEVEL.match(c)[1]))


def normalize_path(path: str) -> str:
    """'a / b//c ' -> 'a/b/c'."""
    return "/".join(part.strip() for part in str(path).split("/") if part.strip())


def format_path(template: str, row: pd.Series) -> str:
    """
    Group path of one run: {column} in the template is replaced by the run's value of that config column, e.g.
    '{meta.algorithm}/lr={lr}'. A '/' inside a value is replaced by '-' so that it does not add a level.
    Raises KeyError for an unknown column.
    """
    def value(match):
        column = match.group(1).strip()
        if column not in row.index:
            raise KeyError(column)
        return str(row[column]).replace("/", "-")

    return normalize_path(_TEMPLATE.sub(value, template))


def template_columns(template: str):
    """The config columns that a group template refers to: '{meta.algorithm}/lr={lr}' -> ['meta.algorithm', 'lr']."""
    return [match.group(1).strip() for match in _TEMPLATE.finditer(template)]


def assign_groups(groups: Mapping[str, str], configs: pd.DataFrame, runs: Sequence[str], template: str) -> Dict[str, str]:
    """
    New run -> path mapping where runs are moved to the group given by template (see format_path), or removed from
    their group when it gives an empty path.
    """
    rows = configs.set_index("run")
    updated = dict(groups)
    for run in runs:
        path = format_path(template, rows.loc[run])
        if path:
            updated[run] = path
        else:
            updated.pop(run, None)
    return updated


def add_group_columns(configs: pd.DataFrame, groups: Mapping[str, str]) -> pd.DataFrame:
    """
    configs with meta.group (the path of each run, UNGROUPED when it has none) and one column per level of the
    deepest path; levels that a shorter path does not have are UNGROUPED too.
    """
    paths = [groups.get(run, "") for run in configs["run"]]
    parts = [path.split("/") if path else [] for path in paths]
    result = configs.copy()
    result[GROUP_COLUMN] = [path or UNGROUPED for path in paths]
    for level in range(max(map(len, parts), default=0)):
        result[f"{GROUP_COLUMN}.{level + 1}"] = [p[level] if level < len(p) else UNGROUPED for p in parts]
    return result


def group_counts(groups: Mapping[str, str], runs: Sequence[str]) -> pd.DataFrame:
    """
    One row per group at every level ('sac', 'sac/gaussian', ...) with its number of runs (subgroups included), in
    path order so the hierarchy reads top-down; runs without a group are counted in UNGROUPED, first.
    """
    counts = Counter()
    for run in runs:
        parts = (groups.get(run) or UNGROUPED).split("/")
        counts.update("/".join(parts[:depth]) for depth in range(1, len(parts) + 1))
    order = sorted(counts, key=lambda path: (path != UNGROUPED, path.split("/")))
    return pd.DataFrame({"group": order, "level": [path.count("/") + 1 for path in order],
                         "runs": [counts[path] for path in order]})


def in_group(paths: pd.Series, group: str) -> pd.Series:
    """Whether each path (a meta.group column) is the group or one of its subgroups."""
    return (paths == group) | paths.str.startswith(group + "/")


def match_rows(table: pd.DataFrame, query: str) -> pd.Series:
    """Rows whose values contain every space-separated term of query, ignoring case: 'sac 0.001'."""
    text = table.astype(str).apply(" ".join, axis=1).str.lower()
    keep = pd.Series(True, index=table.index)
    for term in query.lower().split():
        keep &= text.str.contains(term, regex=False)
    return keep
