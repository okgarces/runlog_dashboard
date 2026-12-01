"""
Load runs into long-format pandas DataFrames.

A run is either a directory written by runlog.Logger (config.json + metrics.jsonl) or a log file of the previous
logger ('<prefix>_log_performance_<date>.csv', see runlog.legacy), which is read directly.
"""
import json
import math
import os
import warnings
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Tuple, Union

import pandas as pd

from runlog.legacy import config_of_record, is_legacy_log, legacy_meta, parse_legacy_line
from runlog.logger import CONFIG_FILE, METRICS_FILE, STEP_KEYS, TIME_KEY

SCALAR_INDEX = -1
"""index of a scalar metric in the metrics table; elements of vector metrics use 0, 1, ..."""
COUNT_STEP_KEY = "_count"
"""step_key of records without any step key: the step is the number of previous values of that metric"""

METRIC_COLUMNS = ["run", "metric", "step_key", "step", "index", "value", "time"]
ARRAY_COLUMNS = ["run", "metric", "step_key", "step", "value", "time"]


@dataclass
class Runs:
    configs: pd.DataFrame
    """one row per run: run, the config flattened into columns (nested keys joined by '.'), meta.* columns"""
    metrics: pd.DataFrame
    """numbers and lists of numbers: run, metric, step_key, step, index (SCALAR_INDEX for scalars), value, time"""
    arrays: pd.DataFrame
    """any other value (e.g. a Pareto front as a list of points), kept as python objects: run, metric, step_key, step, value, time"""


@dataclass
class _Parsed:
    metrics: pd.DataFrame
    arrays: pd.DataFrame
    configs: List[Dict] = field(default_factory=list)
    """configs found inside the file (legacy logs only)"""


def find_runs(root: str) -> List[str]:
    """
    Run directories (containing metrics.jsonl) and legacy log files under root, root included.
    Hidden directories are skipped. Raises OSError when root does not exist or cannot be read, and warns about
    subdirectories that cannot be read (os.walk would skip them silently).
    """
    root = os.path.expanduser(root)
    if os.path.isfile(root):
        return [root] if is_legacy_log(root) else []
    os.listdir(root)  # FileNotFoundError / PermissionError with the path, instead of an empty result
    runs, errors = [], []
    for dirpath, dirnames, filenames in os.walk(root, onerror=errors.append):
        dirnames[:] = sorted(d for d in dirnames if not d.startswith("."))
        if METRICS_FILE in filenames:
            runs.append(dirpath)
        runs.extend(os.path.join(dirpath, filename) for filename in filenames if is_legacy_log(filename))
    for error in errors:
        warnings.warn(f"Cannot read {error.filename}: {error.strerror}")
    return sorted(runs)


def _metrics_path(run_path: str) -> str:
    return os.path.abspath(run_path if os.path.isfile(run_path) else os.path.join(run_path, METRICS_FILE))


_cache: Dict[str, Tuple[Tuple[int, int], _Parsed]] = {}


def _read(run_path: str) -> _Parsed:
    """
    Parsed file of a run, cached until the file changes, so reloading a live run is cheap.
    """
    path = _metrics_path(run_path)
    stat = os.stat(path)
    version = (stat.st_mtime_ns, stat.st_size)
    cached = _cache.get(path)
    if cached is None or cached[0] != version:
        cached = (version, _parse_metrics(path, legacy=is_legacy_log(path)))
        _cache[path] = cached
    return cached[1]


def _cached(run_path: str):
    """
    Parsed file of a run if it is cached and the file has not changed since, else None.
    """
    path = _metrics_path(run_path)
    cached = _cache.get(path)
    if cached is None:
        return None
    stat = os.stat(path)
    return cached[1] if cached[0] == (stat.st_mtime_ns, stat.st_size) else None


_LEGACY_CONFIG_PREFIX = b'{"config": '


_config_cache: Dict[str, Tuple[Tuple[int, int], List[Dict]]] = {}


def _scan_legacy_configs(path: str) -> List[Dict]:
    """
    Configs of a legacy log without parsing its metrics: only the lines starting with {"config": are parsed, found
    with a byte search (~2 GB/s; faster than mmap or a regex). Cached until the file changes.
    """
    path = os.path.abspath(path)
    stat = os.stat(path)
    version = (stat.st_mtime_ns, stat.st_size)
    cached = _config_cache.get(path)
    if cached is not None and cached[0] == version:
        return cached[1]

    with open(path, "rb") as f:
        data = f.read()
    configs = []
    position = data.find(_LEGACY_CONFIG_PREFIX)
    while position != -1:
        end = data.find(b"\n", position)
        end = len(data) if end == -1 else end
        if position == 0 or data[position - 1:position] == b"\n":
            try:
                config = config_of_record(parse_legacy_line(data[position:end].decode("utf-8")))
            except (ValueError, SyntaxError):
                config = None
            if config is not None:
                configs.append(config)
        position = data.find(_LEGACY_CONFIG_PREFIX, end)
    _config_cache[path] = (version, configs)
    return configs


def _run_name(run_path: str) -> str:
    name = os.path.basename(os.path.normpath(run_path))
    return name[:-len(".csv")] if is_legacy_log(name) else name


def read_config(run_path: str) -> Dict:
    """
    {"config": {...}, "meta": {...}} of a run. For a legacy log, the config is the first one in the file (all of them
    are in meta.all_configs when there are several) and meta holds the prefix and start time of the file name.
    """
    if is_legacy_log(run_path):
        configs = _cached(run_path).configs if _cached(run_path) is not None else _scan_legacy_configs(run_path)
        meta = legacy_meta(run_path)
        if len(configs) > 1:
            meta["all_configs"] = configs
        return {"config": configs[0] if configs else {}, "meta": meta}
    path = os.path.join(run_path, CONFIG_FILE)
    if not os.path.exists(path):
        return {"config": {}, "meta": {}}
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def read_metrics(run_path: str, run: str = None) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    (metrics, arrays) of one run directory or legacy log file.
    """
    run = run if run is not None else _run_name(run_path)
    parsed = _read(run_path)
    return parsed.metrics.assign(run=run)[METRIC_COLUMNS], parsed.arrays.assign(run=run)[ARRAY_COLUMNS]


def _is_number(value) -> bool:
    return value is None or isinstance(value, (int, float))


def _parse_metrics(path: str, legacy: bool = False) -> _Parsed:
    metrics = {column: [] for column in METRIC_COLUMNS if column != "run"}
    arrays = {column: [] for column in ARRAY_COLUMNS if column != "run"}
    configs = []
    counts: Dict[str, int] = {}
    malformed = 0

    with open(path, encoding="utf-8") as f:
        lines = f.readlines()

    for line_number, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            record = parse_legacy_line(line) if legacy else json.loads(line)
        except (ValueError, SyntaxError):
            # The last line of a run that is still writing can be incomplete.
            if line_number != len(lines) - 1:
                malformed += 1
            continue
        if not isinstance(record, dict):
            malformed += 1
            continue
        if legacy:
            config = config_of_record(record)
            if config is not None:
                configs.append(config)
                continue

        step_key = next((key for key in STEP_KEYS if key in record), None)
        time = record.get(TIME_KEY, math.nan)
        for key, value in record.items():
            if key == step_key or key == TIME_KEY:
                continue
            if step_key is None:
                key_step_key, step = COUNT_STEP_KEY, counts.get(key, 0)
                counts[key] = step + 1
            else:
                key_step_key, step = step_key, record[step_key]

            if _is_number(value):
                values = [(SCALAR_INDEX, value)]
            elif isinstance(value, list) and all(_is_number(v) for v in value):
                values = list(enumerate(value))
            else:
                for column, column_value in zip(("metric", "step_key", "step", "value", "time"), (key, key_step_key, step, value, time)):
                    arrays[column].append(column_value)
                continue

            for index, element in values:
                metrics["metric"].append(key)
                metrics["step_key"].append(key_step_key)
                metrics["step"].append(step)
                metrics["index"].append(index)
                metrics["value"].append(math.nan if element is None else float(element))
                metrics["time"].append(time)

    if malformed:
        warnings.warn(f"{path}: skipped {malformed} malformed lines")

    metrics = pd.DataFrame(metrics)
    for column in ("metric", "step_key"):
        metrics[column] = metrics[column].astype("category")
    return _Parsed(metrics=metrics, arrays=pd.DataFrame(arrays), configs=configs)


def _flatten(value: Dict, prefix: str = "") -> Dict:
    flat = {}
    for key, item in value.items():
        if isinstance(item, dict) and item:
            flat.update(_flatten(item, f"{prefix}{key}."))
        else:
            flat[f"{prefix}{key}"] = item
    return flat


def _flatten_config(config: Dict) -> Dict:
    flat = _flatten(config) if config else {}
    # Lists and dicts become strings so the columns can be grouped and compared.
    return {key: json.dumps(value) if isinstance(value, (list, dict)) else value for key, value in flat.items()}


def _discover(roots: Union[str, Iterable[str]]) -> List[Tuple[str, str]]:
    """
    (run name, run path) of every run under the roots. Run names are paths relative to their root without the '.csv'
    of legacy logs, prefixed by the root name when several roots are given.
    """
    roots = [roots] if isinstance(roots, (str, os.PathLike)) else list(roots)
    roots = [os.path.expanduser(root) for root in roots]
    found = []
    for root in roots:
        for run_path in find_runs(root):
            run = os.path.relpath(run_path, root)
            run = _run_name(root) if run == "." else (run[:-len(".csv")] if is_legacy_log(run) else run)
            if len(roots) > 1:
                run = f"{os.path.basename(os.path.abspath(root))}/{run}"
            found.append((run, run_path))
    return found


def _config_row(run: str, run_path: str) -> Dict:
    config = read_config(run_path)
    return {
        "run": run,
        **_flatten_config(config.get("config", {})),
        **{f"meta.{key}": value for key, value in _flatten_config(config.get("meta", {})).items()},
        "meta.size_mb": round(os.path.getsize(_metrics_path(run_path)) / 1e6, 2),
    }


def load_configs(roots: Union[str, Iterable[str]] = "runs") -> pd.DataFrame:
    """
    One row per run (config columns and meta.*, including meta.size_mb) without loading any metrics, so large
    collections can be browsed before choosing the runs to load with load_runs(roots, runs=...).
    """
    rows = [_config_row(run, run_path) for run, run_path in _discover(roots)]
    return pd.DataFrame(rows, columns=None if rows else ["run"])


def load_runs(roots: Union[str, Iterable[str]] = "runs", runs: Iterable[str] = None) -> Runs:
    """
    Load the runs under one or several root directories (or legacy log files): every run, or only the run names in
    runs (as given by load_configs).
    """
    found = _discover(roots)
    if runs is not None:
        wanted = set(runs)
        found = [(run, run_path) for run, run_path in found if run in wanted]
    configs, metrics, arrays = [], [], []
    for run, run_path in found:
        # Metrics first: the config of a legacy log then comes from the parsed file instead of a second scan.
        run_metrics, run_arrays = read_metrics(run_path, run)
        metrics.append(run_metrics)
        arrays.append(run_arrays)
        configs.append(_config_row(run, run_path))

    configs = pd.DataFrame(configs, columns=None if configs else ["run"])
    metrics = pd.concat(metrics, ignore_index=True) if metrics else pd.DataFrame(columns=METRIC_COLUMNS)
    arrays = pd.concat(arrays, ignore_index=True) if arrays else pd.DataFrame(columns=ARRAY_COLUMNS)
    for column in ("run", "metric", "step_key"):
        metrics[column] = metrics[column].astype("category")
    return Runs(configs=configs, metrics=metrics, arrays=arrays)
