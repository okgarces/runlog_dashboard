"""
Logs of the previous logger (gaussian_successor_features/utils/logger.py), read directly or converted into runs.

Files are named '<prefix>_log_performance_<%d_%b_%Y_%H_%M_%S_%f>[suffix].csv' and hold one JSON value per line:
    {"config": "<config as a JSON string>"}                       config, once per task
    "{'metrics/episode_reward/source_task_0': 37.8, 'episode': 40}"   to_str=True: a python dict repr inside a JSON string
    {"metrics/weights_reward_mapper/source_task_0": [0.1, 0.2]}       to_str=False: plain JSON
"""
import ast
import json
import os
import re
from datetime import datetime
from typing import Dict, Optional, Tuple

from runlog.logger import CONFIG_FILE, METRICS_FILE, to_json

LEGACY_PATTERN = re.compile(
    r"^(?:(?P<prefix>.+)_)?log_performance_(?P<date>\d{2}_[A-Za-z]{3}_\d{4}_\d{2}_\d{2}_\d{2}_\d{6})(?P<suffix>.*)\.csv$"
)
LEGACY_DATE_FORMAT = "%d_%b_%Y_%H_%M_%S_%f"


def is_legacy_log(path: str) -> bool:
    return LEGACY_PATTERN.match(os.path.basename(path)) is not None


def legacy_meta(path: str) -> Dict:
    """
    Run information encoded in the file name: prefix (the lower-cased config class name, '<env>config<algorithm>',
    e.g. gotoavoidconfighgpi), split into env (gotoavoid) and algorithm (hgpi), and the start time.
    """
    match = LEGACY_PATTERN.match(os.path.basename(path))
    meta = {"source": os.path.abspath(path), "format": "legacy"}
    if match is None:
        return meta
    meta["prefix"] = match.group("prefix") or ""
    env, separator, algorithm = meta["prefix"].partition("config")
    if separator and env and algorithm:
        meta["env"], meta["algorithm"] = env, algorithm
    try:
        meta["start_time"] = datetime.strptime(match.group("date"), LEGACY_DATE_FORMAT).isoformat()
    except ValueError:
        pass
    return meta


class _NonFiniteFloats(ast.NodeTransformer):
    """
    repr() writes nan and inf as bare names, which ast.literal_eval rejects.
    """

    def visit_Name(self, node):
        if node.id in ("nan", "inf"):
            return ast.copy_location(ast.Constant(float(node.id)), node)
        return node


def _parse_python_repr(text: str):
    # Without double quotes, every string was single quoted and contains no quote, so swapping the quotes gives
    # the same value as JSON, which parses ~10x faster than ast.literal_eval.
    if '"' not in text:
        try:
            return json.loads(text.replace("'", '"'))
        except json.JSONDecodeError:
            pass
    return ast.literal_eval(_NonFiniteFloats().visit(ast.parse(text, mode="eval")))


def parse_legacy_line(line: str) -> Dict:
    """
    One line of a legacy log as a dict. Raises ValueError or SyntaxError when it cannot be parsed.
    """
    record = json.loads(line)
    if isinstance(record, str):
        record = _parse_python_repr(record)
    if not isinstance(record, dict):
        raise ValueError(f"not a dict: {type(record).__name__}")
    return record


def config_of_record(record: Dict) -> Optional[Dict]:
    """
    The config of a {"config": ...} record, None for any other record.
    """
    if set(record) != {"config"}:
        return None
    config = record["config"]
    return json.loads(config) if isinstance(config, str) else config


def convert_legacy_log(path: str, out_dir: str, overwrite: bool = False) -> Tuple[str, int]:
    """
    Write <out_dir>/<file name without extension>/{config.json, metrics.jsonl}. Reading the converted run is faster
    than reading the legacy file, which load_runs also supports directly.
    Returns the run directory and the number of lines that could not be parsed.
    Files with several configs (several tasks trained in sequence) keep the first one as config and all of them in
    meta.all_configs.
    """
    run_dir = os.path.join(out_dir, os.path.splitext(os.path.basename(path))[0])
    metrics_path = os.path.join(run_dir, METRICS_FILE)
    if os.path.exists(metrics_path) and not overwrite:
        raise FileExistsError(f"{metrics_path} already exists (use overwrite=True)")
    os.makedirs(run_dir, exist_ok=True)

    configs, failed = [], 0
    with open(path, encoding="utf-8") as source, open(metrics_path, "w", encoding="utf-8") as target:
        for line in source:
            if not line.strip():
                continue
            try:
                record = parse_legacy_line(line)
            except (ValueError, SyntaxError):
                failed += 1
                continue
            config = config_of_record(record)
            if config is not None:
                configs.append(config)
                continue
            target.write(json.dumps(record, default=to_json) + "\n")

    meta = {**legacy_meta(path), "converted_from": "legacy"}
    meta.pop("format")
    if len(configs) > 1:
        meta["all_configs"] = configs
    with open(os.path.join(run_dir, CONFIG_FILE), "w", encoding="utf-8") as f:
        json.dump({"config": configs[0] if configs else {}, "meta": meta}, f, indent=2)
    return run_dir, failed
