"""
JSON-lines experiment logger.

Each run is a directory with two files:
    config.json    {"config": {...}, "meta": {...}}, written once
    metrics.jsonl  one flat JSON object per log call, e.g.
                   {"losses/q_loss": 0.12, "metrics/vector_reward": [1.0, -3.0], "global_step": 4000, "_time": 12.3}

Values are numbers, lists of numbers (vector metrics) or any other JSON value (e.g. a Pareto front as a list of
points). The x-axis of a record is the first key of STEP_KEYS it contains.
"""
import dataclasses
import json
import os
import socket
import subprocess
import sys
import time
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, Optional

CONFIG_FILE = "config.json"
METRICS_FILE = "metrics.jsonl"
STEP_KEYS = ("global_step", "timesteps", "step", "episode", "iteration")
TIME_KEY = "_time"


def to_json(value):
    """
    json.dumps fallback for numpy scalars and arrays, and torch tensors.
    """
    if hasattr(value, "tolist"):
        return value.tolist()
    if hasattr(value, "item"):
        return value.item()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def _as_dict(config) -> Dict[str, Any]:
    if config is None:
        return {}
    if isinstance(config, str):
        return json.loads(config)
    if dataclasses.is_dataclass(config):
        return dataclasses.asdict(config)
    if isinstance(config, dict):
        return dict(config)
    return dict(vars(config))


def _git_commit() -> Optional[str]:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, timeout=5, check=True
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


class Logger:
    """
    Writes config.json and metrics.jsonl into log_dir.

    The API covers both styles in use:
        logger.log({"losses/q_loss": 0.1, "timesteps": 100})       # dict per call
        logger.add_scalar("losses/q_loss", 0.1, global_step=100)   # tensorboard SummaryWriter style

    mirrors: objects with add_scalar(tag, value, step) (e.g. a SummaryWriter, needed by wandb's sync_tensorboard)
    that receive every numeric scalar.
    """

    def __init__(self, log_dir: str, config=None, flush_secs: float = 5.0, mirrors: Iterable = ()):
        os.makedirs(log_dir, exist_ok=True)
        self.log_dir = log_dir
        self.metrics_path = os.path.join(log_dir, METRICS_FILE)
        self.config_path = os.path.join(log_dir, CONFIG_FILE)
        self.flush_secs = flush_secs
        self.mirrors = list(mirrors)

        self._start_time = time.time()
        self._last_flush = self._start_time
        self._file = open(self.metrics_path, "a", encoding="utf-8")
        if config is not None:
            self.log_config(config)

    def log_config(self, config, **meta):
        """
        Write config.json. config can be a dict, a dataclass, an argparse/tyro namespace or a JSON string.
        """
        meta = {
            "start_time": datetime.fromtimestamp(self._start_time, timezone.utc).isoformat(),
            "command": " ".join(sys.argv),
            "host": socket.gethostname(),
            "git_commit": _git_commit(),
            **meta,
        }
        with open(self.config_path, "w", encoding="utf-8") as f:
            json.dump({"config": _as_dict(config), "meta": meta}, f, indent=2, default=to_json)

    def log(self, record: Dict[str, Any], step=None, step_key: str = "global_step"):
        """
        Append one record. The step can be inside the record (any key of STEP_KEYS) or passed as step.
        """
        record = dict(record)
        if step is not None:
            record[step_key] = step
        record[TIME_KEY] = round(time.time() - self._start_time, 3)
        self._file.write(json.dumps(record, default=to_json) + "\n")

        if self.mirrors:
            record_step_key = next((key for key in STEP_KEYS if key in record), None)
            mirror_step = record[record_step_key] if record_step_key else None
            for key, value in record.items():
                if key in (record_step_key, TIME_KEY):
                    continue
                if isinstance(value, (int, float)) or (hasattr(value, "item") and getattr(value, "ndim", 0) == 0):
                    for mirror in self.mirrors:
                        mirror.add_scalar(key, value, mirror_step)

        if time.time() - self._last_flush > self.flush_secs:
            self.flush()

    def add_scalar(self, tag: str, scalar_value, global_step=None):
        self.log({tag: scalar_value}, step=global_step)

    def flush(self):
        self._file.flush()
        self._last_flush = time.time()
        for mirror in self.mirrors:
            if hasattr(mirror, "flush"):
                mirror.flush()

    def close(self):
        if not self._file.closed:
            self._file.close()
        for mirror in self.mirrors:
            if hasattr(mirror, "close"):
                mirror.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
