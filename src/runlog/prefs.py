"""
Dashboard settings (custom groups, grouping, filters, selected runs...) saved per runs directory. They are stored
outside the runs directory, so the dashboard never writes next to the logs: in $RUNLOG_STATE_DIR, else
$XDG_CONFIG_HOME/runlog, else ~/.config/runlog, one JSON file per runs directory.
"""
import hashlib
import json
import os
import warnings
from pathlib import Path


def prefs_path(logdir: str) -> Path:
    root = os.environ.get("RUNLOG_STATE_DIR")
    if not root:
        root = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config") / "runlog"
    key = hashlib.sha1(os.path.abspath(logdir).encode()).hexdigest()[:16]
    return Path(root) / "dashboards" / f"{key}.json"


def load_prefs(logdir: str) -> dict:
    """The saved settings of a runs directory, {} when there are none or they cannot be read (with a warning)."""
    path = prefs_path(logdir)
    try:
        data = json.loads(path.read_text())
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as error:
        warnings.warn(f"Ignoring the dashboard settings in {path}: {error}")
        return {}
    prefs = data.get("prefs") if isinstance(data, dict) else None
    return prefs if isinstance(prefs, dict) else {}


def save_prefs(logdir: str, prefs: dict) -> bool:
    """Save the settings of a runs directory, atomically; returns False when the file already holds them."""
    path = prefs_path(logdir)
    text = json.dumps({"logdir": os.path.abspath(logdir), "prefs": prefs}, indent=1, sort_keys=True)
    try:
        if path.read_text() == text:
            return False
    except OSError:
        pass
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text)
    os.replace(temporary, path)
    return True
