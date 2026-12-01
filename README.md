# runlog

Local experiment logging without TensorBoard or W&B: runs are plain JSON lines, load into pandas in one call, and
are browsed with a [marimo](https://marimo.io) dashboard.

## Format

One directory per run:

```
runs/<run_name>/config.json    {"config": {...}, "meta": {"start_time", "command", "host", "git_commit"}}
runs/<run_name>/metrics.jsonl  one JSON object per log call
```

```json
{"losses/q_loss": 0.12, "global_step": 4000, "_time": 12.3}
{"metrics/episode_vector_reward": [37.8, 33.9, 26.1], "episode": 40, "_time": 12.4}
{"eval/morl/front": [[0.7, -1.0], [8.2, -3.0]], "global_step": 8000, "_time": 30.1}
```

- Values are numbers, lists of numbers (vector metrics) or any other JSON value (e.g. a Pareto front).
- The x-axis of a record is the first key it contains from `global_step`, `timesteps`, `step`, `episode`,
  `iteration`. Records without one are indexed by their position (`_count`).
- `_time` is the number of seconds since the logger started.

## Logging

```python
from runlog import Logger

logger = Logger(f"runs/{run_name}", config=vars(args))   # dict, dataclass, namespace or JSON string
logger.log({"losses/q_loss": loss.item(), "timesteps": t})
logger.add_scalar("charts/episodic_return", ret, global_step)   # SummaryWriter-compatible
logger.close()
```

numpy values and torch tensors are converted automatically. To keep TensorBoard (e.g. for wandb's
`sync_tensorboard`), pass `mirrors=[SummaryWriter(...)]`: every numeric scalar is forwarded to it.

## Analysis

```python
from runlog import load_runs, final_scores, group_labels

runs = load_runs("runs")
runs.configs   # one row per run: config columns + meta.*
runs.metrics   # long format: run, metric, step_key, step, index (-1 for scalars), value, time
runs.arrays    # other values (e.g. Pareto fronts): run, metric, step_key, step, value, time

labels = group_labels(runs.configs, runs.configs["run"], ["exp_name"])   # average over seeds
final_scores(runs.metrics, labels, last_fraction=0.1)
```

Files are cached by modification time, so reloading only parses runs that changed.

For large collections, index the runs first and load only some of them:

```python
from runlog import load_configs, load_runs

configs = load_configs("results")      # configs and meta.size_mb only: seconds even for GBs of logs
picked = configs[configs["meta.prefix"] == "cartpoleconfigsfdqngaussianprocess"]["run"]
runs = load_runs("results", runs=picked)
```

The dashboard does the same: the runs table is built from the index and metrics are loaded for the selected runs
(every run without a selection when they add up to less than 2 GB).

## Dashboard

```bash
pip install -e ".[dashboard]"
runlog dashboard runs          # read-only app in the browser
runlog dashboard runs --edit   # open the notebook in marimo's editor to customise it
```

- **Runs**: config table (columns that differ between runs; toggle for all), select rows to filter.
- **Metrics**: filter by name, group runs by config columns (mean with a 95% CI or std band across the other
  runs, e.g. seeds), smoothing, one line per element for vector metrics, auto refresh for live runs.
- **Final scores**: mean of the last points of each run, then mean, std and run count per group.
- **Fronts**: any metric whose values are lists of points (e.g. a Pareto front), per step, against a reference.

## Logs of the previous logger

Files named `<prefix>_log_performance_<%d_%b_%Y_%H_%M_%S_%f>[suffix].csv` (e.g.
`cartpoleconfigsfdqngaussianprocess_log_performance_01_Feb_2025_14_40_02_180625.csv`) are runs too: `load_runs` and
the dashboard read them directly, next to runlog runs.

```bash
runlog dashboard ../gaussian_successor_features/results
```

- The config comes from the `config` lines of the file (all of them in `meta.all_configs` when there are several).
- `meta.prefix` (environment and config class) and `meta.start_time` come from the file name; group runs by
  `meta.prefix` in the dashboard.
- Both line kinds are parsed (a python dict repr inside a JSON string, and plain JSON), including `nan`/`inf`
  values; lines that cannot be parsed are reported instead of dropped silently.

Reading the old format is slower than JSON lines. To convert files once:

```bash
runlog convert-legacy results/*.csv --out runs_legacy
```
