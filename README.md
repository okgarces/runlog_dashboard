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

The dashboard does the same: the runs table is built from the index, and metrics are loaded only for the groups and
runs you choose (nothing is loaded until you do).

## Dashboard

```bash
pip install -e ".[dashboard]"
runlog dashboard runs          # read-only app in the browser
runlog dashboard runs --edit   # open the notebook in marimo's editor to customise it
```

- **Runs**: config table (columns that differ between runs; toggle for all), select rows to filter.
  *Load the runs of groups* loads every run of the chosen groups (e.g. one environment each), together with the
  selected rows, with no size limit since it is an explicit choice; *Clear selection* unticks every row. The line
  under the table says how many runs are loaded, by top-level group. A selection is loaded once: moving runs between
  groups or changing a chart does not reload it. Nothing is loaded until groups are chosen or rows are selected; the
  choice is saved with the other settings of the directory, so the next start loads the same runs.
- **Metrics**: filter by name, group runs by config columns (mean with a 95% CI or std band across the other
  runs, e.g. seeds), smoothing, one line per element for vector metrics, auto refresh for live runs.
- **Groups** (first; its *Show* switch hides it): put runs in groups such as `dqn/gaussian-prior`. Each level of the path is a column (`meta.group.1`,
  `meta.group.2`, ...) to compare by. In the tree, check a group to show its runs and use its switch to open its
  subgroups. *Show runs matching* filters the table (e.g. `sac 0.001`). *Move* and *Ungroup* apply to the selected
  runs, or to every run shown when none is selected, so thousands of runs can be moved at once. `{column}` in the
  group takes each run's value: `{meta.algorithm}/lr={lr}` groups every run in one click.
- **Hierarchical grouping**: *compare by* lists the levels in order (e.g. `meta.group.1`, `meta.group.2`, `lr`).
  *Average at level* chooses how deep to split and averages over the rest. With two or more levels, a top-level group
  keeps one color and its subgroups differ by line style.
- **Show groups or runs**: *Groups* draws the mean of each group with its band (95% CI or std) after smoothing;
  *Runs* draws every run on its own, colored by its group and dashed within it, with the legend listed by group, to
  compare runs within groups.
- **Final scores**: mean of the last points of each run, then mean, std and run count per group.
- **Aggregate statistics** (with *compare by* set): for one score, the final score of each run, optionally
  normalized (min-max per task, or a reference range such as random = 0 and expert = 1), then per group the mean,
  median, interquartile mean (IQM) and optimality gap with 95% stratified bootstrap confidence intervals, as a table
  and an interval plot. Runs are resampled within each task, a config column such as `meta.env` (Agarwal et al.,
  2021, *Deep Reinforcement Learning at the Edge of the Statistical Precipice*). The same functions are in
  `runlog.stats` for notebooks: `normalize_scores`, `aggregate_scores`, `stratified_bootstrap`, `iqm`.
- **Saved settings**: groups, compare by, level, the view, metric filter and selection, smoothing, band, the selected
  runs and the statistics options
  are saved for each runs directory and restored on the next start. They are stored outside the runs directory, in
  `$RUNLOG_STATE_DIR`, else `$XDG_CONFIG_HOME/runlog`, else `~/.config/runlog`, so the dashboard never writes next to
  your logs.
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
