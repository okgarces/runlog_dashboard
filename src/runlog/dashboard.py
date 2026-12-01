import marimo

__generated_with = "0.25.1"
app = marimo.App(width="full", app_title="runlog")


@app.cell
def _():
    import marimo as mo
    import numpy as np

    from runlog import final_scores, group_labels, load_configs, load_runs
    from runlog.analysis import BANDS
    from runlog.plots import front_figure, metric_figure

    # Without a selection in the runs table, every run is loaded only when they add up to less than this.
    LOAD_ALL_LIMIT_MB = 2000
    # Run information that identifies what to compare: legacy logs are named '<env>config<algorithm>_log_performance_...'.
    GROUPABLE_META = ("meta.algorithm", "meta.env", "meta.prefix")
    return (
        BANDS,
        GROUPABLE_META,
        LOAD_ALL_LIMIT_MB,
        final_scores,
        front_figure,
        group_labels,
        load_configs,
        load_runs,
        metric_figure,
        mo,
        np,
    )


@app.cell
def _(mo):
    logdir = mo.ui.text(value=str(mo.cli_args().get("logdir") or "runs"), label="Runs directory", full_width=True)
    reload = mo.ui.run_button(label="Reload runs")
    refresh = mo.ui.refresh(options=["5s", "15s", "1m"], label="Auto refresh data")
    mo.vstack([
        mo.md("# Runs"),
        mo.hstack([logdir, reload, refresh], widths=[6, 1, 2], align="end"),
        mo.md("*Reload runs* picks up new runs and metrics; *auto refresh* only updates the data of the charts, so "
              "selections are kept.").style({"color": "#52514e", "font-size": "0.85rem"}),
    ])
    return logdir, refresh, reload


@app.cell
def _(load_configs, logdir, mo, reload):
    reload.value
    # Configs only (no metrics): fast even for thousands of runs. Metrics are loaded for the selected runs below.
    try:
        with mo.status.spinner(title="Indexing runs"):
            run_configs = load_configs(logdir.value)
    except OSError as error:
        _hint = (
            "\n\nOn macOS, folders such as Downloads and Desktop can only be read when the app that started marimo "
            "(e.g. your terminal) has access to them: System Settings → Privacy & Security → Files and Folders."
            if isinstance(error, PermissionError) else ""
        )
        mo.stop(True, mo.callout(mo.md(f"Cannot read `{error.filename or logdir.value}`: {error.strerror or error}.{_hint}"), kind="danger"))
    mo.stop(
        run_configs.empty,
        mo.callout(mo.md(
            f"No runs in `{logdir.value}`: looking for directories containing `metrics.jsonl` and legacy logs named "
            "`<prefix>_log_performance_<date>.csv`."
        ), kind="warn"),
    )
    return (run_configs,)


@app.cell
def _(mo):
    # Choices that must survive rebuilding their widgets, e.g. when other runs are selected or runs are reloaded.
    get_metrics, set_metrics = mo.state(None)
    get_group_by, set_group_by = mo.state([])
    return get_group_by, get_metrics, set_group_by, set_metrics


@app.cell
def _(mo):
    show_constant = mo.ui.switch(label="Show config columns that are equal in every run")
    return (show_constant,)


@app.cell
def _(mo, run_configs, show_constant):
    _always = ("run", "meta.env", "meta.algorithm", "meta.start_time", "meta.size_mb")
    _configs = run_configs
    if not show_constant.value and len(_configs) > 1:
        _configs = _configs[[
            column for column in _configs.columns
            if column in _always or (not column.startswith("meta.") and _configs[column].astype(str).nunique() > 1)
        ]]
    runs_table = mo.ui.table(
        _configs, selection="multi", page_size=10,
        label=f"{len(run_configs)} runs, {run_configs['meta.size_mb'].sum() / 1000:.1f} GB. Select the runs to load "
              "(search the table, e.g. by prefix or date).",
    )
    mo.vstack([show_constant, runs_table])
    return (runs_table,)


@app.cell
def _(LOAD_ALL_LIMIT_MB, mo, run_configs, runs_table):
    _selected = runs_table.value
    selected_runs = list(_selected["run"]) if len(_selected) else list(run_configs["run"])
    selected_mb = float(run_configs.set_index("run").loc[selected_runs, "meta.size_mb"].sum())
    mo.stop(
        not len(_selected) and selected_mb > LOAD_ALL_LIMIT_MB,
        mo.callout(mo.md(
            f"All {len(selected_runs)} runs add up to {selected_mb / 1000:.1f} GB: select the runs to load in the table "
            f"above (up to {LOAD_ALL_LIMIT_MB / 1000:.0f} GB are loaded without a selection)."
        ), kind="info"),
    )
    return selected_mb, selected_runs


@app.cell
def _(load_runs, logdir, mo, reload, selected_mb, selected_runs):
    reload.value
    # Metric names of the selected runs: the controls are built from them, so they are not reset by the auto refresh.
    with mo.status.spinner(title=f"Loading {len(selected_runs)} runs ({selected_mb:.0f} MB)"):
        loaded = load_runs(logdir.value, runs=selected_runs)
    return (loaded,)


@app.cell
def _(load_runs, loaded, logdir, refresh, selected_runs):
    refresh.value
    loaded
    # Only runs whose files changed are parsed again.
    runs = load_runs(logdir.value, runs=selected_runs)
    return (runs,)


@app.cell
def _(BANDS, GROUPABLE_META, get_group_by, mo, run_configs, set_group_by):
    _groupable = [column for column in GROUPABLE_META if column in run_configs.columns] + [
        column for column in run_configs.columns if column != "run" and not column.startswith("meta.")
    ]
    metric_filter = mo.ui.text(placeholder="e.g. eval/morl", label="Filter metrics")
    group_by = mo.ui.multiselect(
        options=_groupable,
        value=[column for column in get_group_by() if column in _groupable],
        on_change=set_group_by,
        label="Compare by (e.g. meta.algorithm, experiment; runs that only differ in the rest, e.g. seed, are averaged)",
    )
    band = mo.ui.dropdown(options=list(BANDS), value="95% CI", label="Band")
    smoothing = mo.ui.slider(0.0, 0.99, step=0.01, value=0.6, label="Smoothing", show_value=True)
    return band, group_by, metric_filter, smoothing


@app.cell
def _(get_metrics, loaded, metric_filter, mo, set_metrics):
    _names = sorted(map(str, loaded.metrics["metric"].unique()))
    _matching = [name for name in _names if metric_filter.value.lower() in name.lower()]
    # Keep the chosen metrics when other runs are loaded; metrics that the new runs do not have come back when
    # runs that have them are selected again.
    _chosen = _matching[:4] if get_metrics() is None else [name for name in get_metrics() if name in _names]
    metric_select = mo.ui.multiselect(
        options=sorted(set(_matching) | set(_chosen)),
        value=_chosen,
        on_change=set_metrics,
        label=f"Metrics ({len(_matching)} of {len(_names)})",
        full_width=True,
    )
    return (metric_select,)


@app.cell
def _(band, group_by, metric_filter, metric_select, mo, smoothing):
    mo.vstack([
        mo.md("## Metrics"),
        mo.hstack([metric_filter, group_by, band, smoothing], justify="start", gap=2, wrap=True),
        metric_select,
    ])
    return


@app.cell
def _(
    band,
    group_by,
    group_labels,
    metric_figure,
    metric_select,
    mo,
    run_configs,
    runs,
    selected_runs,
    smoothing,
):
    labels = group_labels(run_configs, selected_runs, group_by.value)
    # Order of the groups of the selected runs: each one gets its own color and line style, the same in every chart.
    label_order = sorted(set(labels.values()))
    mo.stop(not metric_select.value, mo.md("Select metrics above."))
    _figures = [
        metric_figure(runs.metrics, metric, labels, label_order, smoothing.value, band.value)
        for metric in metric_select.value
    ]
    mo.vstack([mo.hstack(_figures[i:i + 2], widths="equal") for i in range(0, len(_figures), 2)])
    return (labels,)


@app.cell
def _(mo):
    last_fraction = mo.ui.slider(0.01, 1.0, step=0.01, value=0.1, label="Last fraction of each run", show_value=True)
    return (last_fraction,)


@app.cell
def _(final_scores, labels, last_fraction, metric_select, mo, runs):
    _scores = final_scores(runs.metrics, labels, last_fraction.value, metric_select.value)
    mo.vstack([
        mo.md("## Final scores\nMean of the last points of each run, then mean, std and number of runs per group."),
        last_fraction,
        mo.ui.table(_scores, selection=None, page_size=20, format_mapping={"mean": "{:.4g}", "std": "{:.4g}"}),
    ])
    return


@app.cell
def _(loaded, mo, np):
    def _is_points(value):
        try:
            points = np.asarray(value, dtype=np.float64)
        except (TypeError, ValueError):
            return False
        return points.ndim == 2 and points.shape[1] >= 2

    _first_values = loaded.arrays.groupby("metric", sort=True)["value"].first() if len(loaded.arrays) else {}
    point_metrics = [metric for metric, value in dict(_first_values).items() if _is_points(value)]
    mo.stop(not point_metrics, mo.md("## Fronts\nNo metric whose values are lists of points (e.g. a Pareto front)."))

    _references = [metric for metric in point_metrics if any(word in metric for word in ("known", "reference", "true"))]
    _found = [metric for metric in point_metrics if metric not in _references] or point_metrics
    _point_runs = sorted(loaded.arrays.loc[loaded.arrays["metric"].isin(point_metrics), "run"].unique())
    front_metric = mo.ui.dropdown(point_metrics, value=_found[0], label="Points")
    reference_metric = mo.ui.dropdown(["(none)"] + point_metrics, value=_references[0] if _references else "(none)", label="Reference")
    front_run = mo.ui.dropdown(_point_runs, value=_point_runs[0], label="Run", searchable=True)
    return front_metric, front_run, reference_metric


@app.cell
def _(front_metric, front_run, mo, np, runs):
    _arrays = runs.arrays
    front_values = _arrays[(_arrays["run"] == front_run.value) & (_arrays["metric"] == front_metric.value)].sort_values("step")
    mo.stop(front_values.empty, mo.md(f"`{front_metric.value}` is not logged in `{front_run.value}`."))
    _steps = list(front_values["step"])
    front_step = mo.ui.slider(steps=_steps, value=_steps[-1], label=str(front_values["step_key"].iloc[0]), show_value=True, full_width=True)
    _dimension = np.asarray(front_values["value"].iloc[-1]).shape[1]
    x_objective = mo.ui.dropdown({f"objective {i + 1}": i for i in range(_dimension)}, value="objective 1", label="x")
    y_objective = mo.ui.dropdown({f"objective {i + 1}": i for i in range(_dimension)}, value="objective 2", label="y")
    return front_step, front_values, x_objective, y_objective


@app.cell
def _(
    front_figure,
    front_metric,
    front_run,
    front_step,
    front_values,
    mo,
    reference_metric,
    runs,
    x_objective,
    y_objective,
):
    _points = front_values.loc[front_values["step"] == front_step.value, "value"].iloc[-1]
    _reference = None
    if reference_metric.value != "(none)":
        _arrays = runs.arrays
        _candidates = _arrays[(_arrays["run"] == front_run.value) & (_arrays["metric"] == reference_metric.value)
                              & (_arrays["step"] <= front_step.value)].sort_values("step")
        _reference = _candidates["value"].iloc[-1] if len(_candidates) else None
    mo.vstack([
        mo.md("## Fronts"),
        mo.hstack([front_run, front_metric, reference_metric, x_objective, y_objective], justify="start", gap=2, wrap=True),
        front_step,
        front_figure(_points, _reference, (x_objective.value, y_objective.value),
                     title=f"{front_metric.value} at {front_step.value}"),
    ])
    return


if __name__ == "__main__":
    app.run()
