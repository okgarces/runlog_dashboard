import marimo

__generated_with = "0.25.1"
app = marimo.App(width="full", app_title="runlog")


@app.cell
def _():
    import marimo as mo
    import numpy as np

    from runlog import final_scores, group_labels, load_configs, load_runs
    from runlog.analysis import BANDS, run_final_scores
    from runlog.groups import (GROUP_COLUMN, add_group_columns, assign_groups, group_counts, group_level_columns,
                               in_group, match_rows, template_columns)
    from runlog.plots import front_figure, interval_figure, metric_figure
    from runlog.prefs import load_prefs, prefs_path, save_prefs
    from runlog.stats import NORMALIZATIONS, aggregate_scores, normalize_scores

    # Without a selection in the runs table, every run is loaded only when they add up to less than this.
    LOAD_ALL_LIMIT_MB = 2000
    # Run information that identifies what to compare: legacy logs are named '<env>config<algorithm>_log_performance_...'.
    GROUPABLE_META = ("meta.algorithm", "meta.env", "meta.prefix")
    HINT_STYLE = {"color": "#52514e", "font-size": "0.85rem"}
    # The last runs loaded, so that cells re-running with the same runs (e.g. after moving runs between groups) do
    # not load them again.
    RUN_CACHE = {}
    # Wide tables scroll inside the page instead of widening it.
    SCROLL_X = {"max-width": "100%", "min-width": "0", "overflow-x": "auto"}
    return (
        BANDS,
        GROUPABLE_META,
        GROUP_COLUMN,
        HINT_STYLE,
        LOAD_ALL_LIMIT_MB,
        NORMALIZATIONS,
        RUN_CACHE,
        SCROLL_X,
        add_group_columns,
        aggregate_scores,
        assign_groups,
        final_scores,
        front_figure,
        group_labels,
        group_counts,
        group_level_columns,
        in_group,
        interval_figure,
        load_configs,
        load_prefs,
        load_runs,
        match_rows,
        metric_figure,
        mo,
        normalize_scores,
        np,
        prefs_path,
        run_final_scores,
        save_prefs,
        template_columns,
    )


@app.cell
def _(HINT_STYLE, mo):
    logdir = mo.ui.text(value=str(mo.cli_args().get("logdir") or "runs"), label="Runs directory", full_width=True)
    reload = mo.ui.run_button(label="Reload runs")
    refresh = mo.ui.refresh(options=["5s", "15s", "1m"], label="Auto refresh data")
    mo.vstack([
        mo.md("# runlog"),
        mo.hstack([logdir, reload, refresh], widths=[6, 1, 2], align="end"),
        mo.md("*Reload runs* picks up new runs and metrics; *auto refresh* only updates the data of the charts, so "
              "selections are kept. Groups, grouping and filters are saved for each runs directory.").style(HINT_STYLE),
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
def _(load_prefs, logdir, mo):
    # Settings saved for this runs directory. Each widget starts from its state and writes back to it on change, so
    # choices survive rebuilding the widgets (other runs selected, runs reloaded) and restarting the dashboard.
    # One state per setting: changing one only re-runs the cells that use it.
    saved_prefs = {
        "groups": {}, "group_by": [], "level": None, "metric_filter": "", "metrics": None, "selected_runs": [],
        "show_constant": False, "smoothing": 0.6, "band": "95% CI", "last_fraction": 0.1, "show_groups": True,
        "view": "groups", "score_metric": None, "task_column": None, "normalization": "none", "reference": [0.0, 1.0],
        "load_groups": [],
    }
    saved_prefs.update({key: value for key, value in load_prefs(logdir.value).items() if key in saved_prefs})
    get_groups, set_groups = mo.state(dict(saved_prefs["groups"]))
    get_group_by, set_group_by = mo.state(list(saved_prefs["group_by"]))
    get_level, set_level = mo.state(saved_prefs["level"])
    get_metric_filter, set_metric_filter = mo.state(saved_prefs["metric_filter"])
    get_metrics, set_metrics = mo.state(saved_prefs["metrics"])
    get_selected, set_selected = mo.state(list(saved_prefs["selected_runs"]))
    get_show_constant, set_show_constant = mo.state(bool(saved_prefs["show_constant"]))
    get_smoothing, set_smoothing = mo.state(saved_prefs["smoothing"])
    get_band, set_band = mo.state(saved_prefs["band"])
    get_last_fraction, set_last_fraction = mo.state(saved_prefs["last_fraction"])
    get_show_groups, set_show_groups = mo.state(bool(saved_prefs["show_groups"]))
    get_view, set_view = mo.state(saved_prefs["view"])
    get_score_metric, set_score_metric = mo.state(saved_prefs["score_metric"])
    get_task_column, set_task_column = mo.state(saved_prefs["task_column"])
    get_normalization, set_normalization = mo.state(saved_prefs["normalization"])
    get_reference, set_reference = mo.state(list(saved_prefs["reference"]))
    get_load_groups, set_load_groups = mo.state(list(saved_prefs["load_groups"]))
    return (
        get_load_groups,
        set_load_groups,
        get_normalization,
        get_reference,
        get_score_metric,
        get_show_groups,
        get_task_column,
        get_view,
        set_normalization,
        set_reference,
        set_score_metric,
        set_show_groups,
        set_task_column,
        set_view,
        get_band,
        get_group_by,
        get_groups,
        get_last_fraction,
        get_level,
        get_metric_filter,
        get_metrics,
        get_selected,
        get_show_constant,
        get_smoothing,
        saved_prefs,
        set_band,
        set_group_by,
        set_groups,
        set_last_fraction,
        set_level,
        set_metric_filter,
        set_metrics,
        set_selected,
        set_show_constant,
        set_smoothing,
    )


@app.cell
def _(
    get_band,
    get_group_by,
    get_groups,
    get_last_fraction,
    get_level,
    get_load_groups,
    get_metric_filter,
    get_metrics,
    get_normalization,
    get_reference,
    get_score_metric,
    get_selected,
    get_show_constant,
    get_show_groups,
    get_smoothing,
    get_task_column,
    get_view,
    logdir,
    mo,
    prefs_path,
    save_prefs,
    saved_prefs,
):
    # Runs again only when a setting changes; nothing is written for a directory until one of its settings changes.
    _prefs = {
        "groups": get_groups(), "group_by": get_group_by(), "level": get_level(), "metric_filter": get_metric_filter(),
        "metrics": get_metrics(), "selected_runs": get_selected(), "show_constant": get_show_constant(),
        "smoothing": get_smoothing(), "band": get_band(), "last_fraction": get_last_fraction(),
        "show_groups": get_show_groups(), "view": get_view(), "score_metric": get_score_metric(),
        "task_column": get_task_column(), "normalization": get_normalization(), "reference": get_reference(),
        "load_groups": get_load_groups(),
    }
    if _prefs != saved_prefs or prefs_path(logdir.value).exists():
        try:
            save_prefs(logdir.value, _prefs)
        except OSError as _error:
            mo.output.replace(mo.callout(mo.md(f"Cannot save the dashboard settings: {_error}"), kind="warn"))
    return


@app.cell
def _(add_group_columns, get_groups, run_configs):
    # Configs with the custom group of each run: meta.group (its path) and one column per level, meta.group.1, ...
    # Kept apart from the runs table, so moving runs between groups does not reload any metrics.
    configs = add_group_columns(run_configs, get_groups())
    return (configs,)


@app.cell
def _(mo):
    # For this session only: the groups whose runs are shown, and the groups opened in the tree. The tree is rebuilt
    # by its own clicks (allow_self_loops): its handlers only run on a click, so this cannot loop.
    get_shown, set_shown = mo.state([], allow_self_loops=True)
    get_expanded, set_expanded = mo.state([], allow_self_loops=True)
    return get_expanded, get_shown, set_expanded, set_shown


@app.cell
def _(get_show_groups, mo, set_show_groups):
    show_groups = mo.ui.switch(value=get_show_groups(), on_change=set_show_groups, label="Show")
    return (show_groups,)


@app.cell
def _(mo):
    group_path = mo.ui.text(placeholder="e.g. dqn/gaussian-prior, or {meta.algorithm}/lr={lr}", label="Move to group",
                            full_width=True)
    run_filter = mo.ui.text(placeholder="e.g. sac 0.001", label="Show runs matching", full_width=True)
    return group_path, run_filter


@app.cell
def _(get_expanded, get_groups, get_shown, group_counts, mo, run_configs, set_expanded, set_shown):
    _counts = group_counts(get_groups(), list(run_configs["run"]))
    _parents = {path.rsplit("/", 1)[0] for path in _counts["group"] if "/" in path}
    _expanded, _shown = set(get_expanded()), set(get_shown())
    # A group is listed when all its parents are open.
    _rows = [(path, runs) for path, runs in zip(_counts["group"], _counts["runs"])
             if all("/".join(path.split("/")[:depth]) in _expanded for depth in range(1, path.count("/") + 1))]
    _paths = [path for path, _ in _rows]
    _openable = [path for path in _paths if path in _parents]
    # Groups hidden in a closed parent keep their state.
    group_checks = mo.ui.array(
        [mo.ui.checkbox(value=path in _shown, label=f"{path.rsplit('/', 1)[-1]} ({runs} runs)") for path, runs in _rows],
        on_change=lambda values: set_shown([p for p, v in zip(_paths, values) if v] + [p for p in _shown if p not in _paths]),
    )
    group_toggles = mo.ui.array(
        [mo.ui.switch(value=path in _expanded) for path in _openable],
        on_change=lambda values: set_expanded(
            [p for p, v in zip(_openable, values) if v] + [p for p in _expanded if p not in _openable]),
    )
    _blank = mo.Html("<span style='display:inline-block;width:2.25rem'></span>")
    group_tree_view = mo.vstack([
        mo.hstack([
            mo.Html(f"<span style='display:inline-block;width:{1.5 * path.count('/')}rem'></span>"),
            group_toggles[_openable.index(path)] if path in _parents else _blank,
            group_checks[i],
        ], justify="start", align="center", gap=0.5)
        for i, path in enumerate(_paths)
    ], gap=0.1)
    return group_checks, group_toggles, group_tree_view


@app.cell
def _(GROUPABLE_META, GROUP_COLUMN, configs, get_shown, in_group, match_rows, mo, run_filter):
    _columns = ["run", GROUP_COLUMN] + [column for column in GROUPABLE_META if column in configs.columns] + [
        column for column in configs.columns
        if not column.startswith("meta.") and column != "run" and configs[column].astype(str).nunique() > 1
    ]
    _rows = configs[_columns]
    # Groups checked in the tree that still exist.
    _shown = [group for group in get_shown() if in_group(configs[GROUP_COLUMN], group).any()]
    if _shown:
        _keep = in_group(_rows[GROUP_COLUMN], _shown[0])
        for _group in _shown[1:]:
            _keep |= in_group(_rows[GROUP_COLUMN], _group)
        _rows = _rows[_keep]
    if run_filter.value.strip():
        _rows = _rows[match_rows(_rows, run_filter.value)]
    # Moves apply to the selected runs, or to every run shown: thousands of runs can be moved at once.
    _rows = _rows.reset_index(drop=True)  # no index column in the table
    shown_runs = list(_rows["run"])
    # run and its group stay on the left however many config columns the table has.
    group_table = mo.ui.table(
        _rows, selection="multi", page_size=10, freeze_columns_left=["run", GROUP_COLUMN],
        label=f"{len(_rows)} of {len(configs)} runs" + (f" in {', '.join(f'`{g}`' for g in _shown)}" if _shown else "")
              + (f" matching `{run_filter.value.strip()}`" if run_filter.value.strip() else ""),
    )
    return group_table, shown_runs


@app.cell
def _(assign_groups, configs, get_groups, group_path, group_table, mo, set_groups, shown_runs, template_columns):
    # The runs are moved in the click handlers: they run on a click only, never when this cell runs again.
    _targets = list(group_table.value["run"]) or shown_runs
    _template = group_path.value
    _unknown = [column for column in template_columns(_template) if column not in configs.columns]
    group_error = (
        f"No config column {', '.join(f'`{column}`' for column in _unknown)}." if _unknown
        else "No runs shown: change the filter or the group shown." if not _targets else None
    )
    move = mo.ui.button(
        label="Move", kind="success", disabled=bool(group_error) or not _template.strip(),
        on_click=lambda _: set_groups(assign_groups(get_groups(), configs, _targets, _template)),
    )
    ungroup = mo.ui.button(
        label="Ungroup", disabled=not _targets,
        on_click=lambda _: set_groups(assign_groups(get_groups(), configs, _targets, "")),
    )
    return group_error, move, ungroup


@app.cell
def _(
    GROUP_COLUMN,
    HINT_STYLE,
    SCROLL_X,
    configs,
    get_groups,
    group_error,
    group_path,
    group_table,
    group_tree_view,
    mo,
    move,
    run_configs,
    run_filter,
    show_groups,
    shown_runs,
    ungroup,
):
    _picked = list(group_table.value["run"])
    _targets = _picked or shown_runs
    _from = sorted(set(configs.set_index("run").loc[_targets, GROUP_COLUMN])) if _targets else []
    _from_text = ", ".join(f"`{group}`" for group in _from[:5]) + (f" and {len(_from) - 5} more" if len(_from) > 5 else "")
    _hint = (
        (f"**{len(_picked)} selected runs**" if _picked else f"**All {len(shown_runs)} runs shown** (none selected)")
        + (f", now in {_from_text}" if _targets else "")
    ) if not group_error else f"**{group_error}**"
    _grouped = sum(run in get_groups() for run in run_configs["run"])
    _header = mo.hstack([mo.md("## Groups"), show_groups,
                         mo.md(f"{_grouped} of {len(run_configs)} runs in groups").style(HINT_STYLE)],
                        justify="start", align="center", gap=2)
    mo.stop(not show_groups.value, _header)
    mo.vstack([
        _header,
        mo.md(
            "Put runs in groups such as `dqn/gaussian-prior` to compare and average them. Each level of the path is a "
            "column, `meta.group.1`, `meta.group.2`, ..., to *compare by* in Metrics, where *average at level* chooses "
            "how deep to split. `{column}` takes the value of each run, e.g. `{meta.algorithm}/lr={lr}`. "
            "*Move* and *Ungroup* apply to the selected runs, or to all the runs shown when none is selected."
        ).style(HINT_STYLE),
        # Controls first and full width, so they stay in view whatever the width of the table.
        mo.hstack([run_filter, group_path, move, ungroup], widths=[3, 4, 1, 1], align="end", gap=1),
        mo.md(_hint),
        # A grid instead of hstack: the tree takes its natural width and the table the rest, scrolling inside it.
        mo.Html(
            "<div style='display:grid;grid-template-columns:minmax(12rem,max-content) minmax(0,1fr);gap:2rem;"
            "align-items:start'>"
            + mo.vstack([
                mo.md(f"**{_grouped} of {len(run_configs)} runs in groups**"),
                mo.md("Check a group to show its runs;<br>the switch opens its subgroups.").style(HINT_STYLE),
                group_tree_view,
            ]).text
            + group_table.style(SCROLL_X).text
            + "</div>"
        ),
    ])
    return


@app.cell
def _(get_groups, get_load_groups, group_counts, mo, run_configs, set_load_groups, set_selected):
    _options = list(group_counts(get_groups(), list(run_configs["run"]))["group"])
    load_groups = mo.ui.multiselect(
        _options, value=[group for group in get_load_groups() if group in _options], on_change=set_load_groups,
        label="Load the runs of groups (and the rows selected below)",
    )
    clear_selection = mo.ui.button(label="Clear selection", on_click=lambda _: set_selected([]))
    return clear_selection, load_groups


@app.cell
def _(get_show_constant, mo, set_show_constant):
    show_constant = mo.ui.switch(value=get_show_constant(), on_change=set_show_constant,
                                 label="Show config columns that are equal in every run")
    return (show_constant,)


@app.cell
def _(SCROLL_X, clear_selection, get_selected, load_groups, mo, run_configs, set_selected, show_constant):
    _always = ("run", "meta.env", "meta.algorithm", "meta.start_time", "meta.size_mb")
    _configs = run_configs
    if not show_constant.value and len(_configs) > 1:
        _configs = _configs[[
            column for column in _configs.columns
            if column in _always or (not column.startswith("meta.") and _configs[column].astype(str).nunique() > 1)
        ]]
    _selected = set(get_selected())
    runs_table = mo.ui.table(
        _configs, selection="multi", page_size=10,
        initial_selection=[i for i, run in enumerate(_configs["run"]) if run in _selected],
        on_change=lambda value: set_selected(list(value["run"])),
        label=f"{len(run_configs)} runs, {run_configs['meta.size_mb'].sum() / 1000:.1f} GB. Select the runs to load "
              "(search the table, e.g. by prefix or date).",
    )
    mo.vstack([
        mo.md("## Runs"),
        mo.hstack([load_groups, clear_selection], justify="start", align="end", gap=1),
        show_constant,
        runs_table.style(SCROLL_X),
    ])
    return (runs_table,)


@app.cell
def _(GROUP_COLUMN, LOAD_ALL_LIMIT_MB, configs, in_group, load_groups, mo, run_configs, runs_table):
    _picked = set(runs_table.value["run"])
    for _group in load_groups.value:
        _picked |= set(configs.loc[in_group(configs[GROUP_COLUMN], _group), "run"])
    selected_runs = [run for run in run_configs["run"] if run in _picked] if _picked else list(run_configs["run"])
    selected_mb = float(run_configs.set_index("run").loc[selected_runs, "meta.size_mb"].sum())
    mo.stop(
        not _picked and selected_mb > LOAD_ALL_LIMIT_MB,
        mo.callout(mo.md(
            f"All {len(selected_runs)} runs add up to {selected_mb / 1000:.1f} GB: choose groups to load or select "
            f"runs in the table above (up to {LOAD_ALL_LIMIT_MB / 1000:.0f} GB are loaded without a choice)."
        ), kind="info"),
    )
    _top = configs.set_index("run").loc[selected_runs, GROUP_COLUMN].str.split("/").str[0].value_counts().sort_index()
    mo.md(f"**Loaded: {len(selected_runs)} of {len(run_configs)} runs ({selected_mb:.0f} MB)**"
          + ("" if _picked else ", all runs (nothing chosen)") + " — "
          + ", ".join(f"{group} {count}" for group, count in _top.items()))
    return selected_mb, selected_runs


@app.cell
def _(RUN_CACHE, load_runs, logdir, mo, reload, selected_mb, selected_runs):
    # Metric names of the selected runs: the controls are built from them, so they are not reset by the auto refresh.
    _key = (logdir.value, tuple(selected_runs))
    if reload.value or RUN_CACHE.get("key") != _key:
        with mo.status.spinner(title=f"Loading {len(selected_runs)} runs ({selected_mb:.0f} MB)"):
            RUN_CACHE.update(key=_key, runs=load_runs(logdir.value, runs=selected_runs))
    loaded = RUN_CACHE["runs"]
    return (loaded,)


@app.cell
def _(RUN_CACHE, load_runs, loaded, logdir, refresh, selected_runs):
    # Load again only on an auto refresh tick (only runs whose files changed are parsed again); otherwise the runs
    # were just loaded above.
    RUN_CACHE.setdefault("tick", refresh.value)
    if refresh.value != RUN_CACHE["tick"]:
        RUN_CACHE["tick"] = refresh.value
        runs = load_runs(logdir.value, runs=selected_runs)
    else:
        runs = loaded
    return (runs,)


@app.cell
def _(GROUPABLE_META, configs, get_group_by, group_level_columns, mo, set_group_by, set_level):
    _groupable = group_level_columns(configs) + [column for column in GROUPABLE_META if column in configs.columns] + [
        column for column in configs.columns if column != "run" and not column.startswith("meta.")
    ]

    def _set_group_by(value):
        set_group_by(value)
        set_level(None)  # new columns are split on, up to the last one

    group_by = mo.ui.multiselect(
        options=_groupable,
        value=[column for column in get_group_by() if column in _groupable],
        on_change=_set_group_by,
        label="Compare by, in hierarchy order (e.g. meta.group.1, lr; runs that only differ in the rest, e.g. seed, "
              "are averaged)",
    )
    return (group_by,)


@app.cell
def _(get_level, group_by, mo, set_level):
    _names = [column[len("meta."):] if column.startswith("meta.") else column for column in group_by.value]
    _options = {" › ".join(_names[:depth]): depth for depth in range(1, len(_names) + 1)}
    _depth = min(get_level() or len(_names), len(_names))
    # Hierarchical grouping: split on the first levels only, averaging over the rest.
    level = mo.ui.dropdown(_options, value=" › ".join(_names[:_depth]), on_change=set_level,
                           label="Average at level") if len(_names) > 1 else None
    return (level,)


@app.cell
def _(
    BANDS,
    get_band,
    get_metric_filter,
    get_smoothing,
    get_view,
    mo,
    set_band,
    set_metric_filter,
    set_smoothing,
    set_view,
):
    metric_filter = mo.ui.text(value=get_metric_filter(), on_change=set_metric_filter, placeholder="e.g. eval/morl",
                               label="Filter metrics")
    band = mo.ui.dropdown(options=list(BANDS), value=get_band() if get_band() in BANDS else BANDS[0],
                          on_change=set_band, label="Band")
    smoothing = mo.ui.slider(0.0, 0.99, step=0.01, value=get_smoothing(), on_change=set_smoothing, label="Smoothing",
                             show_value=True)
    # Groups: mean of each group with its band. Runs: every run on its own, colored by its group, to compare runs
    # within groups.
    _views = {"Groups (mean and band)": "groups", "Runs (colored by group)": "runs"}
    view = mo.ui.radio(_views, value=next((k for k, v in _views.items() if v == get_view()), "Groups (mean and band)"),
                       on_change=set_view, inline=True, label="Show")
    return band, metric_filter, smoothing, view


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
def _(band, group_by, level, metric_filter, metric_select, mo, smoothing, view):
    mo.vstack([
        mo.md("## Metrics"),
        mo.hstack([metric_filter, group_by] + ([level] if level is not None else []), justify="start", gap=2, wrap=True),
        # The band only applies to groups.
        mo.hstack([view] + ([band] if view.value == "groups" else []) + [smoothing], justify="start", gap=2, wrap=True),
        metric_select,
    ])
    return


@app.cell
def _(
    band,
    configs,
    group_by,
    group_labels,
    level,
    metric_figure,
    metric_select,
    mo,
    runs,
    selected_runs,
    smoothing,
    view,
):
    _hierarchy = group_by.value[:level.value] if level is not None else group_by.value
    # The group of each run (the run itself without 'compare by'): final scores and aggregate statistics use it.
    labels = group_labels(configs, selected_runs, _hierarchy)
    # Order of the groups of the selected runs: each one gets its own color and line style, the same in every chart.
    group_order = sorted(set(labels.values()))
    _by_family = False
    if view.value == "runs" and _hierarchy:
        # One line per run, colored by its group and dashed within it, the legend listed by group.
        _lines = {run: run for run in selected_runs}
        _order = sorted(selected_runs, key=lambda run: (labels[run], run))
        _families, _by_family = dict(labels), True
    else:
        _lines, _order, _families = labels, group_order, None
        # Several levels: groups share the color of their top level and differ by line style within it.
        if len(_hierarchy) > 1:
            _top = group_labels(configs, selected_runs, _hierarchy[:1])
            _families = {labels[run]: _top[run] for run in selected_runs}
    mo.stop(not metric_select.value, mo.md("Select metrics above."))
    _figures = [
        metric_figure(runs.metrics, metric, _lines, _order, smoothing.value, band.value, families=_families,
                      legend_by_family=_by_family)
        for metric in metric_select.value
    ]
    mo.vstack([mo.hstack(_figures[i:i + 2], widths="equal") for i in range(0, len(_figures), 2)])
    return group_order, labels


@app.cell
def _(get_last_fraction, mo, set_last_fraction):
    last_fraction = mo.ui.slider(0.01, 1.0, step=0.01, value=get_last_fraction(), on_change=set_last_fraction,
                                 label="Last fraction of each run", show_value=True)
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
def _(last_fraction, metric_select, run_final_scores, runs, selected_runs):
    # Final score of each selected run and metric (mean of its last points), for the aggregate statistics.
    run_scores = run_final_scores(runs.metrics, selected_runs, last_fraction.value, metric_select.value)
    return (run_scores,)


@app.cell
def _(
    GROUPABLE_META,
    NORMALIZATIONS,
    configs,
    get_normalization,
    get_reference,
    get_score_metric,
    get_task_column,
    group_level_columns,
    mo,
    run_scores,
    set_normalization,
    set_reference,
    set_score_metric,
    set_task_column,
):
    _names = sorted(run_scores["metric"].unique())
    score_metric = mo.ui.dropdown(
        _names, value=get_score_metric() if get_score_metric() in _names else (_names[0] if _names else None),
        on_change=set_score_metric, label="Score",
    )
    # Tasks can be a level of the custom groups too, e.g. meta.group.1 when it is the environment.
    _tasks = ["(none)"] + group_level_columns(configs) + [column for column in GROUPABLE_META if column in configs.columns] + [
        column for column in configs.columns if column != "run" and not column.startswith("meta.")
    ]
    task_column = mo.ui.dropdown(
        _tasks, value=get_task_column() if get_task_column() in _tasks else "(none)",
        on_change=lambda value: set_task_column(None if value == "(none)" else value),
        label="Tasks (bootstrap stratified by)",
    )
    normalization = mo.ui.dropdown(
        list(NORMALIZATIONS), value=get_normalization() if get_normalization() in NORMALIZATIONS else "none",
        on_change=set_normalization, label="Normalize",
    )
    _low, _high = get_reference()
    reference_low = mo.ui.number(value=_low, on_change=lambda value: set_reference([value, get_reference()[1]]),
                                 label="Score of 0 (e.g. random)")
    reference_high = mo.ui.number(value=_high, on_change=lambda value: set_reference([get_reference()[0], value]),
                                  label="Score of 1 (e.g. expert)")
    bootstrap_reps = mo.ui.number(start=100, stop=100000, step=100, value=2000, label="Bootstrap samples")
    return bootstrap_reps, normalization, reference_high, reference_low, score_metric, task_column


@app.cell
def _(
    HINT_STYLE,
    SCROLL_X,
    aggregate_scores,
    bootstrap_reps,
    configs,
    group_by,
    group_order,
    interval_figure,
    labels,
    mo,
    normalization,
    normalize_scores,
    reference_high,
    reference_low,
    run_scores,
    score_metric,
    task_column,
):
    _intro = mo.vstack([
        mo.md("## Aggregate statistics"),
        mo.md(
            "Final score of each run (mean of its last points, see *last fraction* above), optionally normalized, then "
            "per group: mean, median, interquartile mean (IQM: mean of the middle 50% of the scores) and optimality "
            "gap (mean shortfall from 1, for normalized scores), with 95% stratified bootstrap confidence intervals: "
            "runs are resampled within each task (Agarwal et al., 2021, *Deep RL at the Edge of the Statistical "
            "Precipice*)."
        ).style(HINT_STYLE),
    ])
    _controls = mo.hstack(
        [score_metric, task_column, normalization]
        + ([reference_low, reference_high] if normalization.value == "reference range" else []) + [bootstrap_reps],
        justify="start", gap=2, wrap=True,
    )
    mo.stop(not group_by.value, mo.vstack([_intro, mo.md("Choose groups to compare in *Compare by* above.")]))
    mo.stop(score_metric.value is None, mo.vstack([_intro, mo.md("Select metrics above.")]))

    _scores = run_scores.loc[run_scores["metric"] == score_metric.value, ["run", "score"]].copy()
    _scores["group"] = _scores["run"].map(labels)
    _task = task_column.value
    _scores["task"] = (_scores["run"].map(configs.set_index("run")[_task].astype(str)) if _task != "(none)" else "all")
    try:
        _scores = normalize_scores(_scores, normalization.value, reference_low.value, reference_high.value)
    except ValueError as _error:
        mo.stop(True, mo.vstack([_intro, _controls, mo.callout(mo.md(f"Cannot normalize: {_error}."), kind="warn")]))
    with mo.status.spinner(title="Bootstrapping"):
        _table = aggregate_scores(_scores, reps=int(bootstrap_reps.value or 2000))
    if normalization.value == "none":
        # The optimality gap is a shortfall from a normalized score of 1.
        _table = _table[_table["aggregate"] != "Optimality gap"]

    _aggregates = list(dict.fromkeys(_table["aggregate"]))
    _text = _table.assign(text=[f"{v:.4g} [{lo:.4g}, {hi:.4g}]" for v, lo, hi in zip(_table["value"], _table["low"], _table["high"])])
    _wide = _text.pivot(index="group", columns="aggregate", values="text")[_aggregates]
    _counts = _table.drop_duplicates("group").set_index("group")[["runs", "tasks"]]
    _wide = _counts.join(_wide).reindex([g for g in group_order if g in _counts.index]).reset_index()
    mo.vstack([
        _intro,
        _controls,
        mo.ui.table(_wide, selection=None, page_size=20, show_column_summaries=False).style(SCROLL_X),
        interval_figure(_table, group_order, title=f"{score_metric.value}: 95% stratified bootstrap CIs"),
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
