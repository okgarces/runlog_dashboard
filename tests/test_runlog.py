import json
import math
import os
import time
import warnings
from dataclasses import dataclass

import numpy as np
import pytest

from runlog import (SCALAR_INDEX, Logger, aggregate, downsample, ema, final_scores, group_labels, interpolate_runs,
                    load_configs, load_runs, read_metrics)
from runlog.analysis import t95
from runlog.legacy import convert_legacy_log


@dataclass
class Args:
    seed: int = 1
    exp_name: str = "ppo"
    ref_point: tuple = (0.0, -25.0)


def write_run(root, name, seed, exp_name="ppo", steps=(0, 10, 20), offset=0.0):
    with Logger(os.path.join(root, name), config=Args(seed=seed, exp_name=exp_name)) as logger:
        for step in steps:
            logger.add_scalar("charts/return", step + offset, step)
            logger.log({"charts/vec": np.array([step, -step], dtype=np.float32), "episode": step // 10})
            logger.log({"eval/front": [[1.0, 2.0], [2.0, 1.0]]}, step=step)


def test_logger_round_trip(tmp_path):
    write_run(tmp_path, "run_a", seed=1)
    with open(tmp_path / "run_a" / "config.json") as f:
        config = json.load(f)
    assert config["config"] == {"seed": 1, "exp_name": "ppo", "ref_point": [0.0, -25.0]}
    assert {"start_time", "command", "host", "git_commit"} <= set(config["meta"])

    with open(tmp_path / "run_a" / "metrics.jsonl") as f:
        first = json.loads(f.readline())
    assert first["charts/return"] == 0.0 and first["global_step"] == 0 and "_time" in first

    runs = load_runs(str(tmp_path))
    assert list(runs.configs["run"]) == ["run_a"]
    assert runs.configs.loc[0, "ref_point"] == "[0.0, -25.0]"  # lists become strings so they can be grouped

    returns = runs.metrics[runs.metrics["metric"] == "charts/return"]
    assert list(returns["step"]) == [0, 10, 20] and set(returns["index"]) == {SCALAR_INDEX}
    assert set(returns["step_key"]) == {"global_step"}

    vec = runs.metrics[runs.metrics["metric"] == "charts/vec"]
    assert list(vec["index"]) == [0, 1] * 3 and set(vec["step_key"]) == {"episode"}
    assert list(vec["value"]) == [0.0, -0.0, 10.0, -10.0, 20.0, -20.0]

    assert len(runs.arrays) == 3 and runs.arrays.iloc[0]["value"] == [[1.0, 2.0], [2.0, 1.0]]


def test_torch_like_values_and_mirrors(tmp_path):
    class Tensor:  # minimal stand-in for a torch scalar tensor
        ndim = 0

        def item(self):
            return 3.5

        def tolist(self):
            return 3.5

    class Mirror:
        def __init__(self):
            self.calls = []

        def add_scalar(self, tag, value, step):
            self.calls.append((tag, value.item() if hasattr(value, "item") else value, step))

    mirror = Mirror()
    with Logger(str(tmp_path / "run"), mirrors=[mirror]) as logger:
        logger.log({"loss": Tensor(), "vec": [1, 2], "timesteps": 7})
    assert mirror.calls == [("loss", 3.5, 7)]
    metrics, _ = read_metrics(str(tmp_path / "run"))
    assert metrics.loc[metrics["metric"] == "loss", "value"].item() == 3.5


def test_records_without_step_and_malformed_lines(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    lines = ['{"a": 1}', '{"a": 2}', "not json", '{"b": null, "step": 3}', '{"a": 3, "st']  # last line still being written
    (run / "metrics.jsonl").write_text("\n".join(lines))
    with pytest.warns(UserWarning, match="skipped 1 malformed"):
        metrics, _ = read_metrics(str(run))
    a = metrics[metrics["metric"] == "a"]
    assert list(a["step"]) == [0, 1] and set(a["step_key"]) == {"_count"}
    assert math.isnan(metrics.loc[metrics["metric"] == "b", "value"].item())


def test_cache_is_invalidated_when_the_file_grows(tmp_path):
    run = tmp_path / "run"
    with Logger(str(run)) as logger:
        logger.log({"a": 1}, step=0)
    assert len(read_metrics(str(run))[0]) == 1
    time.sleep(0.01)
    with Logger(str(run)) as logger:
        logger.log({"a": 2}, step=1)
    assert len(read_metrics(str(run))[0]) == 2


def test_group_aggregation_and_final_scores(tmp_path):
    write_run(tmp_path, "ppo_1", seed=1, offset=0.0)
    write_run(tmp_path, "ppo_2", seed=2, offset=2.0)
    write_run(tmp_path, "dqn_1", seed=1, exp_name="dqn", steps=(0, 10), offset=100.0)
    runs = load_runs(str(tmp_path))

    labels = group_labels(runs.configs, list(runs.configs["run"]), ["exp_name"])
    assert labels == {"dqn_1": "exp_name=dqn", "ppo_1": "exp_name=ppo", "ppo_2": "exp_name=ppo"}

    scores = final_scores(runs.metrics, labels, last_fraction=0.3, metric_names=["charts/return"]).set_index("group")
    assert scores.loc["exp_name=ppo", "mean"] == pytest.approx(21.0)  # last point of each seed: 20 and 22
    assert scores.loc["exp_name=ppo", "std"] == pytest.approx(math.sqrt(2.0))
    assert scores.loc["exp_name=ppo", "runs"] == 2 and scores.loc["exp_name=dqn", "runs"] == 1


def test_interpolate_and_aggregate():
    grid, matrix = interpolate_runs([(np.array([0.0, 10.0]), np.array([0.0, 10.0])),
                                     (np.array([0.0, 5.0]), np.array([2.0, 7.0]))], num_points=3)
    assert list(grid) == [0.0, 5.0, 10.0]
    assert np.isnan(matrix[1, 2])  # second run stops at 5
    mean, lower, upper, n = aggregate(matrix, "95% CI")
    assert list(n) == [2, 2, 1] and mean[2] == 10.0 and np.isnan(lower[2])
    half_width = t95(1) * np.std([0.0, 2.0], ddof=1) / np.sqrt(2)
    assert upper[0] - mean[0] == pytest.approx(half_width)
    _, lower, upper, _ = aggregate(matrix, "std")
    assert upper[1] - mean[1] == pytest.approx(np.std([5.0, 7.0], ddof=1))


def test_ema_and_downsample():
    assert list(ema([1.0, 1.0, 1.0], 0.9)) == pytest.approx([1.0, 1.0, 1.0])  # debiased: no pull towards 0
    assert list(ema([0.0, 10.0], 0.0)) == [0.0, 10.0]
    x, y = downsample(np.arange(10), np.arange(10) * 2.0, max_points=5)
    assert list(x) == [0.5, 2.5, 4.5, 6.5, 8.5] and list(y) == [1.0, 5.0, 9.0, 13.0, 17.0]


def test_convert_legacy_log(tmp_path):
    legacy = tmp_path / "gotoavoid_log_performance_09_Jun_2025.csv"
    lines = [
        json.dumps({"config": json.dumps({"gamma": 0.95, "adaptation_phase_steps": float("inf")})}),
        json.dumps(str({"metrics/episode_reward/source_task_0": 37.8, "episode": 40})),
        json.dumps({"metrics/weights_reward_mapper/source_task_0": [0.1, 0.2, 0.3]}),  # to_str=False, no step
        json.dumps(str({"metrics/episode_vector_reward/source_task_0": [1.0, 2.0], "episode": 40})),
        json.dumps({"config": json.dumps({"gamma": 0.9})}),
        '"{broken',
    ]
    legacy.write_text("\n".join(lines) + "\n")
    run_dir, failed = convert_legacy_log(str(legacy), str(tmp_path / "converted"))
    assert failed == 1

    runs = load_runs(str(tmp_path / "converted"))
    assert runs.configs.loc[0, "gamma"] == 0.95 and math.isinf(runs.configs.loc[0, "adaptation_phase_steps"])
    assert len(json.loads(runs.configs.loc[0, "meta.all_configs"])) == 2
    mapper = runs.metrics[runs.metrics["metric"] == "metrics/weights_reward_mapper/source_task_0"]
    assert list(mapper["value"]) == [0.1, 0.2, 0.3] and set(mapper["step_key"]) == {"_count"}
    reward = runs.metrics[runs.metrics["metric"] == "metrics/episode_reward/source_task_0"]
    assert reward["step"].item() == 40 and set(reward["step_key"]) == {"episode"}

    with pytest.raises(FileExistsError):
        convert_legacy_log(str(legacy), str(tmp_path / "converted"))


def test_read_legacy_logs_directly(tmp_path):
    results = tmp_path / "results"
    (results / "model_weights").mkdir(parents=True)
    (results / "model_weights" / "cartpoleconfigsfdqn_log_performance_01_Feb_2025_14_40_02_180625.csv_target_task_0.tar").write_bytes(b"\0")
    lines = [
        json.dumps({"config": json.dumps({"gamma": 0.95, "experiment": "SFDQN"})}),
        json.dumps(str({"losses/critic_loss/target_task_0": 0.5, "timesteps": 100})),
        json.dumps(str({"losses/critic_loss/target_task_0": float("nan"), "timesteps": 200})),  # nan in a repr
        json.dumps(str({"metrics/gp_lengthscales/target_task_0/1": [0.1, float("inf")], "timesteps": 200})),
        json.dumps({"metrics/weights_reward_mapper/target_task_0": [0.1, 0.2]}),
        json.dumps(str({"message_log": "it's \"quoted\"", "episode": 1})),  # both quote kinds: literal_eval path
    ]
    name = "cartpoleconfigsfdqngaussianprocess_log_performance_01_Feb_2025_14_40_02_180625.csv"
    (results / name).write_text("\n".join(lines) + "\n")
    (results / "log_performance_02_Feb_2025_10_00_00_000001_source_task_1.csv").write_text(lines[1] + "\n")
    (results / "notes.csv").write_text("not a run\n")

    runs = load_runs(str(results))
    assert list(runs.configs["run"]) == [
        "cartpoleconfigsfdqngaussianprocess_log_performance_01_Feb_2025_14_40_02_180625",
        "log_performance_02_Feb_2025_10_00_00_000001_source_task_1",
    ]
    first = runs.configs.iloc[0]
    assert first["gamma"] == 0.95 and first["experiment"] == "SFDQN"
    assert first["meta.prefix"] == "cartpoleconfigsfdqngaussianprocess"
    assert first["meta.env"] == "cartpole" and first["meta.algorithm"] == "sfdqngaussianprocess"
    labels = group_labels(runs.configs, list(runs.configs["run"]), ["meta.algorithm", "experiment"])
    assert labels[first["run"]] == "algorithm=sfdqngaussianprocess, experiment=SFDQN"
    assert first["meta.start_time"] == "2025-02-01T14:40:02.180625"
    assert runs.configs.iloc[1]["meta.prefix"] == ""

    run = first["run"]
    loss = runs.metrics[(runs.metrics["run"] == run) & (runs.metrics["metric"] == "losses/critic_loss/target_task_0")]
    assert loss["value"].iloc[0] == 0.5 and math.isnan(loss["value"].iloc[1])
    lengthscales = runs.metrics[runs.metrics["metric"] == "metrics/gp_lengthscales/target_task_0/1"]
    assert list(lengthscales["index"]) == [0, 1] and math.isinf(lengthscales["value"].iloc[1])
    assert len(runs.metrics[runs.metrics["metric"] == "metrics/weights_reward_mapper/target_task_0"]) == 2
    assert runs.arrays.loc[runs.arrays["metric"] == "message_log", "value"].item() == "it's \"quoted\""

    # A single legacy file can also be loaded on its own.
    assert list(load_runs(str(results / name)).configs["run"]) == [name[:-len(".csv")]]


def test_unreadable_or_missing_roots_raise(tmp_path, monkeypatch):
    with pytest.raises(FileNotFoundError):
        load_runs(str(tmp_path / "missing"))
    locked = tmp_path / "locked"
    locked.mkdir()
    locked.chmod(0)
    try:
        if os.access(str(locked), os.R_OK):
            pytest.skip("running with permissions that ignore chmod")
        with pytest.raises(PermissionError):
            load_runs(str(locked))
    finally:
        locked.chmod(0o755)

    write_run(tmp_path, "home_run", seed=1)
    monkeypatch.setenv("HOME", str(tmp_path))
    assert list(load_runs("~/home_run").configs["run"]) == ["home_run"]


def test_load_configs_then_selected_runs(tmp_path):
    write_run(tmp_path, "ppo_1", seed=1)
    write_run(tmp_path, "ppo_2", seed=2)
    legacy = tmp_path / "cartpoleconfigsfdqn_log_performance_01_Feb_2025_14_40_02_180625.csv"
    legacy.write_text("\n".join([
        json.dumps({"config": json.dumps({"gamma": 0.9})}),
        json.dumps(str({"loss": 1.0, "timesteps": 1})),
        json.dumps({"config": json.dumps({"gamma": 0.8})}),  # second task, mid-file
        json.dumps(str({"loss": 2.0, "timesteps": 2})),
    ]) + "\n")

    configs = load_configs(str(tmp_path))
    assert list(configs["run"]) == ["cartpoleconfigsfdqn_log_performance_01_Feb_2025_14_40_02_180625", "ppo_1", "ppo_2"]
    assert configs.loc[0, "gamma"] == 0.9 and len(json.loads(configs.loc[0, "meta.all_configs"])) == 2
    assert (configs["meta.size_mb"] >= 0).all()

    runs = load_runs(str(tmp_path), runs=["ppo_2", configs.loc[0, "run"]])
    assert sorted(runs.configs["run"]) == sorted(["ppo_2", configs.loc[0, "run"]])
    assert set(runs.metrics["run"]) == {"ppo_2", configs.loc[0, "run"]}
    assert runs.configs.set_index("run").loc[configs.loc[0, "run"], "gamma"] == 0.9


def test_figures(tmp_path):
    pytest.importorskip("plotly")
    from runlog.plots import PALETTE, front_figure, metric_figure

    write_run(tmp_path, "ppo_1", seed=1)
    write_run(tmp_path, "ppo_2", seed=2, offset=1.0)
    runs = load_runs(str(tmp_path))
    labels = group_labels(runs.configs, ["ppo_1", "ppo_2"], ["exp_name"])
    fig = metric_figure(runs.metrics, "charts/return", labels, ["exp_name=ppo"], smoothing=0.5)
    assert [trace.name for trace in fig.data if trace.showlegend is not False] == ["exp_name=ppo (n=2)"]
    assert fig.data[-1].line.color == PALETTE[0]

    fig = metric_figure(runs.metrics, "charts/vec", {"ppo_1": "ppo_1"}, ["ppo_1", "ppo_2"])
    assert [trace.name for trace in fig.data] == ["ppo_1[0]", "ppo_1[1]"]
    assert [trace.line.color for trace in fig.data] == list(PALETTE[:2])

    fig = front_figure([[1.0, 2.0], [2.0, 1.0]], reference=[[0.0, 3.0], [3.0, 0.0]])
    assert [trace.name for trace in fig.data] == ["reference front", "found"]


def test_figure_styles_are_distinct(tmp_path):
    pytest.importorskip("plotly")
    from runlog.plots import PALETTE, metric_figure

    names = [f"run_{i:02d}" for i in range(20)]
    for i, name in enumerate(names):
        write_run(tmp_path, name, seed=i, offset=float(i))
    runs = load_runs(str(tmp_path))
    fig = metric_figure(runs.metrics, "charts/return", {name: name for name in names}, names)
    styles = [(trace.line.color, trace.line.dash) for trace in fig.data]
    # Past the eighth run, lines are neither gray nor repeated, and consecutive ones differ in color and dash.
    assert len(set(styles)) == len(names)
    assert {color for color, _ in styles} == set(PALETTE)
    assert all(a[0] != b[0] and a[1] != b[1] for a, b in zip(styles, styles[1:]))
