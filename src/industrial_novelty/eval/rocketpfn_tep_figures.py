"""Графики по сохранённым оценкам без пересчёта детекторов."""

from __future__ import annotations

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

from industrial_novelty.eval.rocketpfn_context_stability import read_json
from industrial_novelty.eval.rocketpfn_tep_analysis import confirm_alarm

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection


def _save(fig: plt.Figure, path: Path) -> None:
    fig.savefig(path, dpi=135, bbox_inches="tight")
    plt.close(fig)


def _read(path: Path) -> pd.DataFrame:
    if not path.is_file() or path.stat().st_size <= 2:
        return pd.DataFrame()
    return pd.read_csv(path)


def envelope(
    score: np.ndarray, bins: int, start: int = 0, stop: int | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Общая сетка корзин сохраняет оба экстремума каждой корзины."""
    stop = len(score) if stop is None else stop
    cuts = np.linspace(start, stop, min(bins, stop - start) + 1, dtype=int)
    index = cuts[:-1] - start
    values = score[start:stop]
    return (
        (cuts[1:] + cuts[:-1] - 1) / 2,
        np.minimum.reduceat(values, index),
        np.maximum.reduceat(values, index),
    )


def score_sequence(
    ax: plt.Axes,
    score: np.ndarray,
    threshold: float,
    runs: pd.DataFrame,
    fault_start: np.ndarray,
    *,
    bins: int = 7000,
    start: int = 0,
    stop: int | None = None,
) -> None:
    stop = len(score) if stop is None else stop
    ax.set_facecolor("#eaf3f0")
    right = runs.window_stop.to_numpy()
    mask = (right > start) & (fault_start < stop) & runs.fault_number.ne(0).to_numpy()
    post = [
        [(max(start, a), 0), (min(stop, b), 0), (min(stop, b), 1), (max(start, a), 1)]
        for a, b in zip(fault_start[mask], right[mask], strict=True)
        if a < b
    ]
    if post:
        ax.add_collection(
            PolyCollection(
                post,
                transform=ax.get_xaxis_transform(),
                facecolor="#f4dfca",
                edgecolor="none",
                alpha=0.75,
                zorder=0,
            )
        )
    x, lo, hi = envelope(score, bins, start, stop)
    ax.vlines(x, lo, hi, color="#195571", lw=0.55)
    ax.plot(x, (lo + hi) / 2, color="#195571", lw=0.45, alpha=0.65)
    ax.axhline(threshold, color="#9f3220", lw=1, ls="--", label="Порог")
    bounds = runs.groupby("fault_number", sort=True).agg(
        begin=("window_start", "min"), end=("window_stop", "max")
    )
    for fault, row in bounds.iterrows():
        if start < row.begin < stop:
            ax.axvline(row.begin, color="0.34", lw=0.45, alpha=0.6)
        if row.begin < stop and row.end > start:
            mid = (max(row.begin, start) + min(row.end, stop)) / 2
            ax.text(
                mid,
                0.985,
                f"{fault}" if fault else "Норма",
                va="top",
                ha="center",
                fontsize=7,
                transform=ax.get_xaxis_transform(),
            )
    ax.set(xlim=(start, stop), ylabel="Score")


def make_figures(shared: Path, results: Path, cache: Path) -> list[str]:
    status = read_json(results / "analysis_status.json")
    protocol = read_json(shared / "protocol.json")
    keys = [k for k in status["available_methods"] if not k.endswith("-full")]
    if not keys:
        return []
    out = results / "figures"
    out.mkdir(exist_ok=True)
    saved = []

    def save(fig: plt.Figure, name: str) -> None:
        saved.append(name)
        _save(fig, out / name)

    table = _read(results / "main_metrics.csv").set_index("method").loc[keys]
    curve = _read(results / "curves.csv")
    interval = _read(results / "confidence_intervals.csv")
    fault = _read(results / "per_fault.csv")
    alarms = _read(results / "confirmation_metrics.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, name, x, y in zip(
        axes, ("PR", "ROC"), ("Recall", "FPR"), ("Precision", "TPR"), strict=True
    ):
        for key in keys:
            rows = curve.loc[curve.method.eq(key) & curve.curve.eq(name)]
            ax.plot(rows.x, rows.y, label=key)
        if name == "PR":
            ax.axhline(
                table.prevalence.iloc[0],
                color="0.5",
                ls=":",
                label="Доля аномальных окон",
            )
        ax.set(xlabel=x, ylabel=y, title=name, xlim=(0, 1), ylim=(0, 1.02))
        ax.legend(fontsize=8)
    save(fig, "pr_and_roc.png")

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.7))
    for ax, metric, ylabel in zip(
        axes,
        ("ap", "run_far"),
        ("Average Precision", "Доля нормальных прогонов с тревогой"),
        strict=True,
    ):
        ax.bar(keys, table[metric], color="#236082", alpha=0.85)
        if len(interval):
            ci = interval.loc[interval.metric.eq(metric)].set_index("method").loc[keys]
            ax.vlines(np.arange(len(keys)), ci.lo95, ci.hi95, color="#302923", lw=2)
        ax.set(ylim=(0, 1.04), ylabel=ylabel)
    save(fig, "ap_and_run_far.png")

    fig, axes = plt.subplots(1, 3, figsize=(12, 6), layout="constrained")
    for ax, metric, title in zip(
        axes,
        ("ap", "recall", "fault_detection_rate"),
        ("Average Precision", "Recall", "Обнаруженные прогоны"),
        strict=True,
    ):
        matrix = fault.pivot(
            index="fault_number", columns="method", values=metric
        ).reindex(columns=keys)
        tile = ax.imshow(
            matrix.to_numpy(), vmin=0, vmax=1, aspect="auto", cmap="viridis"
        )
        ax.set(
            xticks=np.arange(len(keys)),
            xticklabels=keys,
            yticks=np.arange(len(matrix)),
            yticklabels=matrix.index,
            title=title,
            ylabel="Тип неисправности",
        )
        fig.colorbar(tile, ax=ax, shrink=0.78)
    save(fig, "fault_heatmaps.png")

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    for ax, x, y, xlabel, ylabel in zip(
        axes,
        ("run_far", "run_far", "recall"),
        ("fault_detection_rate", "delay_median_minutes", "delay_median_minutes"),
        ("Run FAR", "Run FAR", "Recall"),
        ("Обнаруженные прогоны", "Медианная задержка, мин", "Медианная задержка, мин"),
        strict=True,
    ):
        for key in keys:
            rows = alarms.loc[alarms.method.eq(key)]
            ax.plot(rows[x], rows[y], "o-", label=key, ms=3)
            for row in rows.itertuples():
                ax.annotate(
                    row.rule,
                    (getattr(row, x), getattr(row, y)),
                    fontsize=6,
                    xytext=(3, 3),
                    textcoords="offset points",
                )
        ax.set(xlabel=xlabel, ylabel=ylabel)
    axes[-1].legend(fontsize=8)
    save(fig, "confirmation_tradeoffs.png")

    fig, ax = plt.subplots(figsize=(7, 4))
    for key in keys:
        detected = (
            _read(results / f"runs_{key}.csv.gz")
            .delay_minutes.dropna()
            .sort_values()
            .to_numpy()
        )
        if len(detected):
            ax.step(
                detected,
                np.arange(1, len(detected) + 1) / len(detected),
                where="post",
                label=key,
            )
    ax.set(
        xlabel="Задержка, мин", ylabel="Накопленная доля среди обнаруженных прогонов"
    )
    ax.legend()
    save(fig, "detection_delay.png")

    eff = _read(results / "efficiency.csv").set_index("method").loc[keys]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
    axes[0].bar(keys, eff.score_seconds, label="Score")
    axes[0].bar(
        keys,
        eff.feature_seconds_shared,
        bottom=eff.score_seconds,
        label="Общие признаки",
    )
    axes[0].set(yscale="log", ylabel="Секунды")
    axes[0].legend(fontsize=8)
    axes[1].scatter(eff.score_seconds, table.ap)
    for key in keys:
        axes[1].annotate(
            key,
            (eff.loc[key, "score_seconds"], table.loc[key, "ap"]),
            xytext=(4, 4),
            textcoords="offset points",
        )
    axes[1].set(
        xscale="log", xlabel="Время расчёта score, с", ylabel="Average Precision"
    )
    save(fig, "efficiency.png")

    runs = pd.read_csv(results / "test_runs.csv")
    meta = pd.read_csv(cache / "test_window_meta.csv")
    onset = np.full(len(runs), len(meta), dtype=np.int64)
    eligible = meta.fault_number.ne(0) & meta.sample_end.ge(meta.onset_sample)
    np.minimum.at(
        onset, meta.loc[eligible, "run_index"], meta.loc[eligible, "window_id"]
    )
    scores = {
        key: np.load(cache / f"score_{key}.npy", mmap_mode="r", allow_pickle=False)
        for key in keys
    }
    caption = "Сквозной индекс окна в независимых прогонах"
    fig, axes = plt.subplots(
        len(keys), 1, figsize=(15, 2.0 * len(keys)), sharex=True, squeeze=False
    )
    for ax, (key, values) in zip(axes[:, 0], scores.items(), strict=True):
        threshold = protocol["method"][key]["threshold"]
        score_sequence(ax, values, threshold, runs, onset)
        ax.set_ylabel(key)
        single, single_ax = plt.subplots(figsize=(15, 3.3))
        score_sequence(single_ax, values, threshold, runs, onset)
        single_ax.set(xlabel=caption, title=key)
        single_ax.legend(loc="lower right")
        save(single, f"sequence_{key}.png")
    axes[-1, 0].set_xlabel(caption)
    save(fig, "sequence_comparison.png")

    primary = "E6" if "E6" in scores else ("E4" if "E4" in scores else keys[0])
    values = scores[primary]
    threshold = protocol["method"][primary]["threshold"]
    if primary == "E6":
        fig, ax = plt.subplots(figsize=(19, 5))
        score_sequence(ax, values, threshold, runs, onset, bins=24000)
        ax.set(
            xlabel=caption,
            title="E6, вся последовательность со всплесками внутри корзин",
        )
        save(fig, "sequence_E6_detailed.png")
    selected_faults = (1, 2) if status["mode"] == "smoke" else (1, 5, 15, 20)
    fig, axes = plt.subplots(
        len(selected_faults), 1, figsize=(12, 2.25 * len(selected_faults))
    )
    for ax, number in zip(axes, selected_faults, strict=True):
        selected = runs.loc[runs.fault_number.eq(number)].head(3)
        score_sequence(
            ax,
            values,
            threshold,
            runs,
            onset,
            bins=1000,
            start=int(selected.window_start.iloc[0]),
            stop=int(selected.window_stop.iloc[-1]),
        )
        ax.set(title=f"{primary}, тип {number}, первые три прогона")
    axes[-1].set_xlabel(caption)
    save(fig, "sequence_fault_zoom.png")

    fig, axes = plt.subplots(
        len(selected_faults) + 1,
        1,
        figsize=(10, 2.2 * (len(selected_faults) + 1)),
        sharex=True,
    )
    for ax, number in zip(axes, (0, *selected_faults), strict=True):
        run = runs.loc[runs.fault_number.eq(number)].iloc[0]
        left, right = int(run.window_start), int(run.window_stop)
        scores_run = values[left:right]
        time = meta.sample_end.iloc[left:right].to_numpy() * protocol["period_minutes"]
        alarm = scores_run > threshold
        ax.plot(time, scores_run, lw=1.1)
        ax.axhline(threshold, color="#9f3220", ls="--", lw=0.8, label="Порог")
        if number:
            ax.axvline(
                run.onset_sample * protocol["period_minutes"],
                color="0.3",
                ls=":",
                label="Начало неисправности",
            )
        if alarm.any():
            pos = np.flatnonzero(alarm)[0]
            ax.scatter(
                time[pos],
                scores_run[pos],
                marker="x",
                color="#a52b11",
                label="Первая тревога",
                zorder=3,
            )
        confirmed = confirm_alarm(alarm, np.zeros(len(alarm), dtype=int), 2, 3)
        ax.scatter(
            time[confirmed],
            scores_run[confirmed],
            s=10,
            color="#65358a",
            label="Подтверждение T4",
        )
        ax.set(
            ylabel="Score",
            title=f"{primary}, тип {number}, прогон {run.simulation_run}",
        )
        ax.legend(fontsize=7, ncol=4, loc="upper left")
    axes[-1].set_xlabel("Момент доступности окна, мин")
    save(fig, "score_examples.png")
    return saved
