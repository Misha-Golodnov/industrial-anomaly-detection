"""Подготовка общего паспорта и признаков официального Test TEP."""

from __future__ import annotations

import os
from collections import Counter
from functools import partial
from itertools import pairwise
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import pandas as pd
from pyreadr.librdata import Parser
from threadpoolctl import threadpool_limits

from industrial_novelty.data.rocketpfn import _sha256
from industrial_novelty.data.schema import (
    ALL_CHANNELS,
    ID_COLUMNS,
    SHUTDOWN_PRESSURE_COLUMN,
    SHUTDOWN_PRESSURE_KPA,
)
from industrial_novelty.data.windows import windows_from_frame
from industrial_novelty.eval.rocketpfn_context_stability import read_json
from industrial_novelty.eval.rocketpfn_pilot import measure
from industrial_novelty.eval.rocketpfn_tep_control import RunControl
from industrial_novelty.eval.rocketpfn_tep_protocol import (
    BATCH,
    SOURCE_NAMES,
    THREADS,
    load_bundle,
    project,
    require_protocol,
)
from industrial_novelty.eval.rocketpfn_validation import write_json
from industrial_novelty.eval.rocketpfn_validation_stages import (
    configure_validation_runtime,
)

RUNS_PER_SHARD = 32
CLASSICAL_BLOCK = 8192


class DiskColumns(Parser):
    """Тот же librdata, что в pyreadr.read_r, с записью столбцов вместо общей RAM-таблицы."""

    def __init__(self, directory: Path) -> None:
        self.directory = directory
        self.names: dict[int, str] = {}
        self.tables: list[str] = []
        self.counts: list[int] = []

    def handle_table(self, name: str) -> None:
        self.tables.append(name)

    def handle_column(
        self, name: str, data_type: Any, data: np.ndarray, count: int
    ) -> None:
        values = np.asarray(data)
        if values.shape != (count,) or values.dtype.kind not in "iuf":
            raise ValueError(f"TEP содержит неожиданную колонку {name} ({data_type}).")
        np.save(
            self.directory / f"column_{len(self.counts):02}.npy",
            values,
            allow_pickle=False,
        )
        self.counts.append(count)

    def handle_column_name(self, name: str, index: int) -> None:
        self.names[index] = name


def open_columns(file: Path, cache: Path) -> tuple[dict[str, np.ndarray], dict]:
    """Получить отображённые на диск массивы после проверки SHA исходного RData."""
    digest = _sha256(file)
    directory = cache / f"{file.stem}_{digest[:12]}"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "columns.json"
    if path.exists():
        record = read_json(path)
        if record["source_sha256"] != digest:
            raise ValueError("Изменился исходный RData.")
    else:
        parser = DiskColumns(directory)
        parser.parse(os.fsencode(file))
        names = [parser.names[i] for i in range(len(parser.counts))]
        if (
            len(parser.tables) != 1
            or len(set(parser.counts)) != 1
            or set(names) != {*ID_COLUMNS, *ALL_CHANNELS}
            or len(names) != 55
        ):
            raise ValueError(f"Неожиданная структура таблицы {file.name}.")
        record = {
            "source_sha256": digest,
            "names": names,
            "rows": parser.counts[0],
            "object": parser.tables[0],
        }
        write_json(path, record)
    arrays = {
        name: np.load(
            directory / f"column_{i:02}.npy", mmap_mode="r", allow_pickle=False
        )
        for i, name in enumerate(record["names"])
    }
    if any(v.shape != (record["rows"],) for v in arrays.values()):
        raise ValueError("Повреждён кэш столбцов RData.")
    return arrays, record


def label_windows(meta: pd.DataFrame, onset: int, period: int) -> pd.DataFrame:
    """Сохранить переходные окна с отдельной меткой -1 и временем доступности."""
    faulty = meta.fault_number.ne(0)
    post = faulty & meta.sample_start.ge(onset)
    end_post = faulty & meta.sample_end.ge(onset)
    return meta.assign(
        label=np.select([post, end_post], [1, -1], default=0).astype(np.int8),
        label_end=end_post.astype(np.int8),
        onset_sample=np.where(faulty, onset, 0),
        available_minutes=meta.sample_end * period,
    )


def _integer_id(array: np.ndarray, name: str) -> np.ndarray:
    if (
        not np.isfinite(array).all()
        or np.any(array < 0)
        or np.any(array > np.iinfo(np.int32).max)
    ):
        raise ValueError(f"Некорректный диапазон {name}.")
    ids = np.asarray(array, dtype=np.int32)
    if not np.array_equal(array, ids):
        raise ValueError(f"Дробные идентификаторы в {name}.")
    return ids


def survey(
    columns: dict[str, np.ndarray], source: str, *, normal: bool, protocol: dict
) -> tuple[pd.DataFrame, np.ndarray, dict]:
    ids = [_integer_id(columns[k], k) for k in ID_COLUMNS]
    fault, run, sample = ids
    keys = np.unique(fault).tolist()
    if keys != ([0] if normal else list(range(1, 21))):
        raise ValueError(f"Неполный набор типов в {source}: {keys}.")
    missing, infinite = {}, {}
    for channel in ALL_CHANNELS:
        values = columns[channel]
        missing[channel] = int(np.isnan(values).sum())
        infinite[channel] = int(np.isinf(values).sum())
    order = np.lexsort((sample, run, fault)).astype(np.int32)
    f, r, s = (values[order] for values in ids)
    breaks = np.flatnonzero((f[1:] != f[:-1]) | (r[1:] != r[:-1])) + 1
    boundaries = np.r_[0, breaks, len(s)]
    within_run = np.ones(len(s) - 1, dtype=bool)
    within_run[breaks - 1] = False
    step = np.diff(s)
    duplicates = int(np.sum((step == 0) & within_run))
    gap_count = int(np.sum((step > 1) & within_run))
    pressure = columns[SHUTDOWN_PRESSURE_COLUMN]
    records = []
    onset = protocol["fault_onset_sample"]
    for start, stop in pairwise(boundaries):
        n = int(stop - start)
        positions = order[start:stop]
        trip = np.flatnonzero(pressure[positions] >= SHUTDOWN_PRESSURE_KPA)
        count = max(0, (n - protocol["window"]) // protocol["stride"] + 1)
        records.append(
            {
                "source": source,
                "fault_number": int(f[start]),
                "simulation_run": int(r[start]),
                "row_start": int(start),
                "row_stop": int(stop),
                "samples": n,
                "first_sample": int(s[start]),
                "last_sample": int(s[stop - 1]),
                "onset_sample": 0 if normal else onset,
                "windows": count,
                "pressure_trip_sample": int(s[start + trip[0]]) if len(trip) else 0,
            }
        )
    catalogue = pd.DataFrame(records)
    nominal = int(catalogue.samples.max())
    counts = catalogue.groupby("fault_number").size()
    report = {
        "source": source,
        "rows": len(s),
        "channels": len(ALL_CHANNELS),
        "runs": len(catalogue),
        "types": keys,
        "runs_by_type": {str(k): int(v) for k, v in counts.items()},
        "run_lengths": {str(k): int(v) for k, v in Counter(catalogue.samples).items()},
        "shorter_than_longest_run": int(catalogue.samples.lt(nominal).sum()),
        "pressure_trip_runs": int(catalogue.pressure_trip_sample.gt(0).sum()),
        "windows": int(catalogue.windows.sum()),
        "missing": missing,
        "infinite": infinite,
        "duplicates": duplicates,
        "internal_sample_gaps": gap_count,
        "first_sample_min": int(catalogue.first_sample.min()),
        "last_sample_max": int(catalogue.last_sample.max()),
    }
    return catalogue, order, report


def audit_test(root: Path, results: Path, cache: Path) -> dict:
    """Открыть только два официальных файла после фиксации протокола."""
    protocol = require_protocol(root, results)
    digest = _sha256(results / "protocol.json")
    audits, catalogues = [], []
    for i, source in enumerate(SOURCE_NAMES):
        columns, raw = open_columns(root / f"data/raw/{source}.RData", cache / "raw")
        catalogue, order, report = survey(
            columns, source, normal=i == 0, protocol=protocol
        )
        audits.append(report | {"sha256": raw["source_sha256"]})
        catalogues.append(catalogue)
        np.save(cache / f"{source}_ordered_rows.npy", order, allow_pickle=False)
        print(
            f"{source}: {report['rows']} строк, {report['runs']} прогонов, {report['windows']} окон",
            flush=True,
        )
        del columns, order
    catalogue = pd.concat(catalogues, ignore_index=True)
    catalogue["window_stop"] = catalogue.windows.cumsum()
    catalogue["window_start"] = catalogue.window_stop - catalogue.windows
    catalogue.insert(0, "run_index", np.arange(len(catalogue)))
    catalogue.to_csv(results / "test_runs.csv", index=False)
    audit = {
        "protocol_sha256": digest,
        "sources": audits,
        "n_runs": len(catalogue),
        "total_windows": int(catalogue.windows.sum()),
        "onset_sample": protocol["fault_onset_sample"],
        "period_minutes": protocol["period_minutes"],
        "shutdown_proxy": f"{SHUTDOWN_PRESSURE_COLUMN} >= {SHUTDOWN_PRESSURE_KPA} kPa",
    }
    write_json(results / "test_audit.json", audit)
    if any(
        any(r[field].values()) for r in audits for field in ("missing", "infinite")
    ) or any(
        r["duplicates"] or r["internal_sample_gaps"] or r["first_sample_min"] != 1
        for r in audits
    ):
        raise ValueError(
            "Test содержит дефекты сетки. Подробности сохранены в test_audit.json."
        )
    return audit


def _feature_part(
    rows: pd.DataFrame,
    order: np.ndarray,
    columns: dict[str, np.ndarray],
    bundles: dict,
    protocol: dict,
) -> tuple[pd.DataFrame, dict[str, np.ndarray], dict]:
    positions = np.concatenate(
        [order[a:b] for a, b in zip(rows.row_start, rows.row_stop, strict=True)]
    )
    frame = pd.DataFrame({name: data[positions] for name, data in columns.items()})
    windows = windows_from_frame(
        frame,
        channels=ALL_CHANNELS,
        window_size=protocol["window"],
        stride=protocol["stride"],
        scaler=bundles["stats"]["channel_scaler"],
        fault_onset_sample=None,
        shutdown_pressure=SHUTDOWN_PRESSURE_KPA,
        split=rows.source.iloc[0],
    )
    meta = label_windows(
        windows.meta, protocol["fault_onset_sample"], protocol["period_minutes"]
    )
    expected = int(rows.windows.sum())
    if (
        len(meta) != expected
        or not np.array_equal(
            meta.simulation_run, np.repeat(rows.simulation_run, rows.windows)
        )
        or not np.array_equal(
            meta.fault_number, np.repeat(rows.fault_number, rows.windows)
        )
    ):
        raise ValueError("Порядок окон не соответствует паспорту прогонов.")
    meta = meta.assign(
        window_id=np.arange(rows.window_start.iloc[0], rows.window_stop.iloc[-1]),
        run_index=np.repeat(rows.run_index.to_numpy(), rows.windows.to_numpy()),
        source=rows.source.iloc[0],
    )
    projected, timings = {}, {}
    with threadpool_limits(limits=THREADS):
        for kind, bundle in bundles.items():
            projected[kind], timings[kind] = measure(
                partial(project, bundle, windows.X)
            )
    return meta, projected, timings


def manifest_rows(runs: pd.DataFrame, protocol: dict) -> pd.DataFrame:
    """Восстановить календарь, включая смешанные окна, по аудиту прогонов."""
    count = runs.windows.to_numpy(dtype=np.int64)
    gid = np.arange(int(runs.window_start.iloc[0]), int(runs.window_stop.iloc[-1]))
    within = gid - np.repeat(runs.window_start.to_numpy(), count)
    start = np.repeat(runs.first_sample.to_numpy(), count) + within * protocol["stride"]
    trip = np.repeat(runs.pressure_trip_sample.to_numpy(), count)
    meta = pd.DataFrame(
        {
            "window_id": gid,
            "source": np.repeat(runs.source.to_numpy(), count),
            "run_index": np.repeat(runs.run_index.to_numpy(), count),
            "fault_number": np.repeat(runs.fault_number.to_numpy(), count),
            "simulation_run": np.repeat(runs.simulation_run.to_numpy(), count),
            "window_index_in_run": within,
            "sample_start": start,
            "sample_end": start + protocol["window"] - 1,
            "post_shutdown": (trip > 0) & (start >= trip),
            "tabpfn_packet": gid // BATCH,
            "classical_block": gid // CLASSICAL_BLOCK,
        }
    )
    return label_windows(
        meta, protocol["fault_onset_sample"], protocol["period_minutes"]
    )


def create_evaluation_manifest(
    shared: Path, results: Path, cache: Path, mode: str
) -> dict:
    """Материализовать оба режима без расчёта признаков или score."""
    if mode not in {"smoke", "full"}:
        raise ValueError("Режим должен быть smoke или full.")
    results.mkdir(parents=True, exist_ok=True)
    cache.mkdir(parents=True, exist_ok=True)
    protocol = read_json(shared / "protocol.json")
    audit = read_json(shared / "test_audit.json")
    if audit["protocol_sha256"] != _sha256(shared / "protocol.json") or any(
        r["duplicates"]
        or r["internal_sample_gaps"]
        or any(r["missing"].values())
        or any(r["infinite"].values())
        for r in audit["sources"]
    ):
        raise ValueError(
            "Протокол или проверенная сетка официальных файлов изменились."
        )
    signature = {
        "mode": mode,
        "protocol_sha256": audit["protocol_sha256"],
        "audit_sha256": _sha256(shared / "test_audit.json"),
        "input_runs_sha256": _sha256(shared / "test_runs.csv"),
        "tabpfn_batch": BATCH,
        "classical_block": CLASSICAL_BLOCK,
    }
    target = results / "evaluation_manifest.json"
    meta_path = cache / "test_window_meta.csv"
    if target.exists():
        saved = read_json(target)
        if (
            saved["signature"] != signature
            or _sha256(meta_path) != saved["metadata_sha256"]
            or any(_sha256(results / k) != v for k, v in saved["files"].items())
        ):
            raise ValueError("Манифест окон или его файлы изменились.")
        return saved
    all_runs = pd.read_csv(shared / "test_runs.csv")
    runs = (
        pd.concat(
            [
                all_runs.loc[all_runs.fault_number.eq(f)].head(n)
                for f, n in ((0, 2), (1, 1), (2, 1))
            ],
            ignore_index=True,
        )
        if mode == "smoke"
        else all_runs.copy()
    )
    if mode == "smoke" and runs.fault_number.tolist() != [0, 0, 1, 2]:
        raise ValueError(
            "Smoke требует два нормальных прогона и по одному прогону типов 1 и 2."
        )
    runs["run_index"] = np.arange(len(runs))
    runs["window_stop"] = runs.windows.cumsum()
    runs["window_start"] = runs.window_stop - runs.windows
    runs.to_csv(results / "test_runs.csv", index=False)
    files = {"test_runs.csv": _sha256(results / "test_runs.csv")}
    counts = Counter()
    temporary = meta_path.with_suffix(".part")
    for i in range(0, len(runs), 800):
        frame = manifest_rows(runs.iloc[i : i + 800], protocol)
        frame.to_csv(temporary, mode="w" if i == 0 else "a", header=i == 0, index=False)
        name = f"test_windows_{int(frame.window_id.iloc[0]):07}.csv.gz"
        frame.to_csv(
            results / name, index=False, compression={"method": "gzip", "mtime": 0}
        )
        files[name] = _sha256(results / name)
        counts.update(frame.label.value_counts().to_dict())
    temporary.replace(meta_path)
    record = {
        "signature": signature,
        "total_windows": int(runs.windows.sum()),
        "runs": len(runs),
        "labels": {"normal": counts[0], "transition": counts[-1], "fault": counts[1]},
        "metadata_sha256": _sha256(meta_path),
        "files": files,
    }
    write_json(target, record)
    return record


def prepare_features(
    root: Path,
    shared: Path,
    results: Path,
    raw_cache: Path,
    cache: Path,
    window_manifest: dict,
    control: RunControl,
) -> dict:
    protocol = require_protocol(root, shared)
    configure_validation_runtime(root, raw_cache / "runtime")
    signature = {
        "window_manifest_sha256": _sha256(results / "evaluation_manifest.json"),
        "preparation_sha256": _sha256(Path(__file__)),
        "feature_artifacts": protocol["feature_artifacts"],
        "runs_per_shard": RUNS_PER_SHARD,
    }
    finished = cache / "feature_manifest.json"
    if finished.exists():
        old = read_json(finished)
        if old["signature"] != signature or any(
            _sha256(cache / k) != v for k, v in old["files"].items()
        ):
            raise ValueError("Кэш общего признакового представления изменился.")
        return old
    parts = cache / f"feature_parts_{signature['preparation_sha256'][:12]}"
    parts.mkdir(exist_ok=True)
    marker = parts / "signature.json"
    if marker.exists() and read_json(marker) != signature:
        raise ValueError("Частично подготовленные признаки имеют другую сигнатуру.")
    write_json(marker, signature)
    runs = pd.read_csv(results / "test_runs.csv")
    bundles = {k: load_bundle(root, k) for k in ("stats", "rocket")}
    for key in ("mean_", "scale_"):
        if not np.array_equal(
            getattr(bundles["stats"]["channel_scaler"], key),
            getattr(bundles["rocket"]["channel_scaler"], key),
        ):
            raise ValueError("Семейства признаков используют разный масштаб каналов.")
    manifest, timings = [], []
    start_clock = perf_counter()
    for source, group in runs.groupby("source", sort=False):
        columns, raw = open_columns(
            root / f"data/raw/{source}.RData", raw_cache / "raw"
        )
        audit = read_json(shared / "test_audit.json")
        if raw["source_sha256"] != next(
            r["sha256"] for r in audit["sources"] if r["source"] == source
        ):
            raise ValueError("Контрольная сумма официального источника изменилась.")
        order = np.load(
            raw_cache / f"{source}_ordered_rows.npy", mmap_mode="r", allow_pickle=False
        )
        for i in range(0, len(group), RUNS_PER_SHARD):
            rows = group.iloc[i : i + RUNS_PER_SHARD]
            left, right = int(rows.window_start.iloc[0]), int(rows.window_stop.iloc[-1])
            if left == right:
                continue
            directory = parts / f"{left:07}"
            directory.mkdir(exist_ok=True)
            done = directory / "done.json"
            if not done.exists():
                control.check()
                meta, z, time = _feature_part(rows, order, columns, bundles, protocol)
                columns_to_compare = [
                    "window_id",
                    "label",
                    "label_end",
                    "run_index",
                    "sample_start",
                    "sample_end",
                    "post_shutdown",
                ]
                if not np.array_equal(
                    meta[columns_to_compare],
                    manifest_rows(rows, protocol)[columns_to_compare],
                ):
                    raise ValueError(
                        "Фактические окна отличаются от заранее размеченной сетки."
                    )
                for kind, values in z.items():
                    np.save(directory / f"{kind}.npy", values, allow_pickle=False)
                write_json(
                    done,
                    {
                        "start": left,
                        "end": right,
                        "timings": time,
                        "files": {
                            name: _sha256(directory / name)
                            for name in ("rocket.npy", "stats.npy")
                        },
                    },
                )
                control.check()
            info = read_json(done)
            if (info["start"], info["end"]) != (left, right) or any(
                _sha256(directory / k) != v for k, v in info["files"].items()
            ):
                raise ValueError("Шард признаков не соответствует ожидаемым окнам.")
            manifest.append((directory, left, right))
            timings.extend(
                {"kind": k, "n_windows": right - left, **v}
                for k, v in info["timings"].items()
            )
            if len(manifest) % 40 == 0 or right == window_manifest["total_windows"]:
                print(
                    f"Признаки: {right}/{window_manifest['total_windows']} окон",
                    flush=True,
                )
        del columns, order
    n = window_manifest["total_windows"]
    for kind in bundles:
        target = np.lib.format.open_memmap(
            cache / f"test_{kind}.npy", mode="w+", dtype=np.float32, shape=(n, 8)
        )
        for directory, a, b in manifest:
            target[a:b] = np.load(directory / f"{kind}.npy", allow_pickle=False)
        target.flush()
        del target
    pd.DataFrame(timings).to_csv(results / "feature_efficiency.csv", index=False)
    record = {
        "signature": signature,
        "total_windows": n,
        "labels": window_manifest["labels"],
        "preparation_wall_seconds": perf_counter() - start_clock,
        "files": {
            name: _sha256(cache / name)
            for name in ("test_rocket.npy", "test_stats.npy", "test_window_meta.csv")
        },
    }
    write_json(finished, record)
    write_json(results / "test_window_manifest.json", record)
    return record
