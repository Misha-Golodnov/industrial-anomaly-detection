"""Пакетный скоринг с транзакционным возобновлением без повторов."""

from __future__ import annotations

import hashlib
import json
import os
from functools import partial
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from industrial_novelty.data.rocketpfn import _sha256
from industrial_novelty.eval.rocketpfn_context_stability import read_json
from industrial_novelty.eval.rocketpfn_pilot import environment_report, measure
from industrial_novelty.eval.rocketpfn_tep_control import RunControl
from industrial_novelty.eval.rocketpfn_tep_data import CLASSICAL_BLOCK
from industrial_novelty.eval.rocketpfn_tep_protocol import (
    BATCH,
    THREADS,
    require_protocol,
    score_model,
)
from industrial_novelty.eval.rocketpfn_validation import write_json
from industrial_novelty.eval.rocketpfn_validation_stages import (
    configure_validation_runtime,
)


class ScorePackets:
    """Один атомарно опубликованный файл на полный вычислительный блок."""

    def __init__(
        self,
        path: Path,
        signature: dict,
        *,
        size: int,
        batch: int,
        threshold: float = 0.0,
    ) -> None:
        self.size, self.batch = size, batch
        self.path, self.threshold = path, threshold
        self.method = signature.get("method", "test")
        path.mkdir(parents=True, exist_ok=True)
        config = signature | {
            "size": size,
            "batch": batch,
            "threshold": threshold,
            "operator": ">",
        }
        identity = json.dumps(config, sort_keys=True, allow_nan=False)
        self.hash = hashlib.sha256(identity.encode()).hexdigest()
        meta = path / "signature.json"
        if meta.exists() and read_json(meta) != {
            "sha256": self.hash,
            "configuration": json.loads(identity),
        }:
            raise ValueError(
                f"Кэш {path} относится к другой конфигурации или сетке окон."
            )
        if not meta.exists():
            write_json(
                meta, {"sha256": self.hash, "configuration": json.loads(identity)}
            )

    def _boundary(self, start: int) -> int:
        if start < 0 or start >= self.size or start % self.batch:
            raise ValueError(f"Сдвиг {start} нарушает общую схему пакетов.")
        return min(start + self.batch, self.size)

    def get(self, start: int) -> tuple[np.ndarray, dict] | None:
        self._boundary(start)
        file = self.path / f"block_{start:07}.npz"
        if not file.exists():
            return None
        return self._read(file, start)

    def _read(self, path: Path, start: int) -> tuple[np.ndarray, dict]:
        stop = self._boundary(start)
        with np.load(path, allow_pickle=False) as block:
            header = json.loads(block["header"].item())
            values, alarm, ids = block["score"], block["alarm"], block["window_id"]
        if (
            header["hash"] != self.hash
            or header["status"] != "ok"
            or header["method"] != self.method
            or header["threshold"] != self.threshold
            or header["operator"] != ">"
            or not np.array_equal(ids, np.arange(start, stop))
            or values.shape != (stop - start,)
            or not np.isfinite(values).all()
            or not np.array_equal(alarm, values > self.threshold)
        ):
            raise ValueError(
                f"Блок {path.name} неполный или не соответствует текущему протоколу."
            )
        return values, header["timing"]

    def put(self, start: int, score: np.ndarray, timing: dict) -> None:
        stop = self._boundary(start)
        values = np.asarray(score, dtype="<f8")
        if values.shape != (stop - start,) or not np.isfinite(values).all():
            raise ValueError("Модель вернула неполный пакет или неконечные оценки.")
        target = self.path / f"block_{start:07}.npz"
        if target.exists():
            raise ValueError(f"Блок {start} уже сохранён.")
        temp = target.with_suffix(".part")
        header = {
            "hash": self.hash,
            "method": self.method,
            "threshold": self.threshold,
            "operator": ">",
            "status": "ok",
            "timing": timing,
        }
        with temp.open("wb") as handle:
            np.savez(
                handle,
                header=json.dumps(header, allow_nan=False),
                score=values,
                alarm=values > self.threshold,
                window_id=np.arange(start, stop),
            )
            handle.flush()
            os.fsync(handle.fileno())
        self._read(temp, start)
        temp.replace(target)

    def assemble(self) -> tuple[np.ndarray, list[dict]]:
        result = np.empty(self.size, dtype=np.float64)
        timing = []
        for start in range(0, self.size, self.batch):
            packet = self.get(start)
            if packet is None:
                raise ValueError(f"Не хватает пакета с позиции {start}.")
            values, elapsed = packet
            result[start : start + len(values)] = values
            timing.append(elapsed)
        return result, timing


def run_test(
    root: Path,
    shared: Path,
    results: Path,
    cache: Path,
    methods: list[str],
    features: dict,
    control: RunControl,
) -> None:
    protocol = require_protocol(root, shared)
    if not methods or any(key not in protocol["method"] for key in methods):
        raise ValueError(
            "Нужен список ID из предварительно зафиксированного протокола."
        )
    configure_validation_runtime(root, cache / "runtime")
    import torch

    torch.set_num_threads(THREADS)
    env = environment_report()
    old_env = read_json(shared / "environment.json")
    if env["versions"] != old_env["versions"] or env["cpu"] != old_env["cpu"]:
        raise ValueError("Вычислительная среда отличается от зафиксированной.")
    n = features["total_windows"]
    methods = list(dict.fromkeys(methods))
    elapsed_start = perf_counter()
    for key in methods:
        cfg = protocol["method"][key]
        batch = BATCH if cfg["algorithm"] == "TabPFN" else CLASSICAL_BLOCK
        data_file = f"test_{cfg['kind']}.npy"
        data = np.load(cache / data_file, mmap_mode="r", allow_pickle=False)
        signature = {
            "protocol_sha256": _sha256(shared / "protocol.json"),
            "feature_sha256": features["files"][data_file],
            "meta_sha256": features["files"]["test_window_meta.csv"],
            "implementation_sha256": _sha256(Path(__file__)),
            "model_loader_sha256": _sha256(
                Path(__file__).with_name("rocketpfn_tep_protocol.py")
            ),
            "evaluation_manifest_sha256": _sha256(results / "evaluation_manifest.json"),
            "method": key,
            "device": protocol["device"],
            "versions": env["versions"],
        }
        score_fn: Any = None
        times = []
        new_blocks = 0
        load_time = None
        packets = ScorePackets(
            cache / "packets" / key,
            signature,
            size=n,
            batch=batch,
            threshold=cfg["threshold"],
        )
        reused = 0
        total_blocks = (n + batch - 1) // batch
        for start in range(0, n, batch):
            old = packets.get(start)
            stop = min(start + batch, n)
            if old is not None:
                times.append(old[1]["seconds"])
                reused += 1
                continue
            control.check()
            if score_fn is None:
                score_fn, load_time = measure(
                    partial(score_model, root, shared, key, cfg)
                )
            if cfg["algorithm"] == "TabPFN":
                score, timing = measure(partial(score_fn, data[start:stop]))
            else:
                with threadpool_limits(limits=THREADS):
                    score, timing = measure(partial(score_fn, data[start:stop]))
            packets.put(start, score, timing)
            times.append(timing["seconds"])
            new_blocks += 1
            done = start // batch + 1
            left = total_blocks - done
            if new_blocks % 50 == 1 or stop == n:
                eta = float(np.mean(times[-50:]) * left)
                print(
                    f"{key}: блок {done}/{total_blocks}, окон {stop}/{n}, осталось {left} блоков, прошло {control.elapsed / 60:.1f} мин, ETA {eta / 60:.1f} мин",
                    flush=True,
                )
                write_json(
                    results / "progress.json",
                    {
                        "method": key,
                        "blocks_done": done,
                        "blocks_left": left,
                        "windows_done": stop,
                        "total": n,
                        "elapsed_seconds": control.elapsed,
                        "eta_seconds": eta,
                    },
                )
            control.check()
        score, all_timings = packets.assemble()
        write_json(
            results / f"resume_{key}.json",
            {
                "method": key,
                "reused_blocks": reused,
                "new_blocks": new_blocks,
                "total_blocks": total_blocks,
                "configuration_sha256": packets.hash,
            },
        )
        _publish_model_scores(
            results,
            cache,
            key,
            score,
            cfg["threshold"],
            all_timings,
            load_time,
            signature,
        )
    print(
        f"Завершены {', '.join(methods)} за {perf_counter() - elapsed_start:.1f} с текущего запуска.",
        flush=True,
    )


def _publish_model_scores(
    results: Path,
    cache: Path,
    key: str,
    score: np.ndarray,
    threshold: float,
    timings: list[dict],
    load_time: dict | None,
    signature: dict,
) -> None:
    directory = results / "scores" / key
    directory.mkdir(parents=True, exist_ok=True)
    completed = directory / "complete.json"
    target = cache / f"score_{key}.npy"
    if completed.exists():
        manifest = read_json(completed)
        if (
            manifest["signature"] != signature
            or not target.exists()
            or _sha256(target) != manifest["score_sha256"]
        ):
            raise ValueError(
                f"Изменилась ранее опубликованная последовательность {key}."
            )
        if any(
            _sha256(directory / path) != digest
            for path, digest in manifest["parts"].items()
        ):
            raise ValueError(f"Изменились опубликованные части {key}.")
        return
    np.save(target, score, allow_pickle=False)
    parts = {}
    for start in range(0, len(score), 200_000):
        values = score[start : start + 200_000]
        name = f"{start:07}.csv.gz"
        pd.DataFrame(
            {
                "window_id": np.arange(start, start + len(values)),
                "score": values,
                "alarm": values > threshold,
            }
        ).to_csv(directory / name, index=False)
        parts[name] = _sha256(directory / name)
    seconds = float(sum(row["seconds"] for row in timings))
    manifest = {
        "signature": signature,
        "score_sha256": _sha256(target),
        "parts": parts,
        "threshold": threshold,
        "windows": len(score),
        "packets": len(timings),
        "score_seconds": seconds,
        "windows_per_second": len(score) / seconds,
        "seconds_per_window": seconds / len(score),
        "peak_rss_mib": max(x["sampled_peak_rss_mib"] for x in timings),
        "peak_vram_mib": None,
        "load_or_context_fit": load_time,
    }
    write_json(completed, manifest)
