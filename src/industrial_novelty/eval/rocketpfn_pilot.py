"""Измерения технического пилота без доступа к неисправным данным."""

from __future__ import annotations

import hashlib
import os
import platform
import threading
import urllib.request
from collections.abc import Callable
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import psutil

CHECKPOINT_REVISION = "02a44705ff7790b50cded404bc59adb94da456a1"
CHECKPOINT_SHA256 = "2ab5a07d5c41dfe6db9aa7ae106fc6de898326c2765be66505a07e2868c10736"


def configure_runtime(project_root: Path) -> Path:
    """Локальные кэши и отключение телеметрии до импорта TabPFN."""
    cache = project_root / "data" / "processed" / "rocketpfn_pilot"
    cache.mkdir(parents=True, exist_ok=True)
    os.environ["TABPFN_DISABLE_TELEMETRY"] = "1"
    os.environ["DO_NOT_TRACK"] = "1"
    os.environ["SKB_DATA_DIRECTORY"] = str(cache / "skrub")
    os.environ["TABPFN_MODEL_CACHE_DIR"] = str(cache / "checkpoints")
    os.environ.setdefault("NUMBA_CACHE_DIR", str(cache / "numba"))
    if os.environ.get("FAST_TEST_MODE") == "1":
        raise RuntimeError("Отключите FAST_TEST_MODE: он заменяет число перестановок.")
    return cache


def ensure_checkpoint(cache: Path) -> Path:
    """Скачать только публичные веса с закреплённой ревизией и проверить SHA256."""
    folder = cache / "checkpoints"
    folder.mkdir(parents=True, exist_ok=True)
    checkpoint = folder / "tabpfn-v2-regressor.ckpt"
    if not checkpoint.is_file():
        url = (
            "https://huggingface.co/Prior-Labs/TabPFN-v2-reg/resolve/"
            f"{CHECKPOINT_REVISION}/{checkpoint.name}"
        )
        temporary = checkpoint.with_suffix(".part")
        with (
            urllib.request.urlopen(url, timeout=60) as response,
            temporary.open("wb") as out,
        ):
            while chunk := response.read(1024 * 1024):
                out.write(chunk)
        with temporary.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != CHECKPOINT_SHA256:
            raise ValueError("SHA256 скачанного checkpoint не совпадает.")
        temporary.replace(checkpoint)
    with checkpoint.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != CHECKPOINT_SHA256:
        raise ValueError("Локальные веса повреждены или относятся к другой версии.")
    return checkpoint


def measure[T](call: Callable[[], T], *, device: str = "cpu") -> tuple[T, dict]:
    """Время и выборочный пик RSS процесса, не всей операционной системы."""
    import torch

    gpu = device.startswith("cuda")
    if gpu:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    process = psutil.Process()
    before = process.memory_info().rss
    samples = [before]
    stop = threading.Event()

    def sample() -> None:
        while not stop.wait(0.02):
            samples.append(process.memory_info().rss)

    monitor = threading.Thread(target=sample, daemon=True)
    monitor.start()
    started = perf_counter()
    try:
        result = call()
        if gpu:
            torch.cuda.synchronize()
    finally:
        elapsed = perf_counter() - started
        stop.set()
        monitor.join()
    after = process.memory_info().rss
    samples.append(after)
    info = {
        "seconds": elapsed,
        "rss_before_mib": before / 2**20,
        "rss_after_mib": after / 2**20,
        "sampled_peak_rss_mib": max(samples) / 2**20,
        "sample_interval_seconds": 0.02,
        "cuda_peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20
        if gpu
        else None,
        "cuda_peak_reserved_mib": torch.cuda.max_memory_reserved() / 2**20
        if gpu
        else None,
    }
    return result, info


def environment_report() -> dict:
    """Паспорт фактического локального окружения."""
    import torch

    versions = {}
    for name in (
        "numpy",
        "pandas",
        "scipy",
        "scikit-learn",
        "sktime",
        "numba",
        "tabpfn",
        "tabpfn-extensions",
        "torch",
        "pyreadr",
        "psutil",
    ):
        try:
            versions[name] = version(name)
        except PackageNotFoundError:
            versions[name] = None
    cpu = platform.processor()
    if platform.system() == "Windows":
        import winreg

        with winreg.OpenKey(
            winreg.HKEY_LOCAL_MACHINE,
            r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
        ) as key:
            cpu = winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    physical_gpu = []
    try:
        import pynvml

        pynvml.nvmlInit()
        for i in range(pynvml.nvmlDeviceGetCount()):
            handle = pynvml.nvmlDeviceGetHandleByIndex(i)
            physical_gpu.append(
                {
                    "name": pynvml.nvmlDeviceGetName(handle),
                    "total_vram_mib": pynvml.nvmlDeviceGetMemoryInfo(handle).total
                    / 2**20,
                }
            )
        pynvml.nvmlShutdown()
    except Exception as exc:  # noqa: BLE001 - диагностика устройства не должна прерывать CPU-пилот
        physical_gpu = [{"inventory_error": f"{type(exc).__name__}: {exc}"}]
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "cpu": cpu,
        "logical_cpus": psutil.cpu_count(),
        "total_ram_mib": psutil.virtual_memory().total / 2**20,
        "available_ram_mib": psutil.virtual_memory().available / 2**20,
        "cuda_available": torch.cuda.is_available(),
        "physical_gpu_nvml": physical_gpu,
        "torch_cuda_version": torch.version.cuda,
        "gpu": [
            {
                "name": torch.cuda.get_device_name(i),
                "total_vram_mib": torch.cuda.get_device_properties(i).total_memory
                / 2**20,
            }
            for i in range(torch.cuda.device_count())
        ],
        "versions": versions,
    }


def synthetic_dependency(seed: int = 42) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Нарушение зависимости при сохранении диапазонов отдельных координат."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(-2, 2, 100)
    train = np.column_stack((x, x + rng.normal(0, 0.04, len(x))))
    x = rng.uniform(-1.5, 1.5, 16)
    normal = np.column_stack((x, x + rng.normal(0, 0.04, len(x))))
    x = rng.uniform(0.6, 1.5, 16) * rng.choice([-1, 1], 16)
    anomalous = np.column_stack((x, -x + rng.normal(0, 0.04, len(x))))
    query = np.vstack((normal, anomalous))
    if not ((query >= train.min(axis=0)) & (query <= train.max(axis=0))).all():
        raise ValueError("Синтетические точки вышли за диапазоны контекста.")
    return train.astype(np.float32), query.astype(np.float32), np.repeat([0, 1], 16)


def stability_audit(
    model, query: np.ndarray
) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Не предполагает инвариантность штатного outliers к порядку и пакетам."""
    from scipy.stats import spearmanr

    n = len(query)
    reference = model.score(query)
    order = np.random.default_rng(2026).permutation(n)
    shuffled = model.score(query[order])[np.argsort(order)]
    results = {
        "reference": reference,
        "repeat": model.score(query),
        "shuffled": shuffled,
        "batch_half": model.score(query, batch_size=max(1, n // 2)),
        "batch_one": model.score(query, batch_size=1),
    }
    rows = []
    for name, scores in results.items():
        rows.append(
            {
                "check": name,
                "n": n,
                "finite": bool(np.isfinite(scores).all()),
                "max_abs_difference": float(np.max(np.abs(scores - reference))),
                "mean_abs_difference": float(np.mean(np.abs(scores - reference))),
                "spearman": float(spearmanr(reference, scores).statistic),
                "allclose_1e-5": bool(
                    np.allclose(reference, scores, atol=1e-5, rtol=1e-5)
                ),
            }
        )
    return pd.DataFrame(rows), results
