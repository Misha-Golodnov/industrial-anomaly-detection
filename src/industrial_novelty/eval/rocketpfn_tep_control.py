"""Мягкая остановка между атомарно сохранёнными блоками."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter


class Paused(RuntimeError):
    """Оператор или лимит времени остановил запуск следующих блоков."""


@dataclass(frozen=True)
class RunControl:
    stop_file: Path
    max_runtime_hours: float | None = None
    started: float = field(default_factory=perf_counter)

    @property
    def elapsed(self) -> float:
        return perf_counter() - self.started

    def check(self) -> None:
        if self.stop_file.is_file():
            raise Paused(
                f"Мягкая остановка по {self.stop_file}. Готовые блоки сохранены."
            )
        if (
            self.max_runtime_hours is not None
            and self.elapsed >= self.max_runtime_hours * 3600
        ):
            raise Paused("Достигнут лимит времени. Готовые блоки сохранены.")
