"""Memory-bounded TEP run selection for capped and batched experiments.

The default project reader is unchanged. The bounded reader first scans the
RData file to collect compact run metadata, then reads only the selected rows
in a separate pass for each batch. pyreadr/librdata still holds one full numeric
source column transiently.

The private pyreadr callback interface is intentionally guarded. TEP's numeric
data-frame schema and contiguous runs are validated rather than assumed.
"""

from __future__ import annotations

import importlib.metadata
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from industrial_novelty.data.schema import ID_COLUMNS

if TYPE_CHECKING:
    from industrial_novelty.data.experiment import ExperimentConfig


def _parser_classes():
    version = importlib.metadata.version("pyreadr")
    if version != "0.5.8":
        raise RuntimeError(
            "The bounded reader uses private pyreadr callbacks tested with "
            f"pyreadr 0.5.8; found {version}. Use the default reader or validate "
            "the callback interface before enabling this mode."
        )
    from pyreadr._pyreadr_parser import PyreadrParser
    from pyreadr.librdata import Parser

    required = ("set_rows", "_slice_rows", "finish_text_column")
    if any(not hasattr(PyreadrParser, name) for name in required):
        raise RuntimeError("Unsupported pyreadr callback interface.")
    return Parser, PyreadrParser


def _integer_ids(values: np.ndarray, name: str) -> np.ndarray:
    """Validate in chunks to avoid several full-column temporary arrays."""
    if not isinstance(values, np.ndarray) or values.ndim != 1:
        raise ValueError(f"Expected a numeric TEP identifier column: {name}.")
    limit = np.iinfo(np.int32)
    result = np.empty(len(values), dtype=np.int32)
    for left in range(0, len(values), 250_000):
        part = values[left : left + 250_000]
        if (
            not np.isfinite(part).all()
            or np.any(part < limit.min)
            or np.any(part > limit.max)
            or np.any(part != np.floor(part))
        ):
            raise ValueError(f"Invalid integer TEP identifiers in {name}.")
        result[left : left + len(part)] = part
    return result


@dataclass(frozen=True)
class TEPRunMetadata:
    """One row per contiguous (faultNumber, simulationRun), not per sample."""

    object_name: str | None
    columns: tuple[str, ...]
    row_count: int
    runs: pd.DataFrame

    def summary(self) -> dict[str, object]:
        return {
            "object_name": self.object_name,
            "columns": list(self.columns),
            "source_rows": self.row_count,
            "source_runs": len(self.runs),
            "fault_numbers": sorted(int(x) for x in self.runs.faultNumber.unique()),
        }


def _run_table(
    faults: np.ndarray, runs: np.ndarray, samples: np.ndarray
) -> pd.DataFrame:
    if not len(faults) or not (len(faults) == len(runs) == len(samples)):
        raise ValueError("Empty or inconsistent TEP identifier columns.")
    if np.any(faults < 0) or np.any(runs < 1):
        raise ValueError("faultNumber must be nonnegative; simulationRun positive.")
    # Only the one current sample vector is float64. Do not retain another full
    # sample vector after validating individual short trajectories.
    cuts = (faults[1:] != faults[:-1]) | (runs[1:] != runs[:-1])
    if np.count_nonzero(cuts) > 200_000:
        raise ValueError("Too many run segments; expected contiguous TEP trajectories.")
    starts = np.r_[0, np.flatnonzero(cuts) + 1]
    stops = np.r_[starts[1:], len(faults)]
    records = []
    seen = set()
    for left, right in zip(starts, stops, strict=True):
        pair = int(faults[left]), int(runs[left])
        if pair in seen:
            raise ValueError("A TEP run appears in multiple noncontiguous segments.")
        seen.add(pair)
        part = _integer_ids(samples[left:right], "sample")
        if part[0] < 1 or np.any(np.diff(part) != 1):
            raise ValueError(
                f"Missing, repeated or unordered samples in TEP run {pair}."
            )
        records.append(
            (
                *pair,
                int(left),
                int(right),
                int(part[0]),
                int(part[-1]),
                int(right - left),
            )
        )
    return pd.DataFrame(
        records,
        columns=[
            "faultNumber",
            "simulationRun",
            "row_start",
            "row_stop",
            "sample_start",
            "sample_end",
            "n_rows",
        ],
    )


def load_tep_run_ids(path: Path | str) -> TEPRunMetadata:
    """Scan numeric TEP data retaining IDs/compact run ranges, never sensor arrays.

    R data-frame column names arrive after their vectors. The first three
    vectors are tentatively interpreted as IDs, then their actual names are
    verified after parsing. Unexpected schema is rejected explicitly.
    """
    Parser, _ = _parser_classes()

    class MetadataParser(Parser):
        def __init__(self):
            self.tables = 0
            self.object_name = None
            self.names = {}
            self.column_count = 0
            self.row_count = None
            self.faults = None
            self.runs = None
            self.run_table = None

        def handle_table(self, name):
            self.tables += 1
            if self.tables > 1:
                raise ValueError("Bounded TEP loading requires exactly one R object.")
            self.object_name = name.decode() if isinstance(name, bytes) else name

        def handle_column(self, name, data_type, data, count):
            index = self.column_count
            self.column_count += 1
            if self.row_count is None:
                self.row_count = int(count)
            if int(count) != self.row_count or data is None:
                raise ValueError(
                    "Expected equal-length numeric TEP data-frame columns."
                )
            if name is not None:
                self.names[index] = name.decode() if isinstance(name, bytes) else name
            if index == 0:
                self.faults = _integer_ids(data, "faultNumber")
            elif index == 1:
                self.runs = _integer_ids(data, "simulationRun")
            elif index == 2:
                self.run_table = _run_table(self.faults, self.runs, data)
                self.faults = None
                self.runs = None

        def handle_column_name(self, name, index):
            name = name.decode() if isinstance(name, bytes) else name
            if index in self.names and self.names[index] != name:
                raise ValueError("Conflicting RData column names.")
            self.names[index] = name

        def handle_dim(self, name, data_type, data, count):
            raise ValueError(
                "Bounded TEP loading supports data frames, not R matrices."
            )

    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(file_path)
    parser = MetadataParser()
    parser.parse(str(file_path.resolve()).encode("utf-8"))
    names = tuple(parser.names.get(i) for i in range(parser.column_count))
    if parser.tables != 1 or parser.run_table is None:
        raise ValueError("No readable numeric TEP data frame.")
    if names[:3] != ID_COLUMNS or any(name is None for name in names):
        raise ValueError(f"Expected first TEP columns {ID_COLUMNS}; found {names[:3]}.")
    if len(set(names)) != len(names):
        raise ValueError("Repeated TEP column names.")
    return TEPRunMetadata(parser.object_name, names, parser.row_count, parser.run_table)


def _selected_frame(path: Path, metadata: TEPRunMetadata, selected: pd.DataFrame):
    _, PyreadrParser = _parser_classes()
    if selected.empty:
        raise ValueError("The bounded TEP selection contains no runs.")
    indices = np.concatenate(
        [
            np.arange(int(left), int(right), dtype=np.int64)
            for left, right in selected[["row_start", "row_stop"]].itertuples(
                index=False, name=None
            )
        ]
    )

    class SelectedParser(PyreadrParser):
        def __init__(self):
            super().__init__()
            self.set_rows(0, 1)  # Enable the guarded callback, not a one-row limit.
            self.seen_tables = 0

        def handle_table(self, name):
            self.seen_tables += 1
            if self.seen_tables > 1:
                raise ValueError("More than one R object during selected TEP reading.")
            super().handle_table(name)

        def handle_column(self, name, data_type, data, count):
            if int(count) != metadata.row_count or data is None:
                raise ValueError("Source shape/type changed between TEP reader passes.")
            super().handle_column(name, data_type, data, count)

        def _slice_rows(self, values):
            return values[indices]  # Advanced indexing owns its selected data.

        def handle_row_name(self, name, index):
            # Project windows use explicit sample IDs, never R row names.
            pass

        def handle_dim(self, name, data_type, data, count):
            raise ValueError("Expected a TEP data frame, not an array.")

    parser = SelectedParser()
    parser.parse(str(path.resolve()).encode("utf-8"))
    parser.finish_text_column()
    if len(parser.table_data) != 1:
        raise ValueError("No selected TEP data frame.")
    frame = parser.table_data[0].convert_to_dataframe()
    if tuple(frame.columns) != metadata.columns or len(frame) != len(indices):
        raise ValueError("Source columns/rows changed between TEP reader passes.")
    cursor = 0
    for row in selected.itertuples(index=False):
        stop = cursor + row.n_rows
        part = frame.iloc[cursor:stop]
        if (
            not part.faultNumber.eq(row.faultNumber).all()
            or not part.simulationRun.eq(row.simulationRun).all()
            or not np.array_equal(
                part["sample"].to_numpy(),
                np.arange(row.sample_start, row.sample_end + 1),
            )
        ):
            raise ValueError("Selected TEP identifier rows do not match metadata.")
        cursor = stop
    for name in ID_COLUMNS:
        frame[name] = frame[name].astype(np.int32)
    return frame


def iter_tep_fault_frames(
    path: Path, faults: Sequence[int], *, batch_size: int = 4
) -> Iterator[tuple[int, pd.DataFrame]]:
    """Read every run of the requested faults through the bounded RData reader."""
    if batch_size < 1:
        raise ValueError("A TEP batch must contain at least one fault type.")
    original = path.stat()
    metadata = load_tep_run_ids(path)
    missing = set(faults) - set(metadata.runs.faultNumber)
    if missing:
        raise ValueError(f"Fault IDs missing from the RData file: {sorted(missing)}.")
    for start in range(0, len(faults), batch_size):
        batch = faults[start : start + batch_size]
        selected = metadata.runs.loc[metadata.runs.faultNumber.isin(batch)]
        frame = _selected_frame(path, metadata, selected)
        current = path.stat()
        if (original.st_size, original.st_mtime_ns) != (
            current.st_size,
            current.st_mtime_ns,
        ):
            raise ValueError("RData file changed during batched reading.")
        for fault in batch:
            yield fault, frame.loc[frame.faultNumber.eq(fault)]


class LimitedTEPLoader:
    """Callable reader preserving the existing split then per-role run cap.

    Pass to the optional loader argument of build_experiment. This class does
    not construct windows, scale channels, label faults or change evaluation.
    ``metadata`` contains JSON-ready audit records for the notebook manifest.
    """

    def __init__(self, config: ExperimentConfig):
        if config.max_runs is None or config.max_runs < 1:
            raise ValueError(
                "LimitedTEPLoader requires explicit positive config.max_runs."
            )
        self.config = config
        self.metadata: dict[str, dict[str, object]] = {}
        # The experiment builder must consume these exact capped partitions;
        # re-splitting the reduced union would change the original protocol.
        self.training_split: tuple[np.ndarray, np.ndarray] | None = None

    def __call__(self, path: Path | str) -> pd.DataFrame:
        from industrial_novelty.data.experiment import split_run_ids

        path = Path(path)
        before = path.stat()
        metadata = load_tep_run_ids(path)
        runs = metadata.runs
        limit = self.config.max_runs
        name = path.name.lower()
        if name == "tep_faultfree_training.rdata":
            if not runs.faultNumber.eq(0).all():
                raise ValueError("Fault-free training file contains faulty run IDs.")
            train, validation = split_run_ids(
                runs.simulationRun.to_numpy(),
                val_fraction=self.config.val_fraction,
                seed=self.config.seed,
            )
            self.training_split = (train[:limit].copy(), validation[:limit].copy())
            chosen = np.r_[*self.training_split]
            selected = runs.loc[runs.simulationRun.isin(chosen)]
        elif name == "tep_faultfree_testing.rdata":
            if not runs.faultNumber.eq(0).all():
                raise ValueError("Fault-free test file contains faulty run IDs.")
            chosen = np.sort(runs.simulationRun.unique())[:limit]
            selected = runs.loc[runs.simulationRun.isin(chosen)]
        elif name == "tep_faulty_testing.rdata":
            if not runs.faultNumber.gt(0).all():
                raise ValueError("Faulty test file contains nonpositive fault IDs.")
            selected = (
                runs.sort_values(["faultNumber", "simulationRun"])
                .groupby("faultNumber", sort=True, group_keys=False)
                .head(limit)
                .sort_values("row_start")
            )
        else:
            raise ValueError(f"Unsupported bounded TEP filename: {path.name}")
        selected = selected.sort_values("row_start")
        after_metadata = path.stat()
        if (before.st_size, before.st_mtime_ns) != (
            after_metadata.st_size,
            after_metadata.st_mtime_ns,
        ):
            raise ValueError("RData file changed during metadata reading.")
        frame = _selected_frame(path, metadata, selected)
        after = path.stat()
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise ValueError("RData file changed during selected reading.")
        self.metadata[path.name] = metadata.summary() | {
            "selected_rows": len(frame),
            "selected_runs": selected[
                ["faultNumber", "simulationRun", "n_rows"]
            ].to_dict("records"),
            "max_runs_per_role": limit,
            "reader": "pyreadr 0.5.8 two-pass sparse callback selection",
            "memory_note": "At least one full numeric source column is transiently allocated.",
        }
        return frame
