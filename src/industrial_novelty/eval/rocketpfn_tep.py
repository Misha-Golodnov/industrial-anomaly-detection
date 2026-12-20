"""Единая точка входа для smoke и полного эксперимента на TEP."""

from __future__ import annotations

import argparse
from pathlib import Path
from uuid import uuid4

from industrial_novelty.data.rocketpfn import _sha256
from industrial_novelty.eval.rocketpfn_context_stability import read_json
from industrial_novelty.eval.rocketpfn_tep_control import Paused, RunControl
from industrial_novelty.eval.rocketpfn_tep_protocol import METHODS, prepare_protocol
from industrial_novelty.eval.rocketpfn_validation import write_json


def project_root() -> Path:
    current = Path.cwd()
    return next(
        root
        for root in (current, *current.parents)
        if (root / "pyproject.toml").is_file()
        and (root / "src/industrial_novelty").is_dir()
    )


def analysis_signature(results: Path, keys: list[str]) -> dict:
    code = [
        Path(__file__).with_name(f"rocketpfn_tep_{name}.py")
        for name in ("analysis", "figures", "report")
    ]
    return {
        "analysis_code": {path.name: _sha256(path) for path in code},
        "scores": {
            key: _sha256(results / "scores" / key / "complete.json") for key in keys
        },
    }


def execute_study(
    root: Path,
    mode: str,
    *,
    max_runtime_hours: float | None = None,
    use_cache: bool = True,
    stop_file: str = "results/rocketpfn_tep/STOP",
) -> Path:
    """Один пайплайн, различаются выборка, реплики bootstrap и каталог."""
    if mode not in {"smoke", "full"}:
        raise ValueError('RUN_MODE должен быть "smoke" или "full".')
    if max_runtime_hours is not None and max_runtime_hours <= 0:
        raise ValueError("Лимит часов должен быть положительным или None.")
    shared = root / "results/rocketpfn_tep"
    raw_cache = root / "data/processed/rocketpfn_pilot/tep_main_cache"
    scope = Path(mode) if use_cache else Path(mode) / f"attempt_{uuid4().hex[:8]}"
    results, cache = shared / scope, raw_cache / scope
    control = RunControl(root / stop_file, max_runtime_hours)
    results.mkdir(parents=True, exist_ok=True)
    try:
        control.check()
        from industrial_novelty.eval.rocketpfn_tep_data import (
            audit_test,
            create_evaluation_manifest,
            prepare_features,
        )
        from industrial_novelty.eval.rocketpfn_tep_scoring import run_test

        prepare_protocol(root, shared, raw_cache)
        if not (shared / "test_audit.json").exists():
            audit_test(root, shared, raw_cache)
        create_evaluation_manifest(shared, shared / "full", raw_cache / "full", "full")
        manifest = create_evaluation_manifest(shared, results, cache, mode)
        control.check()
        features = prepare_features(
            root, shared, results, raw_cache, cache, manifest, control
        )
        methods = [
            key for key in METHODS if mode == "full" or not key.endswith("-full")
        ]
        run_test(root, shared, results, cache, methods, features, control)
        control.check()
        analysis_id = analysis_signature(results, methods)
        execution = results / "execution.json"
        if execution.exists():
            last = read_json(execution)
            if (
                last.get("status") == "ok"
                and last.get("analysis_signature") == analysis_id
                and (results / "analysis_status.json").exists()
                and (results / "figures.json").exists()
                and (
                    shared / "rocketpfn_tep_report.md"
                    if mode == "smoke"
                    else results / "rocketpfn_tep_report.md"
                ).is_file()
            ):
                print("Таблицы и графики загружены из готового анализа.", flush=True)
                return results
        from industrial_novelty.eval.rocketpfn_tep_analysis import analyze
        from industrial_novelty.eval.rocketpfn_tep_figures import make_figures
        from industrial_novelty.eval.rocketpfn_tep_report import write_report

        print("Анализ завершённых методов и построение графиков", flush=True)
        analyze(root, shared, results, cache, mode, control)
        graphs = make_figures(shared, results, cache)
        write_json(results / "figures.json", {"files": graphs})
        write_json(
            execution,
            {
                "status": "ok",
                "mode": mode,
                "wall_seconds": control.elapsed,
                "analysis_signature": analysis_id,
            },
        )
        write_report(shared, results, mode)
    except Paused as err:
        print(err, flush=True)
        write_json(
            results / "execution.json",
            {
                "status": "paused",
                "mode": mode,
                "wall_seconds": control.elapsed,
                "reason": str(err),
            },
        )
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("smoke", "full"))
    parser.add_argument(
        "--project",
        type=Path,
        help="корень проекта, если запуск идёт из другого каталога",
    )
    parser.add_argument("--max-runtime-hours", type=float)
    parser.add_argument(
        "--no-cache", action="store_true", help="отдельная чистая попытка"
    )
    parser.add_argument("--stop-file", default="results/rocketpfn_tep/STOP")
    args = parser.parse_args()
    root = args.project.resolve() if args.project else project_root()
    print(
        execute_study(
            root,
            args.mode,
            max_runtime_hours=args.max_runtime_hours,
            use_cache=not args.no_cache,
            stop_file=args.stop_file,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
