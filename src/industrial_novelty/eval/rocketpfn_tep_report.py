"""Русскоязычный отчёт по реально завершённым конфигурациям."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from industrial_novelty.eval.rocketpfn_context_stability import read_json


def _read(directory: Path, name: str) -> pd.DataFrame:
    path = directory / f"{name}.csv"
    if not path.is_file() or path.stat().st_size <= 2:
        return pd.DataFrame()
    return pd.read_csv(path)


def _num(value: float, digits: int = 4) -> str:
    return (
        f"{value:.{digits}f}".replace(".", ",") if pd.notna(value) else "не определено"
    )


def _pct(value: float) -> str:
    return _num(100 * value, 2) + "%" if pd.notna(value) else "не определено"


def _table(headers: list[str], rows: list[list]) -> str:
    return "\n".join(
        "| " + " | ".join(map(str, row)) + " |"
        for row in [headers, ["---"] * len(headers), *rows]
    )


def _main_table(frame: pd.DataFrame) -> str:
    return _table(
        [
            "Метод",
            "AP",
            "ROC-AUC",
            "Precision",
            "Recall",
            "F1",
            "FPR",
            "Run FAR",
            "Обнаружено прогонов",
            "Медианная задержка, мин",
            "Score, с",
        ],
        [
            [
                r.method,
                _num(r.ap),
                _num(r.roc_auc),
                _pct(r.precision),
                _pct(r.recall),
                _num(r.f1),
                _pct(r.fpr),
                _pct(r.run_far),
                _pct(r.fault_detection_rate),
                _num(r.delay_median_minutes, 1),
                _num(r.inference_seconds, 1),
            ]
            for r in frame.itertuples()
        ],
    )


def _contrast_text(rows: pd.DataFrame, keys: list[str]) -> str:
    output = []
    for key in keys:
        row = rows.loc[rows.contrast.eq(key) & rows.metric.eq("ap")]
        if row.empty:
            continue
        x = row.iloc[0]
        interval = (
            f" [95% ДИ от {_num(x.lo95)} до {_num(x.hi95)}]"
            if "lo95" in x.index and pd.notna(x.lo95)
            else ""
        )
        output.append(f"{key} = {_num(x.difference)}{interval}")
    return ", ".join(output)


def _instructions() -> list[str]:
    return [
        "## Полный запуск и возобновление",
        "",
        'В единой ячейке Configuration установите `RUN_MODE = "full"`. Остальные параметры можно оставить по умолчанию. Запустите ноутбук из корня проекта через Poetry.',
        "",
        "```powershell",
        "poetry run jupyter nbconvert --to notebook --execute notebooks/rocketpfn_tep.ipynb --output-dir results/rocketpfn_tep/full --output rocketpfn_tep_executed.ipynb --ExecutePreprocessor.timeout=-1",
        "```",
        "",
        "В другом терминале можно создать запрос на остановку. Текущий блок сначала завершится и сохранится.",
        "",
        "```powershell",
        "New-Item results/rocketpfn_tep/STOP -ItemType File -Force",
        "```",
        "",
        'Перед продолжением удалите STOP, оставьте `RUN_MODE = "full"` и `USE_CACHE = True` и повторите команду nbconvert. По журналу видны уже сохранённые блоки. `MAX_RUNTIME_HOURS` задаёт лимит текущего запуска. `USE_CACHE = False` создаёт отдельную попытку внутри каталога режима.',
        "",
        "```powershell",
        "Remove-Item results/rocketpfn_tep/STOP -ErrorAction SilentlyContinue",
        "```",
        "",
    ]


def write_report(shared: Path, results: Path, mode: str) -> Path:
    if mode == "smoke":
        return _smoke_report(shared, results)
    p = read_json(shared / "protocol.json")
    audit = (
        read_json(shared / "test_audit.json")
        if (shared / "test_audit.json").exists()
        else {}
    )
    status = (
        read_json(results / "analysis_status.json")
        if (results / "analysis_status.json").exists()
        else {}
    )
    ready = status.get("available_methods", [])
    main, full, contrasts, faults, rules, sensitivity, calibration, estimate, smoke = (
        _read(directory, name)
        for directory, name in (
            (results, "main_metrics"),
            (results, "full_train_comparison"),
            (results, "paired_contrasts"),
            (results, "per_fault"),
            (results, "confirmation_metrics"),
            (results, "label_sensitivity"),
            (shared, "calibration"),
            (shared / "smoke", "runtime_estimate"),
            (shared, "normal_smoke"),
        )
    )
    complete = status.get("complete", False)
    content = ["# Сравнительный эксперимент ROCKET и TabPFN на TEP", ""]
    if complete:
        content += [
            "Завершены E1-E6 и четыре классических конфигурации с полным Train. Статистика рассчитана на общей сетке официального Test.",
            "",
        ]
    else:
        present = (
            f"Готовы {', '.join(ready)}."
            if ready
            else "Расчёт официальных оценок ещё не завершён."
        )
        content += [
            (
                f"{present} Полные E3 и E6 требуют отдельного подтверждения длительного запуска. "
                "До их завершения выводы о TabPFN остаются открытыми."
            ),
            "",
        ]
    content += [
        "## Цель и условия",
        "",
        "H1 проверяет вклад ROCKET при том же детекторе. H2 проверяет вклад TabPFN при сопоставимых признаках и объёме обучения. H3 относится к результату совместного применения ROCKET и TabPFN. H4 оценивает, какие изменения ложных тревог сопровождают подтверждение сигнала во времени.",
        "",
        "Масштабирование каналов, стандартизация признаков и PCA получены на 18 000 нормальных Train-окнах. Для статистического семейства из 52 каналов извлекаются 312 признаков, для ROCKET из 100 ядер извлекаются 200 MAX/PPV-признаков. В обеих ветвях используются восемь направлений PCA. Все шесть детекторов основного сравнения получают одни и те же 200 Train-окон. Классические варианты с суффиксом `-full` используют все 18 000 окон. Протокол с параметрами, порогами, порядком пакетирования и идентификаторами окон зафиксирован до чтения Test.",
        "",
        f"У TabPFN сохранён статус `{p['configuration_status']}`. При повторном выборе контекста ранее минимальный Спирмен составил 0,957, доля изменившихся оконных решений достигла 0,67%, а доля изменившихся прогонных решений 14,67%. Нарушены все три допуска предыдущего исследования. Здесь используется зафиксированный случайный контекст с seed 42. Checkpoint, его SHA256 и преобразования совпадают с окончательной калибровкой предыдущего этапа.",
        "",
    ]
    if len(smoke):
        cpu = smoke.loc[smoke.device.eq("cpu")]
        content += [
            f"В контроле на нормальных пакетах максимальная абсолютная разница с сохранёнными оценками составила {_num(cpu.max_abs_difference.max(), 8)}. Все пороговые решения совпали. Сохранены точные пороги E3 и E6. Классические пороги рассчитаны по тем же 57 нормальным прогонам. Для всех моделей используется строгое `score > threshold` с ограничением на число превышений и обработкой равных оценок.",
            "",
        ]
    if len(calibration):
        content += [
            _table(
                [
                    "Метод",
                    "Порог",
                    "Оконная FPR на калибровке",
                    "Run FAR на калибровке",
                ],
                [
                    [
                        r.method,
                        _num(r.threshold, 9),
                        _pct(r.window_fpr),
                        _pct(r.run_far),
                    ]
                    for r in calibration.itertuples()
                ],
            ),
            "",
        ]
    content += ["## Данные и разметка Test", ""]
    if audit:
        content += [
            _table(
                ["Источник", "Строки", "Прогоны", "Окна", "Сигнал порога давления"],
                [
                    [
                        r["source"],
                        r["rows"],
                        r["runs"],
                        r["windows"],
                        r["pressure_trip_runs"],
                    ]
                    for r in audit["sources"]
                ],
            ),
            "",
            "Момент неисправности задан после 160 нормальных отсчётов, начиная с отсчёта 161. Интервал сетки составляет три минуты. Используется описание версии Rieth и граница, зафиксированная в схеме проекта. Числовые ID прогонов имеют смысл внутри источника и типа неисправности. Прогоны Train и Test ведутся как разные источники. [Harvard Dataverse](https://doi.org/10.7910/DVN/6C3JR1) · [Текст описания схемы файлов](https://github.com/puneetgunwani/Quality-control/tree/main/Dataset)",
            "",
            "Окна сформированы внутри прогонов с длиной 24 и шагом 8. Для основной оконной оценки переходные окна исключены. Их score и время сохранены, чтобы учитывать момент доступности окна при расчёте задержки. Основная оценка сохраняет окна после сигнала давления. Дополнительный пересчёт исключает окна, целиком лежащие после этой отметки, и отдельно проверяет разметку по концу окна. Порог давления является диагностическим признаком возможного останова.",
            "",
        ]
    if len(main):
        point = main.set_index("method")
        content += [
            "## Фактические результаты",
            "",
            f"Доля аномальных окон в основной выборке составляет {_pct(main.prevalence.iloc[0])}. Она задаёт уровень случайного ранжирования для AP.",
            "",
            _main_table(main),
            "",
        ]
        if len(full):
            content += [
                "### Классические детекторы на 18 000 окнах",
                "",
                _main_table(full),
                "",
            ]
        content += [
            "Отрицательный класс для метрик каждого типа состоит из общего набора окон официальных нормальных прогонов. Положительные примеры берутся из полностью аварийных окон данного типа. Доаварийные окна аварийных прогонов участвуют в общей оценке и отдельно в анализе ложных тревог до отказа. Медиана задержки рассчитана среди обнаруженных прогонов. Доля пропусков приводится рядом в таблицах.",
            "",
        ]
        if len(sensitivity):
            delta = sensitivity.merge(
                main[["method", "ap"]], on="method", suffixes=("", "_primary")
            )
            if len(delta):
                content += [
                    "Максимальные абсолютные изменения AP среди завершённых основных методов при альтернативной разметке приведены ниже. Правила выбраны до тестирования.",
                    "",
                    _table(
                        ["Правило", "Максимальное изменение AP"],
                        [
                            [k, _num((x.ap - x.ap_primary).abs().max())]
                            for k, x in delta.groupby("policy")
                        ],
                    ),
                    "",
                ]
        content += ["## Интерпретация гипотез", ""]
        if len(contrasts):
            content += [
                "**H1.** Наблюдаемые парные различия AP для ROCKET и статистик. "
                + _contrast_text(contrasts, ["E4-E1", "E5-E2", "E6-E3"])
                + ".",
                "",
            ]
        if complete:
            h1 = contrasts.loc[
                contrasts.contrast.isin(["E4-E1", "E5-E2", "E6-E3"])
                & contrasts.metric.eq("ap")
            ]
            positive = int(h1.lo95.gt(0).sum())
            negative = int(h1.hi95.lt(0).sum())
            content += [
                f"Для H1 описательные интервалы полностью выше нуля в {positive} из 3 сравнений и полностью ниже нуля в {negative} из 3. Различия оценивают вклад признаков при фиксированном детекторе.",
                "",
            ]
            content += [
                "**H2.** Вклад TabPFN на одинаковых признаках. "
                + _contrast_text(contrasts, ["E3-E1", "E3-E2", "E6-E4", "E6-E5"])
                + ".",
                "",
                "Сравнение с классическими детекторами, получившими 18 000 Train-окон. "
                + _contrast_text(
                    contrasts, ["E3-E1-full", "E3-E2-full", "E6-E4-full", "E6-E5-full"]
                )
                + ".",
                "",
                "**H3.** Контрасты взаимодействия показывают, меняется ли преимущество TabPFN при смене признаков. "
                + _contrast_text(contrasts, ["IF interaction", "SVM interaction"])
                + ".",
                "",
            ]
            compared = contrasts.loc[
                contrasts.contrast.eq("E6-E4") & contrasts.metric.eq("ap")
            ].iloc[0]
            primary = (
                "поддерживает преимущество E6 в первичном сравнении"
                if compared.one_sided_lower95 > 0
                else "оставляет преимущество E6 в первичном сравнении неподтверждённым"
            )
            content += [
                f"Односторонняя нижняя 95%-я граница разности E6-E4 составляет {_num(compared.one_sided_lower95)}. Это {primary}. Разность AP равна {_num(compared.difference)}, предварительный ориентир практической значимости равен 0,02. Для остальных сравнений приводятся описательные интервалы.",
                "",
            ]
            low, high = (
                faults.loc[faults.method.eq("E6")]
                .sort_values(["ap", "fault_number"], ascending=[ascending, True])
                .head(3)
                for ascending in (True, False)
            )
            rank = int(main.ap.gt(point.loc["E6", "ap"]).sum()) + 1
            content += [
                f"E6 занимает место {rank} по точечной оценке AP среди шести основных методов. Для прямого сравнения E6 с альтернативами получены следующие разности. "
                + _contrast_text(
                    contrasts, ["E6-E1", "E6-E2", "E6-E3", "E6-E4", "E6-E5"]
                )
                + ".",
                "",
                "Наименьший AP E6 получен для "
                + ", ".join(
                    f"типа {x.fault_number} ({_num(x.ap)})" for x in low.itertuples()
                )
                + ". Наибольший AP получен для "
                + ", ".join(
                    f"типа {x.fault_number} ({_num(x.ap)})" for x in high.itertuples()
                )
                + ".",
                "",
                f"Для E6 при T1 оконная FPR составляет {_pct(point.loc['E6', 'fpr'])}, Run FAR {_pct(point.loc['E6', 'run_far'])}. Различие отражает накопление повторных возможностей для тревоги внутри прогона.",
                "",
            ]
            by_type = faults.pivot(index="fault_number", columns="method", values="ap")
            content += [
                f"По отдельным типам неисправностей E6 имеет больший AP, чем E3, в {int(by_type.E6.gt(by_type.E3).sum())} случаях из 20. По отношению к E4 таких случаев {int(by_type.E6.gt(by_type.E4).sum())}, по отношению к E5 {int(by_type.E6.gt(by_type.E5).sum())}. Физические причины этих различий требуют отдельного анализа сигналов.",
                "",
            ]
        else:
            content += [
                "**H1, H2 и H3.** Доступны только сравнения завершённых методов. Сравнение вклада ROCKET для TabPFN, вклад TabPFN и взаимодействие факторов требуют E3 и E6.",
                "",
            ]
        if len(rules):
            selected = (
                "E6"
                if "E6" in point.index
                else ("E4" if "E4" in point.index else main.method.iloc[0])
            )
            content += [
                f"**H4.** Ниже фиксированные правила для {selected}. Остальные методы приведены в `confirmation_metrics.csv`. Каждый ряд использует сохранённый порог. Состояние сбрасывается между прогонами. Непрерывная последовательность подтверждений представляет одно событие. Для параметров допустимой потери полноты и задержки эксплуатационная граница не задана.",
                "",
                _table(
                    [
                        "Правило",
                        "Run FAR",
                        "Recall",
                        "Обнаружено прогонов",
                        "Медианная задержка, мин",
                    ],
                    [
                        [
                            r.rule,
                            _pct(r.run_far),
                            _pct(r.recall),
                            _pct(r.fault_detection_rate),
                            _num(r.delay_median_minutes, 1),
                        ]
                        for r in rules.loc[rules.method.eq(selected)].itertuples()
                    ],
                ),
                "",
            ]
            if complete:
                changes = _read(results, "confirmation_contrasts")
                selected_changes = changes.loc[changes.method.eq(selected)]
                confirmed = int(
                    (
                        selected_changes.metric.eq("run_far")
                        & selected_changes.hi95.lt(0)
                    ).sum()
                )
                content += [
                    f"Для {selected} у {confirmed} из четырёх правил описательный интервал разности Run FAR с T1 полностью ниже нуля. Границы изменений Recall, Fault Detection Rate и медианной задержки сохранены в `confirmation_contrasts.csv`. Основные H1-H3 используют T1.",
                    "",
                ]
    content += ["## Вычисления и границы интерпретации", ""]
    if len(estimate):
        content += [
            _table(
                [
                    "Метод",
                    "Ожидаемые часы по нормальному контролю",
                    "Ожидаемые часы по прежнему Dev75",
                ],
                [
                    [
                        r.method,
                        _num(r.estimated_score_hours, 1),
                        _num(r.previous_dev75_score_hours_full_grid, 1),
                    ]
                    for r in estimate.itertuples()
                ],
            ),
            "",
            "Это оценки CPU-времени в смысле длительности исполнения расчёта score. Нормальный контроль короткий, поэтому на прогноз влияют прогрев, системная нагрузка и различие данных. Время подготовки признаков учитывается отдельно и переиспользуется детекторами одного семейства.",
            "",
        ]
    if complete:
        eff = _read(results, "efficiency").set_index("method")
        ratio = eff.loc["E6", "score_seconds"] / eff.loc["E4", "score_seconds"]
        content += [
            f"На одинаковом пространстве ROCKET расчёт score E6 занял в {_num(ratio, 1)} раза больше времени, чем E4. Разность AP составляет {_num(point.loc['E6', 'ap'] - point.loc['E4', 'ap'])}. Эти значения вместе с Run FAR и задержкой определяют компромисс. Допустимый бюджет времени зависит от предполагаемого режима работы.",
            "",
        ]
    content += [
        "Окна перекрываются на 66,7%. Парные интервалы используют 2000 стратифицированных выборок целых прогонов с общими весами повторов для сравниваемых моделей. Они относятся к зафиксированным параметрам и контексту. Вариативность при новом контексте оценивалась отдельно. Синтетическая природа TEP, 100 случайных ядер, восемь компонент PCA с возможной потерей диагностических признаков, одна перестановка TabPFN и ограниченный контекст сдерживают перенос результатов. Ретроспективное пакетирование и задержка в отсчётах с момента отказа описывают разные аспекты обработки.",
        "",
        "Оценки и бинарные решения сохранены в `scores/<метод>/` в сжатых CSV. Общий паспорт `test_windows_*.csv.gz` соединяется с ними по `window_id`. Полная последовательность на графиках объединяет независимые эксперименты исключительно для визуализации. Сквозная ось X не является временем единого технологического процесса.",
        "",
    ]
    content += _instructions()
    prose = "\n".join(content).replace("\u2013", "-").replace("\u2014", "-")
    destination = results / "rocketpfn_tep_report.md"
    destination.write_text(prose, encoding="utf-8")
    return destination


def _smoke_report(shared: Path, results: Path) -> Path:
    status = read_json(results / "analysis_status.json")
    execution = read_json(results / "execution.json")
    audit = read_json(shared / "test_audit.json")
    resume_path = results / "resume_verification.json"
    resume = read_json(resume_path) if resume_path.exists() else {}
    full_windows = audit["total_windows"]
    efficiency = _read(results, "efficiency")
    estimates = efficiency.loc[
        efficiency.method.isin(["E3", "E6"]), ["method", "windows_per_second"]
    ].copy()
    estimates["estimated_score_hours"] = (
        full_windows / estimates.windows_per_second / 3600
    )
    forecast = _read(
        shared.parent / "rocketpfn_tep_context_stability", "test_cost_forecast"
    )
    estimates["previous_dev75_score_hours_full_grid"] = estimates.method.map(
        forecast.set_index("experiment").test_hours_full_grid
    )
    estimates.to_csv(results / "runtime_estimate.csv", index=False)
    lines = [
        "# Основной эксперимент RocketPFN на TEP",
        "",
        '**Черновой отчёт до полного эксперимента.** Численные результаты и научные выводы будут сформированы после `RUN_MODE = "full"`. Smoke используется для проверки реализации.',
        "",
        "## Что реализовано",
        "",
        "Сравнение E1-E6 проверяет вклад ROCKET, вклад TabPFN и их взаимодействие. Дополнительные E1-full, E2-full, E4-full и E5-full учитывают доступ к полному нормальному Train у классических детекторов. Все ветви используют сохранённые признаки и PCA8, обученные на 18 000 нормальных окнах. Основным детекторам передаются одинаковые 200 окон. Используется тот же checkpoint TabPFN v2 с экспериментальным статусом `experimental_fallback` и строгим правилом `score > threshold`. Окончательная калибровка выполнена по 57 нормальным прогонам.",
        "",
        "Тестовые траектории нарезаются внутри прогона на окна 24 с шагом 8. Начало неисправности задано отсчётом 161. Прогоны нормального Test и типов 1-20 упорядочены по источнику, типу, ID и времени. Переходные окна исключаются из основных оконных метрик и остаются в ряду для задержки. Альтернативный анализ относится к разметке по концу и исключению окон после отметки давления. [Описание данных Rieth](https://doi.org/10.7910/DVN/6C3JR1)",
        "",
        "Манифесты фиксируют окно, прогон, сквозной индекс, ID пакета TabPFN и блока классического метода. Score и тревога записываются с порогом и хешем во временный файл. После проверки чтения файл атомарно переименовывается. Кэш предыдущих пакетов валидируется до использования. Предварительные пороги, общий порядок окон и состав контекста сохраняются при перезапуске.",
        "",
        "В полном анализе предусмотрены AP, ROC-AUC, точность, полнота, F1, FPR, FNR, специфичность, матрица ошибок и метрики прогонов. Задержка считается по времени окончания первого доступного после отказа тревожного окна. Пропущенным прогонам не назначается нулевая задержка. Для сравнения используются 2000 парных стратифицированных выборок целых прогонов. Правила T1-T5 применяются к сохранённым тревогам и сбрасываются на границе прогонов.",
        "",
        "## Подтверждённая проверка",
        "",
        f"Smoke прошёл по {status['windows']} окнам из двух нормальных прогонов и по одному прогону типов 1 и 2. Завершились {', '.join(status['available_methods'])}. Выполнено {status['bootstrap_repeats']} технических повторов bootstrap. Сохранены таблицы, бинарные решения и графики. Время последнего запуска составило {_num(execution['wall_seconds'], 1)} с.",
        "",
        *(
            [
                f"При фактической проверке первый блок E1 сохранён перед остановкой по STOP. Возобновление использовало этот блок без пересчёта. Хеши блока и манифеста совпали. Вся проверка с остановкой и возобновлением заняла {_num(resume['wall_seconds_including_stop_and_resume'], 1)} с.",
                "",
            ]
            if resume.get("status") == "ok"
            else []
        ),
        f"По аудиту в официальных файлах {audit['n_runs']} прогонов и {full_windows} окон. Манифест полного режима рассчитан без вычисления score на полной выборке.",
        "",
        _table(
            ["Метод", "Прогноз часов по smoke", "Прогноз часов по прежнему Dev75"],
            [
                [
                    r.method,
                    _num(r.estimated_score_hours, 1),
                    _num(r.previous_dev75_score_hours_full_grid, 1),
                ]
                for r in estimates.itertuples()
            ],
        ),
        "",
        "Оценки относятся к расчёту score на CPU. Короткий smoke включает прогрев и неполный последний пакет, поэтому фактическое время зависит от нагрузки, данных и устойчивой пакетной скорости. Подготовка признаков, классические методы и bootstrap добавляют время.",
        "",
        "## Ограничения",
        "",
        "Контекст TabPFN из 200 окон чувствителен к повторному отбору. Веса, одна перестановка, 100 случайных ядер и PCA8 зафиксированы. Перекрывающиеся окна учитываются через выборку независимых прогонов. Данные TEP симуляционные, а измеренная скорость относится к ретроспективному вычислению. Настройка выполнялась на нормальных данных.",
        "",
        *_instructions(),
    ]
    destination = shared / "rocketpfn_tep_report.md"
    destination.write_text("\n".join(lines), encoding="utf-8")
    return destination
