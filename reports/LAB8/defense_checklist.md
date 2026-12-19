# Защитный чек-лист (ЛР 1 – ЛР 8)

- **Вариант:** № 15 — «CIFAR-10 шум меток (10–40 %)», профиль P2 (Изображения и статистики пикселей)
- **Автор:** Полянцев Н.С. (SQuiaet) | **Дата:** 2026-12-19 | **Коммит:** `1ce8b88`

## Сводка готовности лабораторных работ (ЛР 1 – ЛР 8)
- **ЛР 1 (Окружение, хеши, EDA):** `reports/LAB1/lab1_report.md`, `hash_manifest.json`, `negative_control.log`, `precommit_controls.log` — **Выполнено**.
- **ЛР 2 (Базовая ML-модель `full`/`chunks`):** `reports/LAB2/lab2_report.md`, `ml_model.joblib`, `ml_metrics.csv`, `config_controls.log` — **Выполнено**.
- **ЛР 3 (Нейросеть `CompactResNet` + SCE):** `reports/LAB3/lab3_report.md`, `dl_model.pt`, `dl_metrics.csv`, `training_curves.png` — **Выполнено**.
- **ЛР 4 (Валидатор OOD, RAM/время, 4 типа аномалий):** `reports/LAB4/lab4_report.md`, `validator_params.npz`, `validator_metrics.csv`, `validator_negative.log` — **Выполнено (замечания учтены)**.
- **ЛР 5 (Генератор синтетики + `pytest-cov`):** `reports/LAB5/lab5_report.md`, `synthetic_metrics.csv`, `coverage_tests.log` — **Выполнено**.
- **ЛР 6 (FastAPI, конкурентный `/promote`+`/rollback`, внешний `monitor.py`):** `reports/LAB6/lab6_report.md`, `registry.json`, `monitor.log`, `service_tests.log` — **Выполнено (замечания учтены)**.
- **ЛР 7 (Многопроцессный `/predict/batch` 1.52x + пооконный `Evidently`):** `reports/LAB7/lab7_report.md`, `parallel_benchmark.csv`, `drift_metrics.csv`, `evidently_drift_report.html` — **Выполнено (замечания учтены)**.
- **ЛР 8 (CLI-пакет, алерты, нагрузочный стенд 6.1–6.6 и C1–C5):** `reports/LAB8/lab8_report.md`, `install.log`, `alerts_sample.jsonl`, `incidents_log.jsonl`, `cpu_ram_telemetry.png`, `artifacts_manifest.json` — **Выполнено**.

## Раскрытие использования ИИ
- ИИ-ассистент применялся для структурирования модулей CLI (`src/isdt/cli.py`), консультаций по архитектуре CLI и проверки форматирования отчётов и проверки форматирования отчётов. Архитектурные решения, пороги алертов, верификация метрик и запуск всех экспериментов выполнены автором самостоятельно.

## Поле приёмки
- **Статус допуска к защите:** Готово к защите
- **Отметка преподавателя:** ______________________ / Дата: ______________
