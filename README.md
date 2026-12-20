# Технологии разработки интеллектуальных систем (Лабораторная работа №1)

Репозиторий для лабораторных работ по курсу ТИС.
+ **Текущая работа:** ЛАБ1 — Git-окружение, прекоммитные проверки и EDA варианта.
+ **Вариант:** № 15 — «CIFAR-10 шум меток (10–40 %)», профиль P2 (Изображения).
+ **Датасет:** CIFAR-10.

## 📌 О проекте
В рамках данной работы реализован полный цикл подготовки и первичного анализа данных:
- Загрузка датасета CIFAR-10 с проверкой контрольной суммы.
- Генерация и верификация манифеста хешей (`hash_manifest.json`).
- Разведочный анализ данных (EDA) средствами `pandas`, `matplotlib` и `seaborn`, включая моделирование проблемы варианта (шум меток 10–40 %).
- Настроен `pre-commit` (проверка стиля, типов, поиск секретов, запрет больших файлов) и защита главной ветки.

## 📁 Структура проекта

    .
    ├── configs/                        # JSON-конфигурации этапов (pydantic)
    │   ├── lab2_config.json            # Настройки ML-пайплайна (ЛАБ2)
    │   ├── lab3_config.json            # Настройки CNN CompactResNet (ЛАБ3)
    │   ├── lab4_config.json            # Настройки OOD-валидатора (ЛАБ4)
    │   └── lab5_config.json            # Настройки генератора синтетики (ЛАБ5)
    ├── data/raw/                       # Сырые данные CIFAR-10 (в .gitignore)
    ├── mlruns/                         # Локальная БД трекинга MLflow (в .gitignore)
    ├── reports/                        # Итоговые отчёты и артефакты проверок
    │   ├── LAB1/                       # Отчёт EDA, манифест, логи проверок и графики
    │   ├── LAB2/                       # Отчёт ML, метрики, ml_model.joblib, тест конфигов
    │   ├── LAB3/                       # Отчёт DL, метрики, dl_model.pt, кривые обучения
    │   ├── LAB4/                       # Отчёт валидатора, метрики отказа, validator_params.npz
    │   ├── LAB5/                       # Отчёт генератора, PSI/KS метрики, лог pytest-cov
    │   ├── LAB6/                       # Отчёт API, registry.json, monitor.log и дашборд
    │   └── LAB7/                       # Отчёт параллельного API, бенчмарк, drift_metrics.csv
    ├── scripts/                        # CLI-точки входа для запуска лабораторных
    │   ├── build_manifest.py           # [ЛАБ1] Генерация SHA-256 хешей сырых данных
    │   ├── download_cifar10.py         # [ЛАБ1] Скачивание и проверка MD5 CIFAR-10
    │   ├── eda.py                      # [ЛАБ1] EDA и графики проблемы варианта
    │   ├── run_negative_control.py     # [ЛАБ1] Негативный тест подмены байта в данных
    │   ├── run_precommit_controls.py   # [ЛАБ1] Негативный тест хуков pre-commit
    │   ├── verify_manifest.py          # [ЛАБ1] Проверка целостности данных по манифесту
    │   ├── run_lab2.py                 # [ЛАБ2] Запуск ML-конвейера (full / chunks)
    │   ├── run_lab3.py                 # [ЛАБ3] Запуск обучения CNN (CompactResNet)
    │   ├── run_lab4.py                 # [ЛАБ4] Запуск OOD-валидатора (full / chunks)
    │   ├── run_lab5.py                 # [ЛАБ5] Запуск генератора синтетики и pytest-cov
    │   ├── run_lab6.py                 # [ЛАБ6] Запуск дрилла FastAPI, /promote и мониторинга
    │   └── run_lab7.py                 # [ЛАБ7] Запуск бенчмарка /predict/batch и drift-дриллов
    ├── src/isdt/                       # Устанавливаемый Python-пакет проекта
    │   ├── configs/                    # Pydantic-схемы настроек (lab2.py .. lab5.py)
    │   ├── data/                       # Загрузка CIFAR-10, метапризнаки и генератор синтетики
    │   ├── models/                     # Модели: ml_pipeline, cnn_noise, validator
    │   ├── pipelines/                  # Оркестрация этапов и отчётов (lab2.py .. lab5.py)
    │   ├── serving/                    # FastAPI (api.py), реестр, монитор и drift_watcher.py
    │   └── utils/                      # SHA-256, бутстрэп-метрики и расчёт PSI/KS
    ├── tests/                          # Автотесты pytest (утечки, генератор, API, дрейф)
    ├── Dockerfile                      # Воспроизводимое окружение контейнера
    ├── hash_manifest.json              # Эталонный манифест хешей сырых данных
    └── pyproject.toml                  # Зависимости проекта (uv, ruff, pytest)

## 🚀 Воспроизводимость (Docker)

Самый надежный способ запустить проект на любом ПК без установки Python — использовать Docker. В `Dockerfile` уже прописана установка `uv` через `curl`, поэтому сборка не должна падать на `ghcr.io`.

1. Соберите образ:
   `docker build -t isdt-lab1 .`

2. Скачайте и распакуйте данные (Монтируем папку `data`, чтобы скачанные файлы сохранились на вашем ПК):
   `docker run --rm -v "${PWD}/data:/app/data" isdt-lab1 uv run python scripts/download_cifar10.py`

3. Сгенерируйте и проверьте манифест хешей:
   `docker run --rm -v "${PWD}:/app" isdt-lab1 uv run python scripts/build_manifest.py`
   `docker run --rm -v "${PWD}:/app" isdt-lab1 uv run python scripts/verify_manifest.py`

4. Запустите EDA (создаст отчеты и графики):
   `docker run --rm -v "${PWD}/reports:/app/reports" isdt-lab1 uv run python scripts/eda.py`

## 🐍 Локальный запуск (через uv)

Если у вас установлен [uv](https://docs.astral.sh/uv/) (рекомендуется Python 3.11+):

1. Установить зависимости:
   `uv sync`

2. Скачать данные и проверить целостность:
   `uv run python scripts/download_cifar10.py`

3. Построить манифест и проверить хеши:
   `uv run python scripts/build_manifest.py`
   `uv run python scripts/verify_manifest.py`

4. Запустить EDA:
   `uv run python scripts/eda.py`

## 🧪 Негативные контроли (проверка отказоустойчивости)

В проекте автоматизированы проверки того, что система обнаруживает дефекты:

- **Подмена файла данных:** запуск `uv run python scripts/run_negative_control.py` инвертирует байт в датасете, фиксирует ошибку хеша в логе и восстанавливает файл.
- **Блокировки pre-commit:** запуск `uv run python scripts/run_precommit_controls.py` генерирует код с ошибкой, файл с фейковым секретом и большой файл, фиксируя их блокировку в логе.

## 📊 Результаты ЛАБ1

- [Итоговый отчет](reports/LAB1/lab1_report.md)
- [Машиночитаемые сводки (EDA Stats)](reports/LAB1/eda_stats.csv)
- [Обязательный график проблемы (Шум меток 10–40 %)](reports/LAB1/figures/problem_plot.png)
- [Сетка примеров классов](reports/LAB1/figures/class_grid.png)

## 📊 Результаты ЛАБ2

- **Пайплайн ML-модели:** `StandardScaler` -> `PCA` / `IncrementalPCA` -> `SGDClassifier(loss="log_loss")` в режимах полного датасета и потоковых чанков (шум меток 10–40 %).
- **Запуск:** `uv run python scripts/run_lab2.py --config configs/lab2_config.json`
- [Итоговый отчет ЛАБ2](reports/LAB2/lab2_report.md)
- [Метрики и бутстрэп-интервалы (ML Metrics)](reports/LAB2/ml_metrics.csv)
- [Лог негативных контролей конфигурации](reports/LAB2/config_negative_test.log)
- [Сохранённая ML-модель (joblib)](reports/LAB2/ml_model.joblib)

## 📊 Результаты ЛАБ3

- **Нейросетевая модель:** `CompactResNet` (112,682 параметров) с устойчивой функцией потерь `SymmetricCrossEntropyLoss` + `LabelSmoothing(0.1)` и аугментациями при 30% шума меток в `train`.
- **Запуск:** `uv run python scripts/run_lab3.py --config configs/lab3_config.json`
- [Итоговый отчет ЛАБ3](reports/LAB3/lab3_report.md)
- [Метрики и профилирование GPU (DL Metrics)](reports/LAB3/dl_metrics.csv)
- [Кривые обучения и валидации](reports/LAB3/learning_curves.png)
- [Сохранённые веса модели (PyTorch)](reports/LAB3/dl_model.pt)

## 📊 Результаты ЛАБ4

- **Оценка и мультимодальность:** объединение 64-мерных эмбеддингов `CompactResNet` с 9 табличными признаками метаданных (`src/isdt/data/tabular_meta.py`), матрица путаницы, срез по яркости, оценка калибровки (`ECE`) и порог уверенности.
- **Запуск:** `uv run python scripts/run_lab4.py --config configs/lab4_config.json`
- [Итоговый отчет ЛАБ4](reports/LAB4/lab4_report.md)
- [Сводка метрик и бутстрэп-интервалов (Eval Metrics)](reports/LAB4/eval_metrics.csv)
- [Матрица путаницы классов](reports/LAB4/confusion_matrix.png)
- [Мультимодальная модель (joblib)](reports/LAB4/multimodal_model.joblib)

## 📊 Результаты ЛАБ5

- **Генератор синтетических данных:** управляемый генератор в режимах `similar` и `random` с 4 ручками дрейфа (`mean_shift`, `class_shift_factor`, `label_flip_rate`, `seasonality_amp`), валидацией `pydantic` и покрытием тестами **94%**.
- **Запуск:** `uv run python scripts/run_lab5.py --config configs/lab5_config.json`
- [Итоговый отчет ЛАБ5](reports/LAB5/lab5_report.md)
- [Сравнение распределений PSI и KS (Synthetic Metrics)](reports/LAB5/synthetic_metrics.csv)
- [Эталонная конфигурация генератора](reports/LAB5/generator_config.json)
- [Лог автотестов и покрытия pytest-cov](reports/LAB5/generator_tests.log)

## 📊 Результаты ЛАБ6

- **FastAPI-сервис и мониторинг:** REST API с валидацией `pydantic` (код `422`), встроенным OOD-валидатором (ЛАБ 4), атомарным переключением и откатом версий (`/promote`, `/rollback`) под нагрузкой (**100%** успешных запросов, **0** потерь) и сервисом мониторинга.
- **Запуск:** `uv run python scripts/run_lab6.py`
- [Итоговый отчет ЛАБ6](reports/LAB6/lab6_report.md)
- [Лог контрактных и нагрузочных тестов](reports/LAB6/service_tests.log)
- [Реестр версий моделей с историей статусов (Registry)](reports/LAB6/registry.json)
- [Текстовый лог сервиса мониторинга](reports/LAB6/monitor.log)
- [Графический дашборд мониторинга](reports/LAB6/monitoring_dashboard.png)

## 📊 Результаты ЛАБ7

- **Параллельный FastAPI-сервис и мониторинг дрейфа:** пакетный адрес `POST /predict/batch` на `joblib.Parallel` (бенчмарк с прогревом и 3 повторами) и оконный наблюдатель дрейфа `evidently` (`PSI`/`KS` признаков и `CSI` предсказаний: **0** ложных тревог на чистом потоке, детекция всех 3 сценариев дрейфа в первом же окне с задержкой **100 объектов**).
- **Запуск:** `uv run python scripts/run_lab7.py`
- [Итоговый отчет ЛАБ7](reports/LAB7/lab7_report.md)
- [Результаты параллельного бенчмарка (Parallel Benchmark)](reports/LAB7/parallel_benchmark.csv)
- [Метрики дрейфа по скользящим окнам (Drift Metrics)](reports/LAB7/drift_metrics.csv)
- [Интерактивный HTML-отчёт Evidently](reports/LAB7/evidently_drift_report.html)

## 📊 Результаты ЛАБ8
- **Сборка пакета, CLI-скрипты, алерты и стендовые испытания:** единый пакет `isdt` с 7 точками входа (`train_ml`, `train_dl`, `train_validator`, `generate`, `serve`, `evaluate`, `monitor`), система алертинга с дедупликацией (`alerts_sample.jsonl`), стенд эксплуатации под нагрузкой `6.1`–`6.6` (`100%` успешных ответов, `0` потерь) и 5 сценариев отказоустойчивости `C1`–`C5` (`PASSED`).
- **Запуск:** `uv run python scripts/run_lab8.py --mode fast` (или `--mode full` для 60-минутного прогона под скринкаст)
- [Итоговый отчет ЛАБ8](reports/LAB8/lab8_report.md)
- [Защитный чек-лист (ЛР 1 – ЛР 8)](reports/LAB8/defense_checklist.md)
- [Общий манифест артефактов 8 работ](reports/LAB8/artifacts_manifest.json)
- [Журнал оповещений с подавлением повторов](reports/LAB8/alerts_sample.jsonl)
- [Журнал сценариев отказоустойчивости C1–C5](reports/LAB8/incidents_log.jsonl)
- [Графики утилизации памяти и процессора](reports/LAB8/cpu_ram_telemetry.png)
- [Скринкаст стендовых испытаний 6.1–6.6 и C1–C5 (ускорение x20)](https://disk.yandex.ru/i/ZQ99lTgDkAyE9A)
