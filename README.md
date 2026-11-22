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
    ├── data/raw/                     # Сырые данные (игнорируются в Git)
    ├── reports/LAB1/                 # Артефакты ЛАБ1 (отчет, графики, CSV)
    │   ├── figures/                  # Графики (problem_plot.png, class_grid.png и др.)
    │   ├── eda_stats.csv             # Машиночитаемые сводки EDA
    │   ├── hash_manifest.json        # Манифест SHA-256 хешей сырых данных
    │   ├── hash_negative_control.log # Лог проверки подмены файла
    │   ├── lab1_report.md            # Итоговый отчет
    │   ├── precommit_block.log       # Лог блокировок pre-commit
    │   └── precommit_config.yaml     # Конфигурация pre-commit
    ├── scripts/                      # Python-скрипты
    │   ├── build_manifest.py         # Генерация хешей данных
    │   ├── download_cifar10.py       # Загрузка и проверка датасета
    │   ├── eda.py                    # EDA и построение графиков
    │   ├── run_negative_control.py   # Автотест подмены файла
    │   ├── run_precommit_controls.py # Автотест блокировок pre-commit
    │   └── verify_manifest.py        # Проверка хешей
    ├── Dockerfile                    # Для воспроизводимости окружения
    ├── hash_manifest.json            # Копия манифеста SHA-256 хешей в корне
    └── pyproject.toml                # Зависимости (управляются через uv)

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
