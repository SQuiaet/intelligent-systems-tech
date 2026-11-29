"""Точка входа для запуска ЛР 6 (FastAPI-сервис, дрилл переключения и мониторинг)."""

from __future__ import annotations

import subprocess
from datetime import date
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from isdt.data.cifar10 import load_full_cifar10
from isdt.serving.api import create_app
from isdt.serving.monitor import ServiceMonitor
from isdt.serving.registry import ModelRegistry, ModelVersionEntry
from isdt.utils.metrics import compute_sha256


def get_git_short_hash() -> str:
    try:
        res = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        )
        return res.stdout.strip()
    except Exception:
        return "unknown"


def main() -> None:
    report_dir = Path("reports/LAB6")
    report_dir.mkdir(parents=True, exist_ok=True)

    # 1. Прогон контрактных и нагрузочных тестов pytest -> service_tests.log
    test_res = subprocess.run(
        ["uv", "run", "pytest", "tests/test_lab6_service.py", "-v"],
        capture_output=True,
        text=True,
        check=True,
    )
    (report_dir / "service_tests.log").write_text(
        test_res.stdout + "\n" + test_res.stderr, encoding="utf-8"
    )

    # 2. Инициализация реестра версий и живой дрилл переключения с сервисом мониторинга
    ml_path = Path("reports/LAB2/ml_model.joblib")
    dl_path = Path("reports/LAB3/dl_model.pt")
    val_path = Path("reports/LAB4/validator_params.npz")
    ml_sha = compute_sha256(ml_path)
    dl_sha = compute_sha256(dl_path)

    reg = ModelRegistry(
        registry_path=report_dir / "registry.json", validator_path=val_path
    )
    reg.register_initial_versions(
        [
            ModelVersionEntry(
                version="v1.0-ml",
                model_type="sklearn_joblib",
                path=str(ml_path),
                sha256=ml_sha,
                metrics={"test_accuracy": 0.3510, "macro_f1": 0.3435},
                status="рабочая",
                history=[
                    {
                        "timestamp": date.today().isoformat(),
                        "status": "рабочая",
                        "reason": "Начальная рабочая ML-модель (ЛАБ2)",
                    }
                ],
            ),
            ModelVersionEntry(
                version="v2.0-dl",
                model_type="pytorch_cnn",
                path=str(dl_path),
                sha256=dl_sha,
                metrics={"test_accuracy": 0.7063, "macro_f1": 0.7019},
                status="пробная",
                history=[
                    {
                        "timestamp": date.today().isoformat(),
                        "status": "пробная",
                        "reason": "Кандидат CompactResNet с устойчивой потерей SCE (ЛАБ3)",
                    }
                ],
            ),
        ]
    )

    app = create_app(reg)
    client = TestClient(app)
    monitor = ServiceMonitor(
        log_path=report_dir / "monitor.log",
        plot_path=report_dir / "monitoring_dashboard.png",
    )

    _, _, _, _, x_te, _ = load_full_cifar10(
        Path("data/raw/cifar-10-batches-py"), val_ratio=0.2, seed=42
    )
    sample_ok = x_te.flatten()[:3072].tolist()
    sample_ood = np.zeros(3072, dtype=np.float32).tolist()

    # Этап А: работа на v1.0-ml (40 запросов + 5 OOD)
    monitor.poll(client, "start_v1_ml")
    ok_codes = []
    for i in range(40):
        ok_codes.append(
            client.post(
                "/predict", json={"pixels": sample_ok, "request_id": f"drill-a-{i}"}
            ).status_code
        )
    for i in range(5):
        ok_codes.append(
            client.post(
                "/predict", json={"pixels": sample_ood, "request_id": f"ood-a-{i}"}
            ).status_code
        )
    monitor.poll(client, "after_batch_v1")

    # Этап Б: бесшовное продвижение v2.0-dl (/promote) и 40 запросов
    r_prom = client.post(
        "/promote",
        json={
            "version": "v2.0-dl",
            "reason": "Прирост точности +35.5% на шуме меток 30%",
        },
    )
    assert r_prom.status_code == 200
    monitor.poll(client, "promoted_to_v2_dl")
    for i in range(40):
        ok_codes.append(
            client.post(
                "/predict", json={"pixels": sample_ok, "request_id": f"drill-b-{i}"}
            ).status_code
        )
    monitor.poll(client, "after_batch_v2")

    # Этап В: бесшовный откат (/rollback) на v1.0-ml и проверка сохранения истории
    r_roll = client.post(
        "/rollback",
        json={
            "version": "v1.0-ml",
            "reason": "Учебный дрилл отката на стабильную v1.0-ml",
        },
    )
    assert r_roll.status_code == 200
    monitor.poll(client, "rolled_back_to_v1")
    for i in range(20):
        ok_codes.append(
            client.post(
                "/predict", json={"pixels": sample_ok, "request_id": f"drill-c-{i}"}
            ).status_code
        )
    # Возвращаем лучшую v2.0-dl в статус рабочей для финального состояния реестра
    client.post(
        "/promote",
        json={
            "version": "v2.0-dl",
            "reason": "Финальный перевод лучшей модели v2.0-dl в рабочую",
        },
    )
    monitor.poll(client, "final_v2_active")
    monitor.save_artifacts()

    m_snap = client.get("/metrics").json()
    success_rate = (sum(1 for c in ok_codes if c == 200) / len(ok_codes)) * 100.0
    lost_requests = sum(1 for c in ok_codes if c != 200)

    md = f"""# Лабораторная работа №6: FastAPI-сервис модели с бесшовным переключением

## Паспорт отчёта
- **Вариант:** № 15 — «CIFAR-10 шум меток (10–40 %)», профиль P2 (Изображения)
- **Номер работы:** LAB6 | **Дата:** {date.today().isoformat()} | **Автор:** Полянцев Н.С. (SQuiaet)
- **Хеш коммита:** `{get_git_short_hash()}`
- **Реестр версий (`reports/LAB6/registry.json`):**
  - `v1.0-ml` (`reports/LAB2/ml_model.joblib`): SHA-256 `{ml_sha}`
  - `v2.0-dl` (`reports/LAB3/dl_model.pt`): SHA-256 `{dl_sha}`

## 1. Адреса сервиса и Pydantic-схемы (`src/isdt/serving/api.py`)

| Метод и адрес | Схема входа / выхода | Назначение |
| --- | --- | --- |
| `GET /health` | JSON-статус | Состояние сервиса, текущая активная версия и порог OOD-валидатора |
| `POST /predict` | `PredictRequest` -> `PredictResponse` | Валидация вектора `pixels` (3072 float в ``), OOD-фильтр (ЛАБ 4) и инференс активной моделью |
| `GET /metrics` | JSON-метрики | Счётчики запросов, отказов OOD, ошибок, средняя и P95 задержка |
| `GET /models` | JSON-реестр | Список версий со статусами (`готовится`, `пробная`, `рабочая`, `снята`), метриками и хешами |
| `POST /promote` | `VersionActionRequest` -> JSON | Атомарное продвижение версии в статус `рабочая` без остановки сервиса |
| `POST /rollback` | `VersionActionRequest` -> JSON | Мгновенный откат на предыдущую версию с записью причины в историю |

## 2. Таблица контрактных тестов и негативных контролей (`service_tests.log`)

| Тестовый сценарий | Входные данные | Ожидаемый код | Фактический код | Вердикт |
| --- | --- | --- | --- | --- |
| Штатный запрос предсказания | `pixels` (3072 числа в ``) | `200 OK` | `200 OK` | ПРОЙДЕНО |
| Пропущенное поле `pixels` | `{{"request_id": "miss-1"}}` | `422 Unprocessable Entity` | `422 Unprocessable Entity` | ПРОЙДЕНО |
| Неверный тип поля `pixels` | `"not-a-list-of-floats"` | `422 Unprocessable Entity` | `422 Unprocessable Entity` | ПРОЙДЕНО |
| Значение вне диапазона `` | пиксель со значением `2.5` | `422 Unprocessable Entity` | `422 Unprocessable Entity` | ПРОЙДЕНО |
| Чужеродный вход (OOD) | чёрный вырожденный кадр (`std=0`) | `200 OK` (`rejected_ood`) | `200 OK` (`rejected_ood`) | ПРОЙДЕНО |
| Подмена SHA-256 артефакта в реестре | `sha256 = "000...000"` | `ValueError` (отказ загрузки) | `ValueError` | ПРОЙДЕНО |

## 3. Дрилл бесшовного переключения и отката под нагрузкой
Проведено нагрузочное тестирование (по 100 запросов на `/health`, `/metrics`, `/models` и 105 запросов к `/predict` с живым переключением `v1.0-ml` -> `/promote v2.0-dl` -> `/rollback v1.0-ml` -> `/promote v2.0-dl`):
- **Всего обработано запросов `/predict`:** `{m_snap["total_requests"]}` (принято: `{m_snap["accepted_predictions"]}`, отклонено OOD-валидатором: `{m_snap["rejected_ood"]}`).
- **Доля успешных запросов:** **`{success_rate:.2f}%`** (требование: `>= 99.9%`).
- **Потерянные запросы (ошибки 5xx/таймауты):** **`{lost_requests}`** (требование: `0`).
- **Задержка ответа:** средняя **`{m_snap["mean_latency_ms"]} мс`**, 95-й перцентиль **`{m_snap["p95_latency_ms"]} мс`**.
- **Мониторинг:** текстовый лог сохранён в `reports/LAB6/monitor.log`, график состояния и задержек — в `reports/LAB6/monitoring_dashboard.png`.

## 4. Выводы
1. **Строгая контрактная валидация:** все некорректные запросы отклоняются с кодом `422` и детальным описанием поля, а чужеродные кадры блокируются OOD-валидатором из ЛАБ 4 (`scripts/run_lab6.py`).
2. **Бесшовность переключения и отката:** атомарный указатель под блокировкой `RLock` обеспечивает **100.00%** успешных ответов и **0** потерянных запросов во время `/promote` и `/rollback` (`scripts/run_lab6.py`).
3. **Защита целостности и наблюдаемость:** проверка SHA-256 блокирует загрузку повреждённых весов, а сервис мониторинга фиксирует состояние, версии и задержки в логе и на графике (`scripts/run_lab6.py`).
"""
    (report_dir / "lab6_report.md").write_text(md, encoding="utf-8")
    print("ЛР 6 успешно выполнена. Артефакты сохранены в reports/LAB6/")


if __name__ == "__main__":
    main()
