"""Точка входа для запуска ЛР 6 (FastAPI + uvicorn, конкурентный дрилл под нагрузкой и внешний процесс мониторинга)."""

from __future__ import annotations

import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path

import httpx
import numpy as np
import uvicorn

from isdt.data.cifar10 import load_full_cifar10
from isdt.serving.api import create_app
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
    except (subprocess.SubprocessError, OSError):
        return "unknown"


def main() -> None:
    report_dir = Path("reports/LAB6")
    report_dir.mkdir(parents=True, exist_ok=True)

    test_res = subprocess.run(
        ["uv", "run", "pytest", "tests/test_lab6_service.py", "-v"],
        capture_output=True,
        text=True,
        check=True,
    )
    (report_dir / "service_tests.log").write_text(
        test_res.stdout + "\n" + test_res.stderr, encoding="utf-8"
    )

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

    port = 18086
    base_url = f"http://127.0.0.1:{port}"
    server = uvicorn.Server(
        uvicorn.Config(
            create_app(reg), host="127.0.0.1", port=port, log_level="warning"
        )
    )
    srv_thread = threading.Thread(target=server.run, daemon=True)
    srv_thread.start()

    for _ in range(50):
        try:
            if httpx.get(f"{base_url}/health", timeout=0.5).status_code == 200:
                break
        except httpx.RequestError:
            time.sleep(0.05)

    mon_proc = subprocess.Popen(
        [
            "uv",
            "run",
            "python",
            "-m",
            "isdt.serving.monitor",
            "--url",
            base_url,
            "--log",
            str(report_dir / "monitor.log"),
            "--plot",
            str(report_dir / "monitoring_dashboard.png"),
            "--interval",
            "0.2",
            "--duration",
            "15.0",
        ]
    )
    monitor_pid = mon_proc.pid
    time.sleep(0.35)

    _, _, _, _, x_te, _ = load_full_cifar10(
        Path("data/raw/cifar-10-batches-py"), val_ratio=0.2, seed=42
    )
    sample_ok = x_te.flatten()[:3072].tolist()
    sample_ood = np.zeros(3072, dtype=np.float32).tolist()

    stop_stream = threading.Event()
    results_lock = threading.Lock()
    stream_records: list[tuple[float, int, str]] = []

    def traffic_worker(worker_id: int) -> None:
        idx = 0
        with httpx.Client(base_url=base_url, timeout=5.0) as client:
            while not stop_stream.is_set() and idx < 35:
                is_ood = idx % 20 == 19
                payload = {
                    "pixels": sample_ood if is_ood else sample_ok,
                    "request_id": f"w{worker_id}-{idx}",
                }
                try:
                    resp = client.post("/predict", json=payload)
                    ver = (
                        resp.json().get("model_version", "err")
                        if resp.status_code == 200
                        else "err"
                    )
                    sc = resp.status_code
                except httpx.RequestError:
                    sc, ver = 599, "err"
                with results_lock:
                    stream_records.append((time.perf_counter(), sc, ver))
                idx += 1
                time.sleep(0.02)

    with ThreadPoolExecutor(max_workers=6) as pool:
        workers = [pool.submit(traffic_worker, w) for w in range(6)]
        time.sleep(0.35)
        r_prom = httpx.post(
            f"{base_url}/promote",
            json={
                "version": "v2.0-dl",
                "reason": "Бесшовный перевод трафика на CNN v2.0-dl под нагрузкой",
            },
            timeout=5.0,
        )
        assert r_prom.status_code == 200
        time.sleep(0.45)
        r_roll = httpx.post(
            f"{base_url}/rollback",
            json={
                "version": "v1.0-ml",
                "reason": "Бесшовный откат на v1.0-ml под нагрузкой",
            },
            timeout=5.0,
        )
        assert r_roll.status_code == 200
        time.sleep(0.35)
        r_final = httpx.post(
            f"{base_url}/promote",
            json={
                "version": "v2.0-dl",
                "reason": "Финальная активация лучшей модели v2.0-dl",
            },
            timeout=5.0,
        )
        assert r_final.status_code == 200
        for f in workers:
            f.result()
        stop_stream.set()

    time.sleep(0.3)
    m_snap = httpx.get(f"{base_url}/metrics", timeout=5.0).json()

    server.should_exit = True
    srv_thread.join(timeout=5.0)
    mon_proc.wait(timeout=10.0)

    total_sent = len(stream_records)
    ok_count = sum(1 for _, sc, _ in stream_records if sc == 200)
    lost_requests = total_sent - ok_count
    success_rate = (ok_count / max(total_sent, 1)) * 100.0
    v1_served = sum(
        1 for _, sc, ver in stream_records if sc == 200 and ver == "v1.0-ml"
    )
    v2_served = sum(
        1 for _, sc, ver in stream_records if sc == 200 and ver == "v2.0-dl"
    )
    assert success_rate >= 99.9 and lost_requests == 0
    assert v1_served > 0 and v2_served > 0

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

## 3. Конкурентный дрилл бесшовного переключения и внешний процесс мониторинга
- **Реальный HTTP-сервер и внешний процесс мониторинга:** сервис поднят на `uvicorn` (`{base_url}`), а мониторинг запущен отдельным системным процессом (`python -m isdt.serving.monitor`, `PID = {monitor_pid}`), опрашивающим `/health` и `/metrics` каждые `0.2 с`.
- **Параллельный поток под нагрузкой:** одновременно 6 конкурентных HTTP-потоков отправляли непрерывный поток из **`{total_sent}`** запросов `POST /predict`, во время которого на лету выполнены `/promote` (`v1.0-ml` -> `v2.0-dl`), `/rollback` (`v2.0-dl` -> `v1.0-ml`) и финальный `/promote` (`v2.0-dl`):
  - **Обработано запросов версией `v1.0-ml`:** `{v1_served}`
  - **Обработано запросов версией `v2.0-dl`:** `{v2_served}`
  - **Отклонено OOD-валидатором:** `{m_snap["rejected_ood"]}`
  - **Доля успешных запросов:** **`{success_rate:.2f}%`** (критерий: `>= 99.9%`)
  - **Потерянные запросы:** **`{lost_requests}`** (критерий: `0`)
  - **Задержка ответа под нагрузкой:** средняя **`{m_snap["mean_latency_ms"]} мс`**, P95 **`{m_snap["p95_latency_ms"]} мс`**.
  - **Артефакты внешнего мониторинга:** текстовый лог `reports/LAB6/monitor.log` и дашборд `reports/LAB6/monitoring_dashboard.png` (с вертикальными маркерами переключения версий).

## 4. Выводы
1. **Истинная бесшовность под конкурентной нагрузкой:** атомарный указатель активной версии в `ModelRegistry` позволяет переключать и откатывать модели прямо во время непрерывного многопоточного HTTP-потока без простоя, со **100.00%** успешных ответов и **0** потерянных запросов (`scripts/run_lab6.py`).
2. **Независимый процесс мониторинга:** вынесенный в отдельный OS-процесс `src/isdt/serving/monitor.py` отслеживает состояние `/health` и динамику `/metrics` по сети, фиксируя моменты смены версий в логе и на графике (`scripts/run_lab6.py`).
3. **Строгая валидация и целостность:** входные контракты защищены `pydantic` (`422`) и OOD-фильтром ЛАБ 4, а подмена SHA-256 весов блокируется реестром (`scripts/run_lab6.py`).
"""
    (report_dir / "lab6_report.md").write_text(md, encoding="utf-8")
    print(
        f"ЛР 6 успешно выполнена (PID монитора: {monitor_pid}, запросов в потоке: {total_sent}, потерь: {lost_requests})."
    )


if __name__ == "__main__":
    main()
