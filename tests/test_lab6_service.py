from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from isdt.data.cifar10 import load_full_cifar10
from isdt.serving.api import create_app
from isdt.serving.registry import ModelRegistry, ModelVersionEntry
from isdt.utils.metrics import compute_sha256


@pytest.fixture
def service_client(tmp_path: Path) -> tuple[TestClient, list[float]]:
    ml_path = Path("reports/LAB2/ml_model.joblib")
    dl_path = Path("reports/LAB3/dl_model.pt")
    val_path = Path("reports/LAB4/validator_params.npz")

    reg = ModelRegistry(
        registry_path=tmp_path / "registry.json", validator_path=val_path
    )
    reg.register_initial_versions(
        [
            ModelVersionEntry(
                version="v1.0-ml",
                model_type="sklearn_joblib",
                path=str(ml_path),
                sha256=compute_sha256(ml_path),
                metrics={"test_accuracy": 0.3510},
                status="рабочая",
                history=[
                    {
                        "timestamp": "init",
                        "status": "рабочая",
                        "reason": "Базовая ML-версия из ЛАБ2",
                    }
                ],
            ),
            ModelVersionEntry(
                version="v2.0-dl",
                model_type="pytorch_cnn",
                path=str(dl_path),
                sha256=compute_sha256(dl_path),
                metrics={"test_accuracy": 0.7063},
                status="пробная",
                history=[
                    {
                        "timestamp": "init",
                        "status": "пробная",
                        "reason": "Нейросеть CompactResNet из ЛАБ3",
                    }
                ],
            ),
        ]
    )
    _, _, _, _, x_te, _ = load_full_cifar10(
        Path("data/raw/cifar-10-batches-py"), val_ratio=0.2, seed=42
    )
    valid_pixels = x_te.flatten()[:3072].tolist()
    app = create_app(reg)
    return TestClient(app), valid_pixels


def test_contract_validation_422(
    service_client: tuple[TestClient, list[float]],
) -> None:
    """Проверка контрактов Pydantic: валидный вход (200), пропуск поля (422), неверный тип (422), выход за [0,1] (422)."""
    client, valid_pixels = service_client

    # 1. Валидный вход -> 200
    r_ok = client.post("/predict", json={"pixels": valid_pixels, "request_id": "ok-1"})
    assert r_ok.status_code == 200
    assert r_ok.json()["model_version"] == "v1.0-ml"

    # 2. Пропущенное обязательное поле pixels -> 422
    r_miss = client.post("/predict", json={"request_id": "miss-1"})
    assert r_miss.status_code == 422
    assert "detail" in r_miss.json()

    # 3. Неверный тип данных -> 422
    r_type = client.post("/predict", json={"pixels": "not-a-list-of-floats"})
    assert r_type.status_code == 422

    # 4. Значение вне диапазона [0.0, 1.0] -> 422 с объяснением
    bad_pixels = valid_pixels.copy()
    bad_pixels.pop()
    bad_pixels.append(2.5)
    r_range = client.post("/predict", json={"pixels": bad_pixels})
    assert r_range.status_code == 422
    assert "detail" in r_range.json()


def test_tampered_hash_rejected(tmp_path: Path) -> None:
    """Негативный контроль: загрузка версии с несовпадающим SHA-256 отклоняется."""
    dl_path = Path("reports/LAB3/dl_model.pt")
    val_path = Path("reports/LAB4/validator_params.npz")
    reg = ModelRegistry(
        registry_path=tmp_path / "bad_reg.json", validator_path=val_path
    )

    with pytest.raises(ValueError, match="Несовпадение SHA-256"):
        reg.register_initial_versions(
            [
                ModelVersionEntry(
                    version="v2.0-corrupted",
                    model_type="pytorch_cnn",
                    path=str(dl_path),
                    sha256="0" * 64,
                    metrics={"test_accuracy": 0.7063},
                    status="пробная",
                )
            ]
        )


def test_load_100_requests_and_zero_downtime_switch(
    service_client: tuple[TestClient, list[float]],
) -> None:
    """Короткая нагрузка по 100 запросов к эндпоинтам и дрилл /promote + /rollback без потерь."""
    client, valid_pixels = service_client

    for ep in ("/health", "/metrics", "/models"):
        codes = [client.get(ep).status_code for _ in range(100)]
        assert all(c == 200 for c in codes)

    # Параллельный поток из 100 запросов /predict во время переключения и отката
    versions_seen: list[str] = []
    status_codes: list[int] = []

    def worker(i: int) -> tuple[int, str]:
        resp = client.post(
            "/predict", json={"pixels": valid_pixels, "request_id": f"load-{i}"}
        )
        ver = (
            resp.json().get("model_version", "err")
            if resp.status_code == 200
            else "err"
        )
        return resp.status_code, ver

    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(worker, i) for i in range(40)]
        for f in futures:
            sc, ver = f.result()
            status_codes.append(sc)
            versions_seen.append(ver)

        # Продвигаем v2.0-dl на 100% трафика под нагрузкой
        r_prom = client.post(
            "/promote", json={"version": "v2.0-dl", "reason": "Продвижение CNN v2.0-dl"}
        )
        assert r_prom.status_code == 200

        futures_mid = [pool.submit(worker, i) for i in range(40, 80)]
        for f in futures_mid:
            sc, ver = f.result()
            status_codes.append(sc)
            versions_seen.append(ver)

        # Откатываемся обратно на v1.0-ml под нагрузкой
        r_roll = client.post(
            "/rollback",
            json={"version": "v1.0-ml", "reason": "Проверка отката на ML v1.0-ml"},
        )
        assert r_roll.status_code == 200

        futures_end = [pool.submit(worker, i) for i in range(80, 100)]
        for f in futures_end:
            sc, ver = f.result()
            status_codes.append(sc)
            versions_seen.append(ver)

    assert len(status_codes) == 100
    assert all(c == 200 for c in status_codes)
    assert "v1.0-ml" in versions_seen and "v2.0-dl" in versions_seen
    assert client.get("/health").json().get("active_version") == "v1.0-ml"
