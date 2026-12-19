from __future__ import annotations

import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from isdt.configs.lab5 import DriftKnobs, Lab5Config
from isdt.data.cifar10 import load_full_cifar10
from isdt.data.synthetic_generator import SyntheticDataGenerator
from isdt.serving.api import create_app
from isdt.serving.drift_watcher import StreamDriftWatcher
from isdt.serving.registry import ModelRegistry, ModelVersionEntry
from isdt.utils.metrics import compute_sha256


@pytest.fixture
def batch_client(tmp_path: Path) -> tuple[TestClient, list[list[float]]]:
    dl_path = Path("reports/LAB3/dl_model.pt")
    val_path = Path("reports/LAB4/validator_params.npz")
    reg = ModelRegistry(registry_path=tmp_path / "reg.json", validator_path=val_path)
    reg.register_initial_versions(
        [
            ModelVersionEntry(
                version="v2.0-dl",
                model_type="pytorch_cnn",
                path=str(dl_path),
                sha256=compute_sha256(dl_path),
                metrics={"test_accuracy": 0.7063},
                status="рабочая",
            )
        ]
    )
    _, _, _, _, x_te, _ = load_full_cifar10(
        Path("data/raw/cifar-10-batches-py"), val_ratio=0.2, seed=42
    )
    batch_pixels = [x_te[i].tolist() for i in range(8)]
    return TestClient(create_app(reg)), batch_pixels


def test_batch_endpoint_and_worker_crash_isolation(
    batch_client: tuple[TestClient, list[list[float]]],
) -> None:
    """Проверка /predict/batch и изоляции при реальном падении (RuntimeError) одного исполнителя пула joblib."""
    client, batch_pixels = batch_client

    too_many = (os.cpu_count() or 1) + 10
    r_bad = client.post(
        "/predict/batch", json={"items": [{"pixels": batch_pixels}], "n_jobs": too_many}
    )
    assert r_bad.status_code == 422

    # Вставляем задачу, которая вызывает крах исполнителя пула (RuntimeError), среди валидных входов
    items = [
        {"pixels": px, "request_id": f"b-{i}"} for i, px in enumerate(batch_pixels)
    ]
    items.append({"pixels": batch_pixels.pop(), "request_id": "simulate-worker-crash"})

    r_resilient = client.post(
        "/predict/batch", json={"items": items, "n_jobs": min(4, os.cpu_count() or 1)}
    )
    assert r_resilient.status_code == 200
    body = r_resilient.json()
    assert body["batch_size"] == 9
    assert len(body["results"]) == 9

    # Упавший исполнитель вернул диагностику WORKER_FALLBACK, а все остальные 7 исполнителей отработали штатно!
    crash_res = next(
        r for r in body["results"] if r["request_id"] == "simulate-worker-crash"
    )
    assert "WORKER_FALLBACK" in crash_res["reason"]
    healthy_results = [
        r for r in body["results"] if r["request_id"] != "simulate-worker-crash"
    ]
    for r in healthy_results:
        assert (
            r["status"] in ("accepted", "rejected_ood")
            and "WORKER_FALLBACK" not in r["reason"]
        ), r


def test_evidently_window_drift_clean_vs_drifted() -> None:
    """Оконный анализ Evidently: 0 ложных тревог на чистом потоке и детекция в срок на дрейфе."""
    _, _, _, _, x_real, y_real = load_full_cifar10(
        Path("data/raw/cifar-10-batches-py"), val_ratio=0.2, seed=42
    )

    _, df_ref = SyntheticDataGenerator(
        Lab5Config(mode="similar", n_samples=600, seed=10)
    ).generate(x_real, y_real)
    watcher = StreamDriftWatcher(
        ref_df=df_ref,
        ref_preds=df_ref["label"].to_numpy(),
        window_size=200,
        step_size=100,
    )

    # 1. Чистый поток -> 0 ложных оповещений по всем окнам
    _, df_clean = SyntheticDataGenerator(
        Lab5Config(mode="similar", n_samples=500, seed=20)
    ).generate(x_real, y_real)
    w_clean, alert_clean, _ = watcher.evaluate_stream(
        "clean", df_clean, df_clean["label"].to_numpy()
    )
    assert alert_clean is None
    assert all("evidently_drift_share" in row for row in w_clean)

    # 2. Поток со сдвигом средних -> Evidently и PSI/KS ловят дрейф в первом же окне
    _, df_shift = SyntheticDataGenerator(
        Lab5Config(
            mode="similar", n_samples=500, seed=30, drift=DriftKnobs(mean_shift=0.25)
        )
    ).generate(x_real, y_real)
    w_shift, alert_shift, lag_shift = watcher.evaluate_stream(
        "mean_shift", df_shift, df_shift["label"].to_numpy(), drift_start_idx=0
    )
    assert alert_shift is not None
    assert lag_shift is not None and lag_shift <= 200
    assert any(row["evidently_drifted_cols"] > 0 for row in w_shift)
