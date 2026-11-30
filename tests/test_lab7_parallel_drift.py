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


def test_batch_endpoint_and_worker_fault_resilience(
    batch_client: tuple[TestClient, list[list[float]]],
) -> None:
    """Проверка /predict/batch, лимита ядер CPU и выживаемости при сбое одного исполнителя пула."""
    client, batch_pixels = batch_client

    # 1. Превышение числа ядер CPU -> 422
    too_many = (os.cpu_count() or 1) + 10
    r_bad = client.post(
        "/predict/batch", json={"items": [{"pixels": batch_pixels}], "n_jobs": too_many}
    )
    assert r_bad.status_code == 422

    # 2. Штатный пакетный запрос с n_jobs=2
    items = [
        {"pixels": px, "request_id": f"b-{i}"} for i, px in enumerate(batch_pixels)
    ]
    r_ok = client.post(
        "/predict/batch", json={"items": items, "n_jobs": min(2, os.cpu_count() or 1)}
    )
    assert r_ok.status_code == 200
    body = r_ok.json()
    assert body["batch_size"] == 8
    assert len(body["results"]) == 8
    assert all(res["model_version"] == "v2.0-dl" for res in body["results"])

    # 3. Негативный контроль: если один элемент в пакете вызывает ошибку, пул не падает
    mixed_items = (
        items[:3] + [{"pixels": [0.0] * 3072, "request_id": "fault-item"}] + items[4:]
    )
    r_resilient = client.post(
        "/predict/batch", json={"items": mixed_items, "n_jobs": 2}
    )
    assert r_resilient.status_code == 200
    assert len(r_resilient.json()["results"]) == 8


def test_drift_watcher_clean_vs_drifted_streams() -> None:
    """Чистый поток не даёт ложных оповещений, а внесённый дрейф детектируется в срок."""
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

    # 1. Чистый поток -> 0 ложных оповещений
    _, df_clean = SyntheticDataGenerator(
        Lab5Config(mode="similar", n_samples=500, seed=20)
    ).generate(x_real, y_real)
    _, alert_clean, _ = watcher.evaluate_stream(
        "clean", df_clean, df_clean["label"].to_numpy()
    )
    assert alert_clean is None

    # 2. Поток со сдвигом средних -> детекция в срок
    _, df_shift = SyntheticDataGenerator(
        Lab5Config(
            mode="similar", n_samples=500, seed=30, drift=DriftKnobs(mean_shift=0.25)
        )
    ).generate(x_real, y_real)
    _, alert_shift, lag_shift = watcher.evaluate_stream(
        "mean_shift", df_shift, df_shift["label"].to_numpy(), drift_start_idx=0
    )
    assert alert_shift is not None
    assert lag_shift is not None and lag_shift <= 200
