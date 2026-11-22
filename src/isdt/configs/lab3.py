from __future__ import annotations

import json
from pathlib import Path

from pydantic import BaseModel, Field, field_validator


class Lab3Config(BaseModel):
    """Конфигурация пайплайна нейросетевой модели (Вариант 15: шум меток 10-40%)."""

    raw_data_dir: Path = Field(default=Path("data/raw/cifar-10-batches-py"))
    report_dir: Path = Field(default=Path("reports/LAB3"))
    mlflow_tracking_uri: str = Field(default="sqlite:///mlruns/mlflow.db")
    experiment_name: str = Field(default="lab3_cifar10_cnn_label_noise")

    val_ratio: float = Field(default=0.2, gt=0.05, lt=0.5)
    noise_rate: float = Field(default=0.30, ge=0.10, le=0.40)

    batch_size: int = Field(default=128, ge=16, le=512)
    epochs: int = Field(default=12, ge=2, le=100)
    lr: float = Field(default=1e-3, gt=1e-5, le=1e-1)
    weight_decay: float = Field(default=1e-4, ge=0.0, le=1e-1)
    label_smoothing: float = Field(default=0.1, ge=0.0, le=0.3)

    n_bootstrap: int = Field(default=300, ge=50, le=2000)
    seed: int = Field(default=42, ge=0)

    @field_validator("raw_data_dir")
    @classmethod
    def check_data_dir(cls, v: Path) -> Path:
        if not v.exists() or not v.is_dir():
            raise ValueError(f"Каталог с данными не найден: {v}")
        return v

    @classmethod
    def from_json(cls, path: Path) -> Lab3Config:
        return cls(**json.loads(path.read_text(encoding="utf-8")))
