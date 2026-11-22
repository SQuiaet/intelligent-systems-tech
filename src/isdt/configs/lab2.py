from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator


class Lab2Config(BaseModel):
    """Конфигурация пайплайна классической ML-модели (Вариант 15: CIFAR-10 шум меток)."""

    raw_data_dir: Path = Field(default=Path("data/raw/cifar-10-batches-py"))
    report_dir: Path = Field(default=Path("reports/LAB2"))
    mlflow_tracking_uri: str = Field(default="sqlite:///mlruns/mlflow.db")
    experiment_name: str = Field(default="lab2_cifar10_label_noise")

    mode: Literal["full", "chunks", "both"] = Field(default="both")
    chunk_size: int = Field(default=2000, ge=100, le=10000)
    val_ratio: float = Field(default=0.2, gt=0.05, lt=0.5)

    noise_rate: float = Field(default=0.30, ge=0.10, le=0.40)
    noise_scan_rates: list[float] = Field(default=[0.10, 0.20, 0.30, 0.40])

    n_components: int = Field(default=50, ge=5, le=512)
    alpha_grid: list[float] = Field(default=[1e-4, 1e-3, 1e-2])
    max_epochs_chunks: int = Field(default=5, ge=1, le=30)

    n_bootstrap: int = Field(default=300, ge=50, le=2000)
    seed: int = Field(default=42, ge=0)

    @field_validator("raw_data_dir")
    @classmethod
    def check_data_dir_exists(cls, v: Path) -> Path:
        if not v.exists() or not v.is_dir():
            raise ValueError(f"Каталог с данными не найден: {v}")
        return v

    @field_validator("noise_scan_rates")
    @classmethod
    def check_scan_rates(cls, rates: list[float]) -> list[float]:
        if not rates:
            raise ValueError("Список noise_scan_rates не может быть пустым")
        for r in rates:
            if not (0.0 <= r <= 0.5):
                raise ValueError(
                    f"Уровень шума {r} выходит за допустимый диапазон [0.0, 0.5]"
                )
        return rates

    @model_validator(mode="after")
    def check_chunk_vs_components(self) -> Lab2Config:
        if self.chunk_size < self.n_components:
            raise ValueError(
                f"chunk_size ({self.chunk_size}) должен быть не меньше n_components ({self.n_components}) для IncrementalPCA"
            )
        return self

    @classmethod
    def from_json(cls, path: Path) -> Lab2Config:
        data = json.loads(path.read_text(encoding="utf-8"))
        return cls(**data)
