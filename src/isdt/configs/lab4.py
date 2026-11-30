from __future__ import annotations

import json
from pathlib import Path

from pydantic import BaseModel, Field, field_validator


class Lab4Config(BaseModel):
    """Конфигурация валидатора входных данных (ЛАБ 4: полный датасет и чанки)."""

    raw_data_dir: Path = Field(default=Path("data/raw/cifar-10-batches-py"))
    dl_weights_path: Path = Field(default=Path("reports/LAB3/dl_model.pt"))
    report_dir: Path = Field(default=Path("reports/LAB4"))
    mlflow_tracking_uri: str = Field(default="sqlite:///mlruns/mlflow.db")
    experiment_name: str = Field(default="lab4_input_validator")

    val_ratio: float = Field(default=0.2, gt=0.05, lt=0.5)
    chunk_size: int = Field(default=2000, ge=200, le=10000)

    target_ood_recall: float = Field(default=0.95, ge=0.80, le=1.0)
    max_in_domain_frr: float = Field(default=0.05, ge=0.01, le=0.20)
    quantile_threshold: float = Field(default=0.96, gt=0.80, lt=0.999)

    seed: int = Field(default=42, ge=0)

    @field_validator("raw_data_dir", "dl_weights_path")
    @classmethod
    def check_exists(cls, v: Path) -> Path:
        if not v.exists():
            raise ValueError(f"Путь не найден: {v}")
        return v

    @classmethod
    def from_json(cls, path: Path) -> Lab4Config:
        return cls(**json.loads(path.read_text(encoding="utf-8")))
