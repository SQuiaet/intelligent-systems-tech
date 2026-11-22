from __future__ import annotations

import json
from pathlib import Path

from pydantic import BaseModel, Field, field_validator


class Lab4Config(BaseModel):
    """Конфигурация оценки, анализа ошибок и мультимодального объединения (ЛАБ 4)."""

    raw_data_dir: Path = Field(default=Path("data/raw/cifar-10-batches-py"))
    dl_weights_path: Path = Field(default=Path("reports/LAB3/dl_model.pt"))
    report_dir: Path = Field(default=Path("reports/LAB4"))
    mlflow_tracking_uri: str = Field(default="sqlite:///mlruns/mlflow.db")
    experiment_name: str = Field(default="lab4_multimodal_error_analysis")

    val_ratio: float = Field(default=0.2, gt=0.05, lt=0.5)
    noise_rate: float = Field(default=0.30, ge=0.10, le=0.40)
    confidence_threshold: float = Field(default=0.70, gt=0.1, lt=0.99)
    n_bootstrap: int = Field(default=300, ge=50, le=2000)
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
