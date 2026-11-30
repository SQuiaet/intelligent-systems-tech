from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, field_validator


class Lab4Config(BaseModel):
    """Конфигурация модели-валидатора (ЛАБ 4, профиль P2)."""

    raw_data_dir: Path = Field(default=Path("data/raw/cifar-10-batches-py"))
    dl_weights_path: Path = Field(default=Path("reports/LAB3/dl_model.pt"))
    report_dir: Path = Field(default=Path("reports/LAB4"))
    mlflow_tracking_uri: str = Field(default="sqlite:///mlruns/mlflow.db")
    experiment_name: str = Field(default="lab4_input_validator")

    feature_names: list[str] = Field(
        default=[
            "r_mean",
            "g_mean",
            "b_mean",
            "r_std",
            "g_std",
            "b_std",
            "brightness",
            "contrast",
            "saturation",
            "spatial_grad",
            "cnn_max_prob",
            "cnn_entropy",
            "cnn_emb_norm",
        ]
    )
    distance_method: Literal["mahalanobis_pixel_stats"] = Field(
        default="mahalanobis_pixel_stats"
    )
    distance_quantile: float = Field(default=0.96, gt=0.80, lt=0.999)
    min_model_confidence: float = Field(default=0.25, gt=0.05, lt=0.90)
    chunk_size: int = Field(default=2000, ge=200, le=10000)

    val_ratio: float = Field(default=0.2, gt=0.05, lt=0.5)
    target_ood_recall: float = Field(default=0.95, ge=0.80, le=1.0)
    max_in_domain_frr: float = Field(default=0.05, ge=0.01, le=0.20)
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
