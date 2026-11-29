from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, field_validator


class DriftKnobs(BaseModel):
    """Управляемые ручки дрейфа синтетических данных."""

    mean_shift: float = Field(default=0.0, ge=-0.5, le=0.5)
    class_shift_factor: float = Field(default=0.0, ge=0.0, le=0.9)
    label_flip_rate: float = Field(default=0.0, ge=0.0, le=0.5)
    seasonality_amp: float = Field(default=0.0, ge=0.0, le=0.3)


class Lab5Config(BaseModel):
    """Конфигурация генератора синтетических данных (ЛАБ 5, профиль P2)."""

    raw_data_dir: Path = Field(default=Path("data/raw/cifar-10-batches-py"))
    report_dir: Path = Field(default=Path("reports/LAB5"))
    mode: Literal["similar", "random"] = Field(default="similar")
    n_samples: int = Field(default=2000, ge=50, le=20000)
    seed: int = Field(default=42, ge=0)
    drift: DriftKnobs = Field(default_factory=DriftKnobs)

    @field_validator("raw_data_dir")
    @classmethod
    def check_dir(cls, v: Path) -> Path:
        if not v.exists() or not v.is_dir():
            raise ValueError(f"Каталог с данными не найден: {v}")
        return v

    @classmethod
    def from_json(cls, path: Path) -> Lab5Config:
        return cls(**json.loads(path.read_text(encoding="utf-8")))
