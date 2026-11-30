from __future__ import annotations

import json
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import joblib
import numpy as np
import torch
from pydantic import BaseModel, Field, field_validator

from isdt.data.tabular_meta import extract_tabular_metadata
from isdt.models.cnn_noise import CompactResNet
from isdt.models.validator import InputDataValidator
from isdt.utils.metrics import compute_sha256

CLASS_NAMES = [
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
]
CIFAR_MEAN = torch.tensor([0.4914, 0.4822, 0.4465]).view(1, 3, 1, 1)
CIFAR_STD = torch.tensor([0.2470, 0.2435, 0.2616]).view(1, 3, 1, 1)


class PredictRequest(BaseModel):
    """Схема запроса на предсказание по профилю P2 (нормализованный тензор 3x32x32 -> 3072)."""

    pixels: list[float] = Field(..., min_length=3072, max_length=3072)
    request_id: str = Field(default="req-0", min_length=1, max_length=64)

    @field_validator("pixels")
    @classmethod
    def validate_pixel_values(cls, v: list[float]) -> list[float]:
        arr = np.asarray(v, dtype=np.float32)
        if not np.isfinite(arr).all():
            raise ValueError("Пиксели содержат NaN или Inf")
        if float(arr.min()) < 0.0 or float(arr.max()) > 1.0:
            raise ValueError(
                "Значения пикселей должны находиться в диапазоне [0.0, 1.0]"
            )
        return v


class PredictResponse(BaseModel):
    """Схема ответа сервиса."""

    request_id: str
    status: Literal["accepted", "rejected_ood"]
    predicted_class: str | None = None
    confidence: float | None = None
    reason: str
    model_version: str
    latency_ms: float


class VersionActionRequest(BaseModel):
    """Запрос на смену статуса версии (/promote или /rollback)."""

    version: str = Field(..., min_length=1)
    reason: str = Field(..., min_length=3)


class ModelVersionEntry(BaseModel):
    """Запись о версии модели в реестре."""

    version: str
    model_type: Literal["sklearn_joblib", "pytorch_cnn"]
    path: str
    sha256: str
    metrics: dict[str, float]
    status: Literal["готовится", "пробная", "рабочая", "снята"]
    history: list[dict[str, str]] = Field(default_factory=list)


class ModelRegistry:
    """Потокобезопасный реестр версий с атомарным указателем и проверкой целостности SHA-256."""

    def __init__(self, registry_path: Path, validator_path: Path) -> None:
        self.registry_path = registry_path
        self._lock = threading.RLock()
        self.versions: dict[str, ModelVersionEntry] = {}
        self._loaded_models: dict[str, Any] = {}
        self.active_version: str = ""
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.validator = InputDataValidator.load(validator_path)

    def register_initial_versions(self, entries: list[ModelVersionEntry]) -> None:
        with self._lock:
            for item in entries:
                self._verify_and_load_artifact(item)
                self.versions[item.version] = item
                if item.status == "рабочая":
                    self.active_version = item.version
            self.save()

    def _verify_and_load_artifact(self, entry: ModelVersionEntry) -> Any:
        art_path = Path(entry.path)
        if not art_path.exists():
            raise FileNotFoundError(f"Файл модели не найден: {art_path}")
        actual_hash = compute_sha256(art_path)
        if actual_hash != entry.sha256:
            raise ValueError(
                f"Несовпадение SHA-256 для {entry.version}: ожидался {entry.sha256}, получен {actual_hash}"
            )
        if entry.version in self._loaded_models:
            return self._loaded_models[entry.version]

        if entry.model_type == "sklearn_joblib":
            model_obj = joblib.load(art_path)
        else:
            cnn = CompactResNet(num_classes=10).to(self.device)
            cnn.load_state_dict(
                torch.load(art_path, map_location=self.device, weights_only=True)
            )
            cnn.eval()
            model_obj = cnn

        self._loaded_models[entry.version] = model_obj
        return model_obj

    def promote(self, target_version: str, reason: str) -> ModelVersionEntry:
        with self._lock:
            if target_version not in self.versions:
                raise KeyError(f"Версия '{target_version}' не найдена в реестре")
            target = self.versions[target_version]
            self._verify_and_load_artifact(target)

            ts = datetime.now(UTC).isoformat()
            prev_active = self.active_version
            if prev_active and prev_active != target_version:
                old = self.versions[prev_active]
                old.status = "снята"
                old.history.append(
                    {
                        "timestamp": ts,
                        "status": "снята",
                        "reason": f"Заменена на {target_version}: {reason}",
                    }
                )

            target.status = "рабочая"
            target.history.append(
                {"timestamp": ts, "status": "рабочая", "reason": reason}
            )
            self.active_version = target_version
            self.save()
            return target

    def rollback(self, target_version: str, reason: str) -> ModelVersionEntry:
        return self.promote(target_version, f"Откат (rollback): {reason}")

    def infer(
        self, pixels: list[float]
    ) -> tuple[bool, str | None, float | None, str, str]:
        """Атомарный инференс текущей активной версией с предварительной OOD-валидацией."""
        with self._lock:
            ver = self.active_version
            entry = self.versions[ver]
            model_obj = self._loaded_models[ver]

        x_raw = np.asarray(pixels, dtype=np.float32).reshape(1, 3072)
        # Извлекаем 12 признаков для валидатора (9 табличных + 3 статистики CNN)
        tab = extract_tabular_metadata(x_raw).to_numpy(dtype=np.float32)
        cnn_model = self._loaded_models.get("v2.0-dl")
        if cnn_model is not None:
            with torch.no_grad():
                xb = (
                    torch.from_numpy(x_raw.reshape(1, 3, 32, 32)) - CIFAR_MEAN
                ) / CIFAR_STD
                xb = xb.to(self.device)
                feat = cnn_model.stage2(
                    cnn_model.trans1(cnn_model.stage1(cnn_model.stem(xb)))
                )
                emb = torch.flatten(torch.nn.functional.adaptive_avg_pool2d(feat, 1), 1)
                probs_v = torch.softmax(cnn_model(xb), dim=1)
                max_p = float(probs_v.max().item())
                ent = float(
                    -(probs_v * torch.log(probs_v.clamp(min=1e-7))).sum().item()
                )
                norm_e = float(torch.norm(emb).item())
                v_feats = np.hstack(
                    [tab, np.array([[max_p, ent, norm_e]], dtype=np.float32)]
                )
        else:
            v_feats = np.hstack([tab, np.zeros((1, 3), dtype=np.float32)])

        expected_dim = (
            self.validator.mean_.shape[0]
            if self.validator.mean_ is not None
            else v_feats.shape[1]
        )
        if v_feats.shape[1] < expected_dim:
            pad = np.zeros((1, expected_dim - v_feats.shape[1]), dtype=np.float32)
            v_feats = np.hstack([v_feats, pad])
        elif v_feats.shape[1] > expected_dim:
            v_feats = v_feats[:, :expected_dim]

        rejected, reasons = self.validator.predict_batch(x_raw, v_feats)
        if bool(rejected[0]):
            return False, None, None, reasons[0], ver

        if entry.model_type == "sklearn_joblib":
            probs = model_obj.predict_proba(x_raw)[0]
        else:
            with torch.no_grad():
                xb = (
                    torch.from_numpy(x_raw.reshape(1, 3, 32, 32)) - CIFAR_MEAN
                ) / CIFAR_STD
                probs = (
                    torch.softmax(model_obj(xb.to(self.device)), dim=1).cpu().numpy()[0]
                )

        cls_idx = int(np.argmax(probs))
        conf = float(probs[cls_idx])
        return True, CLASS_NAMES[cls_idx], round(conf, 4), reasons[0], ver

    def save(self) -> None:
        self.registry_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "active_version": self.active_version,
            "versions": {k: v.model_dump() for k, v in self.versions.items()},
        }
        self.registry_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
