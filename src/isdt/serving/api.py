from __future__ import annotations

import threading
import time
from typing import Any

import numpy as np
from fastapi import FastAPI, HTTPException

from isdt.serving.registry import (
    ModelRegistry,
    PredictRequest,
    PredictResponse,
    VersionActionRequest,
)


class ServiceMetricsTracker:
    """Потокобезопасный сборщик метрик FastAPI-сервиса."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.total_requests: int = 0
        self.accepted_predictions: int = 0
        self.rejected_ood: int = 0
        self.errors_4xx_5xx: int = 0
        self.latencies_ms: list[float] = []

    def record(self, latency_ms: float, status: str) -> None:
        with self._lock:
            self.total_requests += 1
            self.latencies_ms.append(latency_ms)
            if status == "accepted":
                self.accepted_predictions += 1
            elif status == "rejected_ood":
                self.rejected_ood += 1
            else:
                self.errors_4xx_5xx += 1

    def snapshot(self, active_version: str) -> dict[str, Any]:
        with self._lock:
            lats = (
                np.asarray(self.latencies_ms, dtype=np.float64)
                if self.latencies_ms
                else np.array([0.0])
            )
            return {
                "active_version": active_version,
                "total_requests": self.total_requests,
                "accepted_predictions": self.accepted_predictions,
                "rejected_ood": self.rejected_ood,
                "errors_4xx_5xx": self.errors_4xx_5xx,
                "mean_latency_ms": round(float(lats.mean()), 3),
                "p95_latency_ms": round(float(np.percentile(lats, 95)), 3),
            }


def create_app(registry: ModelRegistry) -> FastAPI:
    app = FastAPI(
        title="ISDT CIFAR-10 Noise-Robust Model Service",
        version="1.0.0",
        description="Сервис инференса с OOD-валидатором и бесшовным переключением версий (Вариант 15, P2)",
    )
    tracker = ServiceMetricsTracker()
    app.state.registry = registry
    app.state.tracker = tracker

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "active_version": registry.active_version,
            "validator_threshold": round(registry.validator.threshold_, 4),
            "versions_count": len(registry.versions),
        }

    @app.post("/predict", response_model=PredictResponse)
    def predict(req: PredictRequest) -> PredictResponse:
        t0 = time.perf_counter()
        accepted, pred_cls, conf, reason, ver = registry.infer(req.pixels)
        lat_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        status_str = "accepted" if accepted else "rejected_ood"
        tracker.record(lat_ms, status_str)
        return PredictResponse(
            request_id=req.request_id,
            status=status_str,
            predicted_class=pred_cls,
            confidence=conf,
            reason=reason,
            model_version=ver,
            latency_ms=lat_ms,
        )

    @app.get("/metrics")
    def metrics() -> dict[str, Any]:
        return tracker.snapshot(registry.active_version)

    @app.get("/models")
    def models() -> dict[str, Any]:
        return {
            "active_version": registry.active_version,
            "versions": {k: v.model_dump() for k, v in registry.versions.items()},
        }

    @app.post("/promote")
    def promote(req: VersionActionRequest) -> dict[str, Any]:
        try:
            entry = registry.promote(req.version, req.reason)
            return {
                "status": "promoted",
                "active_version": registry.active_version,
                "entry": entry.model_dump(),
            }
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/rollback")
    def rollback(req: VersionActionRequest) -> dict[str, Any]:
        try:
            entry = registry.rollback(req.version, req.reason)
            return {
                "status": "rolled_back",
                "active_version": registry.active_version,
                "entry": entry.model_dump(),
            }
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    return app
