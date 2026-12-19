from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field


class AlertThresholds(BaseModel):
    """Объявленные пороги системы оповещений ЛР 8 (метрики ЛР 4, ЛР 6, ЛР 7)."""

    evidently_drift_share_max: float = Field(default=0.30)
    max_psi_max: float = Field(default=0.15)
    max_ks_max: float = Field(default=0.15)
    pred_csi_max: float = Field(default=0.15)
    validator_frr_max: float = Field(default=0.08)
    ood_rejection_min: float = Field(default=0.90)
    service_p95_ms_max: float = Field(default=27.0)  # 1.5 * 17.92 мс (p95 из ЛР 6)
    service_health_min: float = Field(default=1.0)
    batch_error_rate_max: float = Field(default=0.05)


class AlertManager:
    """Менеджер алертов с подавлением повторов (<= 1 активный алерт на показатель за эпизод)."""

    def __init__(
        self, thresholds: AlertThresholds | None = None, jsonl_path: Path | None = None
    ) -> None:
        self.thresholds = thresholds or AlertThresholds()
        self.jsonl_path = jsonl_path
        self._active_incidents: dict[str, dict[str, Any]] = {}
        self.records: list[dict[str, Any]] = []
        self.suppressed_count: int = 0

    def evaluate_metric(
        self,
        metric_name: str,
        value: float,
        threshold: float,
        breached: bool,
        level: str,
        action: str,
        context: str = "",
    ) -> dict[str, Any] | None:
        ts = datetime.now(timezone.utc).isoformat(timespec="seconds")
        if breached:
            if metric_name in self._active_incidents:
                # Подавление повторов: эпизод уже открыт
                self.suppressed_count += 1
                return None
            rec = {
                "время": ts,
                "показатель": metric_name,
                "значение": round(float(value), 4),
                "порог": round(float(threshold), 4),
                "уровень": level,
                "действие": action,
                "статус": "FIRING",
                "контекст": context,
            }
            self._active_incidents[metric_name] = rec
            self.records.append(rec)
            self._flush()
            return rec

        # Если показатель вернулся в норму — закрываем активный инцидент
        if metric_name in self._active_incidents:
            del self._active_incidents[metric_name]
            res_rec = {
                "время": ts,
                "показатель": metric_name,
                "значение": round(float(value), 4),
                "порог": round(float(threshold), 4),
                "уровень": "INFO",
                "действие": "Показатель вернулся в норму; инцидент закрыт",
                "статус": "RESOLVED",
                "контекст": context,
            }
            self.records.append(res_rec)
            self._flush()
            return res_rec
        return None

    def check_drift_window(
        self, window_metrics: dict[str, Any], context: str = ""
    ) -> list[dict[str, Any]]:
        fired: list[dict[str, Any]] = []
        t = self.thresholds
        checks = [
            (
                "evidently_drift_share",
                float(window_metrics["evidently_drift_share"]),
                t.evidently_drift_share_max,
                float(window_metrics["evidently_drift_share"])
                >= t.evidently_drift_share_max,
                "CRITICAL",
                "Зафиксирован дрейф признаков (Evidently); подготовить переобучение или откат",
            ),
            (
                "max_psi",
                float(window_metrics["max_psi"]),
                t.max_psi_max,
                float(window_metrics["max_psi"]) > t.max_psi_max,
                "WARNING",
                "Превышен порог PSI статистик пикселей (профиль P2); усилить OOD-фильтрацию",
            ),
            (
                "pred_csi",
                float(window_metrics["pred_csi"]),
                t.pred_csi_max,
                float(window_metrics["pred_csi"]) > t.pred_csi_max,
                "WARNING",
                "Сдвиг распределения предсказанных классов (CSI); проверить баланс классов",
            ),
        ]
        for m_name, val, thr, is_bad, lvl, act in checks:
            r = self.evaluate_metric(
                m_name, val, thr, is_bad, lvl, act, context=context
            )
            if r is not None:
                fired.append(r)
        return fired

    def check_validator_quality(
        self, frr: float, ood_rejection_rate: float, context: str = ""
    ) -> list[dict[str, Any]]:
        fired: list[dict[str, Any]] = []
        t = self.thresholds
        r1 = self.evaluate_metric(
            "validator_in_domain_frr",
            frr,
            t.validator_frr_max,
            frr > t.validator_frr_max,
            "WARNING",
            "Рост ложных отказов валидатора на своих данных; перекалибровать порог Махаланобиса",
            context=context,
        )
        if r1:
            fired.append(r1)
        r2 = self.evaluate_metric(
            "validator_ood_rejection_rate",
            ood_rejection_rate,
            t.ood_rejection_min,
            ood_rejection_rate < t.ood_rejection_min,
            "CRITICAL",
            "Падение полноты отказа OOD ниже 0.90; заблокировать приём без переобучения",
            context=context,
        )
        if r2:
            fired.append(r2)
        return fired

    def check_service_health(
        self, healthy: bool, p95_ms: float, context: str = ""
    ) -> list[dict[str, Any]]:
        fired: list[dict[str, Any]] = []
        t = self.thresholds
        h_val = 1.0 if healthy else 0.0
        r1 = self.evaluate_metric(
            "service_health_status",
            h_val,
            t.service_health_min,
            not healthy,
            "CRITICAL",
            "Сервис недоступен (kill/crash); выполнить перезапуск из чекпоинта и smoke-проверку",
            context=context,
        )
        if r1:
            fired.append(r1)
        if healthy:
            r2 = self.evaluate_metric(
                "service_p95_latency_ms",
                p95_ms,
                t.service_p95_ms_max,
                p95_ms > t.service_p95_ms_max,
                "WARNING",
                "Превышен порог p95 задержки (1.5x от ЛР 6); масштабировать пул исполнителей",
                context=context,
            )
            if r2:
                fired.append(r2)
        return fired

    def active_alerts_count(self) -> int:
        return len(self._active_incidents)

    def _flush(self) -> None:
        if self.jsonl_path is not None:
            self.jsonl_path.parent.mkdir(parents=True, exist_ok=True)
            lines = [json.dumps(r, ensure_ascii=False) for r in self.records]
            self.jsonl_path.write_text(
                "\n".join(lines) + ("\n" if lines else ""), encoding="utf-8"
            )
