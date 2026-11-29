from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from fastapi.testclient import TestClient


class ServiceMonitor:
    """Отдельный сервис мониторинга состояния и метрик API с текстовым и графическим логированием."""

    def __init__(self, log_path: Path, plot_path: Path) -> None:
        self.log_path = log_path
        self.plot_path = plot_path
        self.snapshots: list[dict[str, Any]] = []
        self.log_lines: list[str] = [
            "===== ЛАБ 6. ЛОГ СЕРВИСА МОНИТОРИНГА FASTAPI =====",
        ]

    def poll(self, client: TestClient, step_label: str) -> dict[str, Any]:
        ts = datetime.now(UTC).strftime("%H:%M:%S.%f")[:-3]
        h_resp = client.get("/health")
        m_resp = client.get("/metrics")
        health_ok = h_resp.status_code == 200
        m_data = m_resp.json() if m_resp.status_code == 200 else {}

        snap = {
            "step": len(self.snapshots) + 1,
            "label": step_label,
            "timestamp": ts,
            "healthy": health_ok,
            "active_version": m_data.get("active_version", "unknown"),
            "total_requests": m_data.get("total_requests", 0),
            "rejected_ood": m_data.get("rejected_ood", 0),
            "mean_latency_ms": m_data.get("mean_latency_ms", 0.0),
            "p95_latency_ms": m_data.get("p95_latency_ms", 0.0),
        }
        self.snapshots.append(snap)
        self.log_lines.append(
            f"[{ts}] STEP={snap['step']} ({step_label}) | HEALTH={'OK' if health_ok else 'FAIL'} "
            f"| VERSION={snap['active_version']} | TOTAL={snap['total_requests']} "
            f"| OOD_REJECT={snap['rejected_ood']} | MEAN_LAT={snap['mean_latency_ms']}ms "
            f"| P95_LAT={snap['p95_latency_ms']}ms"
        )
        return snap

    def save_artifacts(self) -> None:
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.log_path.write_text("\n".join(self.log_lines) + "\n", encoding="utf-8")

        steps = [s["step"] for s in self.snapshots]
        totals = [s["total_requests"] for s in self.snapshots]
        oods = [s["rejected_ood"] for s in self.snapshots]
        mean_lat = [s["mean_latency_ms"] for s in self.snapshots]
        p95_lat = [s["p95_latency_ms"] for s in self.snapshots]

        _fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
        ax1.plot(
            steps, totals, "o-", color="#4C72B0", label="Всего запросов (/predict)"
        )
        ax1.plot(steps, oods, "s--", color="#C44E52", label="Отклонено OOD-валидатором")
        ax1.set_title("Поток запросов и отказов валидатора")
        ax1.set_xlabel("Тик мониторинга")
        ax1.set_ylabel("Количество запросов")
        ax1.legend()

        ax2.plot(steps, mean_lat, "o-", color="#55A868", label="Mean latency (мс)")
        ax2.plot(steps, p95_lat, "^--", color="#DD8452", label="P95 latency (мс)")
        ax2.set_title("Задержка ответа сервиса (мс)")
        ax2.set_xlabel("Тик мониторинга")
        ax2.set_ylabel("Задержка, мс")
        ax2.legend()

        plt.tight_layout()
        plt.savefig(self.plot_path, dpi=150)
        plt.close()
