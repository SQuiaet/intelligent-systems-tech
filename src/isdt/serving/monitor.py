from __future__ import annotations

import argparse
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


class ExternalServiceMonitor:
    """Отдельный процесс мониторинга состояния и метрик HTTP-сервиса FastAPI."""

    def __init__(self, base_url: str, log_path: Path, plot_path: Path) -> None:
        self.base_url = base_url.rstrip("/")
        self.log_path = log_path
        self.plot_path = plot_path
        self.snapshots: list[dict[str, Any]] = []
        self.log_lines: list[str] = [
            f"===== ЛАБ 6. ОТДЕЛЬНЫЙ ПРОЦЕСС МОНИТОРИНГА ({self.base_url}) =====",
        ]

    def run_loop(
        self, interval_sec: float = 0.25, max_duration_sec: float = 12.0
    ) -> None:
        t_start = time.perf_counter()
        with httpx.Client(base_url=self.base_url, timeout=2.0) as client:
            while (time.perf_counter() - t_start) < max_duration_sec:
                ts = datetime.now(timezone.utc).strftime("%H:%M:%S.%f")[:-3]
                try:
                    h_resp = client.get("/health")
                    m_resp = client.get("/metrics")
                    health_ok = h_resp.status_code == 200
                    m_data = m_resp.json() if m_resp.status_code == 200 else {}
                except httpx.RequestError:
                    # Сервер ещё не поднялся или уже штатно остановлен после теста
                    if self.snapshots:
                        break
                    time.sleep(0.1)
                    continue

                snap = {
                    "tick": len(self.snapshots) + 1,
                    "timestamp": ts,
                    "healthy": health_ok,
                    "active_version": m_data.get("active_version", "unknown"),
                    "total_requests": m_data.get("total_requests", 0),
                    "rejected_ood": m_data.get("rejected_ood", 0),
                    "errors_4xx_5xx": m_data.get("errors_4xx_5xx", 0),
                    "mean_latency_ms": m_data.get("mean_latency_ms", 0.0),
                    "p95_latency_ms": m_data.get("p95_latency_ms", 0.0),
                }
                self.snapshots.append(snap)
                self.log_lines.append(
                    f"[{ts}] TICK={snap['tick']:02d} | HEALTH={'OK' if health_ok else 'FAIL'} "
                    f"| VERSION={snap['active_version']} | TOTAL={snap['total_requests']} "
                    f"| OOD_REJECT={snap['rejected_ood']} | ERR={snap['errors_4xx_5xx']} "
                    f"| MEAN_LAT={snap['mean_latency_ms']}ms | P95_LAT={snap['p95_latency_ms']}ms"
                )
                time.sleep(interval_sec)

        self.save_artifacts()

    def save_artifacts(self) -> None:
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.log_path.write_text("\n".join(self.log_lines) + "\n", encoding="utf-8")
        if not self.snapshots:
            return

        ticks = [s["tick"] for s in self.snapshots]
        totals = [s["total_requests"] for s in self.snapshots]
        oods = [s["rejected_ood"] for s in self.snapshots]
        mean_lat = [s["mean_latency_ms"] for s in self.snapshots]
        p95_lat = [s["p95_latency_ms"] for s in self.snapshots]
        versions = [s["active_version"] for s in self.snapshots]

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8))
        ax1.plot(
            ticks, totals, "o-", color="#4C72B0", label="Всего запросов (/predict)"
        )
        ax1.plot(ticks, oods, "s--", color="#C44E52", label="Отклонено OOD-валидатором")
        ax1.set_title("Поток запросов (внешний процесс мониторинга)")
        ax1.set_xlabel("Тик опроса /metrics (каждые 0.25 с)")
        ax1.set_ylabel("Количество запросов")
        ax1.legend()

        # Отмечаем вертикальными линиями моменты смены активной версии на лету
        for idx in range(1, len(versions)):
            if versions[idx] != versions[idx - 1]:
                ax1.axvline(ticks[idx], color="#8172B2", linestyle=":", linewidth=1.5)
                ax2.axvline(ticks[idx], color="#8172B2", linestyle=":", linewidth=1.5)

        ax2.plot(ticks, mean_lat, "o-", color="#55A868", label="Mean latency (мс)")
        ax2.plot(ticks, p95_lat, "^--", color="#DD8452", label="P95 latency (мс)")
        ax2.set_title("Задержка ответа под нагрузкой и при переключении")
        ax2.set_xlabel("Тик опроса /metrics")
        ax2.set_ylabel("Задержка, мс")
        ax2.legend()

        plt.tight_layout()
        plt.savefig(self.plot_path, dpi=150)
        plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Отдельный процесс мониторинга FastAPI-сервиса"
    )
    parser.add_argument("--url", type=str, default="http://127.0.0.1:18086")
    parser.add_argument("--log", type=Path, default=Path("reports/LAB6/monitor.log"))
    parser.add_argument(
        "--plot", type=Path, default=Path("reports/LAB6/monitoring_dashboard.png")
    )
    parser.add_argument("--interval", type=float, default=0.25)
    parser.add_argument("--duration", type=float, default=12.0)
    args = parser.parse_args()

    monitor = ExternalServiceMonitor(
        base_url=args.url, log_path=args.log, plot_path=args.plot
    )
    monitor.run_loop(interval_sec=args.interval, max_duration_sec=args.duration)


if __name__ == "__main__":
    main()
