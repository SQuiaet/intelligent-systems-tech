from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

try:
    from evidently import Report
    from evidently.presets import DataDriftPreset
except ImportError:  # совместимость со старыми версиями evidently (< 0.7)
    from evidently.metric_preset import DataDriftPreset  # type: ignore[no-redef]
    from evidently.report import Report  # type: ignore[no-redef]

from isdt.utils.drift import compute_ks, compute_psi

MONITORED_FEATURES = [
    "r_mean",
    "g_mean",
    "b_mean",
    "brightness",
    "contrast",
    "saturation",
]


def compute_csi(
    expected_classes: np.ndarray, actual_classes: np.ndarray, num_classes: int = 10
) -> float:
    """Characteristic Stability Index (CSI) для распределения предсказанных классов."""
    exp_counts = np.bincount(expected_classes.astype(int), minlength=num_classes)
    act_counts = np.bincount(actual_classes.astype(int), minlength=num_classes)
    exp_pct = np.clip(exp_counts / max(len(expected_classes), 1), 1e-4, 1.0)
    act_pct = np.clip(act_counts / max(len(actual_classes), 1), 1e-4, 1.0)
    return float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))


class StreamDriftWatcher:
    """Оконный наблюдатель за дрейфом входов (PSI/KS) и предсказаний (CSI) с отчётами evidently."""

    def __init__(
        self,
        ref_df: pd.DataFrame,
        ref_preds: np.ndarray,
        window_size: int = 200,
        step_size: int = 100,
        psi_threshold: float = 0.15,
        ks_threshold: float = 0.15,
        csi_threshold: float = 0.15,
    ) -> None:
        self.ref_df = ref_df.copy()
        self.ref_preds = ref_preds.copy()
        self.window_size = window_size
        self.step_size = step_size
        self.psi_threshold = psi_threshold
        self.ks_threshold = ks_threshold
        self.csi_threshold = csi_threshold

    def evaluate_stream(
        self,
        scenario_name: str,
        stream_df: pd.DataFrame,
        stream_preds: np.ndarray,
        drift_start_idx: int | None = None,
    ) -> tuple[list[dict[str, Any]], int | None, int | None]:
        """Прогоняет поток скользящими окнами и возвращает метрики окон, окно срабатывания и задержку."""
        n = len(stream_df)
        window_rows: list[dict[str, Any]] = []
        first_alert_win: int | None = None
        detection_lag_samples: int | None = None

        win_idx = 0
        for start in range(0, n - self.window_size + 1, self.step_size):
            end = start + self.window_size
            w_df = stream_df.iloc[start:end]
            w_preds = stream_preds[start:end]

            psi_vals = {
                f: compute_psi(self.ref_df[f].to_numpy(), w_df[f].to_numpy())
                for f in MONITORED_FEATURES
            }
            ks_vals = {
                f: compute_ks(self.ref_df[f].to_numpy(), w_df[f].to_numpy())
                for f in MONITORED_FEATURES
            }
            max_psi = max(psi_vals.values())
            max_ks = max(ks_vals.values())
            csi_pred = compute_csi(self.ref_preds, w_preds)

            alert = bool(
                (max_psi > self.psi_threshold)
                or (max_ks > self.ks_threshold)
                or (csi_pred > self.csi_threshold)
            )
            if alert and first_alert_win is None:
                if drift_start_idx is None or end > drift_start_idx:
                    first_alert_win = win_idx
                    if drift_start_idx is not None:
                        detection_lag_samples = max(0, end - drift_start_idx)

            window_rows.append(
                {
                    "scenario": scenario_name,
                    "window_id": win_idx,
                    "start_idx": start,
                    "end_idx": end,
                    "max_psi": round(max_psi, 4),
                    "max_ks": round(max_ks, 4),
                    "brightness_psi": round(psi_vals["brightness"], 4),
                    "brightness_ks": round(ks_vals["brightness"], 4),
                    "pred_csi": round(csi_pred, 4),
                    "alert": alert,
                }
            )
            win_idx += 1

        return window_rows, first_alert_win, detection_lag_samples

    def save_evidently_html(self, current_df: pd.DataFrame, html_path: Path) -> None:
        """Формирует интерактивный HTML-отчёт evidently для эталона и текущего окна."""
        cols = MONITORED_FEATURES + ["pred_class"]
        report = Report([DataDriftPreset()])
        snapshot = report.run(
            reference_data=self.ref_df[cols], current_data=current_df[cols]
        )
        html_path.parent.mkdir(parents=True, exist_ok=True)
        snapshot.save_html(str(html_path))
