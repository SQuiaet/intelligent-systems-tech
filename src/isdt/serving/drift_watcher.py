from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

try:
    from evidently import Report
    from evidently.presets import DataDriftPreset
except ImportError:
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


def _extract_evidently_window_drift(
    ref_win: pd.DataFrame, cur_win: pd.DataFrame
) -> tuple[bool, float, int]:
    """Запускает Evidently DataDriftPreset на одном окне и извлекает долю и число дрейфующих признаков."""
    report = Report([DataDriftPreset(threshold=0.01)])
    snapshot = report.run(reference_data=ref_win, current_data=cur_win)
    payload = json.loads(snapshot.json())
    drifted_cols = 0
    total_cols = len(ref_win.columns)
    for m in payload.get("metrics", []):
        res = m.get("value", {}) if "value" in m else m.get("result", {})
        if isinstance(res, dict):
            if "number_of_drifted_columns" in res:
                drifted_cols = int(res["number_of_drifted_columns"])
                total_cols = max(int(res.get("number_of_columns", total_cols)), 1)
                break
            if "count" in res and "share" in res:
                drifted_cols = int(res["count"])
                return (
                    bool(res["share"] >= 0.3),
                    round(float(res["share"]), 4),
                    drifted_cols,
                )
    share = round(drifted_cols / max(total_cols, 1), 4)
    return bool(share >= 0.3), share, drifted_cols


class StreamDriftWatcher:
    """Оконный наблюдатель за дрейфом входов и предсказаний с расчётом метрик Evidently на каждом окне."""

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
        """Прогоняет поток скользящими окнами, вызывая Evidently и PSI/KS/CSI на каждом окне."""
        n = len(stream_df)
        window_rows: list[dict[str, Any]] = []
        first_alert_win: int | None = None
        detection_lag_samples: int | None = None
        ev_cols = MONITORED_FEATURES + ["pred_class"]

        ref_ev = self.ref_df.copy()
        if "pred_class" not in ref_ev.columns:
            ref_ev["pred_class"] = self.ref_preds

        for win_idx, start in enumerate(
            range(0, n - self.window_size + 1, self.step_size)
        ):
            end = start + self.window_size
            w_df = stream_df.iloc[start:end].copy()
            w_preds = stream_preds[start:end]
            if "pred_class" not in w_df.columns:
                w_df["pred_class"] = w_preds

            # 1. Оконный анализ через Evidently DataDriftPreset
            ev_drifted, ev_share, ev_n_cols = _extract_evidently_window_drift(
                ref_ev[ev_cols], w_df[ev_cols]
            )

            # 2. Профильные показатели P2: PSI/KS по статистикам пикселей и CSI по предсказаниям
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
                ev_drifted
                or (max_psi > self.psi_threshold)
                or (max_ks > self.ks_threshold)
                or (csi_pred > self.csi_threshold)
            )
            if (
                alert
                and first_alert_win is None
                and (drift_start_idx is None or end > drift_start_idx)
            ):
                first_alert_win = win_idx
                if drift_start_idx is not None:
                    detection_lag_samples = max(0, end - drift_start_idx)

            window_rows.append(
                {
                    "scenario": scenario_name,
                    "window_id": win_idx,
                    "start_idx": start,
                    "end_idx": end,
                    "evidently_drift_share": ev_share,
                    "evidently_drifted_cols": ev_n_cols,
                    "max_psi": round(max_psi, 4),
                    "max_ks": round(max_ks, 4),
                    "pred_csi": round(csi_pred, 4),
                    "alert": alert,
                }
            )

        return window_rows, first_alert_win, detection_lag_samples

    def save_evidently_html(self, current_df: pd.DataFrame, html_path: Path) -> None:
        """Сохраняет визуальный HTML-отчёт Evidently по последнему окну."""
        cols = MONITORED_FEATURES + ["pred_class"]
        report = Report([DataDriftPreset(threshold=0.01)])
        snapshot = report.run(
            reference_data=self.ref_df[cols], current_data=current_df[cols]
        )
        html_path.parent.mkdir(parents=True, exist_ok=True)
        snapshot.save_html(str(html_path))
