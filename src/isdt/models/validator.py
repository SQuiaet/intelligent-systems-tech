from __future__ import annotations

from pathlib import Path

import numpy as np


class InputDataValidator:
    """Модель-валидатор на базе numpy (диапазоны, средние, ковариация и порог достоверности)."""

    def __init__(self, quantile: float = 0.96, min_confidence: float = 0.25) -> None:
        self.quantile = quantile
        self.min_confidence = min_confidence
        self.min_bounds_: np.ndarray | None = None
        self.max_bounds_: np.ndarray | None = None
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None
        self.inv_cov_: np.ndarray | None = None
        self.distance_threshold_: float = 0.0
        self.n_samples_: int = 0
        self._sum: np.ndarray | None = None
        self._sum_sq: np.ndarray | None = None
        self._outer_sum: np.ndarray | None = None

    def fit_full(self, features: np.ndarray) -> InputDataValidator:
        """Оценка статистик обучающего распределения на полном датасете."""
        self.n_samples_ = len(features)
        self.min_bounds_ = features.min(axis=0)
        self.max_bounds_ = features.max(axis=0)
        self.mean_ = features.mean(axis=0)
        self.std_ = np.maximum(features.std(axis=0), 1e-6)
        z = (features - self.mean_) / self.std_
        cov = np.cov(z, rowvar=False) + np.eye(z.shape[1]) * 1e-3
        self.inv_cov_ = np.linalg.inv(cov)
        scores = self.score_features(features)
        self.distance_threshold_ = float(np.quantile(scores, self.quantile))
        self.min_confidence = float(np.quantile(features[:, 10], 0.005))
        return self

    def partial_fit(self, features_chunk: np.ndarray) -> InputDataValidator:
        """Инкрементальное накопление статистик по чанкам без хранения всего датасета в RAM."""
        n_b, d = features_chunk.shape
        if self._sum is None:
            self._sum = np.zeros(d, dtype=np.float64)
            self._sum_sq = np.zeros(d, dtype=np.float64)
            self._outer_sum = np.zeros((d, d), dtype=np.float64)
            self.min_bounds_ = features_chunk.min(axis=0).copy()
            self.max_bounds_ = features_chunk.max(axis=0).copy()
        else:
            assert self.min_bounds_ is not None and self.max_bounds_ is not None
            self.min_bounds_ = np.minimum(self.min_bounds_, features_chunk.min(axis=0))
            self.max_bounds_ = np.maximum(self.max_bounds_, features_chunk.max(axis=0))

        self.n_samples_ += n_b
        f64 = features_chunk.astype(np.float64)
        self._sum += f64.sum(axis=0)
        self._sum_sq += (f64**2).sum(axis=0)
        self._outer_sum += f64.T @ f64
        return self

    def finalize_chunks(self, calibration_chunk: np.ndarray) -> InputDataValidator:
        """Финализирует средние, ковариацию и порог расстояния после прохода по чанкам."""
        assert (
            self._sum is not None
            and self._sum_sq is not None
            and self._outer_sum is not None
        )
        n = float(self.n_samples_)
        self.mean_ = (self._sum / n).astype(np.float32)
        var = np.maximum((self._sum_sq / n) - (self._sum / n) ** 2, 1e-12)
        self.std_ = np.sqrt(var).astype(np.float32)

        exx = self._outer_sum / n
        mu = self._sum / n
        raw_cov = exx - np.outer(mu, mu)
        scale = np.outer(self.std_, self.std_)
        z_cov = (raw_cov / scale) + np.eye(len(mu)) * 1e-3
        self.inv_cov_ = np.linalg.inv(z_cov).astype(np.float32)

        scores = self.score_features(calibration_chunk)
        self.distance_threshold_ = float(np.quantile(scores, self.quantile))
        self.min_confidence = float(np.quantile(calibration_chunk[:, 10], 0.005))
        return self

    def score_features(self, features: np.ndarray) -> np.ndarray:
        """Квадрат расстояния Махаланобиса до центра обучающего распределения."""
        assert (
            self.mean_ is not None
            and self.std_ is not None
            and self.inv_cov_ is not None
        )
        z = (features - self.mean_) / self.std_
        return np.einsum("ij,jk,ik->i", z, self.inv_cov_, z)

    def predict_batch(
        self,
        x_raw: np.ndarray,
        features: np.ndarray,
        model_confidences: np.ndarray | None = None,
    ) -> tuple[np.ndarray, list[str]]:
        """Правило отказа: проверка диапазонов, расстояния Махаланобиса и достоверности рабочей модели."""
        assert self.min_bounds_ is not None and self.max_bounds_ is not None
        n = len(x_raw)
        rejected = np.zeros(n, dtype=bool)
        reasons: list[str] = []
        dists = self.score_features(features)
        # Если достоверность рабочей модели не передана отдельно, берём 11-й признак (cnn_max_prob)
        confs = model_confidences if model_confidences is not None else features[:, 10]

        span = np.maximum(self.max_bounds_ - self.min_bounds_, 1e-3)
        low_limit = self.min_bounds_ - 0.15 * span
        high_limit = self.max_bounds_ + 0.15 * span

        for i in range(n):
            row = x_raw[i]
            f_row = features[i]
            if not np.isfinite(row).all() or not np.isfinite(f_row).all():
                rejected[i] = True
                reasons.append("REJECT [Выброс]: нечисловые значения NaN/Inf")
            elif row.min() < -1e-4 or row.max() > 1.0 + 1e-4 or float(row.std()) < 1e-3:
                rejected[i] = True
                reasons.append(
                    f"REJECT [Выброс]: пиксели вне [0, 1] или нулевая дисперсия (std={row.std():.4f})"
                )
            elif np.any(f_row < low_limit) or np.any(f_row > high_limit):
                rejected[i] = True
                reasons.append(
                    "REJECT [Диапазон]: статистики признаков вышли за обучающие границы [min, max]"
                )
            elif dists[i] > self.distance_threshold_:
                rejected[i] = True
                reasons.append(
                    f"REJECT [Расстояние]: Mahalanobis={dists[i]:.2f} > threshold={self.distance_threshold_:.2f}"
                )
            elif float(confs[i]) < self.min_confidence:
                rejected[i] = True
                reasons.append(
                    f"REJECT [Достоверность модели]: confidence={confs[i]:.3f} < min_confidence={self.min_confidence:.2f}"
                )
            else:
                reasons.append(
                    f"ACCEPT: dist={dists[i]:.2f} <= {self.distance_threshold_:.2f}, conf={confs[i]:.3f} >= {self.min_confidence:.2f}"
                )
        return rejected, reasons

    @property
    def threshold_(self) -> float:
        return self.distance_threshold_

    def save(self, path: Path) -> None:
        assert (
            self.mean_ is not None
            and self.std_ is not None
            and self.inv_cov_ is not None
        )
        assert self.min_bounds_ is not None and self.max_bounds_ is not None
        np.savez(
            path,
            min_bounds=self.min_bounds_,
            max_bounds=self.max_bounds_,
            mean=self.mean_,
            std=self.std_,
            inv_cov=self.inv_cov_,
            threshold=np.array([self.distance_threshold_], dtype=np.float64),
            min_confidence=np.array([self.min_confidence], dtype=np.float64),
            n_samples=np.array([self.n_samples_], dtype=np.int64),
        )

    @classmethod
    def load(cls, path: Path) -> InputDataValidator:
        data = np.load(path)
        obj = cls()
        obj.min_bounds_ = (
            data["min_bounds"]
            if "min_bounds" in data
            else data["mean"] - 4 * data["std"]
        )
        obj.max_bounds_ = (
            data["max_bounds"]
            if "max_bounds" in data
            else data["mean"] + 4 * data["std"]
        )
        obj.mean_ = data["mean"]
        obj.std_ = data["std"]
        obj.inv_cov_ = data["inv_cov"]
        obj.distance_threshold_ = float(data["threshold"][0])
        obj.min_confidence = (
            float(data["min_confidence"][0]) if "min_confidence" in data else 0.25
        )
        obj.n_samples_ = int(data["n_samples"][0])
        return obj
