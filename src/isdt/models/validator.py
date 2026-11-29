from __future__ import annotations

from pathlib import Path

import numpy as np


class InputDataValidator:
    """Валидатор входных данных (OOD-детектор) с поддержкой полного и чанкового режимов."""

    def __init__(self, quantile: float = 0.96) -> None:
        self.quantile = quantile
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None
        self.inv_cov_: np.ndarray | None = None
        self.threshold_: float = 0.0
        self.n_samples_: int = 0
        self._sum: np.ndarray | None = None
        self._sum_sq: np.ndarray | None = None
        self._outer_sum: np.ndarray | None = None

    def fit_full(self, features: np.ndarray) -> InputDataValidator:
        self.n_samples_ = len(features)
        self.mean_ = features.mean(axis=0)
        self.std_ = np.maximum(features.std(axis=0), 1e-6)
        z = (features - self.mean_) / self.std_
        cov = np.cov(z, rowvar=False) + np.eye(z.shape[1]) * 1e-3
        self.inv_cov_ = np.linalg.inv(cov)
        scores = self.score_features(features)
        self.threshold_ = float(np.quantile(scores, self.quantile))
        return self

    def partial_fit(self, features_chunk: np.ndarray) -> InputDataValidator:
        n_b, d = features_chunk.shape
        if self._sum is None:
            self._sum = np.zeros(d, dtype=np.float64)
            self._sum_sq = np.zeros(d, dtype=np.float64)
            self._outer_sum = np.zeros((d, d), dtype=np.float64)
        self.n_samples_ += n_b
        f64 = features_chunk.astype(np.float64)
        self._sum += f64.sum(axis=0)
        self._sum_sq += (f64**2).sum(axis=0)
        self._outer_sum += f64.T @ f64
        return self

    def finalize_chunks(self, calibration_chunk: np.ndarray) -> InputDataValidator:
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
        self.threshold_ = float(np.quantile(scores, self.quantile))
        return self

    def score_features(self, features: np.ndarray) -> np.ndarray:
        assert (
            self.mean_ is not None
            and self.std_ is not None
            and self.inv_cov_ is not None
        )
        z = (features - self.mean_) / self.std_
        return np.einsum("ij,jk,ik->i", z, self.inv_cov_, z)

    def predict_batch(
        self, x_raw: np.ndarray, features: np.ndarray
    ) -> tuple[np.ndarray, list[str]]:
        n = len(x_raw)
        rejected = np.zeros(n, dtype=bool)
        reasons: list[str] = []
        scores = self.score_features(features)

        for i in range(n):
            row = x_raw[i]
            if not np.isfinite(row).all():
                rejected[i] = True
                reasons.append("REJECT: NaN/Inf в пикселях")
            elif row.min() < -1e-4 or row.max() > 1.0 + 1e-4:
                rejected[i] = True
                reasons.append(
                    f"REJECT: выход за [0, 1] (min={row.min():.2f}, max={row.max():.2f})"
                )
            elif float(row.std()) < 1e-3:
                rejected[i] = True
                reasons.append("REJECT: вырожденный/пустой кадр (std < 0.001)")
            elif scores[i] > self.threshold_:
                rejected[i] = True
                reasons.append(
                    f"REJECT: OOD score={scores[i]:.2f} > threshold={self.threshold_:.2f}"
                )
            else:
                reasons.append(
                    f"ACCEPT: score={scores[i]:.2f} <= threshold={self.threshold_:.2f}"
                )
        return rejected, reasons

    def save(self, path: Path) -> None:
        assert (
            self.mean_ is not None
            and self.std_ is not None
            and self.inv_cov_ is not None
        )
        np.savez(
            path,
            mean=self.mean_,
            std=self.std_,
            inv_cov=self.inv_cov_,
            threshold=np.array([self.threshold_], dtype=np.float64),
            n_samples=np.array([self.n_samples_], dtype=np.int64),
        )

    @classmethod
    def load(cls, path: Path) -> InputDataValidator:
        data = np.load(path)
        obj = cls()
        obj.mean_ = data["mean"]
        obj.std_ = data["std"]
        obj.inv_cov_ = data["inv_cov"]
        obj.threshold_ = float(data["threshold"][0])
        obj.n_samples_ = int(data["n_samples"][0])
        return obj
