from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, f1_score


def compute_sha256(file_path: Path) -> str:
    """Вычисляет SHA-256 хеш файла блоками."""
    sha = hashlib.sha256()
    with open(file_path, "rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            sha.update(block)
    return sha.hexdigest()


def bootstrap_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_bootstrap: int = 300,
    seed: int = 42,
) -> dict[str, tuple[float, float, float]]:
    """Считает точечные оценки и 95% доверительные интервалы (бутстрэп) для accuracy и macro-F1."""
    rng = np.random.default_rng(seed)
    n = len(y_true)

    acc_point = float(accuracy_score(y_true, y_pred))
    f1_point = float(f1_score(y_true, y_pred, average="macro"))

    acc_samples = np.empty(n_bootstrap, dtype=np.float64)
    f1_samples = np.empty(n_bootstrap, dtype=np.float64)

    for i in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        acc_samples[i] = accuracy_score(y_true[idx], y_pred[idx])
        f1_samples[i] = f1_score(y_true[idx], y_pred[idx], average="macro")

    acc_ci = (
        float(np.percentile(acc_samples, 2.5)),
        float(np.percentile(acc_samples, 97.5)),
    )
    f1_ci = (
        float(np.percentile(f1_samples, 2.5)),
        float(np.percentile(f1_samples, 97.5)),
    )

    return {
        "accuracy": (acc_point, acc_ci[0], acc_ci[1]),
        "macro_f1": (f1_point, f1_ci[0], f1_ci[1]),
    }
