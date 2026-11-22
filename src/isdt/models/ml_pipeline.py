from __future__ import annotations

import time
import tracemalloc
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA, IncrementalPCA
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import accuracy_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from isdt.data.cifar10 import iter_cifar10_train_chunks


def train_dummy_baseline(
    x_train: np.ndarray, y_train: np.ndarray, seed: int = 42
) -> DummyClassifier:
    """Наивный ориентир (most_frequent)."""
    dummy = DummyClassifier(strategy="most_frequent", random_state=seed)
    dummy.fit(x_train, y_train)
    return dummy


def tune_and_train_full(
    x_train: np.ndarray,
    y_train_noisy: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    n_components: int,
    alpha_grid: list[float],
    seed: int = 42,
) -> tuple[Pipeline, float, float, float, float]:
    """Подбирает alpha на val и обучает конвейер StandardScaler -> PCA -> SGDClassifier в полном режиме."""
    best_alpha = alpha_grid[0]
    best_val_acc = -1.0

    # 1. Предобработка обучается строго на train (без утечки val/test)
    scaler_tune = StandardScaler()
    x_tr_scaled = scaler_tune.fit_transform(x_train)
    x_val_scaled = scaler_tune.transform(x_val)

    pca_tune = PCA(n_components=n_components, random_state=seed)
    x_tr_pca = pca_tune.fit_transform(x_tr_scaled)
    x_val_pca = pca_tune.transform(x_val_scaled)

    for alpha in alpha_grid:
        clf = SGDClassifier(
            loss="log_loss",
            alpha=alpha,
            max_iter=30,
            tol=1e-3,
            random_state=seed,
        )
        clf.fit(x_tr_pca, y_train_noisy)
        val_acc = float(accuracy_score(y_val, clf.predict(x_val_pca)))
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_alpha = alpha

    # 2. Финальный замер памяти и времени обучения на полном датасете с лучшим alpha
    tracemalloc.start()
    t0 = time.perf_counter()

    pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("pca", PCA(n_components=n_components, random_state=seed)),
            (
                "clf",
                SGDClassifier(
                    loss="log_loss",
                    alpha=best_alpha,
                    max_iter=30,
                    tol=1e-3,
                    random_state=seed,
                ),
            ),
        ]
    )
    pipe.fit(x_train, y_train_noisy)

    train_time_sec = time.perf_counter() - t0
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    peak_mb = peak_bytes / (1024 * 1024)

    return pipe, best_alpha, best_val_acc, train_time_sec, peak_mb


def train_chunks_pipeline(
    batches_dir: Path,
    chunk_size: int,
    val_ratio: float,
    noise_rate: float,
    n_components: int,
    alpha: float,
    max_epochs: int,
    seed: int = 42,
) -> tuple[Pipeline, float, float]:
    """Обучает конвейер потоково по чанкам с диска (partial_fit для Scaler, IncrementalPCA, SGD)."""
    tracemalloc.start()
    t0 = time.perf_counter()

    scaler = StandardScaler()
    ipca = IncrementalPCA(n_components=n_components, batch_size=chunk_size)
    clf = SGDClassifier(loss="log_loss", alpha=alpha, random_state=seed)
    classes = np.arange(10, dtype=np.int32)

    # Проход 1: инкрементальное накопление статистик StandardScaler
    for x_chunk, _ in iter_cifar10_train_chunks(
        batches_dir,
        chunk_size=chunk_size,
        val_ratio=val_ratio,
        noise_rate=noise_rate,
        seed=seed,
        epoch=0,
    ):
        scaler.partial_fit(x_chunk)

    # Проход 2: инкрементальное обучение IncrementalPCA
    for x_chunk, _ in iter_cifar10_train_chunks(
        batches_dir,
        chunk_size=chunk_size,
        val_ratio=val_ratio,
        noise_rate=noise_rate,
        seed=seed,
        epoch=0,
    ):
        x_scaled = scaler.transform(x_chunk)
        if len(x_scaled) >= n_components:
            ipca.partial_fit(x_scaled)

    # Проход 3: инкрементальное обучение классификатора SGD по эпохам и чанкам
    for epoch in range(max_epochs):
        for x_chunk, y_chunk in iter_cifar10_train_chunks(
            batches_dir,
            chunk_size=chunk_size,
            val_ratio=val_ratio,
            noise_rate=noise_rate,
            seed=seed,
            epoch=epoch,
        ):
            x_feat = ipca.transform(scaler.transform(x_chunk))
            clf.partial_fit(x_feat, y_chunk, classes=classes)

    train_time_sec = time.perf_counter() - t0
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    peak_mb = peak_bytes / (1024 * 1024)

    pipe = Pipeline([("scaler", scaler), ("pca", ipca), ("clf", clf)])
    return pipe, train_time_sec, peak_mb
