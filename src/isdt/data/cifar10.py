from __future__ import annotations

import pickle
from collections.abc import Iterator
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split


def inject_label_noise(
    y: np.ndarray, noise_rate: float, n_classes: int = 10, seed: int = 42
) -> np.ndarray:
    """Вносит симметричный шум меток заданной доли (0.10 - 0.40) только в переданный массив."""
    if noise_rate <= 0.0:
        return y.copy()
    rng = np.random.default_rng(seed)
    y_noisy = y.copy()
    n_samples = len(y)
    n_noisy = round(n_samples * noise_rate)
    noisy_indices = rng.choice(n_samples, size=n_noisy, replace=False)

    for idx in noisy_indices:
        old_label = int(y_noisy[idx])
        candidates = [c for c in range(n_classes) if c != old_label]
        y_noisy[idx] = rng.choice(candidates)
    return y_noisy


def load_full_cifar10(
    batches_dir: Path, val_ratio: float = 0.2, seed: int = 42
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Загружает весь CIFAR-10 в память (плоские векторы 3072 в) и делит train на train/val."""
    xs, ys = [], []
    for i in range(1, 6):
        with open(batches_dir / f"data_batch_{i}", "rb") as f:
            batch = pickle.load(f, encoding="bytes")
        xs.append(batch[b"data"])
        ys.extend(batch[b"labels"])

    x_all = np.vstack(xs).astype(np.float32) / 255.0
    y_all = np.array(ys, dtype=np.int32)

    x_train, x_val, y_train, y_val = train_test_split(
        x_all, y_all, test_size=val_ratio, random_state=seed, stratify=y_all
    )

    with open(batches_dir / "test_batch", "rb") as f:
        test_batch = pickle.load(f, encoding="bytes")
    x_test = test_batch[b"data"].astype(np.float32) / 255.0
    y_test = np.array(test_batch[b"labels"], dtype=np.int32)

    return x_train, y_train, x_val, y_val, x_test, y_test


def iter_cifar10_train_chunks(
    batches_dir: Path,
    chunk_size: int = 2000,
    val_ratio: float = 0.2,
    noise_rate: float = 0.30,
    seed: int = 42,
    epoch: int = 0,
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Потоково читает батчи CIFAR-10 с диска по чанкам без загрузки всего датасета в память.

    Из каждого файла data_batch_1..5 выделяет обучающую долю (1 - val_ratio),
    вносит детерминированный шум меток и отдаёт чанки размером chunk_size.
    """
    for batch_idx in range(1, 6):
        with open(batches_dir / f"data_batch_{batch_idx}", "rb") as f:
            batch = pickle.load(f, encoding="bytes")

        x_file = batch[b"data"].astype(np.float32) / 255.0
        y_file = np.array(batch[b"labels"], dtype=np.int32)

        # Детерминированно отделяем train-часть файла от val-части
        x_tr, _, y_tr, _ = train_test_split(
            x_file,
            y_file,
            test_size=val_ratio,
            random_state=seed + batch_idx,
            stratify=y_file,
        )
        y_tr_noisy = inject_label_noise(
            y_tr, noise_rate=noise_rate, seed=seed + batch_idx
        )

        # Перемешиваем внутри текущего файла для каждой эпохи
        rng = np.random.default_rng(seed + epoch * 100 + batch_idx)
        perm = rng.permutation(len(x_tr))
        x_tr = x_tr[perm]
        y_tr_noisy = y_tr_noisy[perm]

        for start in range(0, len(x_tr), chunk_size):
            yield (
                x_tr[start : start + chunk_size],
                y_tr_noisy[start : start + chunk_size],
            )
