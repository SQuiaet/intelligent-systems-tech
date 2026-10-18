"""EDA для CIFAR-10 (Профиль P2).

Считает статистики пикселей, размеры изображений и строит сетку примеров классов.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # Для работы без GUI (сохранение в файл)
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from torchvision.datasets import CIFAR10

# Фиксируем seed для воспроизводимости
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)

RAW_DIR = Path("data/raw")
OUT_CSV = Path("reports/lab1/eda_stats.csv")
OUT_FIG = Path("reports/lab1/figures/problem_plot.png")

CLASS_NAMES = [
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
]


def main() -> None:
    print("Загрузка CIFAR-10...")
    train_ds = CIFAR10(root=str(RAW_DIR), train=True, download=False)
    test_ds = CIFAR10(root=str(RAW_DIR), train=False, download=False)

    X_train = train_ds.data
    y_train = np.array(train_ds.targets)

    n_train = len(X_train)
    n_test = len(test_ds.data)
    img_shape = X_train[0].shape

    assert all(img.shape == img_shape for img in X_train), (
        "Размеры картинок различаются!"
    )

    X_train_float = X_train.astype(np.float32) / 255.0
    mean_rgb = X_train_float.mean(axis=(0, 1, 2))
    std_rgb = X_train_float.std(axis=(0, 1, 2))

    class_counts = np.bincount(y_train, minlength=10)
    class_shares = class_counts / n_train

    # --- Сохранение в CSV ---
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    rows = []

    rows.append(
        {
            "metric": "n_train",
            "group": "total",
            "value": n_train,
            "unit": "images",
            "source": "eda.py",
        }
    )
    rows.append(
        {
            "metric": "n_test",
            "group": "total",
            "value": n_test,
            "unit": "images",
            "source": "eda.py",
        }
    )
    rows.append(
        {
            "metric": "img_height",
            "group": "total",
            "value": img_shape[0],
            "unit": "pixels",
            "source": "eda.py",
        }
    )
    rows.append(
        {
            "metric": "img_width",
            "group": "total",
            "value": img_shape[1],
            "unit": "pixels",
            "source": "eda.py",
        }
    )
    rows.append(
        {
            "metric": "img_channels",
            "group": "total",
            "value": img_shape[2],
            "unit": "channels",
            "source": "eda.py",
        }
    )

    for i, ch in enumerate(["R", "G", "B"]):
        rows.append(
            {
                "metric": "pixel_mean",
                "group": ch,
                "value": float(mean_rgb[i]),
                "unit": "0-1",
                "source": "eda.py",
            }
        )
        rows.append(
            {
                "metric": "pixel_std",
                "group": ch,
                "value": float(std_rgb[i]),
                "unit": "0-1",
                "source": "eda.py",
            }
        )

    for i, name in enumerate(CLASS_NAMES):
        rows.append(
            {
                "metric": "class_count",
                "group": name,
                "value": int(class_counts[i]),
                "unit": "images",
                "source": "eda.py",
            }
        )
        rows.append(
            {
                "metric": "class_share",
                "group": name,
                "value": float(class_shares[i]),
                "unit": "share",
                "source": "eda.py",
            }
        )

    df = pd.DataFrame(rows)
    df.to_csv(OUT_CSV, index=False)
    print(f"Сохранено: {OUT_CSV}")

    # --- Построение сетки примеров классов ---
    OUT_FIG.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(10, 5, figsize=(8, 16))
    fig.suptitle("CIFAR-10: примеры по классам", fontsize=16, y=0.92)

    for class_idx in range(10):
        idxs = np.where(y_train == class_idx)[0]
        chosen = np.random.choice(idxs, 5, replace=False)

        for j, idx in enumerate(chosen):
            ax = axes[class_idx, j]
            ax.imshow(X_train[idx])
            ax.axis("off")
            if j == 0:
                ax.set_ylabel(
                    CLASS_NAMES[class_idx],
                    fontsize=12,
                    rotation=0,
                    labelpad=40,
                    va="center",
                )

    plt.tight_layout()
    plt.subplots_adjust(top=0.88)
    plt.savefig(OUT_FIG, dpi=150)
    plt.close()
    print(f"Сохранено: {OUT_FIG}")

    print("\n=== Сводка ===")
    print(f"Train: {n_train}, Test: {n_test}")
    print(f"Размер картинки: {img_shape}")
    print(f"Средние RGB: {mean_rgb}")
    print(f"Std RGB:    {std_rgb}")
    print(
        f"Баланс классов (доли): min={class_shares.min():.3f}, max={class_shares.max():.3f}"
    )


if __name__ == "__main__":
    main()
