"""EDA для CIFAR-10 (Профиль P2) средствами pandas, matplotlib, seaborn.

Включает: структуру данных, пропуски, выбросы, распределения, баланс классов.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # Для работы без GUI
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from torchvision.datasets import CIFAR10

# Фиксируем seed
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)
sns.set_theme(style="whitegrid")

RAW_DIR = Path("data/raw")
OUT_CSV = Path("reports/lab1/eda_stats.csv")
OUT_FIG_PROBLEM = Path("reports/lab1/figures/problem_plot.png")
OUT_FIG_GRID = Path("reports/lab1/figures/class_grid.png")
OUT_FIG_BOXPLOT = Path("reports/lab1/figures/pixel_boxplot.png")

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
    print("1. Загрузка CIFAR-10...")
    train_ds = CIFAR10(root=str(RAW_DIR), train=True, download=False)
    test_ds = CIFAR10(root=str(RAW_DIR), train=False, download=False)

    # Берем подвыборку для EDA (чтобы pandas работал быстро), например, 5000 картинок
    # Но метрики по классам посчитаем на всех 50k
    n_train = len(train_ds)
    n_test = len(test_ds)

    # --- 4. EDA средствами pandas ---
    print("2. Создание DataFrame (подвыборка 5000 для анализа) ...")
    SAMPLE_SIZE = 5000
    indices = np.random.choice(n_train, SAMPLE_SIZE, replace=False)

    rows = []
    for idx in indices:
        img, label = train_ds[idx]  # img: PIL Image
        img_array = np.array(img)
        # Считаем среднюю яркость по каналам
        r_mean = img_array[:, :, 0].mean()
        g_mean = img_array[:, :, 1].mean()
        b_mean = img_array[:, :, 2].mean()
        rows.append(
            {
                "id": idx,
                "label": label,
                "class_name": CLASS_NAMES[label],
                "r_mean": r_mean,
                "g_mean": g_mean,
                "b_mean": b_mean,
                "brightness": (r_mean + g_mean + b_mean) / 3.0,
            }
        )

    df = pd.DataFrame(rows)

    print("\n--- Структура данных (df.info) ---")
    df.info(verbose=False)

    print("\n--- Проверка пропусков ---")
    missing = df.isnull().sum().sum()
    print(f"Всего пропусков: {missing}")

    print("\n--- Статистики (describe) ---")
    print(df[["r_mean", "g_mean", "b_mean", "brightness"]].describe())

    # --- 5. Графики matplotlib/seaborn ---
    print("\n3. Построение графиков...")
    OUT_FIG_PROBLEM.parent.mkdir(parents=True, exist_ok=True)

    # 5.1. Обязательный график проблемы: дисбаланс классов (по всему train)
    counts = np.bincount(train_ds.targets, minlength=10)
    shares = counts / n_train * 100
    plt.figure(figsize=(10, 5))
    ax = sns.barplot(
        x=CLASS_NAMES, y=counts, hue=CLASS_NAMES, palette="viridis", legend=False
    )
    for i, v in enumerate(counts):
        ax.text(i, v + 50, f"{shares[i]:.1f}%", ha="center", fontweight="bold")
    plt.title(
        f"График проблемы: Баланс классов CIFAR-10\n(Всего {n_train} изображений, дисбаланс отсутствует)"
    )
    plt.ylabel("Количество изображений")
    plt.xlabel("Класс")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(OUT_FIG_PROBLEM, dpi=150)
    plt.close()

    # 5.2. Распределение яркости (seaborn)
    plt.figure(figsize=(8, 5))
    sns.histplot(df["brightness"], bins=30, kde=True, color="skyblue")
    plt.title("Распределение средней яркости изображений (подвыборка 5000)")
    plt.xlabel("Средняя яркость (0-255)")
    plt.ylabel("Частота")
    plt.tight_layout()
    plt.savefig(OUT_FIG_PROBLEM.parent / "brightness_dist.png", dpi=150)
    plt.close()

    # 5.3. Boxplot для выбросов (seaborn)
    plt.figure(figsize=(8, 5))
    sns.boxplot(data=df[["r_mean", "g_mean", "b_mean"]], palette="Set2")
    plt.title("Boxplot: Распределение средних значений каналов (выбросы)")
    plt.ylabel("Среднее значение пикселя (0-255)")
    plt.tight_layout()
    plt.savefig(OUT_FIG_BOXPLOT, dpi=150)
    plt.close()

    # 5.4. Сетка примеров (как раньше)
    fig, axes = plt.subplots(10, 5, figsize=(8, 16))
    fig.suptitle("CIFAR-10: примеры по классам", fontsize=16, y=0.92)
    y_train_array = np.array(train_ds.targets)
    for class_idx in range(10):
        idxs = np.where(y_train_array == class_idx)[0]
        chosen = np.random.choice(idxs, 5, replace=False)
        for j, idx in enumerate(chosen):
            ax = axes[class_idx, j]
            ax.imshow(np.array(train_ds[idx][0]))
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
    plt.savefig(OUT_FIG_GRID, dpi=150)
    plt.close()

    # --- 6. Сохранение сводок в CSV ---
    print("\n4. Сохранение сводок в CSV...")
    rows_csv = []

    # Общие данные
    rows_csv.append(
        {
            "metric": "n_train",
            "group": "total",
            "value": n_train,
            "unit": "images",
            "source": "eda.py",
        }
    )
    rows_csv.append(
        {
            "metric": "n_test",
            "group": "total",
            "value": n_test,
            "unit": "images",
            "source": "eda.py",
        }
    )
    rows_csv.append(
        {
            "metric": "img_height",
            "group": "total",
            "value": 32,
            "unit": "pixels",
            "source": "eda.py",
        }
    )
    rows_csv.append(
        {
            "metric": "img_width",
            "group": "total",
            "value": 32,
            "unit": "pixels",
            "source": "eda.py",
        }
    )
    rows_csv.append(
        {
            "metric": "missing_values",
            "group": "total",
            "value": int(missing),
            "unit": "count",
            "source": "eda.py",
        }
    )

    # Статистики пикселей по всему датасету (для нормализации)
    X_all = train_ds.data.astype(np.float32) / 255.0
    mean_rgb = X_all.mean(axis=(0, 1, 2))
    std_rgb = X_all.std(axis=(0, 1, 2))

    for i, ch in enumerate(["R", "G", "B"]):
        rows_csv.append(
            {
                "metric": "pixel_mean",
                "group": ch,
                "value": float(mean_rgb[i]),
                "unit": "0-1",
                "source": "eda.py",
            }
        )
        rows_csv.append(
            {
                "metric": "pixel_std",
                "group": ch,
                "value": float(std_rgb[i]),
                "unit": "0-1",
                "source": "eda.py",
            }
        )

    # Баланс классов
    for i, name in enumerate(CLASS_NAMES):
        rows_csv.append(
            {
                "metric": "class_count",
                "group": name,
                "value": int(counts[i]),
                "unit": "images",
                "source": "eda.py",
            }
        )
        rows_csv.append(
            {
                "metric": "class_share",
                "group": name,
                "value": float(counts[i] / n_train),
                "unit": "share",
                "source": "eda.py",
            }
        )

    # Выбросы (по подвыборке)
    q1 = df["brightness"].quantile(0.25)
    q3 = df["brightness"].quantile(0.75)
    iqr = q3 - q1
    outliers = df[
        (df["brightness"] < q1 - 1.5 * iqr) | (df["brightness"] > q3 + 1.5 * iqr)
    ]
    rows_csv.append(
        {
            "metric": "brightness_outliers",
            "group": "sample_5000",
            "value": len(outliers),
            "unit": "images",
            "source": "eda.py",
        }
    )

    df_out = pd.DataFrame(rows_csv)
    df_out.to_csv(OUT_CSV, index=False)
    print(f"Сохранено: {OUT_CSV}")
    print("\nEDA завершен успешно!")


if __name__ == "__main__":
    main()
