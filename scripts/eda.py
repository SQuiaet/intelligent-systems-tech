from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from torchvision.datasets import CIFAR10

RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)
sns.set_theme(style="whitegrid")

RAW_DIR = Path("data/raw")
REPORT_DIR = Path("reports/LAB1")
OUT_CSV = REPORT_DIR / "eda_stats.csv"
OUT_FIG_PROBLEM = REPORT_DIR / "figures/problem_plot.png"
OUT_FIG_GRID = REPORT_DIR / "figures/class_grid.png"
OUT_FIG_BOXPLOT = REPORT_DIR / "figures/pixel_boxplot.png"
OUT_FIG_BRIGHTNESS = REPORT_DIR / "figures/brightness_dist.png"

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


def inject_symmetric_label_noise(
    y: np.ndarray, noise_rate: float, n_classes: int = 10, seed: int = 42
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    y_noisy = y.copy()
    n_samples = len(y)
    noisy_indices = rng.choice(
        n_samples, size=round(n_samples * noise_rate), replace=False
    )
    for idx in noisy_indices:
        old_label = y_noisy[idx]
        y_noisy[idx] = rng.choice([c for c in range(n_classes) if c != old_label])
    return y_noisy


def main() -> None:
    train_ds = CIFAR10(root=str(RAW_DIR), train=True, download=False)
    test_ds = CIFAR10(root=str(RAW_DIR), train=False, download=False)
    n_train, n_test = len(train_ds), len(test_ds)
    y_train_array = np.array(train_ds.targets, dtype=np.int32)

    rng = np.random.default_rng(RANDOM_SEED)
    indices = rng.choice(n_train, 5000, replace=False)
    rows = []
    for idx in indices:
        img, label = train_ds[int(idx)]
        arr = np.array(img, dtype=np.float64)
        r_m, g_m, b_m = arr[:, :, 0].mean(), arr[:, :, 1].mean(), arr[:, :, 2].mean()
        rows.append(
            {
                "id": int(idx),
                "label": int(label),
                "class_name": CLASS_NAMES[label],
                "r_mean": r_m,
                "g_mean": g_m,
                "b_mean": b_m,
                "brightness": (r_m + g_m + b_m) / 3.0,
            }
        )

    df = pd.DataFrame(rows)
    missing = int(df.isnull().sum().sum())
    b_mean, b_std = (
        float(df["brightness"].to_numpy().mean()),
        float(df["brightness"].to_numpy().std()),
    )
    q1, q3 = df["brightness"].quantile(0.25), df["brightness"].quantile(0.75)
    iqr = q3 - q1
    outliers_cnt = len(
        df[(df["brightness"] < q1 - 1.5 * iqr) | (df["brightness"] > q3 + 1.5 * iqr)]
    )
    outliers_share = round(outliers_cnt / 5000 * 100, 2)

    noise_summary = []
    y_noisy_30 = y_train_array.copy()
    for rate in [0.10, 0.20, 0.30, 0.40]:
        y_noisy = inject_symmetric_label_noise(y_train_array, rate, seed=RANDOM_SEED)
        cnt = int((y_noisy != y_train_array).sum())
        noise_summary.append((rate, cnt, round(cnt / n_train * 100, 2)))
        if rate == 0.30:
            y_noisy_30 = y_noisy

    OUT_FIG_PROBLEM.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))
    x_labels = [f"{int(r * 100)}%" for r, _, _ in noise_summary]
    corrupted_vals = [cnt for _, cnt, _ in noise_summary]
    clean_vals = [n_train - cnt for cnt in corrupted_vals]
    axes[0].bar(x_labels, clean_vals, label="Чистые метки", color="#4C72B0")
    bars_noisy = axes[0].bar(
        x_labels,
        corrupted_vals,
        bottom=clean_vals,
        label="Искажённые метки",
        color="#DD8452",
    )
    for bar, (_, cnt, pct) in zip(bars_noisy, noise_summary):
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_y() + bar.get_height() / 2,
            f"{cnt:,}\n({pct}%)",
            ha="center",
            va="center",
            color="white",
            fontweight="bold",
            fontsize=9,
        )
    axes[0].set_title(
        f"Проблема варианта 15: доля искажённых меток\n(Train N={n_train}, шум 10–40%)"
    )
    axes[0].set_xlabel("Уровень симметричного шума")
    axes[0].set_ylabel("Количество изображений")
    axes[0].legend(loc="lower right")

    conf_matrix = (
        pd.crosstab(
            pd.Series(y_train_array, name="Истинный класс"),
            pd.Series(y_noisy_30, name="Наблюдаемая метка (шум 30%)"),
            normalize="index",
        )
        * 100
    )
    sns.heatmap(
        conf_matrix,
        annot=True,
        fmt=".1f",
        cmap="Blues",
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES,
        cbar_kws={"label": "Доля (%)"},
        ax=axes[1],
    )
    axes[1].set_title(
        "Матрица переходов меток при 30% шума\n(диагональ = 70.0%, ложные = 30.0%)"
    )
    axes[1].tick_params(axis="x", rotation=45)
    plt.tight_layout()
    plt.savefig(OUT_FIG_PROBLEM, dpi=150)
    plt.close()

    plt.figure(figsize=(8, 5))
    sns.histplot(df["brightness"].to_numpy(), bins=30, kde=True, color="skyblue")
    plt.axvline(b_mean, color="red", linestyle="--", label=f"Среднее = {b_mean:.2f}")
    plt.title(
        f"Распределение средней яркости (подвыборка 5000, выбросов: {outliers_cnt})"
    )
    plt.xlabel("Средняя яркость (0-255)")
    plt.ylabel("Частота")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUT_FIG_BRIGHTNESS, dpi=150)
    plt.close()

    plt.figure(figsize=(8, 5))
    sns.boxplot(data=df[["r_mean", "g_mean", "b_mean"]].to_numpy(), palette="Set2")
    plt.title("Boxplot: Распределение средних значений каналов (выбросы)")
    plt.ylabel("Среднее значение пикселя (0-255)")
    plt.tight_layout()
    plt.savefig(OUT_FIG_BOXPLOT, dpi=150)
    plt.close()

    fig, axes = plt.subplots(10, 5, figsize=(8, 16))
    fig.suptitle("CIFAR-10: примеры по классам", fontsize=16, y=0.92)
    for class_idx in range(10):
        chosen = rng.choice(np.where(y_train_array == class_idx)[0], 5, replace=False)
        for j, idx in enumerate(chosen):
            axes[class_idx, j].imshow(np.array(train_ds[int(idx)][0]))
            axes[class_idx, j].axis("off")
            if j == 0:
                axes[class_idx, j].set_ylabel(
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

    rows_csv = [
        {
            "metric": "n_train",
            "group": "total",
            "value": n_train,
            "unit": "images",
            "source": "eda.py",
        },
        {
            "metric": "n_test",
            "group": "total",
            "value": n_test,
            "unit": "images",
            "source": "eda.py",
        },
        {
            "metric": "img_height",
            "group": "total",
            "value": 32,
            "unit": "pixels",
            "source": "eda.py",
        },
        {
            "metric": "img_width",
            "group": "total",
            "value": 32,
            "unit": "pixels",
            "source": "eda.py",
        },
        {
            "metric": "missing_values",
            "group": "total",
            "value": missing,
            "unit": "count",
            "source": "eda.py",
        },
        {
            "metric": "brightness_mean",
            "group": "sample_5000",
            "value": round(b_mean, 2),
            "unit": "0-255",
            "source": "eda.py",
        },
        {
            "metric": "brightness_std",
            "group": "sample_5000",
            "value": round(b_std, 2),
            "unit": "0-255",
            "source": "eda.py",
        },
        {
            "metric": "brightness_outliers",
            "group": "sample_5000",
            "value": outliers_cnt,
            "unit": "images",
            "source": "eda.py",
        },
        {
            "metric": "brightness_outliers_share",
            "group": "sample_5000",
            "value": outliers_share,
            "unit": "percent",
            "source": "eda.py",
        },
    ]
    x_255 = train_ds.data.astype(np.float64)
    m_255 = x_255.mean(axis=(0, 1, 2))
    m_01, s_01 = (
        (x_255 / 255.0).mean(axis=(0, 1, 2)),
        (x_255 / 255.0).std(axis=(0, 1, 2)),
    )
    for i, ch in enumerate(["R", "G", "B"]):
        rows_csv.extend(
            [
                {
                    "metric": "pixel_mean",
                    "group": ch,
                    "value": float(m_01[i]),
                    "unit": "0-1",
                    "source": "eda.py",
                },
                {
                    "metric": "pixel_std",
                    "group": ch,
                    "value": float(s_01[i]),
                    "unit": "0-1",
                    "source": "eda.py",
                },
                {
                    "metric": "pixel_mean_255",
                    "group": ch,
                    "value": round(float(m_255[i]), 2),
                    "unit": "0-255",
                    "source": "eda.py",
                },
            ]
        )
    counts = np.bincount(y_train_array, minlength=10)
    for i, name in enumerate(CLASS_NAMES):
        rows_csv.extend(
            [
                {
                    "metric": "class_count",
                    "group": name,
                    "value": int(counts[i]),
                    "unit": "images",
                    "source": "eda.py",
                },
                {
                    "metric": "class_share",
                    "group": name,
                    "value": round(float(counts[i] / n_train * 100), 1),
                    "unit": "percent",
                    "source": "eda.py",
                },
            ]
        )
    for rate, cnt, pct in noise_summary:
        tag = f"noise_{int(rate * 100)}pct"
        rows_csv.extend(
            [
                {
                    "metric": "corrupted_labels",
                    "group": tag,
                    "value": cnt,
                    "unit": "images",
                    "source": "eda.py",
                },
                {
                    "metric": "corrupted_share",
                    "group": tag,
                    "value": pct,
                    "unit": "percent",
                    "source": "eda.py",
                },
            ]
        )
    pd.DataFrame(rows_csv).to_csv(OUT_CSV, index=False)
    print(f"Готово: {OUT_CSV}")


if __name__ == "__main__":
    main()
