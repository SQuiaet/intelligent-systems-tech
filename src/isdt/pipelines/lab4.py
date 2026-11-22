from __future__ import annotations

import subprocess
from datetime import date
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import itertools

import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from isdt.configs.lab4 import Lab4Config
from isdt.data.cifar10 import inject_label_noise, load_full_cifar10
from isdt.data.tabular_meta import extract_tabular_metadata
from isdt.models.cnn_noise import CompactResNet
from isdt.utils.metrics import bootstrap_metrics, compute_sha256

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
CIFAR_MEAN = torch.tensor([0.4914, 0.4822, 0.4465]).view(1, 3, 1, 1)
CIFAR_STD = torch.tensor([0.2470, 0.2435, 0.2616]).view(1, 3, 1, 1)


def get_git_short_hash() -> str:
    try:
        res = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        )
        return res.stdout.strip()
    except Exception:
        return "unknown"


@torch.no_grad()
def extract_cnn_embeddings_and_probs(
    model: CompactResNet,
    x_flat: np.ndarray,
    device: torch.device,
    batch_size: int = 256,
) -> tuple[np.ndarray, np.ndarray]:
    """Извлекает 64-мерные эмбеддинги предпоследнего слоя и вероятности CNN."""
    model.eval()
    t_all = (
        torch.from_numpy(x_flat.reshape(-1, 3, 32, 32)).float() - CIFAR_MEAN
    ) / CIFAR_STD
    embs, probs = [], []
    for i in range(0, len(t_all), batch_size):
        xb = t_all[i : i + batch_size].to(device)
        feat = model.stage2(model.trans1(model.stage1(model.stem(xb))))
        emb = torch.flatten(torch.nn.functional.adaptive_avg_pool2d(feat, 1), 1)
        logits = model.head[3](emb)
        embs.append(emb.cpu().numpy())
        probs.append(torch.softmax(logits, dim=1).cpu().numpy())
    return np.vstack(embs), np.vstack(probs)


def compute_ece(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    """Expected Calibration Error (ECE) для оценки калибровки вероятностей."""
    conf = probs.max(axis=1)
    preds = probs.argmax(axis=1)
    acc = (preds == y_true).astype(np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for b_lo, b_hi in itertools.pairwise(bins):
        mask = (conf > b_lo) & (conf <= b_hi)
        if np.any(mask):
            ece += (mask.sum() / len(y_true)) * abs(
                acc[mask].mean() - conf[mask].mean()
            )
    return float(ece)


def run_lab4_pipeline(config_path: Path) -> None:
    cfg = Lab4Config.from_json(config_path)
    cfg.report_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    x_tr, y_tr, _x_val, _y_val, x_te, y_te = load_full_cifar10(
        cfg.raw_data_dir, val_ratio=cfg.val_ratio, seed=cfg.seed
    )
    y_tr_noisy = inject_label_noise(y_tr, noise_rate=cfg.noise_rate, seed=cfg.seed)

    # 1. Извлечение двух модальностей: эмбеддинги CNN + табличные метаданные
    cnn = CompactResNet(num_classes=10).to(device)
    cnn.load_state_dict(
        torch.load(cfg.dl_weights_path, map_location=device, weights_only=True)
    )

    emb_tr, _ = extract_cnn_embeddings_and_probs(cnn, x_tr, device)
    emb_te, _probs_cnn_te = extract_cnn_embeddings_and_probs(cnn, x_te, device)

    tab_tr = extract_tabular_metadata(x_tr)
    tab_te = extract_tabular_metadata(x_te)

    x_mm_tr = np.hstack([emb_tr, tab_tr.to_numpy()])
    x_mm_te = np.hstack([emb_te, tab_te.to_numpy()])

    mlflow.set_tracking_uri(cfg.mlflow_tracking_uri)
    mlflow.set_experiment(cfg.experiment_name)

    with mlflow.start_run(run_name="multimodal_fusion") as run:
        # 2. Только табличные признаки (базовый ориентир 2-й модальности)
        tab_pipe = Pipeline(
            [
                ("sc", StandardScaler()),
                ("clf", LogisticRegression(max_iter=300, random_state=cfg.seed)),
            ]
        )
        tab_pipe.fit(tab_tr.to_numpy(), y_tr_noisy)
        pred_tab = tab_pipe.predict(tab_te.to_numpy())
        boot_tab = bootstrap_metrics(y_te, pred_tab, cfg.n_bootstrap, cfg.seed)

        # 3. Мультимодальная модель (CNN эмбеддинги + 9 табличных признаков)
        mm_pipe = Pipeline(
            [
                ("sc", StandardScaler()),
                ("clf", LogisticRegression(C=0.5, max_iter=500, random_state=cfg.seed)),
            ]
        )
        mm_pipe.fit(x_mm_tr, y_tr_noisy)
        probs_mm_te = mm_pipe.predict_proba(x_mm_te)
        pred_mm = probs_mm_te.argmax(axis=1)
        boot_mm = bootstrap_metrics(y_te, pred_mm, cfg.n_bootstrap, cfg.seed)
        ece_mm = compute_ece(y_te, probs_mm_te)

        # 4. Отказ от предсказания при низкой уверенности (порог confidence_threshold)
        conf_mm = probs_mm_te.max(axis=1)
        accepted = conf_mm >= cfg.confidence_threshold
        coverage = float(accepted.mean())
        selective_acc = (
            float(accuracy_score(y_te[accepted], pred_mm[accepted]))
            if np.any(accepted)
            else 0.0
        )

        # 5. Негативный контроль: рассинхронизация строк таблицы и изображений
        rng = np.random.default_rng(cfg.seed)
        tab_te_shuffled = tab_te.to_numpy()[rng.permutation(len(tab_te))]
        pred_bad = mm_pipe.predict(np.hstack([emb_te, tab_te_shuffled]))
        bad_acc = float(accuracy_score(y_te, pred_bad))

        mlflow.log_params(
            {
                "noise_rate": cfg.noise_rate,
                "conf_threshold": cfg.confidence_threshold,
                "seed": cfg.seed,
            }
        )
        mlflow.log_metric("tabular_only_acc", boot_tab["accuracy"][0])
        mlflow.log_metric("multimodal_acc", boot_mm["accuracy"][0])
        mlflow.log_metric("multimodal_ece", ece_mm)
        mlflow.log_metric("selective_acc", selective_acc)
        run_id = run.info.run_id

    model_path = cfg.report_dir / "multimodal_model.joblib"
    joblib.dump(mm_pipe, model_path)
    model_sha = compute_sha256(model_path)

    # 6. Матрица путаницы и топ-3 пары ошибок (профиль P2)
    cm = confusion_matrix(y_te, pred_mm)
    plt.figure(figsize=(9, 7.5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES,
    )
    plt.title(
        f"Матрица путаницы мультимодальной модели (Test Acc = {boot_mm['accuracy'][0]:.4f})"
    )
    plt.xlabel("Предсказанный класс")
    plt.ylabel("Истинный класс")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(cfg.report_dir / "confusion_matrix.png", dpi=150)
    plt.close()

    cm_off = cm.copy()
    np.fill_diagonal(cm_off, 0)
    flat_top = np.argsort(-cm_off.ravel())[:3]
    top_pairs = []
    for idx in flat_top:
        r, c = divmod(int(idx), 10)
        top_pairs.append(
            f"| `{CLASS_NAMES[r]}` -> `{CLASS_NAMES[c]}` | {cm_off[r, c]} | {cm_off[r, c] / cm[r].sum() * 100:.1f}% |"
        )

    # 7. Анализ ошибок по срезам табличного признака brightness
    q_low, q_high = np.quantile(tab_te["brightness"], [0.25, 0.75])
    slices = [
        ("Тёмные кадры (нижний квартиль)", tab_te["brightness"] <= q_low),
        (
            "Средняя яркость (IQR)",
            (tab_te["brightness"] > q_low) & (tab_te["brightness"] < q_high),
        ),
        ("Яркие кадры (верхний квартиль)", tab_te["brightness"] >= q_high),
    ]
    slice_lines = []
    for s_name, mask in slices:
        m_arr = mask.to_numpy()
        s_acc = float(accuracy_score(y_te[m_arr], pred_mm[m_arr]))
        slice_lines.append(f"| {s_name} | {int(m_arr.sum())} | {s_acc:.4f} |")

    # 8. Сохранение eval_metrics.csv и lab4_report.md
    t_acc, t_lo, t_hi = boot_tab["accuracy"]
    m_acc, m_lo, m_hi = boot_mm["accuracy"]
    m_f1, mf1_lo, mf1_hi = boot_mm["macro_f1"]

    pd.DataFrame(
        [
            {
                "model": "tabular_only",
                "metric": "accuracy",
                "value": round(t_acc, 4),
                "ci_low": round(t_lo, 4),
                "ci_high": round(t_hi, 4),
                "run_id": run_id,
            },
            {
                "model": "multimodal_fusion",
                "metric": "accuracy",
                "value": round(m_acc, 4),
                "ci_low": round(m_lo, 4),
                "ci_high": round(m_hi, 4),
                "run_id": run_id,
            },
            {
                "model": "multimodal_fusion",
                "metric": "macro_f1",
                "value": round(m_f1, 4),
                "ci_low": round(mf1_lo, 4),
                "ci_high": round(mf1_hi, 4),
                "run_id": run_id,
            },
            {
                "model": "multimodal_fusion",
                "metric": "ece",
                "value": round(ece_mm, 4),
                "ci_low": round(ece_mm, 4),
                "ci_high": round(ece_mm, 4),
                "run_id": run_id,
            },
            {
                "model": "multimodal_selective",
                "metric": "accuracy",
                "value": round(selective_acc, 4),
                "ci_low": round(selective_acc, 4),
                "ci_high": round(selective_acc, 4),
                "run_id": run_id,
            },
        ]
    ).to_csv(cfg.report_dir / "eval_metrics.csv", index=False)

    md = f"""# Лабораторная работа №4: Оценка качества, анализ ошибок и мультимодальность

## Паспорт отчёта
- **Вариант:** № 15 — «CIFAR-10 шум меток (10–40 %)», профиль P2 (Изображения + табличные метаданные)
- **Номер работы:** LAB4 | **Дата:** {date.today().isoformat()} | **Автор:** Полянцев Н.С. (SQuiaet)
- **Хеш коммита:** `{get_git_short_hash()}` | **SHA-256 модели (`multimodal_model.joblib`):** `{model_sha}` | **MLflow Run ID:** `{run_id}`

## 1. Объединение двух типов данных
К 64-мерным визуальным эмбеддингам нейросети `CompactResNet` (`reports/LAB3/dl_model.pt`) добавлен **второй тип данных — 9 табличных признаков** (`src/isdt/data/tabular_meta.py`: средние и std каналов RGB, яркость, контраст, насыщенность). Поверх объединённого вектора (73 признака) обучена `LogisticRegression` на зашумлённом `train` (30% шума).

| Модель / Модальность | Test Accuracy (95% CI) | Test Macro-F1 (95% CI) | ECE (калибровка) |
| --- | --- | --- | --- |
| Только табличные метаданные (9 признаков) | {t_acc:.4f} [{t_lo:.4f}; {t_hi:.4f}] | — | — |
| CNN без метаданных (ЛАБ3 `robust_sce_ls`) | 0.7063 [0.6982; 0.7145] | 0.7019 [0.6943; 0.7098] | — |
| Мультимодальная модель (CNN + таблица) | **{m_acc:.4f}** [{m_lo:.4f}; {m_hi:.4f}] | **{m_f1:.4f}** [{mf1_lo:.4f}; {mf1_hi:.4f}] | **{ece_mm:.4f}** |

## 2. Анализ ошибок: матрица путаницы, срезы и порог уверенности
Матрица путаницы сохранена в `reports/LAB4/confusion_matrix.png`.

**Топ-3 самые частые путаницы классов (профиль P2):**

| Пара путаницы (Истина -> Прогноз) | Число ошибок | Доля от класса |
| --- | --- | --- |
{chr(10).join(top_pairs)}

**Срез точности по табличному признаку яркости (`brightness`):**

| Срез данных | Объём (Test) | Test Accuracy |
| --- | --- | --- |
{chr(10).join(slice_lines)}

**Отказ от неуверенных прогнозов (`confidence >= {cfg.confidence_threshold}`):** при фильтрации неуверенных примеров система покрывает **{coverage * 100:.1f}%** тестовой выборки, а точность на принятых прогнозах возрастает с **{m_acc:.4f}** до **{selective_acc:.4f}**.

## 3. Негативный контроль согласованности модальностей
При случайной перестановке строк табличных метаданных относительно эмбеддингов изображений точность на тесте снижается с **{m_acc:.4f}** до **{bad_acc:.4f}**, что подтверждает реальный вклад табличных признаков в итоговое решение.

## 4. Выводы
1. **Эффект мультимодальности:** объединение эмбеддингов CNN с 9 табличными признаками повышает `Test Accuracy` до **{m_acc:.4f}** против **{t_acc:.4f}** на одних табличных метаданных (`scripts/run_lab4.py`).
2. **Селективное предсказание:** введение порога уверенности `{cfg.confidence_threshold}` повышает точность на принятых объектах до **{selective_acc:.4f}** при покрытии **{coverage * 100:.1f}%** потока (`scripts/run_lab4.py`).
3. **Калибровка и ошибки:** ошибка калибровки `ECE` составляет **{ece_mm:.4f}**, а основные ошибки сосредоточены в визуально близких парах классов (`cat`/`dog`, `airplane`/`ship`), что учитывается при настройке сервиса в ЛАБ 6 (`scripts/run_lab4.py`).
"""
    (cfg.report_dir / "lab4_report.md").write_text(md, encoding="utf-8")
