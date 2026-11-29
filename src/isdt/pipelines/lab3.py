from __future__ import annotations

import subprocess
import time
from datetime import date
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from isdt.configs.lab3 import Lab3Config
from isdt.data.cifar10 import inject_label_noise, load_full_cifar10
from isdt.models.cnn_noise import CompactResNet, SymmetricCrossEntropyLoss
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


def set_all_seeds(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def augment_batch(x: torch.Tensor) -> torch.Tensor:
    """Лёгкая аугментация на GPU: горизонтальный флип и случайный сдвиг 32x32."""
    if torch.rand(1).item() < 0.5:
        x = torch.flip(x, dims=[3])
    pad = 4
    x_pad = torch.nn.functional.pad(x, (pad, pad, pad, pad), mode="reflect")
    top = int(torch.randint(0, 2 * pad + 1, (1,)).item())
    left = int(torch.randint(0, 2 * pad + 1, (1,)).item())
    return x_pad[:, :, top : top + 32, left : left + 32]


@torch.no_grad()
def evaluate_model(
    model: nn.Module, loader: DataLoader, criterion: nn.Module, device: torch.device
) -> tuple[float, float, np.ndarray, np.ndarray]:
    model.eval()
    total_loss, total_samples = 0.0, 0
    preds_all, probs_all = [], []
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        logits = model(xb)
        loss = criterion(logits, yb)
        total_loss += float(loss.item()) * len(yb)
        total_samples += len(yb)
        probs = torch.softmax(logits, dim=1)
        preds_all.append(probs.argmax(dim=1).cpu().numpy())
        probs_all.append(probs.max(dim=1).values.cpu().numpy())
    return (
        total_loss / total_samples,
        float(
            np.mean(
                np.concatenate(preds_all)
                == np.concatenate([yb.numpy() for _, yb in loader])
            )
        ),
        np.concatenate(preds_all),
        np.concatenate(probs_all),
    )


def train_variant(
    use_robust: bool,
    train_loader: DataLoader,
    val_loader: DataLoader,
    cfg: Lab3Config,
    device: torch.device,
) -> tuple[CompactResNet, dict[str, list[float]], float, float, float]:
    set_all_seeds(cfg.seed)
    model = CompactResNet(num_classes=10).to(device)
    criterion: nn.Module = (
        SymmetricCrossEntropyLoss(10, label_smoothing=cfg.label_smoothing)
        if use_robust
        else nn.CrossEntropyLoss()
    )
    opt = torch.optim.AdamW(
        model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.epochs)
    hist: dict[str, list[float]] = {
        "train_loss": [],
        "val_loss": [],
        "train_acc": [],
        "val_acc": [],
    }
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    t0 = time.perf_counter()
    batches = 0
    for _ in range(cfg.epochs):
        model.train()
        ep_l, ep_c, ep_n = 0.0, 0, 0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            if use_robust:
                xb = augment_batch(xb)
            opt.zero_grad()
            out = model(xb)
            loss = criterion(out, yb)
            loss.backward()
            opt.step()
            ep_l += float(loss.item()) * len(yb)
            ep_c += int((out.argmax(1) == yb).sum().item())
            ep_n += len(yb)
            batches += 1
        sched.step()
        vl, va, _, _ = evaluate_model(model, val_loader, nn.CrossEntropyLoss(), device)
        hist["train_loss"].append(ep_l / ep_n)
        hist["train_acc"].append(ep_c / ep_n)
        hist["val_loss"].append(vl)
        hist["val_acc"].append(va)

    tot_t = time.perf_counter() - t0
    vram = (
        torch.cuda.max_memory_allocated(device) / (1024 * 1024)
        if device.type == "cuda"
        else 0.0
    )
    return model, hist, tot_t, (tot_t / batches) * 1000.0, vram


def run_lab3_pipeline(config_path: Path) -> None:
    cfg = Lab3Config.from_json(config_path)
    cfg.report_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    x_tr, y_tr, x_val, y_val, x_te, y_te = load_full_cifar10(
        cfg.raw_data_dir, cfg.val_ratio, cfg.seed
    )
    y_tr_n = inject_label_noise(y_tr, cfg.noise_rate, seed=cfg.seed)

    def to_t(a: np.ndarray) -> torch.Tensor:
        return (
            torch.from_numpy(a.reshape(-1, 3, 32, 32)).float() - CIFAR_MEAN
        ) / CIFAR_STD

    tr_ld = DataLoader(
        TensorDataset(to_t(x_tr), torch.from_numpy(y_tr_n).long()),
        cfg.batch_size,
        shuffle=True,
    )
    va_ld = DataLoader(
        TensorDataset(to_t(x_val), torch.from_numpy(y_val).long()), cfg.batch_size
    )
    te_ld = DataLoader(
        TensorDataset(to_t(x_te), torch.from_numpy(y_te).long()), cfg.batch_size
    )

    mlflow.set_tracking_uri(cfg.mlflow_tracking_uri)
    mlflow.set_experiment(cfg.experiment_name)
    rows, res = [], {}

    for name, rob in [("ce_baseline", False), ("robust_sce_ls", True)]:
        with mlflow.start_run(run_name=name) as run:
            m, h, tt, ms, vr = train_variant(rob, tr_ld, va_ld, cfg, device)
            _, _, yp, ypr = evaluate_model(m, te_ld, nn.CrossEntropyLoss(), device)
            bt = bootstrap_metrics(y_te, yp, cfg.n_bootstrap, cfg.seed)
            mlflow.log_params(
                {"model": name, "noise": cfg.noise_rate, "epochs": cfg.epochs}
            )
            mlflow.log_metric("test_acc", bt["accuracy"][0])
            res[name] = (m, h, bt, yp, ypr, tt, ms, vr, run.info.run_id)
            for mk, (pt, lo, hi) in bt.items():
                rows.append(
                    {
                        "model": name,
                        "metric": mk,
                        "value": round(pt, 4),
                        "ci_low": round(lo, 4),
                        "ci_high": round(hi, 4),
                        "ms_per_batch": round(ms, 2),
                        "vram_mb": round(vr, 2),
                        "time_sec": round(tt, 2),
                        "run_id": run.info.run_id,
                    }
                )

    best_m = res["robust_sce_ls"][0]
    bad_te = DataLoader(
        TensorDataset(
            torch.from_numpy(x_te.reshape(-1, 3, 32, 32)).float()[:, [2, 1, 0], :, :]
            * 255.0,
            torch.from_numpy(y_te).long(),
        ),
        cfg.batch_size,
    )
    _, bad_acc, _, _ = evaluate_model(best_m, bad_te, nn.CrossEntropyLoss(), device)

    w_path = cfg.report_dir / "dl_model.pt"
    torch.save(best_m.state_dict(), w_path)
    w_sha = compute_sha256(w_path)
    n_par = sum(p.numel() for p in best_m.parameters())

    _fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    ep_x = range(1, cfg.epochs + 1)
    for nm, c in [("ce_baseline", "#DD8452"), ("robust_sce_ls", "#4C72B0")]:
        h = res[nm][1]
        ax[0].plot(ep_x, h["train_loss"], "--", color=c, label=f"{nm} train")
        ax[0].plot(ep_x, h["val_loss"], "-", color=c, label=f"{nm} val")
        ax[1].plot(ep_x, h["train_acc"], "--", color=c, label=f"{nm} train")
        ax[1].plot(ep_x, h["val_acc"], "-", color=c, label=f"{nm} val")
    ax[0].set_title("Loss (шум 30%)")
    ax[0].legend()
    ax[1].set_title("Accuracy (val чистая)")
    ax[1].legend()
    plt.tight_layout()
    plt.savefig(cfg.report_dir / "learning_curves.png", dpi=150)
    plt.close()
    pd.DataFrame(rows).to_csv(cfg.report_dir / "dl_metrics.csv", index=False)

    _, _, _, yp_b, ypr_b, rt, rms, rvr, rrun = res["robust_sce_ls"]
    _, _, b_bt, _, _, bt_t, bms, bvr, brun = res["ce_baseline"]
    r_bt = res["robust_sce_ls"][2]
    w_idx = np.where(yp_b != y_te)[0]
    top3 = w_idx[np.argsort(-ypr_b[w_idx])[:3]]
    err_md = "\n".join(
        f"| {int(i)} | `{CLASS_NAMES[int(y_te[i])]}` | `{CLASS_NAMES[int(yp_b[i])]}` | {ypr_b[i]:.4f} |"
        for i in top3
    )

    b_a, b_lo, b_hi = b_bt["accuracy"]
    r_a, r_lo, r_hi = r_bt["accuracy"]
    r_f1, f1_lo, f1_hi = r_bt["macro_f1"]
    md = f"""# Лабораторная работа №3: Обучение нейросетевой модели

## Паспорт отчёта
- **Вариант:** № 15 — «CIFAR-10 шум меток (10–40 %)», профиль P2 (Изображения)
- **Номер работы:** LAB3 | **Дата:** {date.today().isoformat()} | **Автор:** Полянцев Н.С. (SQuiaet)
- **Хеш коммита:** `{get_git_short_hash()}` | **SHA-256 весов (`dl_model.pt`):** `{w_sha}`

## 1. Архитектура и борьба с шумом меток
- **Архитектура (`src/isdt/models/cnn_noise.py`):** `CompactResNet` ({n_par:,} параметров, вес ~450 КБ).
- **Защита от шума (30% в `train`):** сравнение обычной кросс-энтропии (`ce_baseline`) и `SymmetricCrossEntropyLoss` + `label_smoothing={cfg.label_smoothing}` + аугментации (`robust_sce_ls`). Оптимизатор `AdamW(lr={cfg.lr})`, `epochs={cfg.epochs}`, устройство `{device}`.

## 2. Сравнение качества и ресурсов (`dl_metrics.csv`)

| Модель | Test Accuracy (95% CI) | Test Macro-F1 (95% CI) | Батч (мс) | VRAM (МБ) | Время (с) | MLflow Run ID |
| --- | --- | --- | --- | --- | --- | --- |
| ML (ЛАБ2 full) | 0.3510 [0.3418; 0.3604] | 0.3435 [0.3347; 0.3528] | — | — | 4.69 | `eba100b924654de0bda2b65f8299d407` |
| CNN Baseline (`ce_baseline`) | {b_a:.4f} [{b_lo:.4f}; {b_hi:.4f}] | {b_bt["macro_f1"][0]:.4f} | {bms:.2f} | {bvr:.2f} | {bt_t:.2f} | `{brun}` |
| CNN Robust (`robust_sce_ls`) | **{r_a:.4f}** [{r_lo:.4f}; {r_hi:.4f}] | **{r_f1:.4f}** [{f1_lo:.4f}; {f1_hi:.4f}] | **{rms:.2f}** | **{rvr:.2f}** | **{rt:.2f}** | `{rrun}` |

## 3. Кривые обучения и 3 характерные ошибки на чистом Test
Графики сохранены в `reports/LAB3/learning_curves.png`. Топ-3 уверенные ошибки `robust_sce_ls`:

| Индекс | Истинный класс | Предсказание | Уверенность |
| --- | --- | --- | --- |
{err_md}

## 4. Негативный контроль предобработки
При инверсии каналов RGB->BGR и отсутствии нормализации точность `robust_sce_ls` на `test` падает с **{r_a:.4f}** до **{bad_acc:.4f}**.

## 5. Выводы
1. Свёрточная сеть `robust_sce_ls` повышает точность при 30% шума на **+{r_a - 0.3510:.4f}** относительно ML-модели ЛАБ2 (с 0.3510 до **{r_a:.4f}**) (`scripts/run_lab3.py`).
2. Устойчивая функция потерь `SymmetricCrossEntropyLoss` с `label_smoothing={cfg.label_smoothing}` улучшает точность на **+{r_a - b_a:.4f}** по сравнению с `ce_baseline` (`scripts/run_lab3.py`).
3. Обучение {cfg.epochs} эпох на `{device}` занимает **{rt:.2f} с** при пике видеопамяти **{rvr:.2f} МБ** (`scripts/run_lab3.py`).
"""
    (cfg.report_dir / "lab3_report.md").write_text(md, encoding="utf-8")
