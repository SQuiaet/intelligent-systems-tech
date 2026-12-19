from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Literal

import numpy as np
import torch
import uvicorn
from pydantic import BaseModel, Field

from isdt.configs.lab2 import Lab2Config
from isdt.configs.lab3 import Lab3Config
from isdt.configs.lab4 import Lab4Config
from isdt.configs.lab5 import Lab5Config
from isdt.data.cifar10 import load_full_cifar10
from isdt.data.synthetic_generator import SyntheticDataGenerator
from isdt.models.cnn_noise import CompactResNet
from isdt.models.validator import InputDataValidator
from isdt.pipelines.lab2 import run_lab2_pipeline
from isdt.pipelines.lab3 import run_lab3_pipeline
from isdt.pipelines.lab4 import extract_validator_features, run_lab4_pipeline
from isdt.pipelines.lab5 import run_lab5_pipeline
from isdt.serving.api import create_app
from isdt.serving.monitor import ExternalServiceMonitor
from isdt.serving.registry import ModelRegistry, ModelVersionEntry
from isdt.utils.metrics import compute_sha256


class UnifiedRunConfig(BaseModel):
    """Единая конфигурация CLI-команд ЛР 8 с выбором источника данных (real | synthetic)."""

    source: Literal["real", "synthetic"] = Field(default="real")
    config_path: Path = Field(...)
    output_dir: Path = Field(default=Path("reports/LAB8"))
    seed: int = Field(default=42, ge=0)


def _parse_common_args(desc: str, default_cfg: str) -> UnifiedRunConfig:
    parser = argparse.ArgumentParser(description=desc)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(default_cfg),
        help="Путь к JSON-конфигурации",
    )
    parser.add_argument(
        "--source",
        choices=["real", "synthetic"],
        default="real",
        help="Источник данных",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("reports/LAB8"),
        help="Каталог артефактов",
    )
    parser.add_argument("--seed", type=int, default=42, help="Зерно ГСЧ")
    args = parser.parse_args()
    return UnifiedRunConfig(
        source=args.source,
        config_path=args.config,
        output_dir=args.output_dir,
        seed=args.seed,
    )


def _prepare_synthetic_cifar10_batches(target_dir: Path, seed: int) -> Path:
    """Генерирует синтетический набор в бинарном формате data_batch_1..5 / test_batch для сквозного прогона."""
    target_dir.mkdir(parents=True, exist_ok=True)
    _, _, _, _, x_real, y_real = load_full_cifar10(
        Path("data/raw/cifar-10-batches-py"), val_ratio=0.2, seed=seed
    )
    gen = SyntheticDataGenerator(Lab5Config(mode="similar", n_samples=12000, seed=seed))
    x_syn, df_syn = gen.generate(x_real, y_real)
    y_syn = df_syn["label"].to_numpy(dtype=np.uint8)
    x_u8 = np.clip(np.round(x_syn * 255.0), 0, 255).astype(np.uint8)

    import pickle

    for b_idx in range(5):
        sl = slice(b_idx * 2000, (b_idx + 1) * 2000)
        with (target_dir / f"data_batch_{b_idx + 1}").open("wb") as f:
            pickle.dump({b"data": x_u8[sl], b"labels": y_syn[sl].tolist()}, f)
    with (target_dir / "test_batch").open("wb") as f:
        pickle.dump(
            {b"data": x_u8[10000:12000], b"labels": y_syn[10000:12000].tolist()}, f
        )
    return target_dir


def train_ml_cmd() -> None:
    ucfg = _parse_common_args("Обучение ML-модели (ЛАБ 2)", "configs/lab2_config.json")
    cfg = Lab2Config.from_json(ucfg.config_path)
    if ucfg.source == "synthetic":
        syn_dir = _prepare_synthetic_cifar10_batches(
            ucfg.output_dir / "syn_cifar10", ucfg.seed
        )
        tmp_cfg = ucfg.output_dir / "tmp_lab2_syn.json"
        data = json.loads(ucfg.config_path.read_text(encoding="utf-8"))
        data["raw_data_dir"] = str(syn_dir)
        data["report_dir"] = str(ucfg.output_dir / "e2e_synthetic" / "LAB2")
        tmp_cfg.write_text(json.dumps(data, indent=2), encoding="utf-8")
        run_lab2_pipeline(tmp_cfg)
    else:
        run_lab2_pipeline(ucfg.config_path)


def train_dl_cmd() -> None:
    ucfg = _parse_common_args(
        "Обучение DL-модели CompactResNet (ЛАБ 3)", "configs/lab3_config.json"
    )
    _ = Lab3Config.from_json(ucfg.config_path)
    if ucfg.source == "synthetic":
        syn_dir = _prepare_synthetic_cifar10_batches(
            ucfg.output_dir / "syn_cifar10", ucfg.seed
        )
        tmp_cfg = ucfg.output_dir / "tmp_lab3_syn.json"
        data = json.loads(ucfg.config_path.read_text(encoding="utf-8"))
        data["raw_data_dir"] = str(syn_dir)
        data["report_dir"] = str(ucfg.output_dir / "e2e_synthetic" / "LAB3")
        data["epochs"] = 8
        tmp_cfg.write_text(json.dumps(data, indent=2), encoding="utf-8")
        run_lab3_pipeline(tmp_cfg)
    else:
        run_lab3_pipeline(ucfg.config_path)


def train_validator_cmd() -> None:
    ucfg = _parse_common_args(
        "Обучение модели-валидатора (ЛАБ 4)", "configs/lab4_config.json"
    )
    _ = Lab4Config.from_json(ucfg.config_path)
    if ucfg.source == "synthetic":
        syn_dir = _prepare_synthetic_cifar10_batches(
            ucfg.output_dir / "syn_cifar10", ucfg.seed
        )
        tmp_cfg = ucfg.output_dir / "tmp_lab4_syn.json"
        data = json.loads(ucfg.config_path.read_text(encoding="utf-8"))
        data["raw_data_dir"] = str(syn_dir)
        data["report_dir"] = str(ucfg.output_dir / "e2e_synthetic" / "LAB4")
        tmp_cfg.write_text(json.dumps(data, indent=2), encoding="utf-8")
        run_lab4_pipeline(tmp_cfg)
    else:
        run_lab4_pipeline(ucfg.config_path)


def generate_cmd() -> None:
    ucfg = _parse_common_args(
        "Генерация синтетических данных (ЛАБ 5)", "configs/lab5_config.json"
    )
    _ = Lab5Config.from_json(ucfg.config_path)
    run_lab5_pipeline(ucfg.config_path)


def evaluate_cmd() -> None:
    ucfg = _parse_common_args(
        "Оценка качества моделей и валидатора", "configs/lab4_config.json"
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cnn = CompactResNet(num_classes=10).to(device)
    cnn.load_state_dict(
        torch.load("reports/LAB3/dl_model.pt", map_location=device, weights_only=True)
    )
    cnn.eval()
    val = InputDataValidator.load(Path("reports/LAB4/validator_params.npz"))

    _, _, _, _, x_real, y_real = load_full_cifar10(
        Path("data/raw/cifar-10-batches-py"), val_ratio=0.2, seed=ucfg.seed
    )
    if ucfg.source == "synthetic":
        x_eval, df_syn = SyntheticDataGenerator(
            Lab5Config(mode="similar", n_samples=2000, seed=ucfg.seed)
        ).generate(x_real, y_real)
        y_eval = df_syn["label"].to_numpy()
    else:
        x_eval, y_eval = x_real[:2000], y_real[:2000]

    feats = extract_validator_features(cnn, x_eval, device)
    rej, _ = val.predict_batch(x_eval, feats)
    with torch.no_grad():
        t_x = (
            torch.from_numpy(x_eval.reshape(-1, 3, 32, 32)).float().to(device)
            - torch.tensor([0.4914, 0.4822, 0.4465], device=device).view(1, 3, 1, 1)
        ) / torch.tensor([0.2470, 0.2435, 0.2616], device=device).view(1, 3, 1, 1)
        preds = cnn(t_x).argmax(dim=1).cpu().numpy()
    acc = float((preds == y_eval).mean())
    frr = float(rej.mean())
    ucfg.output_dir.mkdir(parents=True, exist_ok=True)
    res_path = ucfg.output_dir / f"eval_{ucfg.source}.json"
    res_path.write_text(
        json.dumps(
            {
                "source": ucfg.source,
                "dl_accuracy": round(acc, 4),
                "validator_frr": round(frr, 4),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"[evaluate:{ucfg.source}] dl_accuracy={acc:.4f}, validator_frr={frr:.4f}")


def serve_cmd() -> None:
    parser = argparse.ArgumentParser(description="Запуск FastAPI-сервиса (ЛАБ 6–8)")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8088)
    parser.add_argument(
        "--registry", type=Path, default=Path("reports/LAB8/registry.json")
    )
    parser.add_argument(
        "--validator", type=Path, default=Path("reports/LAB4/validator_params.npz")
    )
    args = parser.parse_args()

    reg = ModelRegistry(registry_path=args.registry, validator_path=args.validator)
    if not args.registry.exists():
        ml_p, dl_p = (
            Path("reports/LAB2/ml_model.joblib"),
            Path("reports/LAB3/dl_model.pt"),
        )
        reg.register_initial_versions(
            [
                ModelVersionEntry(
                    version="v1.0-ml",
                    model_type="sklearn_joblib",
                    path=str(ml_p),
                    sha256=compute_sha256(ml_p),
                    metrics={"test_accuracy": 0.3510},
                    status="рабочая",
                ),
                ModelVersionEntry(
                    version="v2.0-dl",
                    model_type="pytorch_cnn",
                    path=str(dl_p),
                    sha256=compute_sha256(dl_p),
                    metrics={"test_accuracy": 0.7063},
                    status="пробная",
                ),
            ]
        )
    uvicorn.run(create_app(reg), host=args.host, port=args.port, log_level="warning")


def monitor_cmd() -> None:
    parser = argparse.ArgumentParser(
        description="Внешний процесс мониторинга (ЛАБ 6–8)"
    )
    parser.add_argument("--url", type=str, default="http://127.0.0.1:8088")
    parser.add_argument("--log", type=Path, default=Path("reports/LAB8/monitor.log"))
    parser.add_argument(
        "--plot", type=Path, default=Path("reports/LAB8/monitoring_dashboard.png")
    )
    parser.add_argument("--interval", type=float, default=1.0)
    parser.add_argument("--duration", type=float, default=30.0)
    args = parser.parse_args()
    ExternalServiceMonitor(
        base_url=args.url, log_path=args.log, plot_path=args.plot
    ).run_loop(interval_sec=args.interval, max_duration_sec=args.duration)


if __name__ == "__main__":
    import sys

    sub = sys.argv[1] if len(sys.argv) > 1 else ""
    sys.argv = [sys.argv[0]] + sys.argv[2:]
    dispatch = {
        "train_ml": train_ml_cmd,
        "train_dl": train_dl_cmd,
        "train_validator": train_validator_cmd,
        "generate": generate_cmd,
        "serve": serve_cmd,
        "evaluate": evaluate_cmd,
        "monitor": monitor_cmd,
    }
    if sub not in dispatch:
        raise SystemExit(f"Укажите подкоманду: {list(dispatch)}")
    dispatch[sub]()
