"""Точка входа для запуска ЛР 3 (Обучение нейросетевой модели CIFAR-10)."""

from __future__ import annotations

import argparse
from pathlib import Path

from isdt.pipelines.lab3 import run_lab3_pipeline


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Запуск ЛР 3: CNN для CIFAR-10 с шумом меток"
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/lab3_config.json"),
        help="Путь к JSON-конфигурации Lab3Config",
    )
    args = parser.parse_args()
    run_lab3_pipeline(args.config)
    print("ЛР 3 успешно выполнена. Артефакты сохранены в reports/LAB3/")


if __name__ == "__main__":
    main()
