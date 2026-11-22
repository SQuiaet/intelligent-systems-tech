"""Точка входа для запуска ЛР 2 (ML-пайплайн: полный датасет и чанки)."""

from __future__ import annotations

import argparse
from pathlib import Path

from isdt.pipelines.lab2 import run_lab2_pipeline


def main() -> None:
    parser = argparse.ArgumentParser(description="Запуск ЛР 2: ML-пайплайн CIFAR-10")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/lab2_config.json"),
        help="Путь к JSON-конфигурации Lab2Config",
    )
    args = parser.parse_args()
    run_lab2_pipeline(args.config)
    print("ЛР 2 успешно выполнена. Артефакты сохранены в reports/LAB2/")


if __name__ == "__main__":
    main()
