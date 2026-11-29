"""Точка входа для запуска ЛР 5 (Генератор синтетических данных и тесты покрытия)."""

from __future__ import annotations

import argparse
from pathlib import Path

from isdt.pipelines.lab5 import run_lab5_pipeline


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Запуск ЛР 5: Генератор синтетических данных"
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/lab5_config.json"),
        help="Путь к JSON-конфигурации Lab5Config",
    )
    args = parser.parse_args()
    run_lab5_pipeline(args.config)
    print("ЛР 5 успешно выполнена. Артефакты сохранены в reports/LAB5/")


if __name__ == "__main__":
    main()
