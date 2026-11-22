"""Точка входа для запуска ЛР 4 (Анализ ошибок и мультимодальное объединение)."""

from __future__ import annotations

import argparse
from pathlib import Path

from isdt.pipelines.lab4 import run_lab4_pipeline


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Запуск ЛР 4: Оценка и мультимодальность"
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/lab4_config.json"),
        help="Путь к JSON-конфигурации Lab4Config",
    )
    args = parser.parse_args()
    run_lab4_pipeline(args.config)
    print("ЛР 4 успешно выполнена. Артефакты сохранены в reports/LAB4/")


if __name__ == "__main__":
    main()
