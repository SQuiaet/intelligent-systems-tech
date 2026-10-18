"""Скрипт для генерации лога precommit_block.log.

Создает временные "плохие" файлы, запускает на них хуки pre-commit,
записывает результаты блокировок в лог в кодировке UTF-8.
"""

from __future__ import annotations

import datetime
import subprocess
from pathlib import Path

LOG_FILE = Path("reports/lab1/precommit_block.log")
NEG_DIR = Path("_negative")


def run_cmd(args: list[str]) -> str:
    """Запускает команду и возвращает stdout + stderr."""
    result = subprocess.run(
        args,
        capture_output=True,
        check=False,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    # pre-commit возвращает код 1 при ошибке, это нормально для контроля
    return result.stdout + result.stderr


def main() -> None:
    NEG_DIR.mkdir(exist_ok=True)
    LOG_FILE.parent.mkdir(parents=True, exist_ok=True)

    # Создаем "плохие" файлы
    (NEG_DIR / "bad_style.py").write_text(
        "import os,sys\nx=1\ndef f( a,b ):\n    return a+b\ny = undefined_name\n",
        encoding="utf-8",
    )
    (NEG_DIR / "secret_test.py").write_text(
        'AWS_ACCESS_KEY_ID = "AKIAIOSFODNN7EXAMPLE"\n'
        'AWS_SECRET_ACCESS_KEY = "wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY"\n',
        encoding="utf-8",
    )
    # 600 КБ мусора для проверки размера
    big_file = NEG_DIR / "big_file.bin"
    big_file.write_bytes(b"\x00" * (600 * 1024))

    # Пишем шапку лога
    with LOG_FILE.open("w", encoding="utf-8") as f:
        f.write("===== ЛАБ1. НЕГАТИВНЫЕ КОНТРОЛИ pre-commit =====\n")
        f.write(f"Дата: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write("Хуки: ruff, detect-secrets, check-added-large-files\n\n")

    # 1. Ruff
    print("Запуск контроля 1: ruff...")
    cmd_ruff = [
        "uv",
        "run",
        "pre-commit",
        "run",
        "ruff",
        "--files",
        "_negative/bad_style.py",
    ]
    out_ruff = run_cmd(cmd_ruff)
    with LOG_FILE.open("a", encoding="utf-8") as f:
        f.write("===== КОНТРОЛЬ 1: код с ошибкой стиля =====\n")
        f.write("Файл: _negative/bad_style.py\n")
        f.write(f"Команда: {' '.join(cmd_ruff)}\n")
        f.write(out_ruff + "\n")

    # 2. Detect-Secrets
    print("Запуск контроля 2: detect-secrets...")
    cmd_secrets = [
        "uv",
        "run",
        "pre-commit",
        "run",
        "detect-secrets",
        "--files",
        "_negative/secret_test.py",
    ]
    out_secrets = run_cmd(cmd_secrets)
    with LOG_FILE.open("a", encoding="utf-8") as f:
        f.write("===== КОНТРОЛЬ 2: файл с секретом =====\n")
        f.write("Файл: _negative/secret_test.py\n")
        f.write(f"Команда: {' '.join(cmd_secrets)}\n")
        f.write(out_secrets + "\n")

        # 3. Large Files (нужно принудительно добавить в git index, т.к. _negative в .gitignore)
    print("Запуск контроля 3: check-added-large-files...")
    subprocess.run(["git", "add", "-f", "_negative/big_file.bin"], check=False)
    cmd_large = [
        "uv",
        "run",
        "pre-commit",
        "run",
        "check-added-large-files",
        "--files",
        "_negative/big_file.bin",
    ]
    out_large = run_cmd(cmd_large)
    subprocess.run(
        ["git", "restore", "--staged", "_negative/big_file.bin"], check=False
    )

    with LOG_FILE.open("a", encoding="utf-8") as f:
        f.write("===== КОНТРОЛЬ 3: бинарный файл сверх размера =====\n")
        f.write("Файл: _negative/big_file.bin\n")
        f.write(f"Команда: {' '.join(cmd_large)}\n")
        f.write(out_large + "\n")

    # Уборка
    print("Удаление временных файлов...")
    import shutil

    shutil.rmtree(NEG_DIR)

    print(f"\nГотово! Лог записан в {LOG_FILE}")


if __name__ == "__main__":
    main()
