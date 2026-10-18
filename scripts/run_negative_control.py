"""Скрипт для автоматического проведения негативного контроля.

1. Подменяет 1 байт в data_batch_1.
2. Запускает verify_manifest.py и пишет результат в лог.
3. Восстанавливает файл (перераспаковывает).
4. Снова запускает verify_manifest.py и дописывает результат в лог.
"""

from __future__ import annotations

import datetime
import shutil
import subprocess
import sys
from pathlib import Path

RAW_DIR = Path("data/raw")
TARGET_FILE = RAW_DIR / "cifar-10-batches-py" / "data_batch_1"
ARCHIVE = RAW_DIR / "cifar-10-python.tar.gz"
LOG_FILE = Path("reports/lab1/hash_negative_control.log")


def run_verify() -> str:
    """Запускает verify_manifest.py и возвращает его вывод."""
    result = subprocess.run(
        [sys.executable, "scripts/verify_manifest.py"],
        capture_output=True,
        check=False,  # Добавили check=False
        text=True,
        encoding="utf-8",
    )
    return result.stdout + result.stderr


def main() -> None:
    if not TARGET_FILE.exists():
        print(f"Файл {TARGET_FILE} не найден. Сначала скачай и распакуй датасет.")
        sys.exit(1)

    LOG_FILE.parent.mkdir(parents=True, exist_ok=True)

    # 1. Пишем заголовок
    with LOG_FILE.open("w", encoding="utf-8") as f:
        f.write("===== ЛАБ1. НЕГАТИВНЫЙ КОНТРОЛЬ: подмена файла данных =====\n")
        f.write(f"Дата: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Файл: {TARGET_FILE.as_posix()}\n")
        f.write("Действие: инвертирован младший байт (XOR 0xFF)\n\n")

    # 2. Подмена файла
    print("Подменяем 1 байт в data_batch_1...")
    data = bytearray(TARGET_FILE.read_bytes())
    data[0] = data[0] ^ 0xFF  # Инвертируем младший байт
    TARGET_FILE.write_bytes(data)

    # 3. Проверяем, что верификатор ловит ошибку
    print("Запускаем верификацию (ожидаем ошибку)...")
    out1 = run_verify()
    print(out1)

    with LOG_FILE.open("a", encoding="utf-8") as f:
        f.write("--- Результат верификации после подмены ---\n")
        f.write(out1 + "\n")

    # 4. Восстановление файла
    print("Восстанавливаем файл (распаковка заново)...")
    if (RAW_DIR / "cifar-10-batches-py").exists():
        shutil.rmtree(RAW_DIR / "cifar-10-batches-py")

    # Запускаем download_cifar10.py, чтобы распаковать архив заново
    subprocess.run([sys.executable, "scripts/download_cifar10.py"], check=True)

    # 5. Проверяем, что верификатор снова всё видит
    print("Запускаем верификацию после восстановления (ожидаем успех)...")
    out2 = run_verify()
    print(out2)

    with LOG_FILE.open("a", encoding="utf-8") as f:
        f.write("--- Восстановление файла ---\n")
        f.write("OK: CIFAR-10 распакован заново\n\n")
        f.write("--- Результат повторной верификации ---\n")
        f.write(out2 + "\n")

    print(f"\nГотово! Лог сохранен в {LOG_FILE}")


if __name__ == "__main__":
    main()
