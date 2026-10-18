"""Скачивание CIFAR-10 и проверка контрольной суммы.

Источник: https://www.cs.toronto.edu/~kriz/cifar.html
Официальная MD5: c58f30108f718f92721af3b95e74349a
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

from torchvision.datasets import CIFAR10

RAW_DIR = Path("data/raw")
EXPECTED_MD5 = "c58f30108f718f92721af3b95e74349a"


def md5_of_file(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    # download=True скачает и распакует
    CIFAR10(root=str(RAW_DIR), train=True, download=True)
    CIFAR10(root=str(RAW_DIR), train=False, download=True)

    archive = RAW_DIR / "cifar-10-python.tar.gz"
    if not archive.exists():
        print(f"Архив не найден: {archive}", file=sys.stderr)
        return 1

    actual = md5_of_file(archive)
    print(f"MD5 архива: {actual}")
    print(f"Ожидаемый:  {EXPECTED_MD5}")
    if actual != EXPECTED_MD5:
        print("ОШИБКА: MD5 не совпадает", file=sys.stderr)
        return 2

    print("OK: CIFAR-10 скачан и проверен")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
