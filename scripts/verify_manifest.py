"""Проверяет целостность файлов по hash_manifest.json.

Возвращает 0, если всё совпадает; 1, если есть расхождения.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")  # type: ignore[union-attr]

MANIFEST = Path("hash_manifest.json")


def sha256_of(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def main() -> int:
    if not MANIFEST.exists():
        print(f"Манифест не найден: {MANIFEST}", file=sys.stderr)
        return 1

    data = json.loads(MANIFEST.read_text(encoding="utf-8"))
    root = Path(data["root"])
    mismatches = []
    missing = []

    for entry in data["files"]:
        p = root / entry["path"]
        if not p.exists():
            missing.append(entry["path"])
            continue
        actual = sha256_of(p)
        if actual != entry["sha256"]:
            mismatches.append(
                {
                    "path": entry["path"],
                    "expected": entry["sha256"],
                    "actual": actual,
                }
            )

    if not missing and not mismatches:
        print(f"Все {len(data['files'])} файлов совпадают")
        return 0

    for m in missing:
        print(f"ОТСУТСТВУЕТ: {m}", file=sys.stderr)
    for m in mismatches:
        print(f"НЕСОВПАДЕНИЕ: {m['path']}", file=sys.stderr)
        print(f"  ожидалось: {m['expected']}", file=sys.stderr)
        print(f"  получено:  {m['actual']}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
