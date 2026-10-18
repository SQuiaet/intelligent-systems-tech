"""Строит hash_manifest.json для всех файлов в data/raw/.

Для каждого файла: относительный путь, размер, sha256.
Результат сохраняется в hash_manifest.json в корне репозитория.
"""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

RAW_DIR = Path("data/raw")
OUT = Path("hash_manifest.json")


def sha256_of(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    if not RAW_DIR.exists():
        raise SystemExit(f"Нет папки {RAW_DIR}")

    files = []
    for p in sorted(RAW_DIR.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(RAW_DIR).as_posix()
        files.append(
            {
                "path": rel,
                "size_bytes": p.stat().st_size,
                "sha256": sha256_of(p),
            }
        )

    manifest = {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "root": RAW_DIR.as_posix(),
        "hash_algorithm": "sha256",
        "n_files": len(files),
        "files": files,
    }

    OUT.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"Записано: {OUT} ({len(files)} файлов)")


if __name__ == "__main__":
    main()
