"""Zstandard helpers backed by Python 3.14+ stdlib compression.zstd with CLI fallback."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Iterable, Iterator

_stdlib_zstd: Any = None
if sys.version_info >= (3, 14):
    from compression import zstd as _stdlib_zstd


def compress_bytes(data: bytes, level: int = 9) -> bytes:
    if _stdlib_zstd is not None:
        return _stdlib_zstd.compress(data, level=level)
    zstd_bin = shutil.which("zstd")
    if not zstd_bin:
        raise RuntimeError("zstd unavailable (requires Python 3.14+ or zstd CLI)")
    res = subprocess.run(
        [zstd_bin, f"-{level}", "-q", "-c"],
        input=data,
        capture_output=True,
        check=True,
    )
    return res.stdout


def decompress_bytes(data: bytes) -> bytes:
    if _stdlib_zstd is not None:
        return _stdlib_zstd.decompress(data)
    zstd_bin = shutil.which("zstd")
    if not zstd_bin:
        raise RuntimeError("zstd unavailable (requires Python 3.14+ or zstd CLI)")
    res = subprocess.run(
        [zstd_bin, "-d", "-q", "-c"],
        input=data,
        capture_output=True,
        check=True,
    )
    return res.stdout


def write_jsonl_zst(path: Path, records: Iterable[dict[str, Any]], level: int = 9) -> int:
    """Atomically write JSON records as a .jsonl.zst file; return compressed byte size."""
    lines = [
        json.dumps(rec, ensure_ascii=False, separators=(",", ":"))
        for rec in records
    ]
    raw = ("\n".join(lines) + "\n").encode("utf-8") if lines else b""
    compressed = compress_bytes(raw, level=level)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(compressed)
    tmp.replace(path)
    return len(compressed)


def iter_jsonl_zst(path: Path) -> Iterator[dict[str, Any]]:
    """Yield parsed JSON dict records from a .jsonl.zst or plain .jsonl file."""
    data = path.read_bytes()
    if path.suffix == ".zst":
        data = decompress_bytes(data)
    for line in data.decode("utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            yield obj
