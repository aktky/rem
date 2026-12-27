"""Append-only R2 sync via rclone (including rclone crypt) with client-side safety fuses."""

from __future__ import annotations

import dataclasses
import datetime
import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

DEFAULT_DAILY_MAX_FILES = 64
DEFAULT_DAILY_MAX_MB = 128.0
DEFAULT_WARN_GB = 8.0
DEFAULT_STOP_GB = 9.0


@dataclasses.dataclass
class SyncResult:
    direction: str
    remote: str
    files_transferred: int
    bytes_transferred: int
    total_local_sot_gb: float
    warning: str | None = None


def compute_dir_stats(root: Path) -> tuple[int, int]:
    files = 0
    total_bytes = 0
    if not root.is_dir():
        return 0, 0
    for entry in root.iterdir():
        if not entry.is_dir() or entry.name.startswith((".", "_")):
            continue
        for p in entry.rglob("*"):
            if p.is_file() and not p.name.endswith(".tmp"):
                files += 1
                total_bytes += p.stat().st_size
    return files, total_bytes


def _load_sync_state(state_path: Path) -> dict[str, Any]:
    if not state_path.is_file():
        return {"day": "", "pushed_files": 0, "pushed_bytes": 0, "uploaded_relpaths": []}
    try:
        data = json.loads(state_path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return data
    except (json.JSONDecodeError, OSError):
        pass
    return {"day": "", "pushed_files": 0, "pushed_bytes": 0, "uploaded_relpaths": []}


def _save_sync_state(state_path: Path, data: dict[str, Any]) -> None:
    state_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = state_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(state_path)


def _is_local_remote(remote: str) -> bool:
    return ":" not in remote or remote.startswith("/")


def _copy_tree_local(src: Path, dst: Path, ignore_existing: bool = True) -> tuple[int, int]:
    copied_files = 0
    copied_bytes = 0
    if not src.is_dir():
        return 0, 0
    for p in sorted(src.rglob("*")):
        if not p.is_file() or p.name.endswith(".tmp"):
            continue
        rel = p.relative_to(src)
        target = dst / rel
        if ignore_existing and target.exists():
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(target.suffix + ".tmp")
        shutil.copy2(p, tmp)
        tmp.replace(target)
        copied_files += 1
        copied_bytes += p.stat().st_size
    return copied_files, copied_bytes


def _run_rclone_copy(src: str, dst: str, *, ignore_existing: bool = True) -> None:
    rclone_bin = shutil.which("rclone")
    if not rclone_bin:
        raise RuntimeError(
            "rclone not found. Install with `brew install rclone` and configure an R2 (or rclone crypt) remote."
        )
    cmd = [
        rclone_bin,
        "copy",
        src,
        dst,
        "--retries",
        "3",
        "--low-level-retries",
        "3",
        "--exclude",
        "*.tmp",
        "--exclude",
        "_*/**",
    ]
    if ignore_existing:
        cmd.append("--ignore-existing")
    subprocess.run(cmd, check=True)


def push_sot(
    *,
    sot_dir: Path,
    state_dir: Path,
    remote: str,
    host: str,
    daily_max_files: int = DEFAULT_DAILY_MAX_FILES,
    daily_max_mb: float = DEFAULT_DAILY_MAX_MB,
    warn_gb: float = DEFAULT_WARN_GB,
    stop_gb: float = DEFAULT_STOP_GB,
    force: bool = False,
) -> SyncResult:
    """Append-only push of this host's spine/ and world/ objects to R2 (or local remote)."""
    _, total_bytes = compute_dir_stats(sot_dir)
    total_gb = total_bytes / 1_000_000_000.0
    warning: str | None = None
    if total_gb >= stop_gb and not force:
        raise RuntimeError(
            f"Safety fuse tripped: local SoT is {total_gb:.2f} GB (>= {stop_gb:.1f} GB limit). "
            "Pass --force only if intentionally overriding."
        )
    if total_gb >= warn_gb:
        warning = f"SoT size is {total_gb:.2f} GB (approaching 10 GB R2 free tier)."

    state_path = state_dir / "sync_state.json"
    state = _load_sync_state(state_path)
    today = datetime.date.today().isoformat()
    if state.get("day") != today:
        state["day"] = today
        state["pushed_files"] = 0
        state["pushed_bytes"] = 0
    uploaded = set(state.get("uploaded_relpaths") or [])

    pending: list[tuple[Path, str, int]] = []
    host_base = sot_dir / host
    if host_base.is_dir():
        for p in sorted(host_base.rglob("*")):
            if not p.is_file() or p.name.endswith(".tmp"):
                continue
            rel = p.relative_to(sot_dir).as_posix()
            if rel not in uploaded:
                pending.append((p, rel, p.stat().st_size))

    if not pending:
        return SyncResult("push", remote, 0, 0, total_gb, warning)

    pending_bytes = sum(sz for _, _, sz in pending)
    if not force:
        if state["pushed_files"] + len(pending) > daily_max_files:
            raise RuntimeError(
                f"Daily file fuse tripped ({state['pushed_files']} + {len(pending)} > {daily_max_files} files/day). "
                "Use --force for one-time bulk migration."
            )
        if (state["pushed_bytes"] + pending_bytes) / (1024 * 1024) > daily_max_mb:
            raise RuntimeError(
                f"Daily byte fuse tripped ({(state['pushed_bytes'] + pending_bytes)/1048576:.1f} MB > {daily_max_mb:.0f} MB/day). "
                "Use --force for one-time bulk migration."
            )

    remote_clean = remote.rstrip("/")
    if _is_local_remote(remote_clean):
        remote_root = Path(remote_clean).expanduser()
        _copy_tree_local(host_base, remote_root / host, ignore_existing=True)
    else:
        if host_base.is_dir():
            dst = f"{remote_clean}{host}" if remote_clean.endswith(":") else f"{remote_clean}/{host}"
            _run_rclone_copy(str(host_base), dst, ignore_existing=True)

    for _, rel, _ in pending:
        uploaded.add(rel)
    state["pushed_files"] += len(pending)
    state["pushed_bytes"] += pending_bytes
    state["uploaded_relpaths"] = sorted(uploaded)
    _save_sync_state(state_path, state)
    return SyncResult("push", remote, len(pending), pending_bytes, total_gb, warning)


def pull_sot(*, sot_dir: Path, remote: str) -> SyncResult:
    """Pull all hosts' immutable <host>/<YYYY>/<MM>/*.jsonl.zst packs from R2 (or local remote)."""
    remote_clean = remote.rstrip("/")
    before_files, before_bytes = compute_dir_stats(sot_dir)
    sot_dir.mkdir(parents=True, exist_ok=True)
    if _is_local_remote(remote_clean):
        remote_root = Path(remote_clean).expanduser()
        if remote_root.is_dir():
            for entry in sorted(remote_root.iterdir()):
                if not entry.is_dir() or entry.name.startswith((".", "_")):
                    continue
                _copy_tree_local(entry, sot_dir / entry.name, ignore_existing=True)
    else:
        _run_rclone_copy(remote_clean, str(sot_dir), ignore_existing=True)

    after_files, after_bytes = compute_dir_stats(sot_dir)
    return SyncResult(
        direction="pull",
        remote=remote,
        files_transferred=max(0, after_files - before_files),
        bytes_transferred=max(0, after_bytes - before_bytes),
        total_local_sot_gb=after_bytes / 1_000_000_000.0,
    )
