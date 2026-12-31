from __future__ import annotations

import json
from pathlib import Path


def load_side_chats(paths: list[Path]) -> dict[str, str | None]:
    sessions: dict[str, tuple[int, str]] = {}
    children: dict[str, str | None] = {}
    for path in paths:
        try:
            obj = json.loads(path.read_bytes())
        except (OSError, ValueError):
            continue
        if not isinstance(obj, dict):
            continue
        desktop_id = obj.get("sessionId")
        cli_id = obj.get("cliSessionId")
        if not isinstance(cli_id, str) or not cli_id.strip():
            continue
        if isinstance(desktop_id, str) and desktop_id:
            at = obj.get("lastActivityAt")
            entry = (at if isinstance(at, int) else 0, cli_id)
            if desktop_id not in sessions or entry > sessions[desktop_id]:
                sessions[desktop_id] = entry
        origin = obj.get("spawnedFrom")
        if not isinstance(origin, dict) or not all(
            origin.get(key) is True for key in ("sideSession", "userFork", "btw")
        ):
            continue
        parent = origin.get("sessionId") or obj.get("forkedFromSessionId")
        children[cli_id] = parent if isinstance(parent, str) else None

    result = {}
    for child, parent in children.items():
        parent_id = sessions[parent][1] if parent in sessions else None
        result[child] = parent_id if parent_id != child else None
    return result


def side_parent(records: list[tuple[int, dict]], session_id: str, fallback: str | None) -> str | None:
    """Use the last inherited turn before the child starts, even if the parent has since resumed."""
    parent = fallback if fallback != session_id else None
    for _, row in records:
        if row.get("type") not in ("user", "assistant"):
            continue
        sid = row.get("sessionId")
        if sid == session_id:
            break
        if isinstance(sid, str) and sid.strip():
            parent = sid
    return parent
