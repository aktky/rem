"""Layer 2 deterministic projection: Spine packs -> normalized sessions, turns, and file events."""

from __future__ import annotations

import dataclasses
import datetime
import json
import re
from pathlib import Path
from typing import Any

from rem import SIDE_CHAT_LINK_LINE, codex
from rem.projects import DEFAULT_OWNER, resolve_project_from_path
from rem.zstd_io import iter_jsonl_zst

LOCAL_TZ = datetime.datetime.now().astimezone().tzinfo or datetime.timezone.utc

_REM_VIEW_RE = re.compile(r"<rem-view\b[^>]*>[\s\S]*?</rem-view>", re.IGNORECASE)
_CODEX_BOILERPLATE_RE = re.compile(
    r"<(?:environment_context|INSTRUCTIONS|permissions instructions|subagent_notification|collaboration_mode)>[\s\S]*?</(?:environment_context|INSTRUCTIONS|permissions instructions|subagent_notification|collaboration_mode)>",
    re.IGNORECASE,
)
_CLAUDE_SYS_REMINDER_RE = re.compile(
    r"<(?:system-reminder|local-command-stdout|local-command-caveat)>[\s\S]*?</(?:system-reminder|local-command-stdout|local-command-caveat)>",
    re.IGNORECASE,
)
_AGY_USER_REQ_RE = re.compile(r"<USER_REQUEST>([\s\S]*?)</USER_REQUEST>")
_AGY_SYS_MSG_RE = re.compile(r"<SYSTEM_MESSAGE>[\s\S]*?</SYSTEM_MESSAGE>")
_AGY_META_RE = re.compile(
    r"<(?:ADDITIONAL_METADATA|USER_SETTINGS_CHANGE)>[\s\S]*?</(?:ADDITIONAL_METADATA|USER_SETTINGS_CHANGE)>"
)
_PATCH_FILE_RE = re.compile(r"^\*\*\* (?:Add|Update|Delete) File:\s*(.+)$", re.MULTILINE)
_AGY_PATH_RE = re.compile(r'"(?:Path|TargetFile|AbsolutePath)"\s*:\s*"([^"]+)"')

_FILE_WRITE_TOOLS = frozenset(
    {
        "Write",
        "Edit",
        "MultiEdit",
        "NotebookEdit",
        "apply_patch",
        "fileChange",
        "write_file",
        "edit_file",
        "create_file",
        "replace_in_file",
        "str_replace_editor",
    }
)


@dataclasses.dataclass(frozen=True)
class ProjectedTurn:
    turn_index: int
    line_no: int
    role: str
    timestamp: str | None
    text: str
    has_rem_view: bool


@dataclasses.dataclass(frozen=True)
class FileEvent:
    timestamp: str | None
    tool_name: str
    file_path: str
    action: str
    turn_index: int


@dataclasses.dataclass(frozen=True)
class ProjectedSession:
    episode_id: str
    host: str
    harness: str
    session_id: str
    cwd: str | None
    project_id: str | None
    title: str
    started_at: str
    ended_at: str
    local_day: str
    turns: tuple[ProjectedTurn, ...]
    file_events: tuple[FileEvent, ...]
    is_side_chat: bool
    parent_episode_id: str | None


def _parse_dt(val: str | int | float | None, fallback_iso: str) -> datetime.datetime:
    if isinstance(val, (int, float)):
        num = float(val)
        if num > 1e12:
            num /= 1000.0
        return datetime.datetime.fromtimestamp(num, tz=datetime.timezone.utc)
    if isinstance(val, str) and val.strip():
        raw = val.strip()
        if raw.endswith("Z"):
            raw = raw[:-1] + "+00:00"
        try:
            dt = datetime.datetime.fromisoformat(raw)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=datetime.timezone.utc)
            return dt
        except ValueError:
            pass
    fb = fallback_iso[:-1] + "+00:00" if fallback_iso.endswith("Z") else fallback_iso
    try:
        dt = datetime.datetime.fromisoformat(fb)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=datetime.timezone.utc)
        return dt
    except ValueError:
        return datetime.datetime.now(datetime.timezone.utc)


def _to_iso_utc(dt: datetime.datetime) -> str:
    return dt.astimezone(datetime.timezone.utc).isoformat().replace("+00:00", "Z")


def _strip_rem_views(text: str) -> tuple[str, bool]:
    if "<rem-view" not in text.lower():
        return text.strip(), False
    cleaned = _REM_VIEW_RE.sub("", text).strip()
    return cleaned, True


def _extract_paths_from_tool_input(tool_name: str, inp: Any) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    if tool_name not in _FILE_WRITE_TOOLS:
        return out
    action = "write" if tool_name in ("Write", "write_file", "create_file") else "edit"
    if isinstance(inp, dict):
        for k in ("file_path", "path", "Path", "TargetFile", "notebook_path"):
            v = inp.get(k)
            if isinstance(v, str) and v.strip():
                out.append((v.strip(), action))
        changes = inp.get("changes")
        if isinstance(changes, list):
            for ch in changes:
                if isinstance(ch, dict) and isinstance(ch.get("path"), str):
                    out.append((ch["path"].strip(), str(ch.get("kind") or "edit")))
    elif isinstance(inp, str):
        for m in _PATCH_FILE_RE.finditer(inp):
            out.append((m.group(1).strip(), "edit"))
        if not out:
            try:
                parsed = json.loads(inp)
                if isinstance(parsed, dict):
                    out.extend(_extract_paths_from_tool_input(tool_name, parsed))
            except json.JSONDecodeError:
                pass
    return out


def _project_session_records(
    *,
    host: str,
    harness: str,
    session_id: str,
    records: list[tuple[int, dict[str, Any], dict[str, Any] | None]],
    pack_created_at: str,
    primary_owner: str = DEFAULT_OWNER,
) -> ProjectedSession | None:
    cwd: str | None = None
    explicit_title: str | None = None
    fallback_start: Any = None
    fallback_end: Any = None
    raw_turns: list[tuple[int, str, str | None, str, bool]] = []
    file_events: list[FileEvent] = []

    norm_harness = "codex" if harness == "codex_db" else harness
    parent_id = None
    side = False

    for line_no, obj, meta in records:
        if meta:
            if meta.get("is_side_chat"):
                side = True
                parent_id = meta.get("parent_session_id")
            if not cwd and isinstance(meta.get("cwd"), str):
                cwd = meta["cwd"]
            if not explicit_title and isinstance(meta.get("title"), str):
                explicit_title = meta["title"]
            if fallback_start is None and meta.get("created_at") is not None:
                fallback_start = meta["created_at"]
            if meta.get("updated_at") is not None:
                fallback_end = meta["updated_at"]

        if harness == "claude":
            if side and obj.get("sessionId") and obj["sessionId"] != session_id:
                continue
            if not cwd and isinstance(obj.get("cwd"), str):
                cwd = obj["cwd"]
            rtype = obj.get("type")
            ts = obj.get("timestamp") if isinstance(obj.get("timestamp"), str) else None
            if rtype == "user" and obj.get("isMeta") is not True:
                origin = obj.get("origin")
                if (
                    side and obj.get("queueTranscriptOnly")
                    and isinstance(origin, dict) and origin.get("kind") == "task-notification"
                ):
                    continue
                msg = obj.get("message") or {}
                content = msg.get("content") if isinstance(msg, dict) else None
                parts: list[str] = []
                if isinstance(content, str):
                    parts.append(content)
                elif isinstance(content, list):
                    for b in content:
                        if isinstance(b, dict) and b.get("type") == "text":
                            parts.append(str(b.get("text") or ""))
                joined = _CLAUDE_SYS_REMINDER_RE.sub("", "\n".join(parts))
                cleaned, had_view = _strip_rem_views(joined)
                if cleaned:
                    raw_turns.append((line_no, "user", ts, cleaned, had_view))
            elif rtype == "assistant":
                msg = obj.get("message") or {}
                content = msg.get("content") if isinstance(msg, dict) else None
                if isinstance(content, list):
                    tparts: list[str] = []
                    for b in content:
                        if not isinstance(b, dict):
                            continue
                        bt = b.get("type")
                        if bt == "text":
                            tparts.append(str(b.get("text") or ""))
                        elif bt == "tool_use":
                            tname = str(b.get("name") or "")
                            for fp, act in _extract_paths_from_tool_input(tname, b.get("input")):
                                file_events.append(FileEvent(ts, tname, fp, act, len(raw_turns)))
                    cleaned, had_view = _strip_rem_views("\n".join(tparts))
                    if cleaned:
                        raw_turns.append((line_no, "assistant", ts, cleaned, had_view))

        elif harness == "codex":
            rtype = obj.get("type")
            ts = obj.get("timestamp") if isinstance(obj.get("timestamp"), str) else None
            payload = obj.get("payload")
            if not isinstance(payload, dict):
                continue
            if rtype in ("session_meta", "turn_context"):
                if rtype == "session_meta" and (parent := codex.side_parent(payload)):
                    side = True
                    parent_id = parent
                if not cwd and isinstance(payload.get("cwd"), str):
                    cwd = payload["cwd"]
                if rtype == "session_meta" and isinstance(payload.get("timestamp"), str):
                    fallback_start = payload["timestamp"]
            elif rtype == "response_item":
                ptype = payload.get("type")
                if ptype == "message":
                    role = payload.get("role")
                    if role not in ("user", "assistant"):
                        continue
                    if parent_id and codex.is_side_instruction(payload, parent_id):
                        continue
                    content = payload.get("content")
                    parts = []
                    if isinstance(content, str):
                        parts.append(content)
                    elif isinstance(content, list):
                        for b in content:
                            if isinstance(b, dict) and b.get("type") in ("input_text", "output_text", "text"):
                                parts.append(str(b.get("text") or ""))
                    joined = "\n".join(parts)
                    if role == "user":
                        joined = _CODEX_BOILERPLATE_RE.sub("", joined).strip()
                        if joined.startswith("# AGENTS.md instructions for "):
                            continue
                    cleaned, had_view = _strip_rem_views(joined)
                    if cleaned:
                        raw_turns.append((line_no, role, ts, cleaned, had_view))
                elif ptype in ("function_call", "custom_tool_call"):
                    tname = str(payload.get("name") or "")
                    targs = payload.get("arguments") or payload.get("input")
                    for fp, act in _extract_paths_from_tool_input(tname, targs):
                        file_events.append(FileEvent(ts, tname, fp, act, len(raw_turns)))

        elif harness == "codex_db":
            itype = obj.get("item_type")
            cms = obj.get("created_at_ms")
            item = obj.get("item")
            if not isinstance(item, dict):
                continue
            ts = _to_iso_utc(_parse_dt(cms, pack_created_at)) if cms is not None else None
            if itype == "userMessage":
                parts = []
                content = item.get("content")
                if isinstance(content, list):
                    for b in content:
                        if isinstance(b, dict) and isinstance(b.get("text"), str):
                            parts.append(b["text"])
                elif isinstance(content, str):
                    parts.append(content)
                joined = _CODEX_BOILERPLATE_RE.sub("", "\n".join(parts)).strip()
                if joined and not joined.startswith("# AGENTS.md instructions for "):
                    cleaned, had_view = _strip_rem_views(joined)
                    if cleaned:
                        raw_turns.append((line_no, "user", ts, cleaned, had_view))
            elif itype == "agentMessage":
                txt = item.get("text")
                if isinstance(txt, str):
                    cleaned, had_view = _strip_rem_views(txt)
                    if cleaned:
                        raw_turns.append((line_no, "assistant", ts, cleaned, had_view))
            elif itype == "fileChange":
                for fp, act in _extract_paths_from_tool_input("fileChange", item):
                    file_events.append(FileEvent(ts, "fileChange", fp, act, len(raw_turns)))
            elif itype == "commandExecution" and not cwd and isinstance(item.get("cwd"), str):
                cwd = item["cwd"]

        elif harness == "grok":
            rtype = obj.get("type")
            if rtype == "user" and not obj.get("synthetic_reason"):
                content = obj.get("content")
                parts = []
                if isinstance(content, str):
                    parts.append(content)
                elif isinstance(content, list):
                    for b in content:
                        if isinstance(b, dict) and isinstance(b.get("text"), str):
                            parts.append(b["text"])
                cleaned, had_view = _strip_rem_views("\n".join(parts))
                if cleaned:
                    raw_turns.append((line_no, "user", None, cleaned, had_view))
            elif rtype == "assistant":
                content = obj.get("content")
                if isinstance(content, str):
                    cleaned, had_view = _strip_rem_views(content)
                    if cleaned:
                        raw_turns.append((line_no, "assistant", None, cleaned, had_view))

        elif harness == "agy":
            rtype = obj.get("type")
            ts = obj.get("created_at") if isinstance(obj.get("created_at"), str) else None
            content = obj.get("content")
            if not isinstance(content, str) or not content.strip():
                continue
            if rtype == "USER_INPUT":
                if side and obj.get("source") != "USER_EXPLICIT":
                    continue
                m = _AGY_USER_REQ_RE.search(content)
                if m:
                    user_text = m.group(1)
                else:
                    stripped = _AGY_SYS_MSG_RE.sub("", _AGY_META_RE.sub("", content)).strip()
                    if not stripped or "<SYSTEM_MESSAGE>" in content:
                        continue
                    user_text = stripped
                cleaned, had_view = _strip_rem_views(user_text)
                if cleaned:
                    raw_turns.append((line_no, "user", ts, cleaned, had_view))
            elif rtype == "PLANNER_RESPONSE":
                cleaned, had_view = _strip_rem_views(content)
                if cleaned:
                    raw_turns.append((line_no, "assistant", ts, cleaned, had_view))
            elif rtype == "GENERIC":
                for tname in ("write_file", "edit_file"):
                    if tname in content:
                        for pm in _AGY_PATH_RE.finditer(content):
                            act = "write" if tname == "write_file" else "edit"
                            file_events.append(FileEvent(ts, tname, pm.group(1), act, len(raw_turns)))

    merged: list[ProjectedTurn] = []
    for line_no, role, ts, text, had_view in raw_turns:
        if merged and merged[-1].role == role:
            prev = merged[-1]
            if text != prev.text:
                merged[-1] = ProjectedTurn(
                    turn_index=prev.turn_index,
                    line_no=prev.line_no,
                    role=role,
                    timestamp=prev.timestamp or ts,
                    text=prev.text + "\n\n" + text,
                    has_rem_view=prev.has_rem_view or had_view,
                )
        else:
            merged.append(
                ProjectedTurn(
                    turn_index=len(merged),
                    line_no=line_no,
                    role=role,
                    timestamp=ts,
                    text=text,
                    has_rem_view=had_view,
                )
            )

    if not merged or not any(t.role == "user" for t in merged):
        return None

    first_ts = next((t.timestamp for t in merged if t.timestamp), None) or fallback_start
    last_ts = next((t.timestamp for t in reversed(merged) if t.timestamp), None) or fallback_end or first_ts
    start_dt = _parse_dt(first_ts, pack_created_at)
    end_dt = _parse_dt(last_ts, pack_created_at)
    if end_dt < start_dt:
        end_dt = start_dt

    proj_ref = resolve_project_from_path(cwd, primary_owner)
    project_id = proj_ref.project_id if proj_ref else None
    if not project_id:
        for fe in file_events:
            pr = resolve_project_from_path(fe.file_path, primary_owner)
            if pr:
                project_id = pr.project_id
                break

    if explicit_title and explicit_title.strip():
        title = re.sub(r"\s+", " ", explicit_title.strip())[:140]
    else:
        first_user = next((t.text for t in merged if t.role == "user"), "")
        title = re.sub(r"\s+", " ", first_user.splitlines()[0] if first_user else session_id)[:140]

    return ProjectedSession(
        episode_id=f"{host}:{norm_harness}:{session_id}",
        host=host,
        harness=norm_harness,
        session_id=session_id,
        cwd=cwd,
        project_id=project_id,
        title=title,
        started_at=_to_iso_utc(start_dt),
        ended_at=_to_iso_utc(end_dt),
        local_day=start_dt.astimezone(LOCAL_TZ).date().isoformat(),
        turns=tuple(merged),
        file_events=tuple(file_events),
        is_side_chat=side,
        parent_episode_id=f"{host}:{norm_harness}:{parent_id}" if parent_id else None,
    )


def project_sot_directory(
    sot_dir: Path, *, primary_owner: str = DEFAULT_OWNER
) -> tuple[list[ProjectedSession], list[tuple[str, str, list[dict[str, Any]]]], int]:
    """Read all <host>/<YYYY>/<MM>/*.jsonl.zst packs under sot_dir and project deterministically."""
    if not sot_dir.is_dir():
        return [], [], 0

    pack_paths: list[Path] = []
    for entry in sorted(sot_dir.iterdir()):
        if not entry.is_dir() or entry.name.startswith((".", "_")):
            continue
        pack_paths.extend(sorted(p for p in entry.rglob("*.jsonl.zst") if p.is_file()))

    grouped: dict[tuple[str, str, str], dict[int, tuple[dict[str, Any], dict[str, Any] | None, str]]] = {}
    repo_snapshots: list[tuple[str, str, list[dict[str, Any]]]] = []

    for pack_path in pack_paths:
        host = "unknown"
        created_at = datetime.datetime.now(datetime.timezone.utc).isoformat().replace("+00:00", "Z")
        for rec in iter_jsonl_zst(pack_path):
            if "_rem_pack" in rec:
                host = str(rec.get("host") or host)
                if isinstance(rec.get("created_at"), str):
                    created_at = rec["created_at"]
                repos = rec.get("repos")
                if isinstance(repos, list) and repos:
                    day = str(rec.get("repos_day") or created_at[:10])
                    repo_snapshots.append((host, day, repos))
                continue
            harness = str(rec.get("h") or "")
            sid = str(rec.get("s") or "")
            line_no = int(rec.get("n") or 0)
            raw = rec.get("raw")
            if not harness or not sid or not isinstance(raw, dict):
                continue
            meta = rec.get("meta") if isinstance(rec.get("meta"), dict) else None
            bucket = grouped.setdefault((host, harness, sid), {})
            if line_no == SIDE_CHAT_LINK_LINE or line_no not in bucket or (meta is not None and bucket[line_no][1] is None):
                bucket[line_no] = (raw, meta, created_at)

    sessions: dict[str, ProjectedSession] = {}
    for (host, harness, sid), by_line in sorted(grouped.items()):
        if harness == "codex":
            link = grouped.get((host, "codex_db", sid), {}).get(SIDE_CHAT_LINK_LINE)
            if link:
                by_line.setdefault(SIDE_CHAT_LINK_LINE, link)
        ordered = [(ln, val[0], val[1]) for ln, val in sorted(by_line.items())]
        pack_ts = next(iter(by_line.values()))[2]
        sess = _project_session_records(
            host=host,
            harness=harness,
            session_id=sid,
            records=ordered,
            pack_created_at=pack_ts,
            primary_owner=primary_owner,
        )
        if sess is None:
            continue
        existing = sessions.get(sess.episode_id)
        if existing is None:
            sessions[sess.episode_id] = sess
        elif len(sess.turns) > len(existing.turns):
            sessions[sess.episode_id] = dataclasses.replace(
                sess,
                is_side_chat=existing.is_side_chat or sess.is_side_chat,
                parent_episode_id=existing.parent_episode_id or sess.parent_episode_id,
            )

    return list(sessions.values()), repo_snapshots, len(pack_paths)
