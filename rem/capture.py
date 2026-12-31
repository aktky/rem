"""Layer 1 SoT capture: human-only 4-harness collector, leaf sanitizer, and world snapshots."""

from __future__ import annotations

import dataclasses
import datetime
import fcntl
import hashlib
import json
import os
import re
import socket
import sqlite3
import subprocess
import urllib.parse
from contextlib import closing
from pathlib import Path
from typing import Any, Iterable, Iterator

from rem import SIDE_CHAT_LINK_LINE, claude
from rem.projects import DEFAULT_OWNER, _make_ref
from rem.redact import redact_text
from rem.zstd_io import decompress_bytes, write_jsonl_zst

PACK_SCHEMA_VERSION = 2
DEFAULT_TOOL_CAP_BYTES = 8192

_OPAQUE_KEYS = frozenset({"signature", "encrypted_content", "encrypted_reasoning"})
_TOOL_OUTPUT_KEYS = frozenset({"output", "stdout", "stderr", "result"})
_BASE64_SAMPLE_RE = re.compile(r"^[A-Za-z0-9+/=\r\n]+$")
_AGY_USER_REQ_RE = re.compile(r"<USER_REQUEST>([\s\S]*?)</USER_REQUEST>")
_AGY_SYS_MSG_RE = re.compile(r"<SYSTEM_MESSAGE>[\s\S]*?</SYSTEM_MESSAGE>")
_AGY_META_RE = re.compile(
    r"<(?:ADDITIONAL_METADATA|USER_SETTINGS_CHANGE)>[\s\S]*?</(?:ADDITIONAL_METADATA|USER_SETTINGS_CHANGE)>"
)


def default_host() -> str:
    return socket.gethostname().split(".", 1)[0].lower()


def local_tz_offset() -> str:
    now = datetime.datetime.now().astimezone()
    off = now.strftime("%z")
    return f"{off[:3]}:{off[3:]}" if len(off) == 5 else "+00:00"


def _sha256_short(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="ignore")).hexdigest()[:16]


def _is_base64_media(val: str) -> bool:
    n = len(val)
    if n < 512:
        return False
    head = val[:120]
    if ";base64," in head or head.startswith(("data:image", "data:application/pdf", "iVBOR", "/9j/", "JVBERi0", "R0lGOD", "UklGR")):
        return True
    sample = val[:512]
    if n >= 2048 and _BASE64_SAMPLE_RE.match(sample) and len(set(sample)) >= 32:
        return True
    return False


def _truncate_tool_text(val: str, cap_bytes: int) -> str:
    if "<rem-view" in val:
        return val
    raw_bytes = val.encode("utf-8", errors="replace")
    if len(raw_bytes) <= cap_bytes:
        return val
    half = max(512, cap_bytes // 2)
    head = raw_bytes[:half].decode("utf-8", errors="ignore")
    tail = raw_bytes[-half:].decode("utf-8", errors="ignore")
    omitted = len(raw_bytes) - (len(head.encode("utf-8")) + len(tail.encode("utf-8")))
    digest = hashlib.sha256(raw_bytes).hexdigest()[:16]
    return f"{head}\n...[omitted {omitted} bytes sha256:{digest}]...\n{tail}"


def sanitize_raw_obj(
    obj: Any,
    *,
    tool_cap_bytes: int = DEFAULT_TOOL_CAP_BYTES,
    in_tool_output: bool = False,
    parent_key: str = "",
) -> Any:
    """Lift opaque/media base64 leaves, cap large tool outputs, and redact secrets."""
    if isinstance(obj, dict):
        rec_type = obj.get("type")
        next_in_tool = in_tool_output or rec_type in (
            "tool_result",
            "function_call_output",
            "custom_tool_call_output",
            "GENERIC",
        )
        out: dict[str, Any] = {}
        for k, v in obj.items():
            if k == "toolUseResult":
                continue
            kl = k.lower()
            if kl in _OPAQUE_KEYS and isinstance(v, str) and len(v) >= 128:
                out[k] = {"_omitted": "opaque", "bytes": len(v), "sha256": _sha256_short(v)}
                continue
            child_in_tool = next_in_tool or (kl in _TOOL_OUTPUT_KEYS)
            out[k] = sanitize_raw_obj(
                v,
                tool_cap_bytes=tool_cap_bytes,
                in_tool_output=child_in_tool,
                parent_key=kl,
            )
        return out
    if isinstance(obj, list):
        return [
            sanitize_raw_obj(
                item,
                tool_cap_bytes=tool_cap_bytes,
                in_tool_output=in_tool_output,
                parent_key=parent_key,
            )
            for item in obj
        ]
    if isinstance(obj, str):
        if _is_base64_media(obj):
            return {"_omitted": "media", "bytes": len(obj), "sha256": _sha256_short(obj)}
        cleaned = redact_text(obj)
        if in_tool_output and tool_cap_bytes > 0:
            cleaned = _truncate_tool_text(cleaned, tool_cap_bytes)
        return cleaned
    return obj


def _iter_json_lines_file(path: Path) -> Iterator[tuple[int, dict[str, Any]]]:
    if path.suffix == ".zst":
        raw_text = decompress_bytes(path.read_bytes()).decode("utf-8", errors="replace")
        lines: Iterable[str] = raw_text.splitlines()
    else:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    for idx, line in enumerate(lines, start=1):
        s = line.strip()
        if not s:
            continue
        try:
            obj = json.loads(s)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            yield idx, obj


def _is_claude_human_session(path: Path, records: list[tuple[int, dict[str, Any]]]) -> bool:
    if path.name.startswith("deleted_") or "/subagents/" in path.as_posix():
        return False
    has_human_user = False
    for _, obj in records:
        if obj.get("isSidechain") is True:
            return False
        if obj.get("entrypoint") == "sdk-cli":
            return False
        if obj.get("turnOrigin") == "sdk":
            return False
        if obj.get("type") == "user" and obj.get("isMeta") is not True:
            msg = obj.get("message") or {}
            content = msg.get("content") if isinstance(msg, dict) else None
            if isinstance(content, str) and content.strip():
                has_human_user = True
            elif isinstance(content, list):
                for b in content:
                    if isinstance(b, dict) and b.get("type") == "text" and str(b.get("text") or "").strip():
                        has_human_user = True
                        break
    return has_human_user


def _should_keep_claude_record(obj: dict[str, Any]) -> bool:
    rtype = obj.get("type")
    if rtype in ("file-history-snapshot", "progress", "api-request-blob"):
        return False
    return True


def _is_codex_human_session(records: list[tuple[int, dict[str, Any]]]) -> tuple[bool, str | None]:
    session_id: str | None = None
    has_user = False
    for _, obj in records:
        rtype = obj.get("type")
        payload = obj.get("payload")
        if not isinstance(payload, dict):
            continue
        if rtype == "session_meta":
            sid = payload.get("id") or payload.get("session_id")
            if sid:
                session_id = str(sid)
            src = payload.get("source")
            orig = str(payload.get("originator") or "")
            if payload.get("parent_thread_id") or (isinstance(src, dict) and "subagent" in src):
                return False, session_id
            if orig == "codex_exec" or src == "exec":
                return False, session_id
        elif rtype == "response_item" and payload.get("type") == "message" and payload.get("role") == "user":
            has_user = True
    return has_user, session_id


def _should_keep_codex_record(obj: dict[str, Any]) -> bool:
    if obj.get("type") == "event_msg":
        payload = obj.get("payload")
        if isinstance(payload, dict) and payload.get("type") in (
            "token_count",
            "agent_message",
            "user_message",
            "item_completed",
        ):
            return False
    return True


_AGY_SIDE_QUESTION = 22
_AGY_ID = re.compile(r"[A-Za-z0-9_-]+")


def _agy_side_links(conn: sqlite3.Connection, columns: set[str]) -> list[tuple[str, str]]:
    source = "AND p.source != 'CORTEX_TRAJECTORY_SOURCE_CLI'" if "source" in columns else ""
    try:
        return conn.execute(
            "SELECT c.conversation_id, c.parent_id FROM conversation_parents c "
            "JOIN conversation_summaries p ON p.conversation_id = c.parent_id "
            f"WHERE p.nesting_depth = 0 AND COALESCE(p.parent_conversation_id, '') = '' {source}"
        ).fetchall()
    except sqlite3.Error:
        return []


def _add_agy_side_questions(
    app: Path, links: list[tuple[str, str]], summaries: dict[Path, dict[str, Any]]
) -> None:
    brain = app / "brain"
    human: dict[str, bool] = {}
    for cid, parent_id in links:
        if not all(isinstance(s, str) and _AGY_ID.fullmatch(s) for s in (cid, parent_id)):
            continue
        parent = summaries.get(brain / parent_id)
        if not parent or parent.get("parent_session_id") or brain / cid in summaries:
            continue
        db = app / "conversations" / f"{cid}.db"
        try:
            with closing(sqlite3.connect(db.absolute().as_uri() + "?mode=ro", uri=True)) as conn:
                if conn.execute("SELECT trajectory_type FROM trajectory_meta").fetchall() != [(_AGY_SIDE_QUESTION,)]:
                    continue
            if parent_id not in human:
                transcript = brain / parent_id / ".system_generated/logs/transcript.jsonl"
                human[parent_id] = _is_agy_human_session(_iter_json_lines_file(transcript), parent)
        except (OSError, sqlite3.Error):
            continue
        if human[parent_id]:
            summaries[brain / cid] = {"cwd": parent["cwd"], "parent_session_id": parent_id}


def _load_agy_summaries(db_paths: list[Path]) -> dict[Path, dict[str, Any]]:
    out: dict[Path, dict[str, Any]] = {}
    for db_path in db_paths:
        if not db_path.is_file():
            continue
        try:
            with closing(sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)) as conn:
                columns = {row[1] for row in conn.execute("PRAGMA table_info(conversation_summaries)")}
                if "non_top_level" not in columns and db_path.parent.name == "antigravity-cli":
                    continue
                flag = "non_top_level" if "non_top_level" in columns else "0"
                rows = conn.execute(
                    "SELECT conversation_id, title, workspace_uris, nesting_depth, parent_conversation_id, "
                    f"{flag} FROM conversation_summaries"
                ).fetchall()
                links = _agy_side_links(conn, columns) if db_path.parent.name == "antigravity" else []
        except sqlite3.Error:
            continue
        for cid, title, ws_raw, depth, parent_id, non_top_level in rows:
            if not isinstance(cid, str) or not _AGY_ID.fullmatch(cid) or non_top_level not in (0, 1):
                continue
            ws_path: str | None = None
            if isinstance(ws_raw, str) and ws_raw.strip():
                try:
                    uris = json.loads(ws_raw)
                    if isinstance(uris, list) and uris:
                        first = str(uris[0])
                        ws_path = urllib.parse.unquote(
                            first[len("file://") :] if first.startswith("file://") else first
                        )
                except json.JSONDecodeError:
                    ws_path = ws_raw
            is_sub = bool(parent_id) or (isinstance(depth, int) and depth > 0)
            out[db_path.parent / "brain" / cid] = {
                "cwd": ws_path,
                "title": str(title) if title else None,
                "is_subagent": is_sub,
                "non_top_level": bool(non_top_level),
            }
        _add_agy_side_questions(db_path.parent, links, out)
    return out


def _is_agy_human_session(records: Iterable[tuple[int, dict[str, Any]]], meta: dict[str, Any]) -> bool:
    if meta.get("is_subagent") or meta.get("non_top_level"):
        return False
    cwd = meta.get("cwd") or ""
    if cwd.startswith(("/private/var/folders/", "/var/folders/", "/tmp/agy-")):
        return False
    for _, obj in records:
        if obj.get("type") != "USER_INPUT":
            continue
        if meta.get("parent_session_id") and obj.get("source") != "USER_EXPLICIT":
            continue
        content = obj.get("content")
        if not isinstance(content, str) or not content.strip():
            continue
        if request := _AGY_USER_REQ_RE.search(content):
            if request.group(1).strip():
                return True
            continue
        stripped = _AGY_SYS_MSG_RE.sub("", _AGY_META_RE.sub("", content)).strip()
        if stripped and "<SYSTEM_MESSAGE>" not in content:
            return True
    return False


@dataclasses.dataclass
class CaptureStats:
    host: str
    pack_path: str | None
    pack_bytes: int
    records_written: int
    sessions_captured: int
    sessions_skipped_non_human: int
    files_unchanged: int
    repos_embedded: int = 0


def _load_capture_state(state_path: Path) -> dict[str, Any]:
    if not state_path.is_file():
        return {"seq": 0, "files": {}, "codex_db_threads": {}, "last_repos_day": ""}
    try:
        data = json.loads(state_path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            data.setdefault("seq", 0)
            data.setdefault("files", {})
            data.setdefault("codex_db_threads", {})
            data.setdefault("last_repos_day", "")
            return data
    except (json.JSONDecodeError, OSError):
        pass
    return {"seq": 0, "files": {}, "codex_db_threads": {}, "last_repos_day": ""}


def _save_capture_state(state_path: Path, state: dict[str, Any]) -> None:
    state_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = state_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(state_path)


def discover_live_sources(home_dir: Path | None = None) -> dict[str, list[Path]]:
    """Locate live session files for Claude Code, Codex, Grok, and Antigravity."""
    home = (home_dir or Path.home()).expanduser()
    claude_files: list[Path] = []
    croot = home / ".claude" / "projects"
    if croot.is_dir():
        for p in sorted(croot.rglob("*.jsonl")):
            if p.is_file() and not p.name.startswith("deleted_") and "/subagents/" not in p.as_posix():
                claude_files.append(p)

    desktop = home / "Library/Application Support/Claude/claude-code-sessions"
    codex_files: list[Path] = []
    for sub in (".codex/sessions", ".codex/archived_sessions"):
        cdir = home / sub
        if cdir.is_dir():
            for pat in ("*.jsonl", "*.jsonl.zst"):
                for p in sorted(cdir.rglob(pat)):
                    if p.is_file():
                        codex_files.append(p)

    codex_dbs = sorted((home / ".codex").glob("thread_history_*.sqlite")) if (home / ".codex").is_dir() else []

    grok_files: list[Path] = []
    gdir = home / ".grok" / "sessions"
    if gdir.is_dir():
        for p in sorted(gdir.rglob("chat_history.jsonl")):
            if p.is_file():
                grok_files.append(p)

    agy_files: list[Path] = []
    for sub in (".gemini/antigravity-cli/brain", ".gemini/antigravity/brain"):
        adir = home / sub
        if adir.is_dir():
            for p in sorted(adir.glob("*/.system_generated/logs/transcript.jsonl")):
                if p.is_file():
                    agy_files.append(p)

    agy_dbs = [
        p
        for p in (
            home / ".gemini/antigravity-cli/conversation_summaries.db",
            home / ".gemini/antigravity/conversation_summaries.db",
        )
        if p.is_file()
    ]

    return {
        "claude": claude_files,
        "claude_desktop": sorted(desktop.glob("*/*/*.json")),
        "codex": codex_files,
        "codex_db": codex_dbs,
        "grok": grok_files,
        "agy": agy_files,
        "agy_db": agy_dbs,
    }


def _collect_and_advance_cursors(
    sources: dict[str, list[Path]],
    *,
    state: dict[str, Any],
    tool_cap_bytes: int,
    base_root: Path,
) -> tuple[list[dict[str, Any]], int, int, int]:
    file_cursors: dict[str, dict[str, Any]] = state["files"]
    db_cursors: dict[str, int] = state["codex_db_threads"]
    emitted: list[dict[str, Any]] = []
    sessions_captured = 0
    sessions_skipped = 0
    files_unchanged = 0
    seen_codex_sids: set[str] = set()
    side_chats = state.setdefault("side_chats", {})

    def _link_side(harness: str, sid: str, parent: str | None, cwd: str | None = None) -> bool:
        key = f"{harness}:{sid}"
        previous = side_chats.get(key, {})
        meta = {
            "is_side_chat": True,
            "parent_session_id": redact_text(parent) if parent else previous.get("parent_session_id"),
        }
        if cwd or previous.get("cwd"):
            meta["cwd"] = redact_text(cwd) if cwd else previous["cwd"]
        if previous == meta:
            return False
        emitted.append({"h": harness, "s": sid, "n": SIDE_CHAT_LINK_LINE, "raw": {}, "meta": meta})
        side_chats[key] = meta
        return True

    def _rel(p: Path) -> str:
        try:
            return p.relative_to(base_root).as_posix()
        except ValueError:
            return p.as_posix()

    def _unchanged(p: Path, key: str) -> tuple[bool, os.stat_result]:
        st = p.stat()
        prev = file_cursors.get(key)
        if prev and prev.get("mtime_ns") == st.st_mtime_ns and prev.get("size") == st.st_size:
            return True, st
        return False, st

    claude_sides = claude.load_side_chats(sources.get("claude_desktop", []))
    for path in sources.get("claude", []):
        key = _rel(path)
        same, st = _unchanged(path, key)
        sid = path.stem
        known = side_chats.get(f"claude:{sid}")
        side = sid in claude_sides or known is not None
        needs_link = side and (not known or (not known.get("parent_session_id") and claude_sides.get(sid)))
        if (same and not needs_link) or st.st_size == 0:
            files_unchanged += 1
            continue
        records = list(_iter_json_lines_file(path))
        prev = file_cursors.get(key, {})
        prev_line = 0 if prev.get("skip") else int(prev.get("last_line", 0))
        if not _is_claude_human_session(path, records):
            sessions_skipped += 1
            file_cursors[key] = {"mtime_ns": st.st_mtime_ns, "size": st.st_size, "last_line": len(records), "skip": True}
            continue
        added = 0
        if side:
            parent = claude.side_parent(records, sid, claude_sides.get(sid))
            added += _link_side("claude", sid, parent)
        for line_no, obj in records:
            if line_no <= prev_line or not _should_keep_claude_record(obj):
                continue
            if side and obj.get("sessionId") and obj["sessionId"] != sid:
                continue
            emitted.append(
                {
                    "h": "claude",
                    "s": sid,
                    "n": line_no,
                    "src": key,
                    "raw": sanitize_raw_obj(obj, tool_cap_bytes=tool_cap_bytes),
                }
            )
            added += 1
        if added:
            sessions_captured += 1
        file_cursors[key] = {"mtime_ns": st.st_mtime_ns, "size": st.st_size, "last_line": records[-1][0] if records else prev_line}

    for path in sources.get("codex", []):
        key = _rel(path)
        same, st = _unchanged(path, key)
        if same or st.st_size == 0:
            files_unchanged += 1
            prev_sid = (file_cursors.get(key) or {}).get("sid")
            if prev_sid:
                seen_codex_sids.add(str(prev_sid))
            continue
        records = list(_iter_json_lines_file(path))
        is_human, detected_sid = _is_codex_human_session(records)
        sid = detected_sid or path.stem.removesuffix(".jsonl")
        seen_codex_sids.add(sid)
        prev = file_cursors.get(key, {})
        prev_line = 0 if prev.get("skip") else int(prev.get("last_line", 0))
        if not is_human:
            sessions_skipped += 1
            file_cursors[key] = {"mtime_ns": st.st_mtime_ns, "size": st.st_size, "last_line": len(records), "sid": sid, "skip": True}
            continue
        added = 0
        for line_no, obj in records:
            if line_no <= prev_line or not _should_keep_codex_record(obj):
                continue
            emitted.append(
                {
                    "h": "codex",
                    "s": sid,
                    "n": line_no,
                    "src": key,
                    "raw": sanitize_raw_obj(obj, tool_cap_bytes=tool_cap_bytes),
                }
            )
            added += 1
        if added:
            sessions_captured += 1
        file_cursors[key] = {"mtime_ns": st.st_mtime_ns, "size": st.st_size, "last_line": records[-1][0] if records else prev_line, "sid": sid}

    for db_path in sources.get("codex_db", []):
        if not db_path.is_file():
            continue
        key = _rel(db_path)
        same, st = _unchanged(db_path, key)
        if same and not db_cursors:
            files_unchanged += 1
            continue
        state_meta: dict[str, dict[str, Any]] = {}
        for sdb in sorted(db_path.parent.glob("state_*.sqlite")):
            try:
                with closing(sqlite3.connect(f"file:{sdb}?mode=ro", uri=True)) as sconn:
                    columns = {row[1] for row in sconn.execute("PRAGMA table_info(threads)")}
                    parent_col = "attached_thread_parent_id" if "attached_thread_parent_id" in columns else "NULL"
                    for tid, orig, src, cwd, title, cat, uat, parent in sconn.execute(
                        f"SELECT id, originator, source, cwd, title, created_at, updated_at, {parent_col} FROM threads"
                    ):
                        state_meta[str(tid)] = {
                            "orig": str(orig or ""),
                            "src": str(src or ""),
                            "cwd": str(cwd) if cwd else None,
                            "title": str(title) if title else None,
                            "created_at": cat,
                            "updated_at": uat,
                            "parent": parent if isinstance(parent, str) and parent != tid else None,
                        }
            except sqlite3.Error:
                continue
        linked = set()
        for tid in sorted(db_cursors.keys() - seen_codex_sids):
            sm = state_meta.get(tid, {})
            if sm.get("parent") and _link_side("codex_db", tid, sm["parent"]):
                linked.add(tid)
        sessions_captured += len(linked)
        if same:
            files_unchanged += 1
            continue
        try:
            hconn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
            rows = hconn.execute(
                "SELECT thread_id, created_at_ms, item_type, item_json "
                "FROM thread_items ORDER BY thread_id, rollout_ordinal, rowid"
            ).fetchall()
            hconn.close()
        except sqlite3.Error:
            continue
        grouped: dict[str, list[tuple[Any, str, str]]] = {}
        for tid, cms, itype, ijson in rows:
            grouped.setdefault(str(tid), []).append((cms, str(itype), str(ijson)))
        for tid, items in grouped.items():
            if tid in seen_codex_sids:
                continue
            sm = state_meta.get(tid) or {}
            if "subagent" in sm.get("src", "") or sm.get("orig") == "codex_exec" or sm.get("src") == "exec":
                sessions_skipped += 1
                continue
            prev_n = int(db_cursors.get(tid, 0))
            if len(items) <= prev_n:
                continue
            has_user = any(itype == "userMessage" for _, itype, _ in items)
            if not has_user:
                sessions_skipped += 1
                continue
            if not prev_n and sm.get("parent"):
                _link_side("codex_db", tid, sm["parent"])
            added = 0
            for idx, (cms, itype, ijson) in enumerate(items, start=1):
                if idx <= prev_n:
                    continue
                try:
                    item_obj = json.loads(ijson)
                except json.JSONDecodeError:
                    continue
                rec: dict[str, Any] = {
                    "h": "codex_db",
                    "s": tid,
                    "n": idx,
                    "src": f"{key}#{tid}",
                    "raw": sanitize_raw_obj(
                        {"item_type": itype, "created_at_ms": cms, "item": item_obj},
                        tool_cap_bytes=tool_cap_bytes,
                    ),
                }
                if idx == 1 and sm:
                    rec["meta"] = {
                        "cwd": sm.get("cwd"),
                        "title": redact_text(sm["title"]) if sm.get("title") else None,
                        "created_at": sm.get("created_at"),
                        "updated_at": sm.get("updated_at"),
                    }
                emitted.append(rec)
                added += 1
            if added:
                sessions_captured += int(tid not in linked)
                db_cursors[tid] = len(items)
        file_cursors[key] = {"mtime_ns": st.st_mtime_ns, "size": st.st_size}

    for path in sources.get("grok", []):
        key = _rel(path)
        same, st = _unchanged(path, key)
        if same or st.st_size == 0:
            files_unchanged += 1
            continue
        sdir = path.parent
        summary: dict[str, Any] = {}
        prompt_ctx: dict[str, Any] = {}
        for fname, target in (("summary.json", summary), ("prompt_context.json", prompt_ctx)):
            fp = sdir / fname
            if fp.is_file():
                try:
                    data = json.loads(fp.read_text(encoding="utf-8", errors="replace"))
                    if isinstance(data, dict):
                        target.update(data)
                except (json.JSONDecodeError, OSError):
                    pass
        skind = summary.get("session_kind")
        if skind in ("subagent", "headless") or prompt_ctx.get("is_non_interactive") is True:
            sessions_skipped += 1
            file_cursors[key] = {"mtime_ns": st.st_mtime_ns, "size": st.st_size, "skip": True}
            continue
        records = list(_iter_json_lines_file(path))
        if not any(o.get("type") == "user" and not o.get("synthetic_reason") for _, o in records):
            sessions_skipped += 1
            file_cursors[key] = {"mtime_ns": st.st_mtime_ns, "size": st.st_size, "skip": True}
            continue
        cwd = prompt_ctx.get("working_directory")
        if not isinstance(cwd, str) or not cwd.strip():
            dec = urllib.parse.unquote(sdir.parent.name)
            cwd = dec if dec.startswith("/") else None
        prev_line = int((file_cursors.get(key) or {}).get("last_line", 0))
        sid = sdir.name
        added = 0
        for line_no, obj in records:
            if line_no <= prev_line:
                continue
            rec = {
                "h": "grok",
                "s": sid,
                "n": line_no,
                "src": key,
                "raw": sanitize_raw_obj(obj, tool_cap_bytes=tool_cap_bytes),
            }
            if added == 0 and prev_line == 0:
                rec["meta"] = {
                    "cwd": cwd,
                    "title": redact_text(str(summary["generated_title"])) if summary.get("generated_title") else None,
                    "created_at": summary.get("created_at"),
                    "updated_at": summary.get("updated_at") or summary.get("last_active_at"),
                }
            emitted.append(rec)
            added += 1
        if added:
            sessions_captured += 1
        file_cursors[key] = {"mtime_ns": st.st_mtime_ns, "size": st.st_size, "last_line": records[-1][0] if records else prev_line}

    agy_summaries = _load_agy_summaries(sources.get("agy_db", []))
    for path in sources.get("agy", []):
        key = _rel(path)
        same, st = _unchanged(path, key)
        conversation_dir = path.parents[2]
        meta = agy_summaries.get(conversation_dir)
        if meta is None:
            continue
        sid = conversation_dir.name
        parent = meta.get("parent_session_id")
        known = side_chats.get(f"agy:{sid}", {})
        needs_link = parent and (
            known.get("parent_session_id") != parent or (meta.get("cwd") and not known.get("cwd"))
        )
        if (same and not needs_link) or st.st_size == 0:
            files_unchanged += 1
            continue
        records = list(_iter_json_lines_file(path))
        if not _is_agy_human_session(records, meta):
            sessions_skipped += 1
            if not parent:
                file_cursors[key] = {"mtime_ns": st.st_mtime_ns, "size": st.st_size, "skip": True}
            continue
        prev_line = int((file_cursors.get(key) or {}).get("last_line", 0))
        added = int(_link_side("agy", sid, parent, meta.get("cwd"))) if parent else 0
        for line_no, obj in records:
            if line_no <= prev_line:
                continue
            rec = {
                "h": "agy",
                "s": conversation_dir.name,
                "n": line_no,
                "src": key,
                "raw": sanitize_raw_obj(obj, tool_cap_bytes=tool_cap_bytes),
            }
            if not parent and added == 0 and prev_line == 0:
                rec["meta"] = {
                    "cwd": meta.get("cwd"),
                    "title": redact_text(meta["title"]) if meta.get("title") else None,
                }
            emitted.append(rec)
            added += 1
        if added:
            sessions_captured += 1
        file_cursors[key] = {"mtime_ns": st.st_mtime_ns, "size": st.st_size, "last_line": records[-1][0] if records else prev_line}

    return emitted, sessions_captured, sessions_skipped, files_unchanged


def collect_repo_snapshot(
    home_dir: Path | None = None,
    primary_owner: str = DEFAULT_OWNER,
) -> list[dict[str, Any]]:
    """Collect local ~/src/github.com and ~/dev/github.com repos with branch/HEAD."""
    root = (home_dir or Path.home()).expanduser()
    repos: list[dict[str, Any]] = []
    for sub in ("src/github.com", "dev/github.com"):
        gh = root / sub
        if not gh.is_dir():
            continue
        for owner_dir in sorted(gh.iterdir()):
            if not owner_dir.is_dir() or owner_dir.name.startswith("."):
                continue
            for repo_dir in sorted(owner_dir.iterdir()):
                if not repo_dir.is_dir() or repo_dir.name.startswith("."):
                    continue
                ref = _make_ref(owner_dir.name, repo_dir.name, primary_owner)
                if not ref:
                    continue
                branch: str | None = None
                head: str | None = None
                if (repo_dir / ".git").exists():
                    try:
                        b = subprocess.run(
                            ["git", "-C", str(repo_dir), "rev-parse", "--abbrev-ref", "HEAD"],
                            capture_output=True,
                            text=True,
                            timeout=2,
                        )
                        if b.returncode == 0:
                            branch = b.stdout.strip()
                        h = subprocess.run(
                            ["git", "-C", str(repo_dir), "rev-parse", "--short", "HEAD"],
                            capture_output=True,
                            text=True,
                            timeout=2,
                        )
                        if h.returncode == 0:
                            head = h.stdout.strip()
                    except (OSError, subprocess.SubprocessError):
                        pass
                repos.append(
                    {
                        "project_id": ref.project_id,
                        "kind": ref.kind,
                        "branch": branch,
                        "head": head,
                    }
                )
    return repos


def run_capture(
    *,
    sot_dir: Path,
    state_dir: Path,
    home_dir: Path | None = None,
    host: str | None = None,
    tool_cap_bytes: int = DEFAULT_TOOL_CAP_BYTES,
    include_repos: bool = True,
    primary_owner: str = DEFAULT_OWNER,
    dry_run: bool = False,
    sources_override: dict[str, list[Path]] | None = None,
    base_root_override: Path | None = None,
) -> CaptureStats:
    """Incrementally capture new human-only harness records into <host>/<YYYY>/<MM>/*.jsonl.zst."""
    host_name = host or default_host()
    home = (home_dir or Path.home()).expanduser()
    state_dir.mkdir(parents=True, exist_ok=True)
    lock_fp = (state_dir / "capture.lock").open("w", encoding="utf-8")
    try:
        fcntl.flock(lock_fp.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        lock_fp.close()
        return CaptureStats(
            host=host_name,
            pack_path=None,
            pack_bytes=0,
            records_written=0,
            sessions_captured=0,
            sessions_skipped_non_human=0,
            files_unchanged=0,
            repos_embedded=0,
        )
    try:
        return _run_capture_locked(
            sot_dir=sot_dir,
            state_dir=state_dir,
            home=home,
            host_name=host_name,
            tool_cap_bytes=tool_cap_bytes,
            include_repos=include_repos,
            primary_owner=primary_owner,
            dry_run=dry_run,
            sources_override=sources_override,
            base_root_override=base_root_override,
        )
    finally:
        fcntl.flock(lock_fp.fileno(), fcntl.LOCK_UN)
        lock_fp.close()


def _run_capture_locked(
    *,
    sot_dir: Path,
    state_dir: Path,
    home: Path,
    host_name: str,
    tool_cap_bytes: int,
    include_repos: bool,
    primary_owner: str,
    dry_run: bool,
    sources_override: dict[str, list[Path]] | None,
    base_root_override: Path | None,
) -> CaptureStats:
    state_path = state_dir / "capture_state.json"
    state = _load_capture_state(state_path)
    sources = sources_override if sources_override is not None else discover_live_sources(home)
    base_root = base_root_override or home

    emitted, sessions_cap, sessions_skip, unchanged = _collect_and_advance_cursors(
        sources,
        state=state,
        tool_cap_bytes=tool_cap_bytes,
        base_root=base_root,
    )

    if not emitted:
        if not dry_run:
            _save_capture_state(state_path, state)
        return CaptureStats(
            host=host_name,
            pack_path=None,
            pack_bytes=0,
            records_written=0,
            sessions_captured=0,
            sessions_skipped_non_human=sessions_skip,
            files_unchanged=unchanged,
            repos_embedded=0,
        )

    now_utc = datetime.datetime.now(datetime.timezone.utc)
    today_local = datetime.datetime.now().astimezone().date().isoformat()
    seq = int(state.get("seq", 0)) + 1
    header: dict[str, Any] = {
        "_rem_pack": PACK_SCHEMA_VERSION,
        "host": host_name,
        "tz": local_tz_offset(),
        "created_at": now_utc.isoformat().replace("+00:00", "Z"),
        "seq": seq,
        "tool_cap_bytes": tool_cap_bytes,
        "source": "live",
    }
    repos_embedded = 0
    if include_repos and state.get("last_repos_day") != today_local:
        repos = collect_repo_snapshot(home, primary_owner=primary_owner)
        header["repos"] = repos
        header["repos_day"] = today_local
        repos_embedded = len(repos)

    pack_rel = Path(host_name) / now_utc.strftime("%Y") / now_utc.strftime("%m") / f"{now_utc.strftime('%Y%m%dT%H%M%SZ')}-{seq:06d}.jsonl.zst"
    pack_path = sot_dir / pack_rel

    if dry_run:
        lines = [json.dumps(r, ensure_ascii=False, separators=(",", ":")) for r in [header, *emitted]]
        raw_bytes = ("\n".join(lines) + "\n").encode("utf-8")
        from rem.zstd_io import compress_bytes

        csize = len(compress_bytes(raw_bytes, level=9))
        return CaptureStats(
            host=host_name,
            pack_path=f"(dry-run) {pack_rel}",
            pack_bytes=csize,
            records_written=len(emitted),
            sessions_captured=sessions_cap,
            sessions_skipped_non_human=sessions_skip,
            files_unchanged=unchanged,
            repos_embedded=repos_embedded,
        )

    pack_bytes = write_jsonl_zst(pack_path, [header, *emitted], level=9)
    state["seq"] = seq
    if repos_embedded or (include_repos and state.get("last_repos_day") != today_local):
        state["last_repos_day"] = today_local
    _save_capture_state(state_path, state)
    return CaptureStats(
        host=host_name,
        pack_path=str(pack_path),
        pack_bytes=pack_bytes,
        records_written=len(emitted),
        sessions_captured=sessions_cap,
        sessions_skipped_non_human=sessions_skip,
        files_unchanged=unchanged,
        repos_embedded=repos_embedded,
    )
