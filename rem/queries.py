"""Stage 0 $0-LLM queries over the disposable local index: now, recall, why, status, show."""

from __future__ import annotations

import datetime
import re
import sqlite3
import subprocess
from pathlib import Path
from typing import Any

from rem.projects import DEFAULT_OWNER, resolve_project_from_path

LOCAL_TZ = datetime.datetime.now().astimezone().tzinfo or datetime.timezone.utc


def wrap_rem_view(cmd: str, body: str) -> str:
    """Wrap CLI output in <rem-view> tags so future rebuilds exclude rem's own output."""
    return f'<rem-view cmd="{cmd}">\n{body.rstrip()}\n</rem-view>'


def _snippet(text: str, query: str | None = None, max_len: int = 240) -> str:
    clean = re.sub(r"\s+", " ", text.strip())
    if len(clean) <= max_len:
        return clean
    if query:
        idx = clean.lower().find(query.lower())
        if idx >= 0:
            start = max(0, idx - max_len // 3)
            end = min(len(clean), start + max_len)
            prefix = "..." if start > 0 else ""
            suffix = "..." if end < len(clean) else ""
            return prefix + clean[start:end] + suffix
    return clean[:max_len] + "..."


def _escape_like(s: str) -> str:
    return s.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def _build_trigram_fts_query(token: str) -> str:
    """Decompose a >=3 char token into 3-gram AND query compatible with FTS5 detail='none'."""
    grams = [token[i : i + 3] for i in range(len(token) - 2)]
    escaped = ['"' + g.replace('"', '""') + '"' for g in grams]
    return " AND ".join(escaped)


def query_recall(
    conn: sqlite3.Connection,
    query: str,
    *,
    project: str | None = None,
    harness: str | None = None,
    role: str | None = None,
    side: bool = False,
    limit: int = 10,
) -> list[dict[str, Any]]:
    """Exact substring search using trigram FTS5 (detail='none') + LIKE verification + 1-2 char fallback."""
    tokens = [t for t in query.strip().split() if t]
    if not tokens:
        return []

    fts_parts = [_build_trigram_fts_query(t) for t in tokens if len(t) >= 3]
    where: list[str] = []
    params: list[Any] = []

    base_sql = (
        "SELECT t.episode_id, t.turn_index, t.role, t.timestamp, t.text, "
        "s.harness, s.project_id, s.local_day, s.title, s.is_side_chat, s.parent_episode_id "
        "FROM turns t JOIN sessions s ON s.episode_id = t.episode_id "
    )
    if fts_parts:
        base_sql += "JOIN turns_fts ON turns_fts.rowid = t.id "
        where.append("turns_fts MATCH ?")
        params.append(" AND ".join(fts_parts))

    for tok in tokens:
        where.append("LOWER(t.text) LIKE ? ESCAPE '\\'")
        params.append(f"%{_escape_like(tok.lower())}%")

    if project:
        where.append("s.project_id = ?")
        params.append(project)
    if harness:
        where.append("s.harness = ?")
        params.append(harness)
    if role:
        where.append("t.role = ?")
        params.append(role)
    if side:
        where.append("s.is_side_chat = 1")

    sql = base_sql + "WHERE " + " AND ".join(where) + " ORDER BY s.ended_at DESC, t.turn_index DESC LIMIT ?"
    params.append(limit)

    rows = conn.execute(sql, params).fetchall()
    return [
        {
            "ref": f"{r['episode_id']}#{r['turn_index']}",
            "episode_id": r["episode_id"],
            "turn_index": r["turn_index"],
            "day": r["local_day"],
            "harness": r["harness"],
            "project": r["project_id"] or "-",
            "role": r["role"],
            "title": r["title"],
            "is_side_chat": bool(r["is_side_chat"]),
            "parent_episode_id": r["parent_episode_id"],
            "snippet": _snippet(r["text"], tokens[0]),
        }
        for r in rows
    ]


def query_now(
    conn: sqlite3.Connection,
    *,
    cwd: str | None = None,
    hours: int = 48,
    limit: int = 8,
    primary_owner: str = DEFAULT_OWNER,
) -> dict[str, Any]:
    """Cross-harness recent handoff view: what was I doing across Claude/Codex/Agy/Grok?"""
    cutoff = (
        datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(hours=hours)
    ).isoformat().replace("+00:00", "Z")
    proj_ref = resolve_project_from_path(cwd, primary_owner) if cwd else None
    project_id = proj_ref.project_id if proj_ref else None

    params: list[Any] = [cutoff]
    sql = "SELECT * FROM sessions WHERE ended_at >= ? "
    if project_id:
        sql += "AND project_id = ? "
        params.append(project_id)
    sql += "ORDER BY ended_at DESC LIMIT ?"
    params.append(limit)
    rows = conn.execute(sql, params).fetchall()

    if not rows:
        params2: list[Any] = []
        sql2 = "SELECT * FROM sessions "
        if project_id:
            sql2 += "WHERE project_id = ? "
            params2.append(project_id)
        sql2 += "ORDER BY ended_at DESC LIMIT ?"
        params2.append(limit)
        rows = conn.execute(sql2, params2).fetchall()

    sessions_out: list[dict[str, Any]] = []
    for r in rows:
        fe_rows = conn.execute(
            "SELECT DISTINCT file_path, action FROM file_events WHERE episode_id = ? ORDER BY id DESC LIMIT 6",
            (r["episode_id"],),
        ).fetchall()
        sessions_out.append(
            {
                "episode_id": r["episode_id"],
                "host": r["host"],
                "harness": r["harness"],
                "project": r["project_id"] or "-",
                "ended_at": r["ended_at"],
                "turns": r["turn_count"],
                "is_side_chat": bool(r["is_side_chat"]),
                "parent_episode_id": r["parent_episode_id"],
                "title": r["title"],
                "last_user": _snippet(r["last_user_text"], max_len=180),
                "last_assistant": _snippet(r["last_assistant_text"], max_len=180),
                "files": [f"{fe['action']}:{Path(fe['file_path']).name}" for fe in fe_rows],
            }
        )

    git_status: list[str] = []
    if cwd and Path(cwd).is_dir():
        try:
            res = subprocess.run(
                ["git", "-C", cwd, "status", "-sb"],
                capture_output=True,
                text=True,
                timeout=2,
            )
            if res.returncode == 0:
                git_status = [ln for ln in res.stdout.splitlines()[:12] if ln.strip()]
        except (OSError, subprocess.SubprocessError):
            pass

    indexed_at = conn.execute("SELECT value FROM meta WHERE key='built_at'").fetchone()
    return {
        "project": project_id,
        "hours": hours,
        "indexed_through": indexed_at["value"] if indexed_at else None,
        "git_status": git_status,
        "sessions": sessions_out,
    }


def query_why(
    conn: sqlite3.Connection,
    path_query: str,
    *,
    cwd: str | None = None,
    limit: int = 10,
) -> dict[str, Any]:
    """Answer 'why is this file like this?' by joining file_events with sessions and user turns."""
    norm = path_query.strip()
    abs_cand = str((Path(cwd) / norm).resolve()) if cwd and not norm.startswith("/") else norm
    like_pat = f"%{_escape_like(norm)}"
    rows = conn.execute(
        """
        SELECT fe.episode_id, fe.timestamp, fe.tool_name, fe.file_path, fe.action, fe.turn_index,
               s.harness, s.project_id, s.local_day, s.title
        FROM file_events fe
        JOIN sessions s ON s.episode_id = fe.episode_id
        WHERE fe.file_path = ? OR fe.file_path LIKE ? ESCAPE '\\'
        ORDER BY fe.timestamp DESC, fe.id DESC
        LIMIT ?
        """,
        (abs_cand, like_pat, limit),
    ).fetchall()

    hits: list[dict[str, Any]] = []
    for r in rows:
        user_turn = conn.execute(
            """
            SELECT turn_index, text FROM turns
            WHERE episode_id = ? AND role = 'user' AND turn_index <= ?
            ORDER BY turn_index DESC LIMIT 1
            """,
            (r["episode_id"], r["turn_index"]),
        ).fetchone()
        hits.append(
            {
                "ref": f"{r['episode_id']}#{user_turn['turn_index'] if user_turn else 0}",
                "day": r["local_day"],
                "harness": r["harness"],
                "project": r["project_id"] or "-",
                "action": f"{r['tool_name']}({r['action']})",
                "file_path": r["file_path"],
                "user_context": _snippet(user_turn["text"], max_len=200) if user_turn else r["title"],
            }
        )

    git_log: list[str] = []
    target_path = Path(abs_cand)
    if target_path.exists():
        try:
            res = subprocess.run(
                ["git", "-C", str(target_path.parent), "log", "-n", "5", "--oneline", "--", str(target_path)],
                capture_output=True,
                text=True,
                timeout=2,
            )
            if res.returncode == 0:
                git_log = [ln for ln in res.stdout.splitlines() if ln.strip()]
        except (OSError, subprocess.SubprocessError):
            pass

    return {"query": path_query, "hits": hits, "git_log": git_log}


def query_status(conn: sqlite3.Connection) -> list[dict[str, Any]]:
    """Simple, deterministic human project activity table (zero Bayesian magic)."""
    all_days = [
        r["local_day"]
        for r in conn.execute("SELECT DISTINCT local_day FROM sessions ORDER BY local_day").fetchall()
    ]
    if not all_days:
        return []
    day_idx = {d: i for i, d in enumerate(all_days)}
    last_idx = len(all_days) - 1
    today = datetime.datetime.now(LOCAL_TZ).date()
    d14 = (today - datetime.timedelta(days=14)).isoformat()
    d60 = (today - datetime.timedelta(days=60)).isoformat()

    rows = conn.execute(
        """
        SELECT project_id,
               COUNT(DISTINCT local_day) AS total_days,
               COUNT(DISTINCT CASE WHEN local_day >= ? THEN local_day END) AS days_14,
               COUNT(DISTINCT CASE WHEN local_day >= ? THEN local_day END) AS days_60,
               COUNT(*) AS episodes,
               MAX(local_day) AS last_day,
               GROUP_CONCAT(DISTINCT harness) AS harnesses
        FROM sessions
        WHERE project_id IS NOT NULL
        GROUP BY project_id
        ORDER BY last_day DESC, days_14 DESC, total_days DESC
        """,
        (d14, d60),
    ).fetchall()

    out: list[dict[str, Any]] = []
    for r in rows:
        gap_opp = last_idx - day_idx.get(r["last_day"], 0)
        if gap_opp <= 5 and r["days_14"] > 0:
            state = "active"
        elif gap_opp <= 18:
            state = "quiet"
        else:
            state = "dormant"
        out.append(
            {
                "project": r["project_id"],
                "state": state,
                "days_total": r["total_days"],
                "days_14": r["days_14"],
                "days_60": r["days_60"],
                "episodes": r["episodes"],
                "gap_opp_days": gap_opp,
                "last_day": r["last_day"],
                "harnesses": r["harnesses"] or "",
            }
        )
    return out


def query_show(
    conn: sqlite3.Connection,
    episode_id: str,
    *,
    start_turn: int = 0,
    end_turn: int | None = None,
) -> dict[str, Any] | None:
    sess = conn.execute("SELECT * FROM sessions WHERE episode_id = ?", (episode_id,)).fetchone()
    if not sess:
        sess = conn.execute(
            "SELECT * FROM sessions WHERE episode_id LIKE ? OR session_id LIKE ? ORDER BY ended_at DESC LIMIT 1",
            (f"%{episode_id}%", f"{episode_id}%"),
        ).fetchone()
    if not sess:
        return None
    params: list[Any] = [sess["episode_id"], start_turn]
    sql = "SELECT turn_index, role, timestamp, text FROM turns WHERE episode_id = ? AND turn_index >= ? "
    if end_turn is not None:
        sql += "AND turn_index <= ? "
        params.append(end_turn)
    sql += "ORDER BY turn_index"
    turns = [dict(r) for r in conn.execute(sql, params).fetchall()]
    children = conn.execute(
        "SELECT episode_id FROM sessions WHERE parent_episode_id = ? ORDER BY started_at, episode_id",
        (sess["episode_id"],),
    )
    return {
        "episode_id": sess["episode_id"],
        "is_side_chat": bool(sess["is_side_chat"]),
        "parent_episode_id": sess["parent_episode_id"],
        "side_chat_ids": [r["episode_id"] for r in children],
        "harness": sess["harness"],
        "project": sess["project_id"],
        "day": sess["local_day"],
        "title": sess["title"],
        "turn_count": sess["turn_count"],
        "turns": turns,
    }
