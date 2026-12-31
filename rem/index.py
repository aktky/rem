"""Layer 2 Stage 0: disposable, 100% rebuildable local SQLite + compact trigram FTS5 index."""

from __future__ import annotations

import dataclasses
import datetime
import json
import sqlite3
import time
from pathlib import Path

from rem.project import project_sot_directory
from rem.projects import DEFAULT_OWNER

INDEX_SCHEMA_SQL = """
PRAGMA journal_mode = DELETE;
PRAGMA synchronous = OFF;
PRAGMA temp_store = MEMORY;

CREATE TABLE meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE sessions (
    episode_id          TEXT PRIMARY KEY,
    host                TEXT NOT NULL,
    harness             TEXT NOT NULL,
    session_id          TEXT NOT NULL,
    is_side_chat        INTEGER NOT NULL,
    parent_episode_id   TEXT,
    cwd                 TEXT,
    project_id          TEXT,
    title               TEXT NOT NULL,
    started_at          TEXT NOT NULL,
    ended_at            TEXT NOT NULL,
    local_day           TEXT NOT NULL,
    turn_count          INTEGER NOT NULL,
    last_user_text      TEXT NOT NULL,
    last_assistant_text TEXT NOT NULL
);

CREATE INDEX idx_sessions_ended ON sessions(ended_at DESC);
CREATE INDEX idx_sessions_proj_day ON sessions(project_id, local_day);
CREATE INDEX idx_sessions_harness ON sessions(harness);
CREATE INDEX idx_sessions_parent ON sessions(parent_episode_id);

CREATE TABLE turns (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    episode_id   TEXT NOT NULL,
    turn_index   INTEGER NOT NULL,
    line_no      INTEGER NOT NULL,
    role         TEXT NOT NULL,
    timestamp    TEXT,
    text         TEXT NOT NULL,
    has_rem_view INTEGER NOT NULL DEFAULT 0,
    UNIQUE(episode_id, turn_index)
);

CREATE INDEX idx_turns_episode ON turns(episode_id, turn_index);

CREATE VIRTUAL TABLE turns_fts USING fts5(
    text,
    content='turns',
    content_rowid='id',
    tokenize='trigram case_sensitive 0',
    detail='none',
    columnsize=0
);

CREATE TABLE file_events (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    episode_id TEXT NOT NULL,
    timestamp  TEXT,
    project_id TEXT,
    tool_name  TEXT NOT NULL,
    file_path  TEXT NOT NULL,
    action     TEXT NOT NULL,
    turn_index INTEGER NOT NULL
);

CREATE INDEX idx_file_events_path ON file_events(file_path);
CREATE INDEX idx_file_events_ep ON file_events(episode_id);

CREATE TABLE world_repos (
    host       TEXT NOT NULL,
    day        TEXT NOT NULL,
    project_id TEXT NOT NULL,
    kind       TEXT NOT NULL,
    branch     TEXT,
    head       TEXT,
    PRIMARY KEY (host, day, project_id)
);
"""


@dataclasses.dataclass
class RebuildStats:
    db_path: str
    packs_read: int
    repo_snapshots_read: int
    sessions: int
    turns: int
    file_events: int
    elapsed_sec: float
    db_mb: float


def rebuild_index(
    *,
    sot_dir: Path,
    db_path: Path,
    primary_owner: str = DEFAULT_OWNER,
) -> RebuildStats:
    """Deterministically rebuild the local SQLite index from scratch via atomic swap."""
    t0 = time.perf_counter()
    sessions, repo_snapshots, packs_read = project_sot_directory(sot_dir, primary_owner=primary_owner)

    db_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_db = db_path.with_suffix(".sqlite.tmp")
    if tmp_db.exists():
        tmp_db.unlink()

    conn = sqlite3.connect(str(tmp_db))
    total_turns = 0
    total_files = 0
    try:
        conn.executescript(INDEX_SCHEMA_SQL)
        with conn:
            for s in sessions:
                last_user = next((t.text for t in reversed(s.turns) if t.role == "user"), "")
                last_asst = next((t.text for t in reversed(s.turns) if t.role == "assistant"), "")
                conn.execute(
                    """
                    INSERT INTO sessions(
                        episode_id, host, harness, session_id, cwd, project_id,
                        title, started_at, ended_at, local_day, turn_count,
                        last_user_text, last_assistant_text, is_side_chat, parent_episode_id
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        s.episode_id,
                        s.host,
                        s.harness,
                        s.session_id,
                        s.cwd,
                        s.project_id,
                        s.title,
                        s.started_at,
                        s.ended_at,
                        s.local_day,
                        len(s.turns),
                        last_user,
                        last_asst,
                        int(s.is_side_chat),
                        s.parent_episode_id,
                    ),
                )
                for t in s.turns:
                    conn.execute(
                        """
                        INSERT INTO turns(episode_id, turn_index, line_no, role, timestamp, text, has_rem_view)
                        VALUES (?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            s.episode_id,
                            t.turn_index,
                            t.line_no,
                            t.role,
                            t.timestamp,
                            t.text,
                            1 if t.has_rem_view else 0,
                        ),
                    )
                    total_turns += 1
                for fe in s.file_events:
                    conn.execute(
                        """
                        INSERT INTO file_events(episode_id, timestamp, project_id, tool_name, file_path, action, turn_index)
                        VALUES (?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            s.episode_id,
                            fe.timestamp or s.ended_at,
                            s.project_id,
                            fe.tool_name,
                            fe.file_path,
                            fe.action,
                            fe.turn_index,
                        ),
                    )
                    total_files += 1

            conn.execute("INSERT INTO turns_fts(turns_fts) VALUES ('rebuild')")

            for whost, wday, repos in repo_snapshots:
                for r in repos:
                    if not isinstance(r, dict) or not r.get("project_id"):
                        continue
                    conn.execute(
                        """
                        INSERT OR REPLACE INTO world_repos(host, day, project_id, kind, branch, head)
                        VALUES (?, ?, ?, ?, ?, ?)
                        """,
                        (
                            whost,
                            wday,
                            str(r["project_id"]),
                            str(r.get("kind") or "owned"),
                            r.get("branch"),
                            r.get("head"),
                        ),
                    )

            built_at = datetime.datetime.now(datetime.timezone.utc).isoformat().replace("+00:00", "Z")
            conn.execute("INSERT INTO meta(key, value) VALUES ('built_at', ?)", (built_at,))
            conn.execute("INSERT INTO meta(key, value) VALUES ('packs_read', ?)", (str(packs_read),))
    finally:
        conn.close()

    tmp_db.replace(db_path)
    elapsed = time.perf_counter() - t0
    db_mb = db_path.stat().st_size / (1024 * 1024)
    return RebuildStats(
        db_path=str(db_path),
        packs_read=packs_read,
        repo_snapshots_read=len(repo_snapshots),
        sessions=len(sessions),
        turns=total_turns,
        file_events=total_files,
        elapsed_sec=round(elapsed, 3),
        db_mb=round(db_mb, 2),
    )


def open_readonly(db_path: Path) -> sqlite3.Connection:
    if not db_path.is_file():
        raise FileNotFoundError(f"Index not found at {db_path}. Run `rem rebuild` first.")
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    if "parent_episode_id" not in {row["name"] for row in conn.execute("PRAGMA table_info(sessions)")}:
        conn.close()
        raise RuntimeError("The index predates side chats. Run `rem rebuild` to update it.")
    return conn
