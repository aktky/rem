import json
import sqlite3
import tempfile
import unittest
from pathlib import Path

from rem.capture import _load_agy_summaries, run_capture
from rem.zstd_io import iter_jsonl_zst


class AntigravitySideTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name)
        self.app = self.home / ".gemini/antigravity"
        (self.app / "conversations").mkdir(parents=True)
        self.summary = self.app / "conversation_summaries.db"
        self.db = sqlite3.connect(self.summary, isolation_level=None)
        self.addCleanup(self.db.close)
        self.db.executescript("""
            CREATE TABLE conversation_summaries (
                conversation_id TEXT PRIMARY KEY, title TEXT, workspace_uris TEXT,
                nesting_depth INTEGER, parent_conversation_id TEXT, non_top_level INTEGER, source TEXT
            );
            INSERT INTO conversation_summaries VALUES
                ('main', 'Parent title', '["file:///project"]', 0, '', 0, '');
            CREATE TABLE conversation_parents (conversation_id TEXT PRIMARY KEY, parent_id TEXT);
            INSERT INTO conversation_parents VALUES ('side', 'main');
        """)
        self.main = self.transcript("main")
        self.side = self.transcript("side")
        self.trajectory = self.app / "conversations/side.db"

    def transcript(self, sid: str, source: str | None = "USER_EXPLICIT", text: str = "question") -> Path:
        path = self.app / "brain" / sid / ".system_generated/logs/transcript.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        row = {"type": "USER_INPUT", "source": source, "content": f"<USER_REQUEST>{text}</USER_REQUEST>"}
        path.write_text(json.dumps(row) + "\n")
        return path

    def trajectory_db(self, kind: int = 22) -> sqlite3.Connection:
        db = sqlite3.connect(self.trajectory, isolation_level=None)
        self.addCleanup(db.close)
        db.execute("CREATE TABLE trajectory_meta (trajectory_type INTEGER)")
        db.execute("INSERT INTO trajectory_meta VALUES (?)", (kind,))
        return db

    def capture(self) -> list[dict]:
        cap = run_capture(
            sot_dir=self.home / "sot", state_dir=self.home / "state",
            home_dir=self.home, host="test", include_repos=False,
        )
        if not cap.pack_path:
            return []
        return [r for r in iter_jsonl_zst(Path(cap.pack_path)) if r.get("s") == "side"]

    def test_retries_unchanged_log_until_type_and_parent_are_available(self) -> None:
        self.assertEqual(self.capture(), [])
        self.assertFalse(self.trajectory.exists())
        db = self.trajectory_db(4)
        self.assertEqual(self.capture(), [])
        db.execute("UPDATE trajectory_meta SET trajectory_type = 22")
        self.main.unlink()
        self.assertEqual(self.capture(), [])
        self.transcript("main", text="")
        self.assertEqual(self.capture(), [])
        self.transcript("main")
        rows = self.capture()
        self.assertEqual([r["n"] for r in rows], [0, 1])
        self.assertEqual(rows[0]["raw"], {})
        self.assertEqual(rows[0]["meta"], {"is_side_chat": True, "parent_session_id": "main", "cwd": "/project"})
        self.assertEqual(self.capture(), [])
        with self.side.open("a") as f:
            f.write(json.dumps({"type": "PLANNER_RESPONSE", "content": "answer"}) + "\n")
        self.db.execute("ALTER TABLE conversation_parents RENAME TO unavailable")
        self.assertEqual(self.capture(), [])
        self.db.execute("ALTER TABLE unavailable RENAME TO conversation_parents")
        self.assertEqual([r["n"] for r in self.capture()], [2])

    def test_links_previously_captured_transcript_once_without_replaying_turns(self) -> None:
        self.trajectory_db()
        self.capture()
        state = self.home / "state/capture_state.json"
        old = json.loads(state.read_text())
        del old["side_chats"]
        state.write_text(json.dumps(old))
        rows = self.capture()
        self.assertEqual([r["n"] for r in rows], [0])
        self.assertEqual(rows[0]["meta"]["parent_session_id"], "main")
        self.assertEqual(self.capture(), [])

    def test_requires_human_desktop_parent(self) -> None:
        self.trajectory_db()
        parent = self.db.execute("SELECT * FROM conversation_summaries").fetchone()
        for change in (
            "nesting_depth = 1", "parent_conversation_id = 'other'", "non_top_level = 1",
            "source = 'CORTEX_TRAJECTORY_SOURCE_CLI'", "workspace_uris = '/tmp/agy-worker'",
            "conversation_id = 'other'",
        ):
            with self.subTest(change=change):
                self.db.execute(f"UPDATE conversation_summaries SET {change}")
                self.assertNotIn(self.side.parents[2], _load_agy_summaries([self.summary]))
                self.db.execute("DELETE FROM conversation_summaries")
                self.db.execute("INSERT INTO conversation_summaries VALUES (?, ?, ?, ?, ?, ?, ?)", parent)

    def test_requires_explicit_child_input(self) -> None:
        self.trajectory_db()
        for source, text in [(None, "question"), ("SYSTEM", "question"), ("USER_EXPLICIT", " ")]:
            self.transcript("side", source, text)
            self.assertEqual(self.capture(), [])

    def test_rejects_paths_and_unsupported_cli_links(self) -> None:
        self.trajectory_db()
        self.db.execute("UPDATE conversation_parents SET conversation_id = './side'")
        self.assertNotIn(self.side.parents[2], _load_agy_summaries([self.summary]))
        self.db.execute("UPDATE conversation_parents SET conversation_id = 'side'")
        self.db.close()
        cli = self.app.with_name("antigravity-cli")
        self.app.rename(cli)
        self.assertNotIn(cli / "brain/side", _load_agy_summaries([cli / self.summary.name]))
